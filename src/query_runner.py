"""Per-query budget loop: cluster selection, sub-questions, SQL, answers."""

import os
import random
from typing import Any, Dict, List, Optional, TypedDict
from langgraph.graph import END, StateGraph

from src.cluster_selection import select_cluster
from src.embeddings import filter_clusters_by_tables, get_relevant_table_ids
from src.llm import get_llm_client
from src.report import generate_final_report
from src.sql_db import (
    build_cluster_sqlite,
    execute_sql,
    fetch_sample_rows,
    load_cluster_table_metas,
)
from src.sql_qa import answer_from_sql_results, generate_sql
from src.sql_qa import refine_sql_with_error
from src.subquestions import (
    filter_semantically_duplicate_subquestions,
    generate_subquestions,
)
from src.utils import ensure_dir, log, save_json


class SQLLoopState(TypedDict, total=False):
    attempt_count: int
    max_attempts: int
    refine_strategy: str
    empty_result: bool
    last_sql: str
    last_error: Optional[str]
    last_row_count: int
    attempts_log: List[Dict[str, Any]]


def _pick_refine_strategy(
    attempt_idx: int,
    last_ok: bool,
    last_row_count: int,
    last_error: Optional[str],
) -> str:
    """
    Inspired by Stage-3's reason_node in pipelinenew_query.py.
    We keep the same *shape* of the retry phases without reproducing every heuristic.
    """
    if attempt_idx <= 0:
        return "generate"
    if attempt_idx == 1:
        return "simplify_drop_join"
    if last_error:
        return "debug"
    if last_ok and last_row_count == 0:
        return "discovery"
    return "debug"


def _run_subquestion_sql_loop_langgraph(
    *,
    client,
    model: str,
    conn,
    sub_question: str,
    schema_string: str,
    samples_string: str,
    temperature: float,
    max_attempts: int,
) -> Dict[str, Any]:
    """
    LangGraph SQL loop in the style of Stage-3's _run_subquestion_sql_loop_langgraph:
    reason -> propose_sql -> execute_sql with conditional retries.

    Attempt 0 generates SQL; subsequent attempts refine based on observed tool output.
    """

    def reason_node(state: SQLLoopState) -> SQLLoopState:
        attempt_idx = int(state.get("attempt_count", 0))
        attempts = state.get("attempts_log") or []
        last_ok = bool(attempts[-1].get("ok")) if attempts else False
        last_row_count = int(attempts[-1].get("row_count", 0) or 0) if attempts else 0
        last_error = attempts[-1].get("error") if attempts else None

        empty = bool(last_ok) and last_row_count == 0 and not last_error
        strategy = _pick_refine_strategy(
            attempt_idx, last_ok, last_row_count, last_error
        )
        return {
            "empty_result": empty,
            "refine_strategy": strategy,
            "last_error": last_error,
            "last_row_count": last_row_count,
        }

    def propose_sql_node(state: SQLLoopState) -> SQLLoopState:
        attempt_idx = int(state.get("attempt_count", 0))
        last_sql = state.get("last_sql", "")
        last_error = state.get("last_error")
        empty_result = bool(state.get("empty_result", False))

        if attempt_idx == 0 or not last_sql:
            sql = generate_sql(
                client,
                model,
                sub_question,
                schema_string,
                samples_string,
                temperature,
            )
        else:
            sql = refine_sql_with_error(
                client,
                model,
                sub_question,
                schema_string,
                samples_string,
                previous_sql=last_sql,
                error_message=last_error,
                empty_result=empty_result,
                temperature=temperature,
                attempts_log=state.get("attempts_log") or [],
            )
        return {"last_sql": sql}

    def execute_sql_node(state: SQLLoopState) -> SQLLoopState:
        attempt_idx = int(state.get("attempt_count", 0))
        sql = state.get("last_sql", "")
        result = execute_sql(conn, sql)

        attempts = list(state.get("attempts_log") or [])
        attempts.append(
            {
                "attempt": attempt_idx + 1,
                "sql": sql,
                "ok": bool(result.get("ok")),
                "row_count": int(result.get("row_count", 0) or 0),
                "error": result.get("error"),
            }
        )

        return {
            "attempt_count": attempt_idx + 1,
            "attempts_log": attempts,
            "last_sql": sql,
            "last_error": result.get("error"),
            "last_row_count": int(result.get("row_count", 0) or 0),
        }

    def should_continue(state: SQLLoopState) -> str:
        attempts = state.get("attempts_log") or []
        if attempts:
            last = attempts[-1]
            if last.get("ok") and int(last.get("row_count", 0) or 0) > 0:
                return "done"
        if int(state.get("attempt_count", 0)) >= int(
            state.get("max_attempts", max_attempts)
        ):
            return "done"
        return "retry"

    graph = StateGraph(SQLLoopState)
    graph.add_node("reason", reason_node)
    graph.add_node("propose_sql", propose_sql_node)
    graph.add_node("execute_sql", execute_sql_node)

    graph.set_entry_point("reason")
    graph.add_edge("reason", "propose_sql")
    graph.add_edge("propose_sql", "execute_sql")
    graph.add_conditional_edges(
        "execute_sql",
        should_continue,
        {"retry": "reason", "done": END},
    )

    app = graph.compile()
    final: SQLLoopState = app.invoke(
        {
            "attempt_count": 0,
            "max_attempts": max_attempts,
            "attempts_log": [],
            "last_sql": "",
            "last_error": None,
            "last_row_count": 0,
            "empty_result": False,
            "refine_strategy": "generate",
        }
    )

    attempts_log = final.get("attempts_log") or []
    last_sql = final.get("last_sql") or ""
    exec_result = (
        execute_sql(conn, last_sql)
        if last_sql
        else {"ok": False, "error": "no sql", "row_count": 0, "rows": []}
    )
    return {"sql": last_sql, "execution": exec_result, "attempts_log": attempts_log}


class QueryRunner:
    """Runs the budget loop for one user query."""

    def __init__(self, args, inference_clusters: List[dict], log_dir: str):
        self.args = args
        self.inference_clusters = inference_clusters
        self.log_dir = log_dir
        self.rng = random.Random(args.seed)
        self.client, self.model = get_llm_client()

        # Per-query state across budget iterations
        self.answered_subquestions: List[str] = []
        # cluster_id -> untried sub-questions for that cluster (reused across budget)
        self.pending_subquestions: Dict[str, List[str]] = {}
        self.iterations: List[Dict[str, Any]] = []
        self.relevant_table_ids: List[str] = []
        self.candidate_clusters: List[dict] = []

    def _query_output_dir(self, query_id: str) -> str:
        return ensure_dir(os.path.join(self.log_dir, str(query_id)))

    def run(self, query_record: Dict[str, str]) -> Dict[str, Any]:
        query_id = query_record["query_id"]
        user_query = query_record["query_text"]
        out_dir = self._query_output_dir(query_id)

        log(
            f"\n=== Query {query_id} ===\n{user_query[:120]}...",
            silent=self.args.silent,
        )

        # Compute once per query (reused across all budget iterations)
        self.relevant_table_ids = get_relevant_table_ids(
            user_query,
            self.args.table_embeddings_path,
            self.args.k_relevant_tables,
            self.args.embedding_model,
        )
        self.candidate_clusters = filter_clusters_by_tables(
            self.inference_clusters,
            self.relevant_table_ids,
        )
        if not self.candidate_clusters:
            log(
                "No clusters overlap relevant tables; skipping this query.",
                silent=self.args.silent,
            )
            self.iterations = []

        for step in range(1, self.args.budget + 1):
            log(f"  Budget step {step}/{self.args.budget}", silent=self.args.silent)
            iteration = self._run_one_iteration(user_query, step)
            if iteration:
                self.iterations.append(iteration)
                path = os.path.join(out_dir, f"iteration_{step:03d}.json")
                save_json(path, iteration)

        report = generate_final_report(
            self.client,
            self.model,
            user_query,
            self.iterations,
            self.args.temperature,
        )

        result = {
            "query_id": query_id,
            "user_query": user_query,
            "coverage": query_record.get("coverage"),
            "answer": report,
            "relevant_table_ids": self.relevant_table_ids,
            "iterations": self.iterations,
        }
        save_json(os.path.join(out_dir, "result.json"), result)
        return result

    def _run_one_iteration(self, user_query: str, step: int) -> Dict[str, Any]:
        if not self.candidate_clusters:
            return {}

        # Sample a cluster (candidate set fixed per query)
        cluster = select_cluster(
            self.candidate_clusters,
            self.args.cluster_selection_method,
            self.rng,
        )
        cluster_id = cluster.get("cluster_id") or "unknown"
        table_ids = [t["table_id"] for t in cluster.get("tables", [])]

        # 4) Sub-questions: reuse pending pool or generate new ones
        pool = self.pending_subquestions.get(cluster_id, [])

        _n_retries = 3
        for _retry in range(_n_retries):
            if not pool:
                pool = generate_subquestions(
                    self.client,
                    self.model,
                    user_query,
                    cluster,
                    self.args.k_subquestions,
                    self.args.temperature,
                )

                if pool:
                    filtered_pool = filter_semantically_duplicate_subquestions(
                        self.client,
                        self.model,
                        self.answered_subquestions,
                        pool,
                        self.args.temperature,
                    )
                    n_filtered = len(pool) - len(filtered_pool)
                    log(f"Removed {n_filtered} semantically duplicate sub-questions.")
                    if len(filtered_pool) > 0:
                        self.pending_subquestions[cluster_id] = filtered_pool
                        break
                    else:
                        pool = []
                else:
                    log(
                        f"Attempt {_retry + 1}/{_n_retries} failed to generate new sub-questions..."
                    )

        if not pool:
            log(
                "Failed to generate new sub-questions after all retries.",
                silent=self.args.silent,
            )
            return {}

        # Select a sub-question from the pool
        sub_question = self.rng.choice(pool)
        pool.remove(sub_question)
        self.pending_subquestions[cluster_id] = pool  # update the pool
        self.answered_subquestions.append(sub_question)  # add to the answered list

        # 5) SQL over cluster tables in SQLite
        table_metas = load_cluster_table_metas(self.args.tables_lake_dir, table_ids)
        conn, schema_string = build_cluster_sqlite(table_metas)
        try:
            samples = fetch_sample_rows(conn, table_ids[:10])
            loop_out = _run_subquestion_sql_loop_langgraph(
                client=self.client,
                model=self.model,
                conn=conn,
                sub_question=sub_question,
                schema_string=schema_string,
                samples_string=samples,
                temperature=self.args.temperature,
                max_attempts=self.args.max_sql_attempts,
            )
            sql = loop_out["sql"]
            exec_result = loop_out["execution"]
            sql_attempts = loop_out["attempts_log"]
            answer = answer_from_sql_results(
                self.client,
                self.model,
                sub_question,
                sql,
                exec_result,
                self.args.temperature,
            )
        finally:
            conn.close()

        return {
            "step": step,
            "selected_cluster": {
                "id": cluster.get("cluster_id"),
                "description": cluster.get("description"),
                "table_ids": table_ids,
            },
            "sql_attempts": sql_attempts,
            "sub_question": sub_question,
            "sql": sql,
            "execution": exec_result,
            "answer": answer,
        }
