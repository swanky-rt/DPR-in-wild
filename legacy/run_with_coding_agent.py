import os
import json
import sqlite3
from datetime import datetime
from tqdm import tqdm
import subprocess
from src.args import ArgParser
from src.cli_ui import init_ui
from src.clustering import ensure_inference_clusters
from src.queries import resolve_queries
from src.query_runner import QueryRunner
from src.sql_db import build_cluster_sqlite, load_cluster_table_metas
from src.utils import load_json, log, resolve_default_paths, save_json, set_seed


if __name__ == "__main__":
    parser = ArgParser()
    args = parser.parse_args()
    resolve_default_paths(args)
    set_seed(args.seed)

    print("Script arguments:")
    print(args.__dict__, "\n")

    # Output / log directory
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = (
        os.path.join(args.output_dir, timestamp)
        if args.use_timestamp_dir
        else args.output_dir
    )
    os.makedirs(log_dir, exist_ok=True)

    args_file = os.path.join(log_dir, "args.json")
    with open(args_file, "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"\nArguments saved to {args_file}\n")

    ui = init_ui(silent=args.silent, rich_cli=args.rich_cli)

    def run_dpr_discovery_pipeline() -> None:
        if ui.rich_cli:
            ui.configure_queries(1)
            ui.set_phase("Setup")
        inference_clusters = ensure_inference_clusters(args)
        log(f"Inference clusters: {len(inference_clusters)}", silent=args.silent)

        if args.expand_inference_clusters:
            # TODO: merge inference clusters by semantic plausibility
            log(
                "expand_inference_clusters=True is not implemented yet.",
                silent=args.silent,
            )

        queries = resolve_queries(args)
        if ui.rich_cli:
            ui.configure_queries(len(queries))

        all_results = []
        runner = QueryRunner(args, inference_clusters, log_dir)

        query_iter = enumerate(queries, start=1)
        if ui.rich_cli:
            for i, q in query_iter:
                result = runner.run(q, query_index=i, query_total=len(queries))
                all_results.append(result)
                ui.finish_query()
        else:
            for q in tqdm(queries, desc="Queries", disable=args.silent):
                all_results.append(runner.run(q))

        results_fpath = os.path.join(log_dir, "results_all.json")
        save_json(results_fpath, all_results)
        ui.set_results_summary(
            results_fpath,
            n_queries=len(queries),
            n_completed=len(all_results),
        )
        log(f"\nDone. Results in {results_fpath}", silent=args.silent)

    def build_coding_agent_sqlite_db() -> str:
      
        sqlite_db_path = os.path.join(log_dir, "data_lake.sqlite")
        schema_path = os.path.join(args.tables_lake_dir, "schema_descriptions.json")
        if not os.path.isfile(schema_path):
            raise FileNotFoundError(f"schema_descriptions.json not found: {schema_path}")

        schema = load_json(schema_path)
        if not isinstance(schema, dict):
            raise ValueError(f"Expected object in {schema_path}")
        table_ids = list(schema.keys())

        log(
            f"Building in-memory SQLite DB from {len(table_ids)} lake tables "
            f"and materializing to {sqlite_db_path}",
            silent=args.silent,
        )

        table_metas = load_cluster_table_metas(args.tables_lake_dir, table_ids)
        conn, _schema_string = build_cluster_sqlite(table_metas)
        try:
            dest = sqlite3.connect(sqlite_db_path)
            try:
                conn.backup(dest)
            finally:
                dest.close()
        finally:
            conn.close()

        if not os.path.isfile(sqlite_db_path):
            raise FileNotFoundError(
                f"SQLite DB materialization completed, but DB was not found at {sqlite_db_path}"
            )

        log(
            f"Materialized data lake SQLite DB: {sqlite_db_path}",
            silent=args.silent,
        )

        return sqlite_db_path


    def build_coding_agent_prompt(
        query_id: str,
        user_query: str,
        coverage: str,
        sqlite_db_path: str,
        schema_descriptions_path: str,
        sql_budget: int,
        query_output_dir: str,
    ) -> str:
        return f"""You are a coding agent answering a user question using SQL over a SQLite database.

Use only the provided SQLite database as evidence. Do not use outside knowledge.

QUERY ID:
{query_id}

USER QUESTION:
{user_query}

USER QUERY COVERAGE BUCKET:
{coverage}

SCHEMA DESCRIPTIONS FILE:
{schema_descriptions_path}

SQLITE DATABASE:
{sqlite_db_path}

OUTPUT FOLDER:
{query_output_dir}

SQL BUDGET:
You should run up to {sql_budget} main evidence SQL queries.
Main evidence SQL queries are queries over source tables used to answer the user question.
Reading or searching schema_descriptions.json to find relevant tables does not count toward the SQL budget.
If a main evidence SQL query fails, you may retry a corrected version up to 3 times. Do not count the retries towards the SQL budget.

SCHEMA DESCRIPTIONS FILE FORMAT:
The file is a JSON object keyed by table_id (for example "T1", "T5990").
Each table entry contains:
- domain
- title
- columns
- description
- numeric_columns
- categorical_columns
- entities

SQLITE DATABASE FORMAT:
- Each source table is stored as its own SQL table in the SQLite database.
- The SQL table name matches the table_id key from schema_descriptions.json.
  Example: if the table_id is T10, query it as "T10".

QUERY STRATEGY:
- First, search through schema_descriptions.json to identify relevant table_ids for the user question.
- After selecting relevant table_ids, query those source tables directly in SQLite.
- Use joins when useful across shared names, teams, dates, countries, events, or other comparable columns.
- Keep the answer grounded in SQL outputs.

FOR EACH MAIN EVIDENCE SQL ITERATION, RECORD:
- step (1-based index)
- sub_question (what the SQL is trying to answer)
- answer (natural language summary of what the SQL output means)
- sql (exact main evidence SQL query)
- execution:
  - ok (true if the query succeeded, false otherwise)
  - error (null if ok, otherwise the error message)
  - row_count (number of rows returned)
  - rows (list of row objects with column names as keys)

FINAL OUTPUT:
Create exactly one file named final_answer.json inside the output folder.

The file must be valid JSON with exactly these top-level fields:

{{
  "query_id": "{query_id}",
  "user_query": "{user_query}",
  "coverage": "{coverage}",
  "answer": "<Final natural language combined answer from all iteration answers that answers the user question>",
  "relevant_table_ids": ["<table_id>", "..."],
  "iterations": [
    {{
      "step": 1,
      "sub_question": "<what the SQL is trying to answer>",
      "answer": "<what the SQL output means>",
      "sql": "<exact main evidence SQL query>",
      "execution": {{
        "ok": true,
        "error": null,
        "row_count": 0,
        "rows": [
          {{"column_name": "actual returned value"}}
        ]
      }}
    }}
  ]
}}

relevant_table_ids must list every source table_id (for example T5990) used across all main evidence SQL queries in iterations.

Do NOT use markdown formatting in JSON values.
""" 

    def run_coding_agent_baseline() -> None:
        queries = resolve_queries(args)
        sqlite_db_path = build_coding_agent_sqlite_db()

        prompts_dir = os.path.join(log_dir, "prompts")
        agent_runs_dir = os.path.join(log_dir, "agent_runs")
        logs_dir = os.path.join(log_dir, "logs")

        os.makedirs(prompts_dir, exist_ok=True)
        os.makedirs(agent_runs_dir, exist_ok=True)
        os.makedirs(logs_dir, exist_ok=True)

        if ui.rich_cli:
            ui.configure_queries(len(queries))
            ui.set_phase("Coding agent baseline")

        log(
            f"Running coding-agent baseline for {len(queries)} queries "
            f"with sql_budget={args.sql_budget}",
            silent=args.silent,
        )

        log(
            f"Data lake SQLite DB path: {sqlite_db_path}",
            silent=args.silent,
        )

        schema_descriptions_path = os.path.join(
            args.tables_lake_dir, "schema_descriptions.json"
        )

        log(
            f"Schema descriptions path: {schema_descriptions_path}",
            silent=args.silent,
        )

        all_results = []

        for i, query_record in enumerate(queries, start=1):
            query_id = query_record["query_id"]
            user_query = query_record["query_text"]
            coverage = query_record.get("coverage", "unknown")

            query_output_dir = os.path.join(agent_runs_dir, f"query_{query_id}")
            os.makedirs(query_output_dir, exist_ok=True)

            if ui.rich_cli:
                ui.begin_query(i, query_id, user_query, args.sql_budget)
                ui.set_status("Building coding-agent prompt")

            prompt = build_coding_agent_prompt(
                query_id=query_id,
                user_query=user_query,
                coverage=coverage,
                sqlite_db_path=sqlite_db_path,
                schema_descriptions_path=schema_descriptions_path,
                sql_budget=args.sql_budget,
                query_output_dir=query_output_dir,
            )

            prompt_path = os.path.join(prompts_dir, f"query_{query_id}_prompt.txt")
            with open(prompt_path, "w", encoding="utf-8") as f:
                f.write(prompt)

            if ui.rich_cli:
                ui.set_status("Running OpenCode")

            model_name = f"{args.llm_provider}/{args.llm_model}"

            stdout_path = os.path.join(
                logs_dir,
                f"query_{query_id}_opencode_stdout.txt",
            )
            stderr_path = os.path.join(
                logs_dir,
                f"query_{query_id}_opencode_stderr.txt",
            )
            final_json_path = os.path.join(query_output_dir, "final_answer.json")

            cmd = [
                "opencode",
                "run",
                "--model",
                model_name,
                prompt,
            ]

            log(
                f"[coding_agent] Running OpenCode for query {query_id} "
                f"using model {model_name}",
                silent=args.silent,
            )

            try:
                completed = subprocess.run(
                    cmd,
                    text=True,
                    capture_output=True,
                    timeout=1800,  # 30 minutes per query
                )

                stdout_text = completed.stdout or ""
                stderr_text = completed.stderr or ""
                returncode = completed.returncode
                status = "completed" if completed.returncode == 0 else "failed"

            except subprocess.TimeoutExpired as exc:
                stdout_text = exc.stdout or ""
                stderr_text = exc.stderr or ""
                returncode = None
                status = "timeout"

            with open(stdout_path, "w", encoding="utf-8") as f:
                f.write(stdout_text)

            with open(stderr_path, "w", encoding="utf-8") as f:
                f.write(stderr_text)

            if not os.path.isfile(final_json_path):
                fallback_output = {
                    "query_id": query_id,
                    "user_query": user_query,
                    "coverage": coverage,
                    "answer": stdout_text,
                    "relevant_table_ids": [],
                    "iterations": [],
                }
                save_json(final_json_path, fallback_output)

            query_result = load_json(final_json_path)
            query_result = {
                "query_id": str(query_result.get("query_id", query_id)),
                "user_query": query_result.get("user_query", user_query),
                "coverage": query_result.get("coverage", coverage),
                "answer": query_result.get("answer", ""),
                "relevant_table_ids": query_result.get("relevant_table_ids", []),
                "iterations": query_result.get("iterations", []),
            }
            save_json(final_json_path, query_result)

            result = {
                "query_id": query_id,
                "user_query": user_query,
                "coverage": coverage,
                "sql_budget": args.sql_budget,
                "sqlite_db_path": sqlite_db_path,
                "prompt_path": prompt_path,
                "query_output_dir": query_output_dir,
                "status": status,
                "opencode": {
                    "model": model_name,
                    "returncode": returncode,
                    "stdout_path": stdout_path,
                    "stderr_path": stderr_path,
                    "final_json_path": final_json_path,
                },
            }

            metadata_path = os.path.join(query_output_dir, "run_metadata.json")
            save_json(metadata_path, result)

            all_results.append(query_result)

            log(
                f"[coding_agent] Finished query {i}/{len(queries)}: "
                f"{query_id} ({coverage}) with status={status}",
                silent=args.silent,
            )
            log(
                f"[coding_agent] Prompt saved to {prompt_path}",
                silent=args.silent,
            )
            log(
                f"[coding_agent] Final JSON saved to {final_json_path}",
                silent=args.silent,
            )
            log(
                f"[coding_agent] Query output directory: {query_output_dir}",
                silent=args.silent,
            )

            if ui.rich_cli:
                ui.set_status(status)
                ui.finish_query()

        results_fpath = os.path.join(log_dir, "coding_agent_results_all.json")
        save_json(results_fpath, all_results)

        if ui.rich_cli:
            ui.set_phase("Done")

        log(
            f"\nDone. Coding-agent outputs saved in {log_dir}",
            silent=args.silent,
        )


    

    with ui.session():
        if args.pipeline == "dpr_discovery":
            run_dpr_discovery_pipeline()
        elif args.pipeline == "coding_agent":
            run_coding_agent_baseline()
        else:
            raise ValueError(f"Unknown pipeline: {args.pipeline}")