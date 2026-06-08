"""Evaluation metrics computed during the query budget loop."""

from __future__ import annotations

import functools
import os
import re
from typing import Any, Dict, List, Optional, Set

import numpy as np

from src.embedding_client import EmbeddingClient
from src.llm import LLMClient, chat, parse_json_from_llm
from src.sql_db import extract_tables_from_sql
from src.utils import load_json

VALID_LLM_SCORES = (0.0, 0.5, 0.75, 1.0)

_TABLE_ID_RE = re.compile(r"^T\d+$", re.IGNORECASE)
_PASSAGE_ID_RE = re.compile(r"^P\d+$", re.IGNORECASE)
_PASSAGE_CITATION_RE = re.compile(r"\[P(\d+)\]", re.IGNORECASE)


def _snap_llm_score(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.5
    return min(VALID_LLM_SCORES, key=lambda s: abs(s - v))


def _round4(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), 4)


def _normalize_table_ids(table_ids: Optional[List[str]]) -> Set[str]:
    if not table_ids:
        return set()
    return {str(t).upper() for t in table_ids}


def _normalize_passage_ids(passage_ids: Optional[List[str]]) -> Set[str]:
    return _normalize_table_ids(passage_ids)


@functools.lru_cache(maxsize=8)
def load_uid_to_table_id_mapping(path: str) -> Dict[str, str]:
    """Load HybridQA table uid -> T<id> mapping from JSON."""
    if not path or not os.path.isfile(path):
        return {}
    data = load_json(path)
    if isinstance(data, dict) and isinstance(data.get("uid_to_table_id"), dict):
        mapping = data["uid_to_table_id"]
    elif isinstance(data, dict):
        mapping = data
    else:
        return {}
    return {str(uid): str(table_id) for uid, table_id in mapping.items()}


@functools.lru_cache(maxsize=8)
def load_uid_to_passage_id_mapping(path: str) -> Dict[str, str]:
    """Load HybridQA passage uid -> P<id> mapping from JSON."""
    if not path or not os.path.isfile(path):
        return {}
    data = load_json(path)
    if not isinstance(data, dict):
        return {}
    return {str(uid): str(passage_id) for uid, passage_id in data.items()}


def map_gt_table_id(item_id: str, uid_to_table_id: Optional[Dict[str, str]] = None) -> str:
    """Normalize a ground-truth table id to canonical ``T<id>`` form."""
    value = str(item_id).strip()
    if _TABLE_ID_RE.match(value):
        return value.upper()
    mapping = uid_to_table_id or {}
    mapped = mapping.get(value)
    if mapped:
        return mapped.upper()
    return value.upper()


def map_gt_passage_id(
    item_id: str,
    uid_to_passage_id: Optional[Dict[str, str]] = None,
) -> str:
    """Normalize a ground-truth passage id to canonical ``P<id>`` form."""
    value = str(item_id).strip()
    if _PASSAGE_ID_RE.match(value):
        return value.upper()
    mapping = uid_to_passage_id or {}
    mapped = mapping.get(value)
    if mapped:
        return mapped.upper()
    return value.upper()


def _map_gt_ids(
    item_ids: List[Any],
    mapper,
    uid_mapping: Optional[Dict[str, str]] = None,
) -> List[str]:
    return [mapper(str(item_id), uid_mapping) for item_id in item_ids]


def extract_gt_table_ids(
    ground_truth: Optional[Dict[str, Any]],
    *,
    uid_to_table_id: Optional[Dict[str, str]] = None,
) -> Optional[List[str]]:
    """Return ground-truth table IDs from either ``tables`` or ``table`` key."""
    if not isinstance(ground_truth, dict):
        return None
    for key in ("tables", "table"):
        value = ground_truth.get(key)
        if isinstance(value, list):
            return _map_gt_ids(value, map_gt_table_id, uid_to_table_id)
    return None


def extract_gt_passage_ids(
    ground_truth: Optional[Dict[str, Any]],
    *,
    uid_to_passage_id: Optional[Dict[str, str]] = None,
    passage_type: str = "synth",
) -> Optional[List[str]]:
    """Return ground-truth passage IDs from passage/text keys in ``ground_truth``."""
    if not isinstance(ground_truth, dict):
        return None
    if passage_type == "raw":
        keys = ("passages", "texts", "text")
    else:
        keys = ("passages", "texts", "synth_text")
    for key in keys:
        value = ground_truth.get(key)
        if isinstance(value, list):
            return _map_gt_ids(value, map_gt_passage_id, uid_to_passage_id)
    return None


@functools.lru_cache(maxsize=8)
def count_lake_tables(tables_lake_dir: str) -> int:
    """Number of tables in the data lake (from schema_descriptions.json)."""
    schema_path = os.path.join(tables_lake_dir, "schema_descriptions.json")
    if not os.path.isfile(schema_path):
        return 0
    metadata = load_json(schema_path)
    return len(metadata)


def is_successful_iteration(execution: Optional[dict]) -> bool:
    if not execution:
        return False
    return bool(execution.get("ok")) and int(execution.get("row_count", 0) or 0) > 0


def is_report_eligible_iteration(iteration: dict) -> bool:
    """Include successful SQL runs and passage-only answers in the final report."""
    if iteration.get("needs_sql"):
        return is_successful_iteration(iteration.get("execution"))
    return True


def compute_table_recall(used_tables: Set[str], gt_tables: Set[str]) -> Optional[float]:
    if not gt_tables:
        return None
    if not used_tables:
        return 0.0
    return len(used_tables & gt_tables) / len(gt_tables)


def compute_table_precision(used_tables: Set[str], gt_tables: Set[str]) -> Optional[float]:
    if not used_tables:
        return None
    if not gt_tables:
        return None
    return len(used_tables & gt_tables) / len(used_tables)


def compute_lake_coverage(used_tables: Set[str], total_lake_tables: int) -> Optional[float]:
    if total_lake_tables <= 0:
        return None
    return len(used_tables) / total_lake_tables


def compute_gt_in_top_k(
    gt_tables: Set[str],
    relevant_table_ids: List[str],
) -> Optional[float]:
    if not gt_tables:
        return None
    top_k = _normalize_table_ids(relevant_table_ids)
    return len(gt_tables & top_k) / len(gt_tables)


def compute_gt_reachable(
    gt_tables: Set[str],
    inference_clusters: List[dict],
    relevant_table_ids: List[str],
) -> Optional[float]:
    if not gt_tables:
        return None
    rel = set(relevant_table_ids)
    reachable: Set[str] = set()
    for cluster in inference_clusters:
        cluster_tables = {
            t["table_id"] for t in cluster.get("tables", []) if t.get("table_id")
        }
        if cluster_tables & rel:
            reachable |= cluster_tables
    return len(gt_tables & reachable) / len(gt_tables)


def extract_passages_from_answer(text: str) -> Set[str]:
    """Return passage IDs cited in an answer as ``[P<id>]`` markers."""
    if not text:
        return set()
    return {f"P{match}" for match in _PASSAGE_CITATION_RE.findall(text)}


def compute_passage_recall(
    cited_passages: Set[str],
    gt_passages: Set[str],
) -> Optional[float]:
    return compute_table_recall(cited_passages, gt_passages)


def compute_passage_precision(
    cited_passages: Set[str],
    gt_passages: Set[str],
) -> Optional[float]:
    return compute_table_precision(cited_passages, gt_passages)


def compute_passage_gt_in_top_k(
    gt_passages: Set[str],
    relevant_passage_ids: List[str],
) -> Optional[float]:
    if not gt_passages:
        return None
    top_k = _normalize_passage_ids(relevant_passage_ids)
    return len(gt_passages & top_k) / len(gt_passages)


def compute_passage_gt_reachable(
    gt_passages: Set[str],
    inference_clusters: List[dict],
    relevant_passage_ids: List[str],
) -> Optional[float]:
    if not gt_passages:
        return None
    rel = _normalize_passage_ids(relevant_passage_ids)
    reachable: Set[str] = set()
    for cluster in inference_clusters:
        cluster_passages = _normalize_passage_ids(
            [
                p["passage_id"]
                for p in cluster.get("passages", [])
                if p.get("passage_id")
            ]
        )
        if cluster_passages & rel:
            reachable |= cluster_passages
    return len(gt_passages & reachable) / len(gt_passages)


def _cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    normed = embeddings / norms
    return normed @ normed.T


def compute_diversity(
    texts: List[str],
    embedder: EmbeddingClient,
) -> Dict[str, Optional[float]]:
    """
    Diversity over successful findings.

    For each item i, diversity_i = 1 - mean cosine sim to all other items.
    Returns mean and max of diversity_i across items.
    """
    if len(texts) < 2:
        return {"mean": None, "max": None}

    embeddings = embedder.encode(
        texts, show_progress_bar=False, feature="metrics_diversity_embedding"
    )
    sims = _cosine_similarity_matrix(embeddings)
    n = sims.shape[0]
    per_item: List[float] = []
    for i in range(n):
        others = [sims[i, j] for j in range(n) if j != i]
        per_item.append(1.0 - float(np.mean(others)))
    return {
        "mean": _round4(float(np.mean(per_item))),
        "max": _round4(float(np.max(per_item))),
    }


FINDING_RELEVANCE_PROMPT = """Research question:
"{user_query}"

Finding:
Sub-question: {sub_question}
Answer: {answer}

SQL executed ({row_count} rows returned):
{sql}

Score how relevant this finding is to the research question.
  0    = Unrelated or does not help answer the research question
  0.5  = Tangentially related but misses the main analytical goals
  0.75 = Mostly relevant with minor gaps
  1.0  = Directly addresses an important part of the research question

Respond ONLY with valid JSON:
{{"relevance": <score>, "reasoning": "<one sentence>"}}
"""

FINDING_QUALITY_PROMPT = """Research question:
"{user_query}"

Finding:
Sub-question: {sub_question}
Answer: {answer}

SQL executed ({row_count} rows returned):
{sql}

SQL result preview:
{rows_preview}

Score the quality of this finding (support from SQL, specificity, non-triviality).
  0    = Unsupported, trivial lookup, or contradicts the SQL results
  0.5  = Weak support, vague, or mostly trivial
  0.75 = Well-supported and reasonably analytical
  1.0  = Strongly grounded, specific, and analytically valuable

Respond ONLY with valid JSON:
{{"quality": <score>, "reasoning": "<one sentence>"}}
"""

FINAL_RELEVANCE_PROMPT = """You are an expert evaluator of data-lake research reports.

Research question:
"{user_query}"

Generated report:
{report}

Score how relevant the report is to the research question.
  0    = Unrelated or addresses completely different questions
  0.5  = Partially addresses the question but misses key goals
  0.75 = Mostly addresses the question with minor gaps
  1.0  = Directly and completely addresses the research question

Respond ONLY with valid JSON:
{{"relevance": <score>, "reasoning": "<one sentence>"}}
"""

FINAL_QUALITY_PROMPT = """You are an expert evaluator of data-lake research reports.

Research question:
"{user_query}"

Generated report:
{report}

Evidence from sub-analyses:
{evidence}

Score the quality of the report (coherence, completeness, faithfulness to evidence).
  0    = Incoherent, incomplete, or invents facts beyond the evidence
  0.5  = Partial synthesis with gaps or minor unsupported claims
  0.75 = Coherent and mostly faithful to the evidence
  1.0  = Excellent synthesis — complete, coherent, and fully grounded

Respond ONLY with valid JSON:
{{"quality": <score>, "reasoning": "<one sentence>"}}
"""


def _rows_preview(execution: dict, max_rows: int = 5) -> str:
    rows = execution.get("rows") or []
    if not rows:
        return "(no rows)"
    return str(rows[:max_rows])


def llm_judge_finding(
    llm: LLMClient,
    *,
    user_query: str,
    sub_question: str,
    answer: str,
    sql: str,
    execution: dict,
    temperature: float = 1.0,
) -> Dict[str, Any]:
    row_count = int(execution.get("row_count", 0) or 0)
    relevance_raw = chat(
        llm,
        FINDING_RELEVANCE_PROMPT.format(
            user_query=user_query,
            sub_question=sub_question,
            answer=answer,
            sql=sql or "(none)",
            row_count=row_count,
        ),
        system_prompt="You are a strict research evaluator.",
        temperature=temperature,
        max_tokens=1024,
        feature="metrics_finding_relevance",
    )
    quality_raw = chat(
        llm,
        FINDING_QUALITY_PROMPT.format(
            user_query=user_query,
            sub_question=sub_question,
            answer=answer,
            sql=sql or "(none)",
            row_count=row_count,
            rows_preview=_rows_preview(execution),
        ),
        system_prompt="You are a strict research evaluator.",
        temperature=temperature,
        max_tokens=1024,
        feature="metrics_finding_quality",
    )
    try:
        rel = parse_json_from_llm(relevance_raw)
        relevance = _snap_llm_score(rel.get("relevance"))
        relevance_reasoning = str(rel.get("reasoning", ""))
    except ValueError as e:
        relevance = None
        relevance_reasoning = f"parse error: {e}"
    try:
        qual = parse_json_from_llm(quality_raw)
        quality = _snap_llm_score(qual.get("quality"))
        quality_reasoning = str(qual.get("reasoning", ""))
    except ValueError as e:
        quality = None
        quality_reasoning = f"parse error: {e}"
    return {
        "relevance": relevance,
        "relevance_reasoning": relevance_reasoning,
        "quality": quality,
        "quality_reasoning": quality_reasoning,
    }


def llm_judge_final_report(
    llm: LLMClient,
    *,
    user_query: str,
    report: str,
    iterations: List[dict],
    temperature: float = 1.0,
) -> Dict[str, Any]:
    evidence_blocks = []
    for i, it in enumerate(iterations, start=1):
        evidence_blocks.append(
            f"Finding {i}:\n"
            f"  Sub-question: {it.get('sub_question')}\n"
            f"  Answer: {it.get('answer')}\n"
            f"  Tables: {sorted(it.get('tables_used') or [])}"
        )
    evidence = "\n".join(evidence_blocks) or "(no evidence)"

    relevance_raw = chat(
        llm,
        FINAL_RELEVANCE_PROMPT.format(user_query=user_query, report=report),
        system_prompt="You are a strict research evaluator.",
        temperature=temperature,
        max_tokens=1024,
        feature="metrics_final_relevance",
    )
    quality_raw = chat(
        llm,
        FINAL_QUALITY_PROMPT.format(
            user_query=user_query,
            report=report,
            evidence=evidence,
        ),
        system_prompt="You are a strict research evaluator.",
        temperature=temperature,
        max_tokens=1024,
        feature="metrics_final_quality",
    )
    try:
        rel = parse_json_from_llm(relevance_raw)
        relevance = _snap_llm_score(rel.get("relevance"))
        relevance_reasoning = str(rel.get("reasoning", ""))
    except ValueError as e:
        relevance = None
        relevance_reasoning = f"parse error: {e}"
    try:
        qual = parse_json_from_llm(quality_raw)
        quality = _snap_llm_score(qual.get("quality"))
        quality_reasoning = str(qual.get("reasoning", ""))
    except ValueError as e:
        quality = None
        quality_reasoning = f"parse error: {e}"
    return {
        "relevance": relevance,
        "relevance_reasoning": relevance_reasoning,
        "quality": quality,
        "quality_reasoning": quality_reasoning,
    }


class MetricsTracker:
    """Accumulates per-step and query-level metrics during a query run."""

    def __init__(
        self,
        *,
        user_query: str,
        gt_tables: Optional[List[str]],
        total_lake_tables: int,
        relevant_table_ids: List[str],
        inference_clusters: List[dict],
        initial_candidate_clusters: int,
        k_relevant_tables: int,
        embedder: EmbeddingClient,
        gt_passages: Optional[List[str]] = None,
        relevant_passage_ids: Optional[List[str]] = None,
        k_relevant_passages: int = 0,
        use_passages: bool = False,
        llm: Optional[LLMClient] = None,
        temperature: float = 1.0,
        llm_judge_enabled: bool = True,
    ) -> None:
        self.user_query = user_query
        self.gt_tables = _normalize_table_ids(gt_tables)
        self.total_lake_tables = total_lake_tables
        self.relevant_table_ids = list(relevant_table_ids)
        self.inference_clusters = inference_clusters
        self.initial_candidate_clusters = initial_candidate_clusters
        self.k_relevant_tables = k_relevant_tables
        self.use_passages = use_passages
        self.gt_passages = _normalize_passage_ids(gt_passages)
        self.relevant_passage_ids = list(relevant_passage_ids or [])
        self.k_relevant_passages = k_relevant_passages
        self.embedder = embedder
        self.llm = llm
        self.temperature = temperature
        self.llm_judge_enabled = llm_judge_enabled and llm is not None

        self.tables_used_cumulative: Set[str] = set()
        self.passages_cited_cumulative: Set[str] = set()
        self.successful_findings: List[Dict[str, str]] = []
        self.steps_completed = 0
        self.steps_with_iteration = 0
        self.sql_successes = 0
        self.clusters_excluded_cumulative = 0
        self.per_step_history: List[Dict[str, Any]] = []

        self.retrieval = {
            "gt_in_top_k": _round4(
                compute_gt_in_top_k(self.gt_tables, self.relevant_table_ids)
            ),
            "gt_reachable": _round4(
                compute_gt_reachable(
                    self.gt_tables,
                    self.inference_clusters,
                    self.relevant_table_ids,
                )
            ),
            "k_relevant_tables": k_relevant_tables,
            "n_gt_tables": len(self.gt_tables),
        }
        if self.use_passages:
            self.retrieval.update(
                {
                    "passage_gt_in_top_k": _round4(
                        compute_passage_gt_in_top_k(
                            self.gt_passages,
                            self.relevant_passage_ids,
                        )
                    ),
                    "passage_gt_reachable": _round4(
                        compute_passage_gt_reachable(
                            self.gt_passages,
                            self.inference_clusters,
                            self.relevant_passage_ids,
                        )
                    ),
                    "k_relevant_passages": k_relevant_passages,
                    "n_gt_passages": len(self.gt_passages),
                }
            )

    def _passage_cumulative_metrics(self) -> Dict[str, Any]:
        if not self.use_passages:
            return {}
        recall = compute_passage_recall(
            self.passages_cited_cumulative,
            self.gt_passages,
        )
        precision = compute_passage_precision(
            self.passages_cited_cumulative,
            self.gt_passages,
        )
        return {
            "passage_recall": _round4(recall),
            "passage_precision": _round4(precision),
            "n_passages_cited": len(self.passages_cited_cumulative),
        }

    def _passage_step_metrics(
        self,
        passages_step: Set[str],
    ) -> Dict[str, Any]:
        if not self.use_passages:
            return {}
        return {
            "passages_cited": sorted(passages_step),
            "passage_recall_at_budget": _round4(
                compute_passage_recall(
                    self.passages_cited_cumulative,
                    self.gt_passages,
                )
            ),
            "passage_recall_marginal": _round4(
                compute_passage_recall(passages_step, self.gt_passages)
            ),
            "passage_precision_step": _round4(
                compute_passage_precision(passages_step, self.gt_passages)
            ),
            "passage_precision_cumulative": _round4(
                compute_passage_precision(
                    self.passages_cited_cumulative,
                    self.gt_passages,
                )
            ),
        }

    def _cumulative_metrics(self) -> Dict[str, Any]:
        recall = compute_table_recall(self.tables_used_cumulative, self.gt_tables)
        precision = compute_table_precision(self.tables_used_cumulative, self.gt_tables)
        lake = compute_lake_coverage(self.tables_used_cumulative, self.total_lake_tables)
        sql_rate = (
            self.sql_successes / self.steps_completed
            if self.steps_completed
            else None
        )
        attrition_rate = (
            self.clusters_excluded_cumulative / self.initial_candidate_clusters
            if self.initial_candidate_clusters
            else None
        )
        diversity = compute_diversity(
            [
                f"Sub-question: {f['sub_question']}\nAnswer: {f['answer']}"
                for f in self.successful_findings
            ],
            self.embedder,
        )
        return {
            "table_recall": _round4(recall),
            "table_precision": _round4(precision),
            "lake_coverage": _round4(lake),
            "n_tables_used": len(self.tables_used_cumulative),
            "sql_success_rate": _round4(sql_rate),
            "cluster_attrition_rate": _round4(attrition_rate),
            "n_clusters_excluded": self.clusters_excluded_cumulative,
            "diversity": diversity,
            "n_successful_findings": len(self.successful_findings),
            **self._passage_cumulative_metrics(),
        }

    def record_empty_step(self, step: int, clusters_excluded_step: int) -> Dict[str, Any]:
        """Record metrics when a budget step produces no iteration."""
        self.steps_completed = step
        self.clusters_excluded_cumulative += clusters_excluded_step
        step_metrics = {
            "step": step,
            "successful": False,
            "tables_used": [],
            "table_recall": _round4(
                compute_table_recall(self.tables_used_cumulative, self.gt_tables)
            ),
            "table_recall_at_budget": _round4(
                compute_table_recall(self.tables_used_cumulative, self.gt_tables)
            ),
            "table_precision": None,
            "lake_coverage": _round4(
                compute_lake_coverage(
                    self.tables_used_cumulative, self.total_lake_tables
                )
            ),
            "sql_success_rate_step": 0.0,
            "sql_success_rate_cumulative": _round4(
                self.sql_successes / step if step else None
            ),
            "cluster_attrition_step": clusters_excluded_step,
            "cluster_attrition_cumulative": self.clusters_excluded_cumulative,
            "cluster_attrition_rate_cumulative": _round4(
                self.clusters_excluded_cumulative / self.initial_candidate_clusters
                if self.initial_candidate_clusters
                else None
            ),
            "diversity": compute_diversity(
                [
                    f"Sub-question: {f['sub_question']}\nAnswer: {f['answer']}"
                    for f in self.successful_findings
                ],
                self.embedder,
            ),
            "llm_judge": None,
            **self._passage_step_metrics(set()),
        }
        self.per_step_history.append(step_metrics)
        return step_metrics

    def record_iteration(
        self,
        iteration: Dict[str, Any],
        step: int,
        clusters_excluded_step: int,
    ) -> Dict[str, Any]:
        """Annotate an iteration with metrics; update cumulative state."""
        self.steps_completed = step
        self.steps_with_iteration += 1
        self.clusters_excluded_cumulative += clusters_excluded_step

        sql = iteration.get("sql") or ""
        tables_step = extract_tables_from_sql(sql)
        iteration["tables_used"] = sorted(tables_step)

        answer = iteration.get("answer") or ""
        passages_step = _normalize_passage_ids(
            list(extract_passages_from_answer(answer))
        )
        iteration["passages_cited"] = sorted(passages_step)

        execution = iteration.get("execution") or {}
        successful = is_successful_iteration(execution)
        if successful:
            self.sql_successes += 1
            self.successful_findings.append(
                {
                    "sub_question": iteration.get("sub_question") or "",
                    "answer": answer,
                }
            )

        self.tables_used_cumulative |= tables_step
        self.passages_cited_cumulative |= passages_step

        recall_at_budget = compute_table_recall(
            self.tables_used_cumulative, self.gt_tables
        )
        precision_step = compute_table_precision(tables_step, self.gt_tables)
        lake_cov = compute_lake_coverage(
            self.tables_used_cumulative, self.total_lake_tables
        )
        diversity = compute_diversity(
            [
                f"Sub-question: {f['sub_question']}\nAnswer: {f['answer']}"
                for f in self.successful_findings
            ],
            self.embedder,
        )

        llm_judge: Optional[Dict[str, Any]] = None
        if successful and self.llm_judge_enabled:
            llm_judge = llm_judge_finding(
                self.llm,
                user_query=self.user_query,
                sub_question=iteration.get("sub_question") or "",
                answer=iteration.get("answer") or "",
                sql=sql,
                execution=execution,
                temperature=self.temperature,
            )

        step_metrics = {
            "step": step,
            "successful": successful,
            "tables_used": sorted(tables_step),
            "table_recall_at_budget": _round4(recall_at_budget),
            "table_recall_marginal": _round4(
                compute_table_recall(tables_step, self.gt_tables)
            ),
            "table_precision_step": _round4(precision_step),
            "table_precision_cumulative": _round4(
                compute_table_precision(self.tables_used_cumulative, self.gt_tables)
            ),
            "lake_coverage": _round4(lake_cov),
            "sql_success_rate_step": 1.0 if successful else 0.0,
            "sql_success_rate_cumulative": _round4(
                self.sql_successes / step if step else None
            ),
            "cluster_attrition_step": clusters_excluded_step,
            "cluster_attrition_cumulative": self.clusters_excluded_cumulative,
            "cluster_attrition_rate_cumulative": _round4(
                self.clusters_excluded_cumulative / self.initial_candidate_clusters
                if self.initial_candidate_clusters
                else None
            ),
            "diversity": diversity,
            "llm_judge": llm_judge,
            **self._passage_step_metrics(passages_step),
        }
        iteration["metrics"] = step_metrics
        self.per_step_history.append(step_metrics)
        return step_metrics

    def finalize(self, final_report: str, iterations: List[dict]) -> Dict[str, Any]:
        """Compute query-level summary metrics including final LLM judges."""
        cumulative = self._cumulative_metrics()
        final_llm_judge: Optional[Dict[str, Any]] = None
        if self.llm_judge_enabled and final_report and iterations:
            final_llm_judge = llm_judge_final_report(
                self.llm,
                user_query=self.user_query,
                report=final_report,
                iterations=iterations,
                temperature=self.temperature,
            )
        return {
            "retrieval": self.retrieval,
            "cumulative": cumulative,
            "per_step": self.per_step_history,
            "final_llm_judge": final_llm_judge,
            "budget_steps_completed": self.steps_completed,
            "budget_steps_with_iteration": self.steps_with_iteration,
            "initial_candidate_clusters": self.initial_candidate_clusters,
            "total_lake_tables": self.total_lake_tables,
        }
