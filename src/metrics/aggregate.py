"""Aggregate per-query metrics into run-level summaries."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

from src.metrics.common import round4

_RETRIEVAL_KEYS = [
    "table_gt_in_top_k",
    "table_gt_reachable",
    "table_recall",
    "table_precision",
    "lake_coverage",
    "passage_gt_in_top_k",
    "passage_gt_reachable",
    "passage_recall",
    "passage_precision",
]
_OPERATIONAL_KEYS = [
    "sql_success_rate",
    "cluster_attrition_rate",
    "diversity_mean",
]
_COVERAGE_BUCKETS = ("low", "medium", "high")


def _normalize_coverage(coverage: Optional[str]) -> Optional[str]:
    if coverage is None:
        return None
    bucket = str(coverage).lower()
    return bucket if bucket in _COVERAGE_BUCKETS else None


def _mean(values: List[Optional[float]]) -> Optional[float]:
    nums = [float(v) for v in values if v is not None]
    if not nums:
        return None
    return round4(sum(nums) / len(nums))


def _mean_int(values: List[Optional[int]]) -> Optional[float]:
    nums = [int(v) for v in values if v is not None]
    if not nums:
        return None
    return round4(sum(nums) / len(nums))


def extract_query_summary(
    query_id: str,
    metrics: Dict[str, Any],
    *,
    query_dir: Optional[str] = None,
    coverage: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract headline scalar metrics for one query."""
    rq = metrics.get("research_quality") or {}
    retrieval = metrics.get("retrieval") or {}
    retrieval_cum = retrieval.get("cumulative") or {}
    operational = (metrics.get("operational") or {}).get("cumulative") or {}
    diversity = operational.get("diversity") or {}

    retrieval_summary: Dict[str, Any] = {
        "table_gt_in_top_k": retrieval.get("table_gt_in_top_k"),
        "table_gt_reachable": retrieval.get("table_gt_reachable"),
        "table_recall": retrieval_cum.get("table_recall"),
        "table_precision": retrieval_cum.get("table_precision"),
        "lake_coverage": retrieval_cum.get("lake_coverage"),
        "passage_gt_in_top_k": retrieval.get("passage_gt_in_top_k"),
        "passage_gt_reachable": retrieval.get("passage_gt_reachable"),
        "passage_recall": retrieval_cum.get("passage_recall"),
        "passage_precision": retrieval_cum.get("passage_precision"),
    }

    summary: Dict[str, Any] = {
        "query_id": query_id,
        "coverage": _normalize_coverage(coverage),
        "report_score": rq.get("report_score"),
        "finding_scores_sum": rq.get("finding_scores_sum"),
        "n_findings_valid": rq.get("n_findings_valid"),
        "retrieval": retrieval_summary,
        "operational": {
            "sql_success_rate": operational.get("sql_success_rate"),
            "cluster_attrition_rate": operational.get("cluster_attrition_rate"),
            "diversity_mean": diversity.get("mean"),
            "n_findings": operational.get("n_findings"),
        },
    }
    if query_dir:
        summary["query_dir"] = query_dir
    return summary


def _aggregate_nested(
    per_query: List[Dict[str, Any]],
    section: str,
    keys: List[str],
) -> Dict[str, Optional[float]]:
    return {
        key: _mean([q.get(section, {}).get(key) for q in per_query])
        for key in keys
    }


def _build_aggregate_block(per_query: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "report_score": _mean([q.get("report_score") for q in per_query]),
        "finding_scores_sum": _mean(
            [q.get("finding_scores_sum") for q in per_query]
        ),
        "n_findings_valid": _mean_int(
            [q.get("n_findings_valid") for q in per_query]
        ),
        "retrieval": _aggregate_nested(per_query, "retrieval", _RETRIEVAL_KEYS),
        "operational": _aggregate_nested(
            per_query, "operational", _OPERATIONAL_KEYS
        ),
    }


def _build_per_coverage(
    per_query: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in per_query:
        bucket = item.get("coverage")
        if bucket is not None:
            grouped[bucket].append(item)

    return {
        bucket: {
            "n_queries": len(items),
            **_build_aggregate_block(items),
        }
        for bucket in _COVERAGE_BUCKETS
        if (items := grouped.get(bucket))
    }


def aggregate_run_metrics(
    outputs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Build a run-level metrics summary from per-query metric payloads.

    Each output item should include ``query_id``, ``metrics``, and optionally
    ``query_dir``.
    """
    per_query = [
        extract_query_summary(
            item["query_id"],
            item["metrics"],
            query_dir=item.get("query_dir"),
            coverage=item.get("coverage"),
        )
        for item in outputs
    ]

    return {
        "n_queries": len(per_query),
        "overall": _build_aggregate_block(per_query),
        "per_coverage": _build_per_coverage(per_query),
        "per_query": per_query,
    }


def _format_aggregate_block(
    lines: List[str],
    label: str,
    block: Dict[str, Any],
) -> None:
    retrieval = block.get("retrieval") or {}
    for key in (
        "table_recall",
        "table_precision",
        "table_gt_in_top_k",
        "table_gt_reachable",
        "passage_recall",
        "passage_precision",
        "passage_gt_in_top_k",
        "passage_gt_reachable",
    ):
        value = retrieval.get(key)
        if value is not None:
            lines.append(f"{label} avg {key}: {value:.4f}")
    if retrieval.get("lake_coverage") is not None:
        lines.append(f"{label} avg lake_coverage: {retrieval['lake_coverage']:.4f}")
    operational = block.get("operational") or {}
    if operational.get("sql_success_rate") is not None:
        lines.append(
            f"{label} avg sql_success_rate: {operational['sql_success_rate']:.4f}"
        )
    report_score = block.get("report_score")
    if report_score is not None:
        lines.append(f"{label} avg report_score: {report_score:.4f}")


def format_run_metrics_summary(summary: Dict[str, Any]) -> str:
    """Render a human-readable overall, per-coverage, and per-query metrics summary."""
    lines: List[str] = []
    lines.append(f"Metrics summary ({summary.get('n_queries', 0)} queries)")
    lines.append("")

    overall = summary.get("overall") or {}
    lines.append("Overall")
    _format_aggregate_block(lines, "Overall", overall)
    lines.append("")

    per_coverage = summary.get("per_coverage") or {}
    if per_coverage:
        lines.append("Per coverage")
        for coverage, block in per_coverage.items():
            n_queries = block.get("n_queries", 0)
            lines.append(f"  {coverage} ({n_queries} queries)")
            coverage_lines: List[str] = []
            _format_aggregate_block(coverage_lines, coverage.capitalize(), block)
            lines.extend(f"    {line}" for line in coverage_lines)
        lines.append("")

    lines.append("Per query")
    lines.append(f"{'Query':<24} {'Report score':>14}")
    lines.append(f"{'-' * 24} {'-' * 14}")
    for item in summary.get("per_query") or []:
        query_id = str(item.get("query_id") or "?")
        score = item.get("report_score")
        score_text = f"{score:.4f}" if score is not None else "n/a"
        lines.append(f"{query_id:<24} {score_text:>14}")

    return "\n".join(lines)


def outputs_from_results(
    results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build aggregate inputs from inline ``results_all.json`` result entries."""
    outputs: List[Dict[str, Any]] = []
    for result in results:
        metrics = result.get("metrics")
        if not metrics:
            continue
        outputs.append(
            {
                "query_id": result.get("query_id") or "unknown",
                "metrics": metrics,
                "coverage": result.get("coverage"),
            }
        )
    return outputs
