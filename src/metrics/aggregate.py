"""Aggregate per-query metrics into run-level summaries."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.metrics.common import round4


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
        )
        for item in outputs
    ]

    retrieval_keys = [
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
    operational_keys = [
        "sql_success_rate",
        "cluster_attrition_rate",
        "diversity_mean",
    ]

    return {
        "n_queries": len(per_query),
        "per_query": per_query,
        "overall": {
            "report_score": _mean([q.get("report_score") for q in per_query]),
            "finding_scores_sum": _mean(
                [q.get("finding_scores_sum") for q in per_query]
            ),
            "n_findings_valid": _mean_int(
                [q.get("n_findings_valid") for q in per_query]
            ),
            "retrieval": _aggregate_nested(per_query, "retrieval", retrieval_keys),
            "operational": _aggregate_nested(
                per_query, "operational", operational_keys
            ),
        },
    }


def format_run_metrics_summary(summary: Dict[str, Any]) -> str:
    """Render a human-readable per-query and overall metrics summary."""
    lines: List[str] = []
    overall = summary.get("overall") or {}
    lines.append(f"Metrics summary ({summary.get('n_queries', 0)} queries)")
    lines.append("")
    lines.append(f"{'Query':<24} {'Report score':>14}")
    lines.append(f"{'-' * 24} {'-' * 14}")
    for item in summary.get("per_query") or []:
        query_id = str(item.get("query_id") or "?")
        score = item.get("report_score")
        score_text = f"{score:.4f}" if score is not None else "n/a"
        lines.append(f"{query_id:<24} {score_text:>14}")
    lines.append("")
    retrieval = overall.get("retrieval") or {}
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
            lines.append(f"Overall avg {key}: {value:.4f}")
    if retrieval.get("lake_coverage") is not None:
        lines.append(
            f"Overall avg lake_coverage: {retrieval['lake_coverage']:.4f}"
        )
    operational = overall.get("operational") or {}
    if operational.get("sql_success_rate") is not None:
        lines.append(
            "Overall avg sql_success_rate: "
            f"{operational['sql_success_rate']:.4f}"
        )
    overall_score = overall.get("report_score")
    if overall_score is not None:
        lines.append(f"Overall avg report_score: {overall_score:.4f}")
    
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
            }
        )
    return outputs
