"""Load and sample user queries."""

import random
from collections import defaultdict
from typing import Any, Dict, List, Optional

from src.utils import load_json, log, slugify


def _normalize_record(item: Any, idx: int) -> Optional[Dict[str, Any]]:
    """Accept several query JSON shapes used in this repo."""
    if isinstance(item, str):
        text = item.strip()
        if not text:
            return None
        return {
            "query_id": f"Q{idx}",
            "query_text": text,
            "coverage": "unknown",
        }

    if not isinstance(item, dict):
        return None

    text = (
        item.get("query_text")
        or item.get("query")
        or item.get("user_query")
        or ""
    ).strip()
    if not text:
        return None

    qid = str(
        item.get("query_id")
        or item.get("qid")
        or slugify(text)
    )
    coverage = (
        item.get("coverage")
        or item.get("coverage_bucket")
        or "unknown"
    ).lower()
    rec: Dict[str, Any] = {
        "query_id": qid,
        "query_text": text,
        "coverage": coverage,
    }
    gt = item.get("ground_truth")
    if isinstance(gt, dict):
        rec["ground_truth"] = gt
    return rec


def load_queries_from_file(path: str) -> List[Dict[str, Any]]:
    data = load_json(path)
    records = []

    if isinstance(data, dict):
        # e.g. {"evaluation_queries": [...]}
        if "evaluation_queries" in data:
            data = data["evaluation_queries"]
        else:
            data = list(data.values())

    if isinstance(data, list):
        for idx, item in enumerate(data, start=1):
            rec = _normalize_record(item, idx)
            if rec:
                records.append(rec)
    return records


def stratified_sample(
    queries: List[Dict[str, Any]],
    n: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Balance low / medium / high coverage buckets when possible."""
    buckets = defaultdict(list)
    for q in queries:
        cov = q.get("coverage", "unknown").lower()
        if cov in ("low", "medium", "high"):
            buckets[cov].append(q)
        else:
            buckets["other"].append(q)

    target_buckets = ["low", "medium", "high"]
    active = [b for b in target_buckets if buckets[b]]
    if not active:
        return rng.sample(queries, min(n, len(queries)))

    per_bucket = max(1, n // len(active))
    selected = []
    for b in active:
        pool = buckets[b][:]
        rng.shuffle(pool)
        selected.extend(pool[:per_bucket])

    # Fill remainder from any leftover queries
    chosen_ids = {q["query_id"] for q in selected}
    remainder = [q for q in queries if q["query_id"] not in chosen_ids]
    rng.shuffle(remainder)
    for q in remainder:
        if len(selected) >= n:
            break
        selected.append(q)

    rng.shuffle(selected)
    return selected[:n]


def sample_queries(
    queries: List[Dict[str, Any]],
    n_queries: Optional[int],
    stratified: bool,
    seed: int,
) -> List[Dict[str, Any]]:
    if not n_queries or n_queries >= len(queries):
        return queries

    rng = random.Random(seed)
    if stratified:
        return stratified_sample(queries, n_queries, rng)
    return rng.sample(queries, n_queries)


def resolve_queries(args) -> List[Dict[str, Any]]:
    if args.user_query:
        return [
            {
                "query_id": "user_query",
                "query_text": args.user_query.strip(),
                "coverage": "unknown",
            }
        ]

    if not args.query_file:
        raise ValueError("Provide --user_query or --query_file.")

    queries = load_queries_from_file(args.query_file)
    if not queries:
        raise ValueError(f"No queries found in {args.query_file}")

    sampled = sample_queries(
        queries,
        args.n_queries,
        args.stratified_sampling,
        args.seed,
    )
    log(
        f"Loaded {len(queries)} queries from {args.query_file}; "
        f"processing {len(sampled)}",
        silent=args.silent,
    )
    return sampled
