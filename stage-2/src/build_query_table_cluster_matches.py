#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def load_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_table_metadata(tables_clean_dir: str) -> Dict[str, Dict[str, Any]]:
    meta: Dict[str, Dict[str, Any]] = {}

    for p in Path(tables_clean_dir).glob("*.json"):
        data = load_json(str(p))
        tid = str(data.get("table_id") or data.get("uid") or p.stem)
        meta[tid] = data

    return meta


def extract_queries(path: str) -> List[Dict[str, Any]]:
    data = load_json(path)

    if isinstance(data, list):
        return data

    if isinstance(data, dict) and "query_results" in data:
        return data["query_results"]

    if isinstance(data, dict) and "evaluation_queries" in data:
        return [
            {
                "query_id": f"Q{i + 1}",
                "query_text": q["user_query"],
                "coverage_bucket": q.get("coverage_bucket"),
            }
            for i, q in enumerate(data["evaluation_queries"])
        ]

    raise ValueError(f"Unsupported query file shape: {path}")


def extract_cluster_tables(cluster: Dict[str, Any]) -> List[str]:
    table_ids: List[str] = []

    for key in ["tables", "table_ids", "all_tables_in_cluster", "table_uids"]:
        if not isinstance(cluster.get(key), list):
            continue

        for t in cluster[key]:
            if isinstance(t, dict):
                tid = t.get("table_id") or t.get("id") or t.get("uid")
            else:
                tid = t

            if tid:
                table_ids.append(str(tid))

    return list(dict.fromkeys(table_ids))


def normalize_clusters(clusters_data: Any) -> List[Dict[str, Any]]:
    clusters: List[Dict[str, Any]] = []

    if isinstance(clusters_data, list):
        iterable = clusters_data
    elif isinstance(clusters_data, dict):
        iterable = []
        for cid, value in clusters_data.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("cluster_id", cid)
                iterable.append(item)
            else:
                iterable.append({"cluster_id": cid, "tables": value})
    else:
        raise ValueError("Unsupported clusters file shape.")

    for idx, cluster in enumerate(iterable, start=1):
        if not isinstance(cluster, dict):
            continue

        cid = str(
            cluster.get("cluster_id")
            or cluster.get("dpr_id")
            or cluster.get("topic_id")
            or idx
        )

        table_ids = extract_cluster_tables(cluster)

        if table_ids:
            clusters.append({
                "cluster_id": cid,
                "cluster_topic": cluster.get("cluster_topic") or cluster.get("topic") or "",
                "table_ids": table_ids,
            })

    if not clusters:
        raise ValueError("No clusters with table IDs found in clusters file.")

    return clusters


def table_to_text(table_id: str, meta: Dict[str, Any]) -> str:
    table = meta.get(table_id, {})
    parts = [table_id]

    for key in ["title", "page_title", "caption", "section_title", "name"]:
        value = table.get(key)
        if value:
            parts.append(str(value))

    cols = table.get("columns") or table.get("header") or table.get("headers")
    if isinstance(cols, list):
        parts.extend(str(c) for c in cols[:30])

    return " ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build query to filtered-cluster matches using semantic similarity."
    )
    parser.add_argument("--queries_file", required=True)
    parser.add_argument("--clusters_path", required=True)
    parser.add_argument("--tables_clean_dir", required=True)
    parser.add_argument("--output", default="ward/query_table_cluster_matches.filtered.json")
    parser.add_argument("--top_k", type=int, default=3)

    args = parser.parse_args()

    queries = extract_queries(args.queries_file)
    table_meta = load_table_metadata(args.tables_clean_dir)
    clusters = normalize_clusters(load_json(args.clusters_path))

    cluster_texts: List[str] = []

    for cluster in clusters:
        table_texts = [
            table_to_text(table_id, table_meta)
            for table_id in cluster["table_ids"][:40]
        ]
        cluster_texts.append(" ".join([cluster["cluster_topic"]] + table_texts))

    model = SentenceTransformer("all-MiniLM-L6-v2")

    query_texts = [q["query_text"] for q in queries]

    query_embeddings = model.encode(query_texts, normalize_embeddings=True)
    cluster_embeddings = model.encode(cluster_texts, normalize_embeddings=True)

    similarities = cosine_similarity(query_embeddings, cluster_embeddings)

    query_results: List[Dict[str, Any]] = []

    for query_index, query in enumerate(queries):
        ranked_cluster_indexes = similarities[query_index].argsort()[::-1][:args.top_k]

        matched_clusters = []

        for cluster_index in ranked_cluster_indexes:
            cluster = clusters[int(cluster_index)]

            matched_clusters.append({
                "cluster_id": cluster["cluster_id"],
                "similarity": float(round(similarities[query_index][cluster_index], 6)),
                "cluster_topic": cluster["cluster_topic"],
                "all_tables_in_cluster": cluster["table_ids"],
                "num_tables": len(cluster["table_ids"]),
            })

        query_results.append({
            "query_id": query.get("query_id", f"Q{query_index + 1}"),
            "query_text": query["query_text"],
            "coverage_bucket": query.get("coverage_bucket"),
            "matched_clusters": matched_clusters,
        })

    output = {
        "meta": {
            "queries_file": args.queries_file,
            "clusters_path": args.clusters_path,
            "tables_clean_dir": args.tables_clean_dir,
            "top_k": args.top_k,
            "matching_method": "all-MiniLM-L6-v2 query-to-filtered-cluster semantic similarity",
        },
        "query_results": query_results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {len(query_results)} query matches -> {out_path}")


if __name__ == "__main__":
    main()