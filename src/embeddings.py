"""Embedding-based table relevance for a user query."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.embedding_client import EmbeddingClient, get_embedding_client
from src.utils import cosine_topk, load_json


def load_table_embedding_index(path: str) -> Tuple[List[str], np.ndarray]:
    """Load table_id -> embedding dict; return ids and matrix in stable key order."""
    tables_embed = load_json(path)
    ids = sorted(tables_embed.keys())
    matrix = np.array([tables_embed[tid] for tid in ids], dtype=np.float64)
    return ids, matrix


def encode_query(
    query_text: str,
    embedding_model: str,
    embedding_provider: str = "local",
    embedder: Optional[EmbeddingClient] = None,
) -> np.ndarray:
    """Embed a single query string."""
    client = embedder or get_embedding_client(embedding_provider, embedding_model)
    return client.encode_one(query_text)


def get_table_similarity_ranks(
    query_text: str,
    embeddings_path: str,
    embedding_model: str,
    embedding_provider: str = "local",
    embedder: Optional[EmbeddingClient] = None,
) -> Dict[str, int]:
    """
    Rank every table by cosine similarity to the query.

    Returns table_id -> 1-based rank (1 = most similar).
    """
    table_ids, matrix = load_table_embedding_index(embeddings_path)
    q_vec = encode_query(
        query_text,
        embedding_model,
        embedding_provider=embedding_provider,
        embedder=embedder,
    )
    idxs = cosine_topk(q_vec, matrix, len(matrix))
    return {table_ids[i]: rank + 1 for rank, i in enumerate(idxs)}


def top_k_table_ids_from_ranks(rank_by_table: Dict[str, int], k: int) -> List[str]:
    """Table ids with the best (lowest) similarity ranks."""
    if k <= 0:
        return []
    return [
        tid
        for tid, _ in sorted(rank_by_table.items(), key=lambda item: item[1])[:k]
    ]


def get_relevant_table_ids(
    query_text: str,
    embeddings_path: str,
    k: int,
    embedding_model: str,
    embedding_provider: str = "local",
    embedder: Optional[EmbeddingClient] = None,
) -> List[str]:
    """Top-k table ids by cosine similarity between query and table embeddings."""
    ranks = get_table_similarity_ranks(
        query_text,
        embeddings_path,
        embedding_model,
        embedding_provider=embedding_provider,
        embedder=embedder,
    )
    return top_k_table_ids_from_ranks(ranks, k)


def cluster_table_rank_summary(
    table_ids: List[str],
    rank_by_table: Dict[str, int],
) -> Dict[str, Any]:
    """Best (min) and average 1-based similarity ranks for tables in a cluster."""
    ranks = [rank_by_table[tid] for tid in table_ids if tid in rank_by_table]
    if not ranks:
        return {"best_rank": None, "avg_rank": None, "table_ranks": {}}
    return {
        "best_rank": min(ranks),
        "avg_rank": round(sum(ranks) / len(ranks), 2),
        "table_ranks": {tid: rank_by_table[tid] for tid in table_ids if tid in rank_by_table},
    }


def filter_clusters_by_tables(
    inference_clusters: List[dict],
    relevant_table_ids: List[str],
) -> List[dict]:
    """Keep clusters that contain at least one relevant table."""
    rel = set(relevant_table_ids)
    out = []
    for cluster in inference_clusters:
        tids = {t["table_id"] for t in cluster.get("tables", [])}
        if tids & rel:
            out.append(cluster)
    return out
