"""Embedding-based table relevance for a user query."""

from typing import Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from src.utils import cosine_topk, load_json


def load_table_embedding_index(path: str) -> Tuple[List[str], np.ndarray]:
    """Load table_id -> embedding dict; return ids and matrix in stable key order."""
    tables_embed = load_json(path)
    ids = sorted(tables_embed.keys())
    matrix = np.array([tables_embed[tid] for tid in ids], dtype=np.float64)
    return ids, matrix


def get_relevant_table_ids(
    query_text: str,
    embeddings_path: str,
    k: int,
    embedding_model: str,
) -> List[str]:
    """Top-k table ids by cosine similarity between query and table embeddings."""
    table_ids, matrix = load_table_embedding_index(embeddings_path)
    model = SentenceTransformer(embedding_model)
    q_vec = model.encode([query_text], show_progress_bar=False)[0]
    idxs = cosine_topk(q_vec, matrix, k)
    return [table_ids[i] for i in idxs]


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
