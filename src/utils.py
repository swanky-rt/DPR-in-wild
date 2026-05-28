"""Shared helpers for the DPR discovery pipeline."""

import json
import os
import random
import re
from typing import Any, Dict, List, Optional

import numpy as np


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, data: Any, indent: int = 2) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def log(msg: str, silent: bool = False) -> None:
    from src.cli_ui import log as cli_log

    cli_log(msg, silent=silent)


def slugify(text: str, max_len: int = 60) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return (s[:max_len] or "query").rstrip("_")


def cosine_topk(
    query_vec: np.ndarray,
    matrix: np.ndarray,
    k: int,
) -> List[int]:
    """Return indices of top-k rows in matrix by cosine similarity to query_vec."""
    if k <= 0:
        return []
    q = query_vec.astype(np.float64)
    m = matrix.astype(np.float64)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return list(range(min(k, len(m))))
    row_norms = np.linalg.norm(m, axis=1)
    row_norms[row_norms == 0] = 1e-12
    scores = (m @ q) / (row_norms * q_norm)
    k = min(k, len(scores))
    top_idxs = np.argpartition(-scores, k - 1)[:k]
    return sorted(top_idxs.tolist(), key=lambda i: -scores[i])


def resolve_default_paths(args) -> None:
    """Fill in path defaults that depend on data_dir."""
    if not args.inference_clusters_path:
        args.inference_clusters_path = os.path.join(args.data_dir, "inference_clusters.json")
    if not args.table_embeddings_path:
        args.table_embeddings_path = os.path.join(args.data_dir, "table_embeddings.json")
    if not args.tables_lake_dir:
        args.tables_lake_dir = os.path.join(args.data_dir, "lake")
    # Default query file only when neither single-query nor file was given
    if not getattr(args, "query_file", None) and not getattr(args, "user_query", None):
        args.query_file = os.path.join(args.data_dir, "queries.json")
