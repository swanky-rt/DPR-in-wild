#!/usr/bin/env python3
"""
Same table I/O as ``embed_hybridqa_tables.py``, embeddings from **Qwen3-Embedding-8B**.

**Default (recommended):** talk to **vLLM** already running on this host (``POST /v1/embeddings``).
No second model load — avoids CUDA OOM when another process (e.g. api_server) owns the GPU.

**Optional:** ``--local-model`` loads the checkpoint in-process with ``SentenceTransformer``
(needs a free GPU; do **not** use while vLLM holds the same card).

**Input (pick one)**

1. **Directory** ``--input-dir`` (default: ``tables_clean/``): ``T1.json`` … ``T{N}.json``.
2. **Single JSON** ``--input``: legacy ``{ "tables": [ ... ] }``.

Per table, the embedded string is::

  Title: <title>. Columns: <col1, col2, ...>. Description: <description>

Output: pretty JSON **list** (``indent=2``) -> ``hybridqa_table_Qwen_embeddings.json``.

Examples::

  # vLLM on :8000 (default) — no local GPU model load
  python3 embed_hybridqa_tables_qwen3_8b.py

  python3 embed_hybridqa_tables_qwen3_8b.py --api-base http://127.0.0.1:8000/v1 --batch-size 16

  # Only if no vLLM / dedicated GPU for Python
  python3 embed_hybridqa_tables_qwen3_8b.py --local-model --device cuda --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

_SCRIPT_DIR = Path(__file__).resolve().parent
T_FILE_RE = re.compile(r"^T(\d+)\.json$", re.IGNORECASE)

DEFAULT_OUT = _SCRIPT_DIR / "hybridqa_table_Qwen_embeddings.json"
DEFAULT_VLLM_BASE = os.environ.get("VLLM_EMBED_API_BASE", "http://127.0.0.1:8000/v1")
DEFAULT_VLLM_MODEL = os.environ.get("VLLM_EMBED_MODEL", "qwen3-embedding-8b")
DEFAULT_LOCAL_MODEL = os.environ.get("QWEN_EMBED_MODEL", "Qwen/Qwen3-Embedding-8B")


def _tid_sort_key(path: Path) -> int:
    m = T_FILE_RE.match(path.name)
    return int(m.group(1)) if m else 0


def build_document(title: str, columns: List[str], description: str) -> str:
    title = title.strip() if title else ""
    description = description.strip() if description else ""
    columns_str = ", ".join(columns) if columns else ""
    return f"Title: {title}. Columns: {columns_str}. Description: {description}"


def load_tables_from_dir(input_dir: Path) -> List[Dict[str, Any]]:
    tables: List[Dict[str, Any]] = []
    for p in sorted(input_dir.glob("T*.json"), key=_tid_sort_key):
        if not T_FILE_RE.match(p.name):
            continue
        try:
            tables.append(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue
    return tables


def _resolve_device(explicit: str | None) -> str:
    if explicit:
        return explicit
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def embeddings_url(api_base: str) -> str:
    b = api_base.rstrip("/")
    if b.endswith("/v1"):
        return f"{b}/embeddings"
    return f"{b}/v1/embeddings"


def post_embeddings_vllm(
    url: str,
    api_key: str,
    model: str,
    inputs: List[str],
    *,
    timeout_s: int = 600,
) -> List[List[float]]:
    payload = {"model": model, "input": inputs}
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")[:4000]
        raise RuntimeError(f"HTTP {e.code}: {err}") from e

    rows = body.get("data") or []
    if len(rows) != len(inputs):
        raise RuntimeError(f"Expected {len(inputs)} embeddings, got {len(rows)}")
    rows_sorted = sorted(rows, key=lambda x: int(x.get("index", 0)))
    return [list(map(float, r["embedding"])) for r in rows_sorted]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory with T1.json … (default: ./tables_clean next to this script)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Single combined JSON with a top-level tables[] list (legacy)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output JSON list (default: {DEFAULT_OUT.name})",
    )
    parser.add_argument(
        "--local-model",
        action="store_true",
        help="Load Qwen with SentenceTransformer in this process (uses GPU VRAM). "
        "Skip when vLLM already serves the model on that GPU.",
    )
    parser.add_argument(
        "--api-base",
        default=DEFAULT_VLLM_BASE,
        help=f"vLLM OpenAI base URL (default: {DEFAULT_VLLM_BASE})",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        help='Bearer for /v1/embeddings (default: env OPENAI_API_KEY or "EMPTY")',
    )
    parser.add_argument(
        "--model",
        default=None,
        help="vLLM: served model id (default: qwen3-embedding-8b). "
        "--local-model: HF id or path (default: Qwen/Qwen3-Embedding-8B or $QWEN_EMBED_MODEL).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Only with --local-model: cuda / cuda:0 / cpu (default: cuda if available)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for vLLM requests or local encode (default: 32)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="If set, only embed the first N tables after sorting (for testing)",
    )
    args = parser.parse_args()

    model = args.model or (DEFAULT_LOCAL_MODEL if args.local_model else DEFAULT_VLLM_MODEL)

    if args.input and args.input_dir is not None:
        print("Use only one of --input or --input-dir.", file=sys.stderr)
        return 1

    tables: List[Dict[str, Any]] = []

    if args.input:
        if not args.input.is_file():
            print(f"Not found: {args.input}", file=sys.stderr)
            return 1
        data = json.loads(args.input.read_text(encoding="utf-8"))
        tables = data.get("tables") or []
    elif args.input_dir is not None:
        if not args.input_dir.is_dir():
            print(f"Not found: {args.input_dir}", file=sys.stderr)
            return 1
        tables = load_tables_from_dir(args.input_dir)
    else:
        default_dir = _SCRIPT_DIR / "tables_clean"
        if not default_dir.is_dir():
            print(
                f"No default directory {default_dir}. Pass --input-dir or --input.",
                file=sys.stderr,
            )
            return 1
        tables = load_tables_from_dir(default_dir)

    if not tables:
        print("No tables to embed.", file=sys.stderr)
        return 1

    if args.limit is not None:
        tables = tables[: max(0, args.limit)]

    metas: List[Dict[str, Any]] = []
    docs: List[str] = []
    for t in tables:
        uid = str(t.get("uid", ""))
        tid = str(t.get("table_id", ""))
        title = str(t.get("title") or "")
        columns = t.get("columns") or []
        if not isinstance(columns, list):
            columns = []
        columns = [str(c) for c in columns]
        description = str(t.get("description") or "")
        metas.append(
            {
                "table_id": tid,
                "uid": uid,
                "title": title,
                "columns": columns,
                "description": description,
            }
        )
        docs.append(build_document(title=title, columns=columns, description=description))

    bs = max(1, args.batch_size)
    results: List[Dict[str, Any]] = []
    dim = 0

    if args.local_model:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            print("Install: pip install sentence-transformers", file=sys.stderr)
            return 1
        device = _resolve_device(args.device)
        print(f"[INFO] Local SentenceTransformer: {model!r} device={device}", flush=True)
        st_model = SentenceTransformer(model, device=device, trust_remote_code=True)
        print(f"[INFO] Encoding {len(docs)} tables (batch_size={bs}) …", flush=True)
        mat = st_model.encode(
            docs,
            batch_size=bs,
            convert_to_numpy=True,
            show_progress_bar=len(docs) > 32,
        )
        dim = int(mat.shape[1]) if mat.ndim == 2 else 0
        for row, m in zip(mat, metas):
            results.append({**m, "embedding": row.tolist()})
    else:
        url = embeddings_url(args.api_base)
        print(f"[INFO] vLLM embeddings (no local load): POST {url} model={model!r}", flush=True)
        print(f"[INFO] Encoding {len(docs)} tables (batch_size={bs}) …", flush=True)
        all_emb: List[List[float]] = []
        for i in range(0, len(docs), bs):
            chunk = docs[i : i + bs]
            try:
                vecs = post_embeddings_vllm(url, args.api_key, model, chunk)
            except Exception as e:
                print(f"[ERROR] batch offset={i}: {e}", file=sys.stderr)
                return 1
            if not dim and vecs:
                dim = len(vecs[0])
            all_emb.extend(vecs)
            print(f"  … {min(i + bs, len(docs))}/{len(docs)}", flush=True)
        for emb, m in zip(all_emb, metas):
            results.append({**m, "embedding": emb})

    print(f"[INFO] Done. dim={dim}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, args.out)
    print(f"[OK] Wrote {len(results)} rows -> {args.out.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())