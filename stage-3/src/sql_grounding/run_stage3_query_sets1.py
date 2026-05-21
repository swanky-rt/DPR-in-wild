from __future__ import annotations

"""
Experimental Stage-3 batch runner: same CLI as run_stage3_query_sets.py but calls
`pipelinenew_query_copy.run_stage3_pipeline` (table-scoped sub-questions + copy logic).

Use a separate --online-output-dir or --output-file so you do not overwrite production outputs.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure sibling modules in this directory resolve when invoked as
# `python stage-3/src/sql_grounding/run_stage3_query_sets_copy.py` from repo root.
_SQL_GROUNDING_DIR = Path(__file__).resolve().parent
if str(_SQL_GROUNDING_DIR) not in sys.path:
    sys.path.insert(0, str(_SQL_GROUNDING_DIR))

from pipelinenew_query_copy import run_stage3_pipeline  # token usage is written inside pipelinenew_query_copy.run_stage3_pipeline


def _iter_input_files(input_dir: Path) -> List[Path]:
    files: List[Path] = []
    for pattern in ("*.jsonl", "*.json"):
        files.extend(input_dir.glob(pattern))
    return sorted(files, key=lambda p: p.name.lower())


def _looks_like_summary_file(path: Path) -> bool:
    n = path.name.lower()
    return "summary" in n or "execution_summary" in n


def _iter_query_folder_inputs(
    stage2_root: Path,
    folder_suffix: str,
) -> List[Tuple[str, Path]]:
    """
    Discover per-query input files from folders such as:
      Q1--online, Q2--online, ...
    and pick the first non-summary .jsonl/.json file in each folder.
    Returns: [(folder_name, input_file_path), ...]
    """
    pairs: List[Tuple[str, Path]] = []
    query_dirs = sorted(
        (
            p
            for p in stage2_root.iterdir()
            if p.is_dir() and p.name.lower().endswith(folder_suffix.lower())
        ),
        key=lambda p: p.name.lower(),
    )
    for qdir in query_dirs:
        candidates: List[Path] = []
        for pattern in ("*.jsonl", "*.json"):
            candidates.extend(qdir.glob(pattern))
        candidates = [p for p in sorted(candidates, key=lambda p: p.name.lower()) if not _looks_like_summary_file(p)]
        if not candidates:
            continue
        pairs.append((qdir.name, candidates[0]))
    return pairs


def _build_output_path(output_dir: Path, input_file: Path) -> Path:
    stem = input_file.stem
    return output_dir / f"{stem}_stage3_output.json"


_OPTIONAL_STAGE2_META_FIELDS = ("cluster_key", "sample_idx", "source", "user_report")


def _prune_optional_stage2_meta(records: List[dict], *, prune_null_stage2_meta: bool) -> None:
    """
    Drop optional passthrough Stage-2 metadata fields when they are null.
    Keeps behavior unchanged unless explicitly enabled.
    """
    if not prune_null_stage2_meta:
        return
    for rec in records:
        if not isinstance(rec, dict):
            continue
        for key in _OPTIONAL_STAGE2_META_FIELDS:
            if rec.get(key) is None:
                rec.pop(key, None)


def _write_output_records(output_file: Path, records: List[dict]) -> None:
    output_file.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


def _load_stage2_records(path: Path) -> List[dict]:
    suf = path.suffix.lower()
    if suf == ".jsonl":
        out: List[dict] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if isinstance(item, dict):
                    out.append(item)
        return out
    if suf == ".json":
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            return [x for x in payload if isinstance(x, dict)]
        raise ValueError(f"Expected JSON list in {path}")
    raise ValueError(f"Unsupported Stage-2 file type (use .json or .jsonl): {path}")


def _write_jsonl(path: Path, records: List[dict]) -> None:
    with open(path, "w", encoding="utf-8") as wf:
        for r in records:
            wf.write(json.dumps(r, ensure_ascii=False) + "\n")


def _filter_max_dprs_per_query(records: List[dict], max_per: int) -> Tuple[List[dict], int]:
    """Keep at most ``max_per`` rows per query_index (first-seen file order)."""
    counts: Dict[int, int] = {}
    out: List[dict] = []
    skipped = 0
    for r in records:
        try:
            qi = int(r.get("query_index", -1))
        except (TypeError, ValueError):
            qi = -1
        n = counts.get(qi, 0)
        if n >= max_per:
            skipped += 1
            continue
        counts[qi] = n + 1
        out.append(r)
    return out, skipped


def _run_group(
    group_name: str,
    input_dir: Path,
    output_dir: Path,
    tables_meta: Path,
    require_non_empty: bool,
    prune_null_stage2_meta: bool,
) -> None:
    input_files = _iter_input_files(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_files:
        print(f"[stage3-batch] {group_name}: no input files in {input_dir}")
        return

    print(f"[stage3-batch] {group_name}: found {len(input_files)} input file(s)")
    for idx, input_file in enumerate(input_files, start=1):
        output_file = _build_output_path(output_dir, input_file)
        print(
            f"[stage3-batch] {group_name} [{idx}/{len(input_files)}] "
            f"input={input_file.name} -> output={output_file.name}",
            flush=True,
        )
        out = run_stage3_pipeline(
            input_path=str(input_file),
            output_path=str(output_file),
            limit=None,
            offset=0,
            tables_meta_path=str(tables_meta),
            require_non_empty=require_non_empty,
        )
        _prune_optional_stage2_meta(out, prune_null_stage2_meta=prune_null_stage2_meta)
        _write_output_records(output_file, out)
        print(
            f"[stage3-batch] {group_name}: wrote {len(out)} DPR rows -> {output_file}",
            flush=True,
        )

    manifest_path = output_dir / "run_manifest.json"
    manifest = {
        "group": group_name,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "tables_meta": str(tables_meta),
        "inputs_processed": [p.name for p in input_files],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[stage3-batch] {group_name}: manifest -> {manifest_path}", flush=True)


def _iter_offline_flat_query_files(stage2_root: Path, name_suffix: str) -> List[Path]:
    """
    Discover flat Stage-2 files directly under stage2_root, e.g.:
      Q1--offline.json, Q2--offline.json, ...
    """
    suf = name_suffix.lower()
    files: List[Path] = []
    if not stage2_root.is_dir():
        return files
    for p in sorted(stage2_root.iterdir(), key=lambda x: x.name.lower()):
        if not p.is_file():
            continue
        if _looks_like_summary_file(p):
            continue
        n = p.name.lower()
        if not (n.endswith(".json") or n.endswith(".jsonl")):
            continue
        if n.endswith(suf + ".json") or n.endswith(suf + ".jsonl"):
            files.append(p)
    return files


def _run_offline_flat_query_group(
    group_name: str,
    stage2_root: Path,
    name_suffix: str,
    output_dir: Path,
    tables_meta: Path,
    require_non_empty: bool,
    prune_null_stage2_meta: bool,
) -> None:
    input_files = _iter_offline_flat_query_files(stage2_root, name_suffix=name_suffix)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_files:
        print(
            f"[stage3-batch] {group_name}: no matching flat files (*{name_suffix}.json/jsonl) in {stage2_root}",
            flush=True,
        )
        return

    print(f"[stage3-batch] {group_name}: found {len(input_files)} flat input file(s)", flush=True)
    processed: List[dict] = []
    for idx, input_file in enumerate(input_files, start=1):
        stem = input_file.stem
        output_file = output_dir / f"{stem}_stage3_output.json"
        print(
            f"[stage3-batch] {group_name} [{idx}/{len(input_files)}] "
            f"input={input_file.name} -> output={output_file.name}",
            flush=True,
        )
        out = run_stage3_pipeline(
            input_path=str(input_file),
            output_path=str(output_file),
            limit=None,
            offset=0,
            tables_meta_path=str(tables_meta),
            require_non_empty=require_non_empty,
        )
        _prune_optional_stage2_meta(out, prune_null_stage2_meta=prune_null_stage2_meta)
        _write_output_records(output_file, out)
        processed.append(
            {
                "input_file": str(input_file),
                "output_file": str(output_file),
                "rows_written": len(out),
            }
        )
        print(
            f"[stage3-batch] {group_name}: wrote {len(out)} DPR rows -> {output_file}",
            flush=True,
        )

    manifest_path = output_dir / "run_manifest.json"
    manifest = {
        "group": group_name,
        "stage2_root": str(stage2_root),
        "offline_flat_name_suffix": name_suffix,
        "output_dir": str(output_dir),
        "tables_meta": str(tables_meta),
        "processed": processed,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[stage3-batch] {group_name}: manifest -> {manifest_path}", flush=True)


def _run_query_folder_group(
    group_name: str,
    stage2_root: Path,
    folder_suffix: str,
    output_dir: Path,
    tables_meta: Path,
    require_non_empty: bool,
    prune_null_stage2_meta: bool,
) -> None:
    pairs = _iter_query_folder_inputs(stage2_root, folder_suffix=folder_suffix)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not pairs:
        print(
            f"[stage3-batch] {group_name}: no matching query folders (*{folder_suffix}) with DPR json/jsonl in {stage2_root}",
            flush=True,
        )
        return

    print(f"[stage3-batch] {group_name}: found {len(pairs)} query folder input(s)", flush=True)
    processed: List[dict] = []
    for idx, (folder_name, input_file) in enumerate(pairs, start=1):
        output_file = output_dir / f"{folder_name}_stage3_output.json"
        print(
            f"[stage3-batch] {group_name} [{idx}/{len(pairs)}] "
            f"folder={folder_name} input={input_file.name} -> output={output_file.name}",
            flush=True,
        )
        out = run_stage3_pipeline(
            input_path=str(input_file),
            output_path=str(output_file),
            limit=None,
            offset=0,
            tables_meta_path=str(tables_meta),
            require_non_empty=require_non_empty,
        )
        _prune_optional_stage2_meta(out, prune_null_stage2_meta=prune_null_stage2_meta)
        _write_output_records(output_file, out)
        processed.append(
            {
                "query_folder": folder_name,
                "input_file": str(input_file),
                "output_file": str(output_file),
                "rows_written": len(out),
            }
        )
        print(
            f"[stage3-batch] {group_name}: wrote {len(out)} DPR rows -> {output_file}",
            flush=True,
        )

    manifest_path = output_dir / "run_manifest.json"
    manifest = {
        "group": group_name,
        "stage2_root": str(stage2_root),
        "folder_suffix": folder_suffix,
        "output_dir": str(output_dir),
        "tables_meta": str(tables_meta),
        "processed": processed,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[stage3-batch] {group_name}: manifest -> {manifest_path}", flush=True)



def _run_single_input_file(
    group_name: str,
    input_file: Path,
    output_dir: Path,
    tables_meta: Path,
    require_non_empty: bool,
    prune_null_stage2_meta: bool,
    *,
    pipeline_limit: Optional[int] = None,
    pipeline_offset: int = 0,
    output_file_override: Optional[Path] = None,
    max_dprs_per_query: Optional[int] = None,
) -> Path:
    """Run Stage-3 on one exact Stage-2 DPR file. This avoids accidentally reading structured sidecars."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_file_override or _build_output_path(output_dir, input_file)
    effective_input = input_file
    if max_dprs_per_query is not None and max_dprs_per_query > 0:
        rows = _load_stage2_records(input_file)
        filtered, n_skip = _filter_max_dprs_per_query(rows, max_dprs_per_query)
        scratch = output_dir / f"{input_file.stem}_max{max_dprs_per_query}_per_query.jsonl"
        _write_jsonl(scratch, filtered)
        effective_input = scratch
        print(
            f"[stage3-batch] max-dprs-per-query={max_dprs_per_query}: "
            f"kept {len(filtered)} rows, skipped {n_skip} -> {scratch}",
            flush=True,
        )
    print(
        f"[stage3-batch] {group_name}: input={effective_input} -> output={output_file} "
        f"(pipelinenew_query_copy | limit={pipeline_limit!r} offset={pipeline_offset})",
        flush=True,
    )
    out = run_stage3_pipeline(
        input_path=str(effective_input),
        output_path=str(output_file),
        limit=pipeline_limit,
        offset=int(pipeline_offset or 0),
        tables_meta_path=str(tables_meta),
        require_non_empty=require_non_empty,
    )
    _prune_optional_stage2_meta(out, prune_null_stage2_meta=prune_null_stage2_meta)
    _write_output_records(output_file, out)
    manifest_path = output_dir / "run_manifest.json"
    manifest = {
        "group": group_name,
        "pipeline_module": "pipelinenew_query_copy",
        "input_file": str(input_file),
        "output_file": str(output_file),
        "rows_written": len(out),
        "tables_meta": str(tables_meta),
        "pipeline_limit": pipeline_limit,
        "pipeline_offset": pipeline_offset,
        "max_dprs_per_query": max_dprs_per_query,
        "effective_input_file": str(effective_input),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[stage3-batch] {group_name}: wrote {len(out)} DPR rows -> {output_file}", flush=True)
    print(f"[stage3-batch] {group_name}: manifest -> {manifest_path}", flush=True)
    return output_file


def _default_tables_meta(repo_root: Path) -> str:
    """Prefer ``stage-1/tables_clean`` in this repo (symlink to shared dump), else Aarti sibling."""
    local_clean = repo_root / "stage-1" / "tables_clean"
    if local_clean.exists():
        return str(local_clean.resolve())
    aarti = repo_root.parent / "Aarti(online version)" / "stage-1" / "tables_clean"
    return str(aarti.resolve())


def main() -> None:
    # This file is stage-3/run_stage3_query_sets_copy.py → repo root is parents[1] (dpr-discovery).
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Experimental copy: runs pipelinenew_query_copy.run_stage3_pipeline. "
            "Same layout as run_stage3_query_sets.py; use a separate output dir/file for tests."
        )
    )
    parser.add_argument(
        "--offline-input-dir",
        default=str(repo_root / "data" / "stage2_outputs" / "dprs_offline_with_query"),
        help="Directory containing offline_with_query Stage-2 DPR files (query1/query2...).",
    )
    parser.add_argument(
        "--offline-query-root",
        default=str(repo_root / "data" / "stage2_outputs"),
        help="Stage-2 root where flat files like Q1--offline.json live (direct children).",
    )
    parser.add_argument(
        "--offline-query-file-suffix",
        default="--offline",
        help="Filename suffix before extension for offline query files (default: --offline).",
    )
    parser.add_argument(
        "--online-input-dir",
        default=str(repo_root / "data" / "stage2_outputs" / "dprs_online_with_query"),
        help="Directory containing online_with_query Stage-2 DPR files (query1/query2...).",
    )
    parser.add_argument(
        "--online-query-root",
        default=str(repo_root / "data" / "stage2_outputs"),
        help="Stage-2 root where per-query folders like Q1--online, Q2--online exist.",
    )
    parser.add_argument(
        "--online-query-folder-suffix",
        default="--online",
        help="Folder suffix used for online query folders (default: --online).",
    )
    parser.add_argument(
        "--offline-output-dir",
        default=str(repo_root / "data" / "stage3_outputs" / "offline_with_query"),
        help="Directory where offline_with_query Stage-3 outputs should be written.",
    )
    parser.add_argument(
        "--online-output-dir",
        default=str(repo_root / "data" / "stage3_outputs" / "online_with_query"),
        help="Directory where online_with_query Stage-3 outputs should be written.",
    )
    parser.add_argument(
        "--tables-meta",
        default=_default_tables_meta(repo_root),
        help=(
            "Path to Stage-1 tables metadata (tables_clean dir or tables.json). "
            "Default: repo stage-1/tables_clean if present, else Aarti sibling."
        ),
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="Exact Stage-2 DPR JSONL/JSON file to process. When set, directory discovery is skipped.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help=(
            "When used with --input-file, write Stage-3 JSON to this path instead of "
            "<output-dir>/<stem>_stage3_output.json."
        ),
    )
    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=None,
        help="Process only the first N DPR rows from the input file (after --offset). For smoke tests.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip this many DPR rows from the start of the input file before applying --limit.",
    )
    parser.add_argument(
        "--max-dprs-per-query",
        type=int,
        default=None,
        metavar="N",
        help=(
            "With --input-file: keep at most N DPR rows per query_index (file order). "
            "Overrides excess rows per query."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "With --input-file and --output-file: set offset from len(existing output JSON). "
            "Overrides --offset."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("all", "offline", "online"),
        default="all",
        help="Which set(s) to process.",
    )
    parser.add_argument(
        "--require-non-empty",
        action="store_true",
        help="If set, marks empty SQL result sets as not grounded.",
    )
    parser.add_argument(
        "--prune-null-stage2-meta",
        action="store_true",
        help=(
            "Drop optional Stage-2 passthrough fields when null "
            "(cluster_key, sample_idx, source, user_report)."
        ),
    )
    args = parser.parse_args()

    offline_input_dir = Path(args.offline_input_dir).resolve()
    offline_query_root = Path(args.offline_query_root).resolve()
    online_input_dir = Path(args.online_input_dir).resolve()
    online_query_root = Path(args.online_query_root).resolve()
    offline_output_dir = Path(args.offline_output_dir).resolve()
    online_output_dir = Path(args.online_output_dir).resolve()
    tables_meta = Path(args.tables_meta).resolve()

    pipeline_offset = int(args.offset or 0)
    if args.resume:
        if not args.output_file:
            print("[stage3-batch] WARN: --resume ignored (need --output-file).", flush=True)
        else:
            outp_resume = Path(args.output_file).resolve()
            if outp_resume.is_file():
                try:
                    with open(outp_resume, encoding="utf-8") as rf:
                        prev_rows = json.load(rf)
                    if isinstance(prev_rows, list):
                        pipeline_offset = len(prev_rows)
                        print(
                            f"[stage3-batch] --resume: prior output has {pipeline_offset} row(s); "
                            f"continuing from offset={pipeline_offset}",
                            flush=True,
                        )
                    else:
                        print(
                            "[stage3-batch] WARN: --resume: output is not a JSON array; "
                            f"keeping --offset={pipeline_offset}.",
                            flush=True,
                        )
                except Exception as e:
                    print(
                        f"[stage3-batch] WARN: --resume could not read {outp_resume}: {e}; "
                        f"keeping --offset={pipeline_offset}.",
                        flush=True,
                    )
            else:
                print(
                    f"[stage3-batch] WARN: --resume: file not found {outp_resume}; "
                    f"starting fresh (--offset={pipeline_offset}).",
                    flush=True,
                )

    if args.input_file:
        out_override = Path(args.output_file).resolve() if args.output_file else None
        _run_single_input_file(
            group_name=args.mode if args.mode != "all" else "single",
            input_file=Path(args.input_file).resolve(),
            output_dir=online_output_dir if args.mode == "online" else offline_output_dir,
            tables_meta=tables_meta,
            require_non_empty=bool(args.require_non_empty),
            prune_null_stage2_meta=bool(args.prune_null_stage2_meta),
            pipeline_limit=args.limit,
            pipeline_offset=pipeline_offset,
            output_file_override=out_override,
            max_dprs_per_query=args.max_dprs_per_query,
        )
        return

    if args.mode in ("all", "offline"):
        # Priority 1: flat Q*--offline.json/jsonl directly under stage2_outputs (common layout)
        # Priority 2: explicit offline input dir with files directly under it
        flat_offline = _iter_offline_flat_query_files(
            offline_query_root, name_suffix=args.offline_query_file_suffix
        )
        if flat_offline:
            _run_offline_flat_query_group(
                group_name="offline_with_query",
                stage2_root=offline_query_root,
                name_suffix=args.offline_query_file_suffix,
                output_dir=offline_output_dir,
                tables_meta=tables_meta,
                require_non_empty=bool(args.require_non_empty),
                prune_null_stage2_meta=bool(args.prune_null_stage2_meta),
            )
        elif offline_input_dir.exists() and _iter_input_files(offline_input_dir):
            _run_group(
                group_name="offline_with_query",
                input_dir=offline_input_dir,
                output_dir=offline_output_dir,
                tables_meta=tables_meta,
                require_non_empty=bool(args.require_non_empty),
                prune_null_stage2_meta=bool(args.prune_null_stage2_meta),
            )
        else:
            print(
                f"[stage3-batch] offline_with_query: no flat *{args.offline_query_file_suffix}.json/jsonl "
                f"in {offline_query_root} and no files in {offline_input_dir}",
                flush=True,
            )
    if args.mode in ("all", "online"):
        # Priority 1: explicit online input dir with files directly under it
        # Priority 2: per-query folders under stage2 root (e.g. Q1--online/Q2--online)
        if online_input_dir.exists() and _iter_input_files(online_input_dir):
            _run_group(
                group_name="online_with_query",
                input_dir=online_input_dir,
                output_dir=online_output_dir,
                tables_meta=tables_meta,
                require_non_empty=bool(args.require_non_empty),
                prune_null_stage2_meta=bool(args.prune_null_stage2_meta),
            )
        else:
            _run_query_folder_group(
                group_name="online_with_query",
                stage2_root=online_query_root,
                folder_suffix=args.online_query_folder_suffix,
                output_dir=online_output_dir,
                tables_meta=tables_meta,
                require_non_empty=bool(args.require_non_empty),
                prune_null_stage2_meta=bool(args.prune_null_stage2_meta),
            )


if __name__ == "__main__":
    main()