#!/usr/bin/env python3
"""Generate deep research queries from DPR text using an LLM."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.llm import LLMClient, chat, get_llm_client
from src.utils import load_json, save_json

SYSTEM_PROMPT = """You convert data product requests into deep research queries.

A data product request (DPR) asks someone to compile, assemble, or build structured datasets with specific fields and schemas.

A deep research query is a natural-language question that requests high-level analysis to obtain insights — such as trends, comparisons, patterns, relationships, or explanatory findings — rather than raw data compilation.

Rules:
- Output exactly one question sentence.
- Do not mention datasets, tables, schemas, columns, or compilation tasks.
- Preserve the topical domain and underlying information need from the DPR.
- Frame the question as an analytical request suitable for a research assistant.
- Return only the final question text, with no preamble or explanation."""

CONVERSION_PROMPT = """Convert the following data product request into one deep research query.

DATA PRODUCT REQUEST:
{dpr_text}

Deep research query:"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert DPR text from a JSON file into deep research queries using an LLM."
        ),
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Input JSON file containing DPR records (e.g. data/hybridqa/sampled_dprs.json).",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output JSON file path for the generated deep research queries.",
    )
    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=None,
        help="Process only the first N DPRs (useful for testing). Default: all DPRs.",
    )
    parser.add_argument(
        "--llm_provider",
        type=str,
        default="openai",
        choices=["openai", "litellm", "vllm"],
        help="LLM backend (default: openai).",
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="gpt-5-mini",
        help="LLM model name (default: gpt-5-mini).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="LLM sampling temperature (default: 1.0).",
    )
    return parser.parse_args()


def load_dpr_records(path: str) -> List[Dict[str, Any]]:
    data = load_json(path)
    if isinstance(data, dict) and isinstance(data.get("dprs"), list):
        return data["dprs"]
    if isinstance(data, list):
        return data
    raise ValueError(
        f"Expected input JSON to contain a top-level 'dprs' list or be a list; got {type(data).__name__}"
    )


def convert_dpr_to_query(
    llm: LLMClient,
    dpr_text: str,
    *,
    temperature: float,
) -> str:
    prompt = CONVERSION_PROMPT.format(dpr_text=dpr_text.strip())
    query = chat(llm, prompt, system_prompt=SYSTEM_PROMPT, temperature=temperature)
    return query.strip().strip('"').strip("'")


def build_output_record(
    dpr: Dict[str, Any],
    query: str,
    qid: int,
) -> Dict[str, Any]:
    dpr_id = str(dpr.get("dpr_id") or f"dpr_{qid}")
    return {
        "qid": qid,
        "dpr_id": dpr_id,
        "coverage": dpr.get("coverage", "unknown"),
        "query": query,
        "ground_truth": dpr.get("ground_truth"),
    }


def generate_queries(
    dprs: List[Dict[str, Any]],
    llm: LLMClient,
    *,
    limit: Optional[int],
    temperature: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    selected = dprs if limit is None else dprs[:limit]
    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for qid, dpr in enumerate(tqdm(selected, desc="Generating deep research queries")):
        dpr_text = (dpr.get("dpr") or dpr.get("DPR") or "").strip()
        if not dpr_text:
            failures.append({"qid": qid, "dpr_id": dpr.get("dpr_id"), "error": "missing DPR text"})
            continue
        try:
            query = convert_dpr_to_query(llm, dpr_text, temperature=temperature)
            if not query:
                raise ValueError("LLM returned an empty query")
            results.append(build_output_record(dpr, query, qid))
        except Exception as exc:
            failures.append({"qid": qid, "dpr_id": dpr.get("dpr_id"), "error": str(exc)})

    return results, failures


def main() -> None:
    args = parse_args()
    dprs = load_dpr_records(args.input)
    if not dprs:
        raise ValueError(f"No DPR records found in {args.input}")

    llm = get_llm_client(args.llm_provider, args.llm_model)
    results, failures = generate_queries(
        dprs,
        llm,
        limit=args.limit,
        temperature=args.temperature,
    )

    save_json(args.output, results)
    print(f"Wrote {len(results)} deep research queries to {args.output}")
    if failures:
        print(f"Skipped {len(failures)} DPR(s) due to errors:")
        for failure in failures:
            print(f"  - {failure['dpr_id']}: {failure['error']}")


if __name__ == "__main__":
    main()
