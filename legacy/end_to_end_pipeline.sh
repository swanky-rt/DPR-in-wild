#!/usr/bin/env bash
set -euo pipefail

HIGH_JSON="${HIGH_JSON:-ward/userQueries_highBucket.metaData.json}"
MEDIUM_JSON="${MEDIUM_JSON:-ward/userQueries_mediumBucket.metaData.json}"
LOW_JSON="${LOW_JSON:-ward/userQueries_lowBucket.metaData.json}"

CLUSTERS_PATH="${CLUSTERS_PATH:-runs/2026-05-04_13-54-29/stage2/filtered_clusters_2026-05-04_13-54-29.json}"
USER_REPORT_PATH="${USER_REPORT_PATH:-ward/user_queries_report.json}"
TABLES_CLEAN_DIR="${TABLES_CLEAN_DIR:-stage-1/tables_clean}"

RUN_NAME="${RUN_NAME:-output-online-full}"
QUERY_INPUT_DIR="${QUERY_INPUT_DIR:-ward}"

MERGED_QUERIES_JSON="${MERGED_QUERIES_JSON:-$QUERY_INPUT_DIR/user_queries_low_medium_high.json}"
QUERIES_JSON="${QUERIES_JSON:-$QUERY_INPUT_DIR/query_table_cluster_matches.filtered.json}"

STAGE2_OUTPUT_DIR="${STAGE2_OUTPUT_DIR:-stage-2/data/$RUN_NAME}"
STAGE3_OUTPUT_DIR="${STAGE3_OUTPUT_DIR:-stage-3/data/$RUN_NAME}"
STAGE4_OUTPUT_DIR="${STAGE4_OUTPUT_DIR:-stage-4/output/$RUN_NAME}"

NUM_QUERIES="${NUM_QUERIES:-1}"
TARGET_DPRS="${TARGET_DPRS:-5}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-200}"
SLEEP_BETWEEN="${SLEEP_BETWEEN:-2}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_K="${TOP_K:-50}"
MATCH_TOP_K="${MATCH_TOP_K:-3}"

echo "===== ENV SETUP ====="

# if [ -d "venv" ]; then
#   source venv/bin/activate
# elif [ -d ".venv" ]; then
#   source .venv/bin/activate
# fi

if [ -f ".env" ]; then
  set -a
  source .env
  set +a
else
  echo "ERROR: .env not found in repo root."
  exit 1
fi

: "${LLM_API_KEY:?LLM_API_KEY is required}"
: "${LLM_API_BASE:?LLM_API_BASE is required}"
: "${LLM_MODEL:=gpt4o}"
export LLM_API_KEY LLM_API_BASE LLM_MODEL

mkdir -p "$QUERY_INPUT_DIR" "$STAGE2_OUTPUT_DIR" "$STAGE3_OUTPUT_DIR" "$STAGE4_OUTPUT_DIR"

echo "===== BUILD LOW/MEDIUM/HIGH MERGED QUERY JSON ====="

python - "$LOW_JSON" "$MEDIUM_JSON" "$HIGH_JSON" "$MERGED_QUERIES_JSON" <<'PY'
import json
import sys
from pathlib import Path

low_path, medium_path, high_path, out_path = map(Path, sys.argv[1:])

inputs = [
    ("low", low_path),
    ("medium", medium_path),
    ("high", high_path),
]

records = []
seen = set()

for bucket, path in inputs:
    data = json.loads(path.read_text(encoding="utf-8"))
    queries = data.get("evaluation_queries", [])

    for idx, item in enumerate(queries, start=1):
        query = str(item.get("user_query", "")).strip()
        if not query:
            continue

        if query in seen:
            continue
        seen.add(query)

        records.append({
            "query_id": f"{bucket.upper()}_Q{idx}",
            "query_text": query,
            "coverage_bucket": bucket,
            "source_file": path.name,
        })

out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(
    json.dumps(records, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)

print(f"Wrote {len(records)} merged queries -> {out_path}")
PY

echo "===== BUILD QUERY TO FILTERED-CLUSTER MATCHES ====="

python stage-2/src/build_query_table_cluster_matches.py \
  --queries_file "$MERGED_QUERIES_JSON" \
  --clusters_path "$CLUSTERS_PATH" \
  --tables_clean_dir "$TABLES_CLEAN_DIR" \
  --output "$QUERIES_JSON" \
  --top_k "$MATCH_TOP_K"

echo "===== STAGE 2: ONLINE DPR GENERATION ====="

python stage-2/src/online_iterative_pipeline.py \
  --queries_file "$QUERIES_JSON" \
  --clusters_path "$CLUSTERS_PATH" \
  --user_report_path "$USER_REPORT_PATH" \
  --tables_clean_dir "$TABLES_CLEAN_DIR" \
  --output_dir "$STAGE2_OUTPUT_DIR" \
  --num_queries "$NUM_QUERIES" \
  --target_dprs "$TARGET_DPRS" \
  --max_attempts "$MAX_ATTEMPTS" \
  --sleep_between "$SLEEP_BETWEEN" \
  --temperature "$TEMPERATURE" \
  --llm_api_key "$LLM_API_KEY" \
  --llm_api_base "$LLM_API_BASE" \
  --llm_model "$LLM_MODEL"

echo "===== STAGE 3: SQL + GROUNDING ====="

python stage-3/src/sql_grounding/run_stage3_query_sets.py \
  --mode online \
  --input-file "$STAGE2_OUTPUT_DIR/online_dprs_all.jsonl" \
  --online-output-dir "$STAGE3_OUTPUT_DIR" \
  --tables-meta "$TABLES_CLEAN_DIR"

echo "===== STAGE 4: EVALUATION + AGGREGATION ====="

python stage-4/run_eval_all_queries.py \
  --input_dir "$STAGE3_OUTPUT_DIR" \
  --dpr_filename_pattern "*_stage3_output.json" \
  --queries_file "$QUERIES_JSON" \
  --output_dir "$STAGE4_OUTPUT_DIR" \
  --top_k "$TOP_K" \
  --llm_api_key "$LLM_API_KEY" \
  --llm_api_base "$LLM_API_BASE" \
  --llm_model "$LLM_MODEL"

echo "===== DONE ====="
