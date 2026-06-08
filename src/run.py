"""
# Deep research for data lakes.

## IMPLEMENTATION PLAN:
--------------------------------

- Either accept a --user_query or a --query_file.
- If --query_file is used, loop over --n_queries if passed, otherwise process all queries.
- If --n_queries is passed, check if --stratified_sampling is True and sample queries balancing low, medium, and high coverage, otherwise randomly sample queries (use the --seed in either case).

### One-time clustering of data lake tables:
- Before processing the queries, perform a one-time data lake specific clustering+filtering step over the tables in the data lake and store it under --inference_clusters_path (default is <data_dir>/inference_clusters.json). Skip this step if it already exists. Refer to the code in legacy/cluster.py and legacy/cluster_filter.py for help with the implementation. Create a new file for this functionality at src/clustering.py.
    - As part of the clustering step, you will need embeddings for the tables. Use --table_embeddings_path (default is <data_dir>/table_embeddings.json; there should be a sample file in the data directory currently). Skip this step if it already exists, otherwise generate the table embeddings. Just create a placeholder file for this functionality right now at src/table_embeddings.py.

### Answering each query:
- For each query, use the --budget to loop over the number of sub-questions/SQL queries that are allowed to be generated.
    - In each iteration of budget, first get the top --k_relevant_tables for the query based on embedding-based semantic similarity. Then, keep only those inference clusters that contain at least one of the relevant tables. Then, sample one of these relevant inference clusters (use --cluster_selection_method to decide how to do the sample; for now, just implement random sampling and create placeholder code with "TODO" comments for the other methods).
    - Then, given the description of the cluster (and the tables in that cluster) + the user query, generate a list of --k_subquestions (default is 8) diverse sub-questions for the user-query that could be answered using the tables in the selected cluster. If there are already untried sub-questions available to answer, use them instead of generating new ones.
    - Then, sample one sub-question from this list, and generate the SQL query to answer it. Execute the SQL query in a SQLite database (see the code in legacy/hybridqa_load_tables_to_db.py to see how to load the tables into a SQLite database), and use the results to generate an "answer" for the sub-question. Store the sub-question, SQL query, and answer in a JSON file under the output directory.
        - NOTE: when starting to sample from the sub-question list, first filter out the sub-questions that are semantically equivalent to ones that have already been answered in previous iterations of the budget. Use a single LLM call for this where you pass in the previously answered sub-questions and a numbered list of candidate sub-questions to filter out, and the LLM responds with a list of sub-questions to filter out.
    - Repeat the above process for each iteration of the budget.
- Once the budget is exhausted, use the generated sub-questions and answers to generate a final report-style response for the user-query, which is grounded in actual data from the data lake (citing the tables used and analyses conducted wherever relevant).

Orchestration lives in this file; logic is split across sibling modules under src/.
"""

import os
import json
import time
from datetime import datetime

from tqdm import tqdm

from src.args import ArgParser
from src.cli_ui import init_ui
from src.clustering import ensure_inference_clusters
from src.queries import resolve_queries
from src.query_runner import QueryRunner
from src.tracking import format_usage_line, get_tracker, reset_tracker
from src.metrics.aggregate import aggregate_run_metrics, outputs_from_results
from src.utils import log, resolve_default_paths, save_json, set_seed


if __name__ == "__main__":
    parser = ArgParser()
    args = parser.parse_args()
    resolve_default_paths(args)
    set_seed(args.seed)

    print("Script arguments:")
    print(args.__dict__, "\n")

    # Output / log directory
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = (
        os.path.join(args.output_dir, timestamp)
        if args.use_timestamp_dir
        else args.output_dir
    )
    os.makedirs(log_dir, exist_ok=True)

    args_file = os.path.join(log_dir, "args.json")
    with open(args_file, "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"\nArguments saved to {args_file}\n")

    ui = init_ui(silent=args.silent, rich_cli=args.rich_cli)
    reset_tracker()

    def run_pipeline() -> None:
        run_started = time.perf_counter()
        if ui.rich_cli:
            ui.configure_queries(1)
            ui.set_phase("Setup")
        inference_clusters = ensure_inference_clusters(args)
        log(f"Inference clusters: {len(inference_clusters)}", silent=args.silent)

        if args.expand_inference_clusters:
            # TODO: merge inference clusters by semantic plausibility
            log(
                "expand_inference_clusters=True is not implemented yet.",
                silent=args.silent,
            )

        queries = resolve_queries(args)
        if ui.rich_cli:
            ui.configure_queries(len(queries))

        all_results = []
        runner = QueryRunner(args, inference_clusters, log_dir)

        query_iter = enumerate(queries, start=1)
        if ui.rich_cli:
            for i, q in query_iter:
                result = runner.run(q, query_index=i, query_total=len(queries))
                all_results.append(result)
                ui.finish_query()
        else:
            for q in tqdm(queries, desc="Queries", disable=args.silent):
                all_results.append(runner.run(q))

        tracker = get_tracker()
        run_usage = tracker.to_dict()
        run_time_taken = round(time.perf_counter() - run_started, 3)
        results_payload: dict = {
            "usage": run_usage,
            "time_taken": run_time_taken,
            "results": all_results,
        }
        if args.compute_metrics:
            metric_outputs = outputs_from_results(all_results)
            if metric_outputs:
                metrics_summary = aggregate_run_metrics(metric_outputs)
                results_payload["metrics_summary"] = metrics_summary
                save_json(os.path.join(log_dir, "metrics_summary.json"), metrics_summary)
        results_fpath = os.path.join(log_dir, "results_all.json")
        save_json(results_fpath, results_payload)
        usage_line = format_usage_line(tracker.total)
        ui.set_results_summary(
            results_fpath,
            n_queries=len(queries),
            n_completed=len(all_results),
            usage_summary=usage_line,
        )
        log(
            f"\nDone. Results in {results_fpath}\n"
            f"Run usage: {usage_line} ({tracker.total.n_calls} API calls)",
            silent=args.silent,
        )

    with ui.session():
        run_pipeline()
