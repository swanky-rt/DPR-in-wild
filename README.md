# Deep Research on Data Lakes

### Setup
1. Clone the repository
    ```bash
    git clone git@github.com:dhdhagar/dpr-discovery.git
    cd dpr-discovery
    ```
2. Create conda environment and install dependencies
    ```bash
    # Install conda/miniconda; on Unity, use `module load conda/latest`
    conda create -n dpr-discovery python=3.11
    conda activate dpr-discovery
    pip install -r requirements.txt
    ```
3. Download all data and setup the lakes

    Download [hybridqa.zip](https://drive.google.com/file/d/1E_aEsuiRFAaSHS3y9ny-xWnyHxgE9Xlb/view?usp=sharing) from Google Drive, then extract it under `data/`:

    ```bash
    gdown 1E_aEsuiRFAaSHS3y9ny-xWnyHxgE9Xlb -O hybridqa.zip
    mkdir -p data
    unzip hybridqa.zip -d data/
    rm hybridqa.zip
    ```

    This creates `data/hybridqa/` (queries, lake tables, and related JSON files).

4. Create the `.env` file with your API credentials (model name is set via `--llm_model` on the CLI).

    **Remote / gateway (openai or litellm):**
    ```
    LLM_API_KEY=<your_key_here>
    LLM_API_BASE=https://thekeymaker.umass.edu/
    ```

    **Local vLLM** (`--llm_provider vllm`): optional overrides; defaults are `http://127.0.0.1:8000/v1` and API key `EMPTY`.
    ```
    VLLM_API_KEY=EMPTY
    VLLM_API_BASE=http://127.0.0.1:8000/v1
    ```
    Use the same model id you passed to `vllm serve` (`--served-model-name`) for `--llm_model`.

### Running the deep research pipeline

1. Run a single query (fastest to iterate):
    ```bash
    python -m src.run \
      --data_dir data/hybridqa \
      --output_dir results \
      --user_query "What are the historical trends in Olympic medal counts?" \
      --llm_provider litellm \
      --llm_model azure/gpt-5-mini \
      --budget 5
    ```

    **Local vLLM** (after starting the server, e.g. `vllm serve <model> --served-model-name my-model`):
    ```bash
    python -m src.run \
      --data_dir data/hybridqa \
      --output_dir results \
      --user_query "What are the historical trends in Olympic medal counts?" \
      --llm_provider vllm \
      --llm_model my-model \
      --budget 5
    ```

2. Run a query file:
    ```bash
    python -m src.run \
      --data_dir data/hybridqa \
      --output_dir results \
      --query_file data/hybridqa/queries_60.json \
      --n_queries 3 \
      --stratified_sampling \
      --budget 10 \
      --llm_provider openai \
      --llm_model gpt-5-mini
    ```

#### Pipeline details

- **Inference clustering (one-time)**: if `data/hybridqa/inference_clusters.json` does not exist, it will be created from `data/hybridqa/table_embeddings.json`.
- **Per-budget loop**: each iteration samples a relevant table cluster, generates a sub-question, generates SQL, executes it in SQLite, and retries/debugs SQL using a LangGraph loop when the query errors or returns 0 rows.
- **Outputs**: written under `--output_dir` (default `results/`) and, by default, inside a timestamp subdirectory.

#### Output format

For each query you will see:
- `args.json`: run configuration
- `<query_id>/iteration_###.json`: per-budget-step artifacts (sub-question, SQL, attempts, execution preview, answer)
- `<query_id>/result.json`: aggregated results for the query
- `results_all.json`: all query results for the run
