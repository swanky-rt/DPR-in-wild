<p align="center">
  <table style="border: none; border-collapse: collapse;">
    <tr>
      <td valign="middle" style="border: none;"><img src="assets/baikal.png" alt="Baikal logo" width="120"/></td>
      <td valign="middle" style="border: none;">
        <h1 style="border-bottom: none; padding-bottom: 0; margin-bottom: 0.25em;"><img src="assets/baikal-text.svg" alt="Baikal" height="32" valign="middle"/><sup style="font-size: 0.45em; font-weight: normal;">1</sup>: Deep Research on Data Lakes</h1>
        <p style="margin: 0;"><small><sup id="why-baikal">1</sup> Named after <a href="https://en.wikipedia.org/wiki/Lake_Baikal">Lake Baikal</a>, the world's deepest freshwater lake.</small></p>
      </td>
    </tr>
  </table>
</p>

---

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

4. Create the `.env` file with your API credentials (model names are set via `--llm_model` and `--embedding_model` on the CLI).

    **Remote / gateway (openai or litellm):**
    ```
    LLM_API_KEY=<your_key_here>
    LLM_API_BASE=https://thekeymaker.umass.edu/
    ```

    Optional embedding overrides (otherwise the LLM credentials above are reused):
    ```
    EMBEDDING_API_KEY=<your_key_here>
    EMBEDDING_API_BASE=https://thekeymaker.umass.edu/
    ```

    **Local vLLM** (`--llm_provider vllm` and/or `--embedding_provider vllm`): optional overrides; defaults are `http://127.0.0.1:8000/v1` and API key `EMPTY`.
    ```
    VLLM_API_KEY=EMPTY
    VLLM_API_BASE=http://127.0.0.1:8000/v1
    ```
    If chat and embedding servers run on different ports, set embedding-specific overrides:
    ```
    VLLM_EMBED_API_KEY=EMPTY
    VLLM_EMBED_API_BASE=http://127.0.0.1:8001/v1
    ```
    Use the same model id you passed to `vllm serve` (`--served-model-name`) for `--llm_model` and/or `--embedding_model`.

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

    **Embeddings** (`--embedding_provider`): used for query–table relevance and (when generated) table embeddings. Default is `local`, which loads `--embedding_model` with SentenceTransformers in-process.

    Local (default):
    ```bash
    python -m src.run \
      --data_dir data/hybridqa \
      --output_dir results \
      --user_query "What are the historical trends in Olympic medal counts?" \
      --embedding_provider local \
      --embedding_model Qwen/Qwen3-Embedding-0.6B \
      --budget 5
    ```

    OpenAI embeddings:
    ```bash
    python -m src.run \
      --data_dir data/hybridqa \
      --output_dir results \
      --user_query "What are the historical trends in Olympic medal counts?" \
      --embedding_provider openai \
      --embedding_model text-embedding-3-small \
      --budget 5
    ```

    LiteLLM embeddings:
    ```bash
    python -m src.run \
      --data_dir data/hybridqa \
      --output_dir results \
      --user_query "What are the historical trends in Olympic medal counts?" \
      --embedding_provider litellm \
      --embedding_model azure/text-embedding-3-small \
      --budget 5
    ```

    Use the same `--embedding_provider` and `--embedding_model` for both table embedding generation and query runs. If you change providers or models, delete or regenerate `table_embeddings.json` so query vectors stay in the same embedding space as the stored table vectors.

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

- **Table embeddings (one-time)**: if `data/hybridqa/table_embeddings.json` does not exist, it is generated from `schema_descriptions.json` using `--embedding_provider` and `--embedding_model`.
- **Inference clustering (one-time)**: if `data/hybridqa/inference_clusters.json` does not exist, it will be created from `data/hybridqa/table_embeddings.json`.
- **Per-budget loop**: each iteration ranks tables by embedding similarity to the user query, samples a relevant table cluster, generates a sub-question, generates SQL, executes it in SQLite, and retries/debugs SQL using a LangGraph loop when the query errors or returns 0 rows.
- **Outputs**: written under `--output_dir` (default `results/`) and, by default, inside a timestamp subdirectory.

#### Output format

For each query you will see:
- `args.json`: run configuration
- `<query_id>/iteration_<idx>.json`: per-budget-step artifacts (sub-question, SQL, attempts, execution preview, answer)
- `<query_id>/result.json`: aggregated results for the query
- `results_all.json`: all query results for the run
