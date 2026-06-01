# DPR Discovery — End-to-End Pipeline for online version

This repository runs the **DPR Discovery** pipeline end to end across three stages:

| Stage | Purpose |
|-------|---------|
| **Stage-2** | Online DPR generation |
| **Stage-3** | SQL grounding and final summary generation |
| **Stage-4** | Evaluation and aggregation |

---

## Prerequisites

- **Git** installed
- **Python 3.x** installed
- A valid **LLM API key** for the UMass keymaker endpoint
- macOS or Linux (the install script below targets these platforms)
- The **`tables_clean`** folder must exist under `stage-1/`.

  After cloning (Step 1), check whether it is present:

  ```bash
  ls stage-1/tables_clean
  ```

  If the folder is missing, copy it from the shared project location:

  ```bash
  cp -r /project/pi_dagarwal_umass_edu/project_18/online_version/stage-1/tables_clean stage-1/
  ```

  Then confirm it copied successfully:

  ```bash
  ls stage-1/tables_clean
  ```

---

## Step 1 — Clone the repository and check out the correct branch

Run these commands **from the directory where you want the project to live** (e.g. your home folder or a `projects/` directory):

```bash
git clone https://github.com/dhdhagar/dpr-discovery.git
cd dpr-discovery
git checkout online_version
git pull origin online_version
```

After this step, your terminal should be inside the `dpr-discovery/` folder. **All remaining commands are run from this folder.**

---

## Step 2 — Create the `.env` file

The pipeline reads credentials from a `.env` file in the **repository root** (`dpr-discovery/`).

Create the file:

```bash
touch .env
```

Then open `.env` in any text editor and paste the following, replacing `<your_key_here>` with your actual key:

```env
LLM_API_KEY=<your_key_here>
LLM_API_BASE=https://thekeymaker.umass.edu/v1
LLM_MODEL=gpt4o

OPENAI_API_KEY=<your_key_here>
OPENAI_API_BASE=https://thekeymaker.umass.edu/v1
```

> **Tip:** `LLM_API_KEY` and `OPENAI_API_KEY` can use the same key value.

---

## Step 3 — Install dependencies

Still inside the `dpr-discovery/` folder, run the install script:

```bash
bash install.sh
```

This creates a virtual environment and installs all required packages.

> **Note:** Installation may take several minutes. This is expected — let the command finish completely before moving on.

If the environment is not activated automatically, activate it manually:

```bash
source venv/bin/activate
```

> Once activated, your terminal prompt will show `(venv)` at the start of the line.

---

## Step 4 — Run the end-to-end pipeline

Run the pipeline from the `dpr-discovery/` folder with the virtual environment active.

**Option A — Quick test run** (1 query, 5 target DPRs):

```bash
NUM_QUERIES=1 TARGET_DPRS=5 bash end_to_end_pipeline.sh
```

**Option B — Full run** (60 queries, 50 target DPRs):

```bash
NUM_QUERIES=60 TARGET_DPRS=50 bash end_to_end_pipeline.sh
```

> Start with **Option A** to confirm everything is wired up correctly before launching the full run, which takes significantly longer.

> **Note:** The pipeline run can take a while to finish, especially the full run. This is expected — do not interrupt it; wait for the command to complete.

---

## Step 5 — Locate the outputs

After a successful run, results are written to the following folders (paths are relative to the `dpr-discovery/` root):

| Stage | Output location |
|-------|-----------------|
| **Stage-2** (online DPR generation) | `stage-2/data/output-online-full/` |
| **Stage-3** (SQL grounding & summaries) | `stage-3/data/output-online-full/` |
| **Stage-4** (evaluation & aggregation) | `stage-4/output/output-online-full/` |

---

## Quick reference — full command sequence

```bash
# 1. Clone and check out the branch
git clone https://github.com/dhdhagar/dpr-discovery.git
cd dpr-discovery
git checkout online_version
git pull origin online_version

# 2. Ensure tables_clean exists under stage-1/ (copy it if missing)
ls stage-1/tables_clean || \
  cp -r /project/pi_dagarwal_umass_edu/project_18/online_version/stage-1/tables_clean stage-1/

# 3. Create the .env file (then edit it to add your keys)
touch .env

# 4. Install dependencies
bash install.sh
source venv/bin/activate

# 5. Run the pipeline (test run)
NUM_QUERIES=1 TARGET_DPRS=5 bash end_to_end_pipeline.sh
```

> **Reminder:** Both installation (Step 3) and the end-to-end run (Step 4) can take a while to complete. Please be patient and let each command finish before continuing.
