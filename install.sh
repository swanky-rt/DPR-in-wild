#!/usr/bin/env bash
# install.sh — Install all dependencies for DPR Discovery Pipeline

set -e

# Create and activate venv
python3 -m venv venv
source venv/bin/activate

# Stage-2 dependencies
pip install dspy-ai python-dotenv sentence-transformers bertopic \
    umap-learn hdbscan scikit-learn tqdm requests

# Stage-3 dependencies
pip install openai langgraph

# Stage-4 dependencies
pip install numpy scikit-learn python-dotenv requests

echo "All dependencies installed."