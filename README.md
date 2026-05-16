# Reimplimentation of paper - LLM-Augmented Retrieval: Enhancing Retrieval Models Through Language Models and Doc-Level Embedding

## Prerequisites

- Python 3.13
- Create a Python virtual environment:
  ```bash
  python3 -m venv venv
  ```
- Activate the environment:
  ```bash
  source venv/bin/activate
  ```
- Install dependencies:
  ```bash
  pip3 install -r requirements.txt
  ```
  **NOTE**: PyTorch is not included in requirements.txt. Please install the GPU-enabled version of PyTorch that matches your specific CUDA driver version (e.g., via the official PyTorch website).

## Steps to Run

### Step 1: Download BEIR Datasets

Run the download script to fetch all required BEIR datasets (ArguAna, FiQA, Quora, SciDocs, SciFact).

```bash
python3 scripts/download_beir.py
```

### Step 2: Chunk Documents

Process the raw datasets to create document chunks and chunk-count metadata.

```bash
python3 scripts/chunk_documents.py
```

### Step 3: Generate Synthetic Data

Run the LLM scripts to generate synthetic queries and titles for the document chunks.
_(Ensure your LLM backend/API is configured)_

```bash
python3 llm/llm_synthesize.py dataset mode --start_index --end_index
```

### Step 4: Preprocess Data

Combine chunks, synthetic queries/titles into the final processed corpus format.
Create queries.json and qrels.json

```bash
python3 scripts/preprocess_beir.py
```

### Step 5: Baseline Evaluation

Generate recall@3 and recall@10 results for vanilla contriever model

```bash
python3 scripts/vanilla_conriever.py
```

### Step 6: Doc-level Embedding Evaluation

Generate recall@3 and recall@10 results using doc-level embeddings with contriever model

```bash 
python3 scripts/doc_level_contriever.py
```


