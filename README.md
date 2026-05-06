# Small PDF-Trained LLM from Scratch

An educational decoder-only language model built from scratch using the JAX AI stack. The project was originally tested on Indian Patent Law text, but the pipeline is generic enough to ingest one or more local PDF files, extract text, tokenize it, train a small Transformer, and generate sample text from saved checkpoints.

> **Important:** This is a learning project, not a legal research product and not a RAG system. The model does not retrieve source passages at inference time. It learns statistical patterns from the PDFs used during training and may generate inaccurate, incomplete, or fabricated text. Do not rely on generated output as legal advice.

## What this project does

The pipeline covers the core pieces needed to train a tiny language model locally:

1. Extract text from PDFs.
2. Clean and normalize the extracted corpus.
3. Tokenize text using `tiktoken`.
4. Build next-token-prediction training data.
5. Batch fixed-length sequences for JAX-friendly training.
6. Define a decoder-only Transformer model.
7. Train using Optax and save checkpoints.
8. Generate text from the latest checkpoint.
9. Run the same flow from a small Streamlit interface.

## Tech stack

- **JAX** — numerical computing and JIT compilation
- **Flax NNX** — Transformer model definition
- **Optax** — optimization and gradient processing
- **Orbax** — checkpoint save/restore
- **Grain** — dataset iteration and batching
- **tiktoken** — tokenization
- **PyMuPDF / pypdf** — PDF text extraction
- **Streamlit** — local training/inference UI
- **FastAPI** — optional inference API
- **pytest** — tests

## Repository layout

```text
.
├── config/
│   └── small_train.yaml          # small CPU-friendly training config
├── data/
│   └── raw/                      # local PDFs go here; do not commit PDFs by default
├── src/
│   ├── ingest/                   # PDF discovery, extraction, corpus building
│   ├── tokenizer/                # tiktoken wrapper and token file builder
│   ├── data_pipeline/            # Grain/Numpy dataset and batch verification
│   ├── model/                    # Transformer layers, model, sampling
│   ├── training/                 # loss, train step, trainer, checkpoints
│   ├── inference/                # CLI text generation
│   ├── web/                      # Streamlit and FastAPI apps
│   └── config/                   # config loader and validation
├── checkpoints/                  # generated checkpoints; ignored by Git
├── logs/                         # generated logs; ignored by Git
└── README.md
```

Some folders are created automatically when the config is loaded.

## Setup

Python 3.11+ is recommended.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

### macOS / Linux / Git Bash

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Add training PDFs

Place one or more PDFs in:

```text
data/raw/
```

Example:

```text
data/raw/indian_patent_law.pdf
data/raw/another_patent_reference.pdf
```

The ingestion step automatically discovers all `*.pdf` files inside `data/raw/` and combines them into one training corpus.

Do not commit PDFs unless you are sure you have the right to redistribute them. For most use cases, keep PDFs local and let each user add their own documents.

## Recommended config: `small_train.yaml`

The project now uses the small training configuration for local testing and Streamlit runs:

```text
config/small_train.yaml
```

The uploaded `small_train.yaml` uses a compact model intended for experimentation:

```yaml
model:
  block_size: 128
  vocab_size: 100277
  n_layers: 4
  n_heads: 4
  d_model: 256
  d_ff: 1024
  dropout_rate: 0.1

training:
  batch_size: 8
  max_steps: 3000
  learning_rate: 0.0003
  save_every_steps: 500
  keep_last_checkpoints: 3
```

This is still a from-scratch model, so output quality depends heavily on corpus size, training time, model size, and hardware. A small PDF corpus (as in this case) will usually overfit and produce unstable or repetitive text. That is expected for this learning prototype.

## Run the training pipeline

Use `small_train.yaml` for the full local flow.

### 1. Build corpus from PDFs

```bash
python -m src.ingest.corpus_builder --config config/small_train.yaml
```

Generated outputs include cleaned text, raw extracted text, page-level JSONL, and corpus metadata under `data/processed/`.

### 2. Tokenize the corpus

```bash
python -m src.tokenizer.dataset_builder --config config/small_train.yaml
```

Generated token files are saved under the configured token directory, for example:

```text
data/tokenized_small/
```

### 3. Verify fixed-shape batches

```bash
python -m src.data_pipeline.batch_iterator --verify --config config/small_train.yaml
```

This confirms that the input and target batches match the configured shape:

```text
(batch_size, block_size)
```

### 4. Train the model

```bash
python -m src.training.trainer --config config/small_train.yaml --no-resume
```

To resume from the latest checkpoint, omit `--no-resume`:

```bash
python -m src.training.trainer --config config/small_train.yaml
```

Checkpoints are saved under the configured checkpoint directory, for example:

```text
checkpoints/patent_law_small/
```

### 5. Generate text

```bash
python -m src.inference.generator --config config/small_train.yaml --prompt "The Controller may"
```

You can tune generation parameters:

```bash
python -m src.inference.generator \
  --config config/small_train.yaml \
  --prompt "A patent application shall" \
  --max-new-tokens 120 \
  --temperature 0.8 \
  --top-k 40 \
  --top-p 0.95
```

## Streamlit app

Run the local UI:

```bash
python -m streamlit run src/web/streamlit_app.py
```

The Streamlit app uses:

```text
config/small_train.yaml
```

From the UI, you can:

- upload a PDF into `data/raw/`
- run ingestion
- tokenize the corpus
- verify batches
- start small training
- view recent training logs
- generate text from the latest checkpoint

## FastAPI app

Run the API:

```bash
uvicorn src.web.fastapi_app:app --reload
```

Available endpoints:

```text
GET  /health
GET  /checkpoints
POST /generate
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Secrecy directions relating to inventions relevant for defence purposes",
    "max_new_tokens": 40,
    "temperature": 0.1,
    "top_k": 1,
    "top_p": 1
  }'
```

Note: if your FastAPI app is still hardcoded to another config, update `CONFIG_PATH` in `src/web/fastapi_app.py` to `config/small_train.yaml` before using the small checkpoint path.

## Tests

Run:

```bash
pytest
```

Some tests may be skipped if optional ML dependencies are not installed in the active Python environment.

## Generated files

These files are generated locally and should not be committed:

```text
data/raw/*.pdf
data/processed/
data/tokenized/
data/tokenized_small/
checkpoints/
logs/
*.log
```

Python/build artifacts should also stay out of Git:

```text
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
*.egg-info/
build/
dist/
.venv/
```

## Git safety checklist before pushing

Before committing, run:

```bash
git status --short
```

Make sure you are **not** committing:

- raw PDFs unless redistribution is allowed
- generated cleaned text files from PDFs
- tokenized `.npy` datasets
- model checkpoints
- training logs
- `.env` files
- API keys, passwords, access tokens, or private keys
- `__pycache__` folders or `.pyc` files
- `*.egg-info` build metadata

A good pre-commit sanity check is:

```bash
git status --short
find . -type f \( -name "*.pyc" -o -name "*.pyo" -o -name "*.log" \)
```

Optional secret scan:

```bash
git grep -n -E "(api[_-]?key|secret|password|token|DATABASE_URL|Bearer|private[_-]?key)"
```

Review any matches manually. Words like `tokenizer` or `tokens.npy` are normal for this project and are not secrets by themselves.

## Suggested `.gitignore`

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
.pytest_cache/
.ruff_cache/
.mypy_cache/

# Virtual environments
.venv/
venv/
env/

# Build/package artifacts
build/
dist/
*.egg-info/
src/*.egg-info/

# Local environment and secrets
.env
.env.*
!.env.example
*.pem
*.key
*.crt

# Data and model artifacts
data/raw/*.pdf
data/processed/
data/tokenized/
data/tokenized_*/
checkpoints/
logs/
*.log

# OS/editor files
.DS_Store
Thumbs.db
.vscode/
.idea/
```

## Limitations

This project intentionally trains a very small model from scratch. It is useful for understanding the mechanics of LLM training, but it is not expected to compete with pretrained models. Because it is not RAG-based, it cannot cite source pages or guarantee factual grounding from the PDFs during generation.

For better output, consider:

- adding more high-quality domain PDFs
- training for more steps
- increasing model size if hardware allows
- improving text cleaning
- adding evaluation prompts
- comparing generated text against held-out validation text
- later adding a RAG layer if factual/legal traceability is required

## License and data note

Add a project license before publishing. Keep third-party PDFs out of the repository unless their license permits redistribution.
