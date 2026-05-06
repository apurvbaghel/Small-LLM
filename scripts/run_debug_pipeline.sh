#!/usr/bin/env bash
set -euo pipefail

python -m src.ingest.corpus_builder --config config/debug.yaml
python -m src.tokenizer.dataset_builder --config config/debug.yaml
python -m src.data_pipeline.batch_iterator --verify --config config/debug.yaml
python -m src.training.trainer --config config/debug.yaml
python -m src.inference.generator --config config/debug.yaml --prompt "The Controller may"
