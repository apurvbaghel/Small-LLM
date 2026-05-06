from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from src.config import load_config
from src.tokenizer.tokenizer import TiktokenTokenizer


def make_lm_windows(tokens: np.ndarray, block_size: int, stride: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    tokens = np.asarray(tokens, dtype=np.int32)
    # For tiny corpora, overlapping windows expose the model to far more contexts.
    # Example: block_size=128 uses stride=32 instead of jumping by 128.
    stride = max(1, block_size // 4) if stride is None else stride
    if len(tokens) < block_size + 1:
        raise ValueError(
            f"Need at least block_size + 1 tokens, got {len(tokens)} for block_size={block_size}."
        )
    starts = range(0, len(tokens) - block_size, stride)
    inputs = [tokens[start : start + block_size] for start in starts]
    targets = [tokens[start + 1 : start + block_size + 1] for start in starts]
    if not inputs:
        raise ValueError("No language-model windows could be created.")
    return np.stack(inputs).astype(np.int32), np.stack(targets).astype(np.int32)


def build_token_files(
    cleaned_text_path: Path,
    output_dir: Path,
    encoding_name: str,
    train_split: float,
    block_size: int,
) -> dict:
    if not cleaned_text_path.exists():
        raise FileNotFoundError(f"Cleaned corpus not found: {cleaned_text_path}")
    text = cleaned_text_path.read_text(encoding="utf-8")
    tokenizer = TiktokenTokenizer(encoding_name)
    tokens = np.asarray(tokenizer.encode(text), dtype=np.int32)
    if len(tokens) < block_size + 1:
        raise ValueError(
            f"Tokenized corpus has {len(tokens)} tokens, less than block_size + 1 ({block_size + 1})."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    split_idx = int(len(tokens) * train_split)
    if len(tokens) - split_idx < block_size + 1:
        warnings.warn("Validation split is too small for one full sequence; validation may be skipped.")
    np.save(output_dir / "tokens.npy", tokens)
    np.save(output_dir / "train_tokens.npy", tokens[:split_idx])
    np.save(output_dir / "val_tokens.npy", tokens[split_idx:])

    metadata = {
        "encoding_name": encoding_name,
        "vocab_size": tokenizer.vocab_size,
        "num_tokens": int(len(tokens)),
        "train_tokens": int(split_idx),
        "val_tokens": int(len(tokens) - split_idx),
        "source_text_path": str(cleaned_text_path),
    }
    (output_dir / "tokenizer_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    metadata = build_token_files(
        config.paths.processed_data_dir / "patent_law_cleaned.txt",
        config.paths.tokenized_data_dir,
        config.tokenizer.encoding_name,
        config.training.train_split,
        config.model.block_size,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
