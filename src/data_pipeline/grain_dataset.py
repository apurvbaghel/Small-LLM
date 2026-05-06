from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.tokenizer.dataset_builder import make_lm_windows


@dataclass
class BatchConfig:
    block_size: int
    batch_size: int
    seed: int
    shuffle: bool = True


class NumpyLMSequence:
    def __init__(self, input_ids: np.ndarray, target_ids: np.ndarray):
        if input_ids.shape != target_ids.shape:
            raise ValueError("input_ids and target_ids must have the same shape.")
        self.input_ids = input_ids.astype(np.int32)
        self.target_ids = target_ids.astype(np.int32)

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        return {"input_ids": self.input_ids[idx], "target_ids": self.target_ids[idx]}


def load_sequence_dataset(tokens_path: Path, block_size: int) -> NumpyLMSequence:
    if not tokens_path.exists():
        raise FileNotFoundError(f"Token file not found: {tokens_path}")
    tokens = np.load(tokens_path)
    inputs, targets = make_lm_windows(tokens, block_size)
    return NumpyLMSequence(inputs, targets)


def _manual_iterator(dataset: NumpyLMSequence, cfg: BatchConfig) -> Iterator[dict[str, np.ndarray]]:
    rng = np.random.default_rng(cfg.seed)
    indices = np.arange(len(dataset))
    while True:
        if cfg.shuffle:
            rng.shuffle(indices)
        for start in range(0, len(indices) - cfg.batch_size + 1, cfg.batch_size):
            batch_idx = indices[start : start + cfg.batch_size]
            yield {
                "input_ids": dataset.input_ids[batch_idx],
                "target_ids": dataset.target_ids[batch_idx],
            }


def create_grain_iterator(dataset: NumpyLMSequence, cfg: BatchConfig) -> Iterator[dict[str, np.ndarray]]:
    """Create a Grain-backed iterator, falling back to an equivalent NumPy iterator if unavailable."""
    try:
        import grain.python as grain

        source = grain.MapDataset.source(dataset)
        if cfg.shuffle:
            source = source.shuffle(seed=cfg.seed)
        batched = source.batch(batch_size=cfg.batch_size, drop_remainder=True)
        return iter(batched.repeat())
    except Exception:
        return _manual_iterator(dataset, cfg)
