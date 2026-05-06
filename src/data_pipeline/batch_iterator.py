from __future__ import annotations

import argparse

from src.config import load_config
from src.data_pipeline.grain_dataset import BatchConfig, create_grain_iterator, load_sequence_dataset
from src.tokenizer.tokenizer import TiktokenTokenizer


def verify_batches(config_path: str) -> dict:
    config = load_config(config_path)
    dataset = load_sequence_dataset(
        config.paths.tokenized_data_dir / "train_tokens.npy", config.model.block_size
    )
    iterator = create_grain_iterator(
        dataset,
        BatchConfig(
            block_size=config.model.block_size,
            batch_size=config.training.batch_size,
            seed=config.project.seed,
            shuffle=False,
        ),
    )
    batch = next(iterator)
    input_shape = tuple(batch["input_ids"].shape)
    target_shape = tuple(batch["target_ids"].shape)
    expected = (config.training.batch_size, config.model.block_size)
    if input_shape != expected or target_shape != expected:
        raise ValueError(f"Expected fixed shapes {expected}, got {input_shape} and {target_shape}")

    tokenizer = TiktokenTokenizer(config.tokenizer.encoding_name)
    sample_input = tokenizer.decode(batch["input_ids"][0].tolist())
    sample_target = tokenizer.decode(batch["target_ids"][0].tolist())
    result = {
        "num_examples": len(dataset),
        "input_shape": input_shape,
        "target_shape": target_shape,
        "sample_input": sample_input[:500],
        "sample_target": sample_target[:500],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        result = verify_batches(args.config)
        for key, value in result.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
