from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class ProjectConfig(BaseModel):
    name: str
    seed: int = 42


class PathsConfig(BaseModel):
    raw_data_dir: Path
    processed_data_dir: Path
    tokenized_data_dir: Path
    checkpoint_dir: Path
    log_dir: Path


class TokenizerConfig(BaseModel):
    encoding_name: str = "cl100k_base"


class ModelConfig(BaseModel):
    block_size: int = Field(gt=0)
    vocab_size: int = Field(gt=0)
    n_layers: int = Field(gt=0)
    n_heads: int = Field(gt=0)
    d_model: int = Field(gt=0)
    d_ff: int = Field(gt=0)
    dropout_rate: float = Field(ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_dimensions(self) -> "ModelConfig":
        if self.d_model % self.n_heads != 0:
            raise ValueError("model.d_model must be divisible by model.n_heads")
        return self


class TrainingConfig(BaseModel):
    batch_size: int = Field(gt=0)
    max_steps: int = Field(gt=0)
    learning_rate: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    grad_clip_norm: float = Field(gt=0.0)
    warmup_steps: int = Field(ge=0)
    train_split: float = Field(gt=0.0, lt=1.0)
    log_every_steps: int = Field(gt=0)
    eval_every_steps: int = Field(gt=0)
    save_every_steps: int = Field(gt=0)
    keep_last_checkpoints: int = Field(gt=0)


class AppConfig(BaseModel):
    project: ProjectConfig
    paths: PathsConfig
    tokenizer: TokenizerConfig
    model: ModelConfig
    training: TrainingConfig

    def ensure_dirs(self) -> None:
        for path in (
            self.paths.raw_data_dir,
            self.paths.processed_data_dir,
            self.paths.tokenized_data_dir,
            self.paths.checkpoint_dir,
            self.paths.log_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def to_plain_dict(self) -> dict:
        return self.model_dump(mode="json")


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    config = AppConfig.model_validate(raw)
    config.ensure_dirs()
    return config
