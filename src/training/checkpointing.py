from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from flax import nnx


def _checkpoint_module():
    import orbax.checkpoint as ocp

    return ocp


def _step_dirs(checkpoint_dir: Path) -> list[Path]:
    return sorted(
        [p for p in checkpoint_dir.glob("step_*") if p.is_dir()],
        key=lambda p: int(p.name.split("_")[-1]),
    )


def latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    checkpoint_dir = checkpoint_dir.resolve()
    dirs = _step_dirs(checkpoint_dir)
    return dirs[-1] if dirs else None


def save_checkpoint(
    model: Any,
    optimizer: Any,
    config: Any,
    tokenizer_metadata: dict,
    checkpoint_dir: Path,
    step: int,
    keep_last: int = 3,
) -> Path:
    checkpoint_dir = checkpoint_dir.resolve()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    step_dir = checkpoint_dir / f"step_{step}"
    config_dict = config.to_plain_dict() if hasattr(config, "to_plain_dict") else config
    payload = {
        "model": nnx.state(model),
        "optimizer": nnx.state(optimizer),
        "step": step,
    }
    ocp = _checkpoint_module()
    checkpointer = ocp.StandardCheckpointer()
    checkpointer.save(step_dir, payload, force=True)
    checkpointer.wait_until_finished()
    (step_dir / "config.json").write_text(json.dumps(config_dict, indent=2), encoding="utf-8")
    (step_dir / "tokenizer_metadata.json").write_text(
        json.dumps(tokenizer_metadata, indent=2), encoding="utf-8"
    )

    old = _step_dirs(checkpoint_dir)[:-keep_last]
    for path in old:
        shutil.rmtree(path)
    return step_dir


def restore_latest_checkpoint(checkpoint_dir: Path, model: Any, optimizer: Any | None = None) -> int:
    checkpoint_dir = checkpoint_dir.resolve()
    latest = latest_checkpoint(checkpoint_dir)
    if latest is None:
        return 0
    ocp = _checkpoint_module()
    target = {"model": nnx.state(model), "step": 0}
    if optimizer is not None:
        target["optimizer"] = nnx.state(optimizer)
    payload = ocp.StandardCheckpointer().restore(latest, target=target)
    nnx.update(model, payload["model"])
    if optimizer is not None and "optimizer" in payload:
        nnx.update(optimizer, payload["optimizer"])
    return int(payload.get("step", latest.name.split("_")[-1]))
