from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_from_root(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else project_root() / path
