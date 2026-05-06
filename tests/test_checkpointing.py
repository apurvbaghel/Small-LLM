import pytest


def test_checkpoint_helpers_import():
    pytest.importorskip("orbax.checkpoint")
    from src.training.checkpointing import latest_checkpoint

    assert latest_checkpoint.__name__ == "latest_checkpoint"
