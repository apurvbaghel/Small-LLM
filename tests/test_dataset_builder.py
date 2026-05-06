import numpy as np

from src.tokenizer.dataset_builder import make_lm_windows


def test_input_target_shift():
    inputs, targets = make_lm_windows(np.array([1, 2, 3, 4, 5]), block_size=4)
    assert inputs.shape == (1, 4)
    assert targets.shape == (1, 4)
    assert inputs[0].tolist() == [1, 2, 3, 4]
    assert targets[0].tolist() == [2, 3, 4, 5]
