"""Day 5b tests: gradient descent and normal equation converge."""
import numpy as np
import pytest

from src.linreg import fit_gd, fit_normal, load_xy, mse, run
from src.utils import load_config

CFG = load_config()


@pytest.fixture(scope="module")
def result():
    return run(CFG)


def test_both_methods_reach_same_mse(result):
    # GD and normal-equation must agree to < 1e-3 MSE on the training set.
    diff = abs(result["mse_train_gd"] - result["mse_train_ne"])
    assert diff < 1e-3, f"train MSE gap too large: {diff:.2e}"


def test_weight_vectors_match(result):
    # L2 distance between the two weight vectors must be tiny.
    assert result["weight_diff_l2"] < 1e-3


def test_gd_loss_decreased(result):
    assert result["history_last"] < result["history_first"]


def test_no_nan_in_weights(result):
    assert not any(np.isnan(w) for w in result["w_gd"])
    assert not any(np.isnan(w) for w in result["w_ne"])


def test_test_mse_reasonable(result):
    # A linear model on this feature set should not blow up on unseen data.
    assert result["mse_test_gd"] < 1e6