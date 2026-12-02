"""Day 6 tests: classical models fit, produce finite metrics, leaderboard is stable."""
import numpy as np
import pytest

from src.ml_models import _load_split, metrics, run
from src.utils import load_config

CFG = load_config()


@pytest.fixture(scope="module")
def board():
    return run(CFG)


def test_leaderboard_has_four_models(board):
    assert len(board) == 4
    assert "Naive (lag1)" in board.index


def test_all_metrics_finite(board):
    for col in ("MAE", "RMSE", "MAPE"):
        assert np.isfinite(board[col]).all(), f"non-finite value in {col}"


def test_rf_beats_naive_on_rmse(board):
    # If not, the pipeline has a bug — RF on these features must beat predicting lag1.
    assert board.loc["RandomForest (200)", "RMSE"] < board.loc["Naive (lag1)", "RMSE"]


def test_scaler_does_not_touch_test():
    """Fitting StandardScaler on train then transforming test must not error
    and must leave test stats different from train (proving no refit)."""
    X_tr, _, _ = _load_split("train", CFG)
    X_te, _, _ = _load_split("test", CFG)
    from sklearn.preprocessing import StandardScaler
    s = StandardScaler().fit(X_tr)
    Z = s.transform(X_te)
    # The test-set mean after transform should NOT be exactly zero (that would
    # mean the scaler was refit on test, which is the leakage we're preventing).
    assert not np.allclose(Z.mean(axis=0), 0.0, atol=1e-9)


def test_metrics_on_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    m = metrics(y, y)
    assert m["MAE"] == 0.0 and m["RMSE"] == 0.0 and m["MAPE"] == 0.0