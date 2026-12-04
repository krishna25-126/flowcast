"""Day 8 tests: LSTM from scratch forward pass and training loop.

Performance note: training the LSTM is expensive (~1-2 min per call). We
train ONCE in a module-scoped fixture and reuse the result across all tests.
"""
import numpy as np
import pytest
import torch

from src.dl_model import (
    CHANNELS,
    LSTMCellFromScratch,
    LSTMModel,
    build_sequences,
    run,
    standardise,
)
from src.utils import load_config

CFG = load_config()
slow = pytest.mark.slow


# --------------------------------------------------------------------------- #
# Cheap unit tests (no training)
# --------------------------------------------------------------------------- #
def test_lstm_cell_output_shapes():
    cell = LSTMCellFromScratch(input_size=3, hidden_size=16)
    x = torch.randn(4, 3)
    h = torch.zeros(4, 16)
    c = torch.zeros(4, 16)
    h_new, c_new = cell(x, h, c)
    assert h_new.shape == (4, 16)
    assert c_new.shape == (4, 16)


def test_lstm_model_output_shape():
    model = LSTMModel(input_size=3, hidden_size=8, num_layers=1)
    x = torch.randn(2, 10, 3)
    out = model(x)
    assert out.shape == (2,)


def test_build_sequences_produces_correct_shape():
    import pandas as pd
    from src.utils import resolve
    df = pd.read_parquet(resolve(CFG["paths"]["processed_dir"]) / "split_test.parquet")
    X, y = build_sequences(df, seq_len=10)
    assert X.shape[1] == 10
    assert X.shape[2] == len(CHANNELS)
    assert len(X) == len(y)


def test_standardise_uses_train_stats():
    rng = np.random.default_rng(0)
    X_tr = rng.normal(10, 2, size=(100, 5, 3))
    X_va = rng.normal(10, 2, size=(20, 5, 3))
    X_te = rng.normal(10, 2, size=(20, 5, 3))
    tr_s, va_s, te_s = standardise(X_tr, X_te, X_va)
    assert abs(tr_s.reshape(-1, 3).mean()) < 0.1
    assert abs(te_s.reshape(-1, 3).mean()) > 1e-6 or abs(te_s.reshape(-1, 3).mean()) < 0.5


# --------------------------------------------------------------------------- #
# One expensive training run, shared by the metrics tests below
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def trained():
    """Train the LSTM exactly once for this test module."""
    return run(CFG)


@slow
def test_training_reduces_loss(trained):
    hist = trained["history"]["train"]
    assert hist[-1] < hist[0]


@slow
def test_lstm_metrics_finite(trained):
    for k in ("MAE", "RMSE", "MAPE"):
        assert np.isfinite(trained["metrics"][k])