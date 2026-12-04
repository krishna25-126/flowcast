"""Day 9 tests: GRU cell shapes + one shared sweep training run."""
import numpy as np
import pytest
import torch

from src.dl_tuning import GRUCellFromScratch, GRUModel, run
from src.utils import load_config

CFG = load_config()
slow = pytest.mark.slow


# --------------------------------------------------------------------------- #
# Cheap unit tests (no training)
# --------------------------------------------------------------------------- #
def test_gru_cell_output_shape():
    cell = GRUCellFromScratch(input_size=3, hidden_size=16)
    h_new = cell(torch.randn(4, 3), torch.zeros(4, 16))
    assert h_new.shape == (4, 16)


def test_gru_model_output_shape():
    model = GRUModel(input_size=3, hidden_size=8, num_layers=1)
    out = model(torch.randn(2, 10, 3))
    assert out.shape == (2,)


def test_gru_handles_zero_input():
    cell = GRUCellFromScratch(input_size=3, hidden_size=8)
    h = cell(torch.zeros(2, 3), torch.zeros(2, 8))
    assert not torch.isnan(h).any()


# --------------------------------------------------------------------------- #
# ONE shared training run for this module
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def trained():
    """Train the whole sweep once — reused by every metric assertion below."""
    return run(CFG)


@slow
def test_sweep_has_three_models(trained):
    assert len(trained["board"]) == 3


@slow
def test_sweep_metrics_finite(trained):
    for col in ("MAE", "RMSE", "MAPE"):
        assert np.isfinite(trained["board"][col]).all()


@slow
def test_gru_trained(trained):
    assert "GRU@32" in trained["board"].index


@slow
def test_prd_verdict_has_number(trained):
    assert trained["final"]["best_classical_rmse"] is not None
    assert trained["final"]["best_deep_rmse"] > 0