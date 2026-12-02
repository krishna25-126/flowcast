"""Day 7 tests: both classifier pipelines fit and produce sane metrics."""
import numpy as np
import pytest

from src.classifiers import (
    ACCIDENT_TARGET,
    CONGESTION_TARGET,
    load_xy,
    run,
)
from src.utils import load_config

CFG = load_config()


@pytest.fixture(scope="module")
def result():
    return run(CFG)


def test_congestion_has_three_models(result):
    assert len(result["congestion_board"]) == 3


def test_accident_has_three_models(result):
    assert len(result["accident_board"]) == 3


def test_congestion_macro_f1_in_range(result):
    f1 = result["congestion_board"]["macro_f1"]
    assert f1.between(0.0, 1.0).all()


def test_accident_roc_auc_in_range(result):
    auc = result["accident_board"]["roc_auc"]
    assert auc.between(0.0, 1.0).all()


def test_congestion_test_classes_are_subset_of_train():
    X_tr, y_tr, _ = load_xy(CFG, "train", CONGESTION_TARGET)
    X_te, y_te, _ = load_xy(CFG, "test", CONGESTION_TARGET)
    assert set(y_te.unique()) <= set(y_tr.unique())


def test_accident_target_is_binary_after_binarisation():
    _, y_tr, _ = load_xy(CFG, "train", ACCIDENT_TARGET)
    assert set((y_tr > 0).astype(int).unique()) <= {0, 1}