"""Day 5a tests: chronological split, no time leakage."""
import pandas as pd
import pytest

from src.split import chronological_split, leakage_audit, run
from src.utils import load_config

CFG = load_config()


@pytest.fixture(scope="module")
def splits():
    return run(CFG)


def test_all_splits_nonempty(splits):
    for name in ("train", "val", "test"):
        assert len(splits[name]) > 0, f"{name} is empty"


def test_chronological_order(splits):
    audit = leakage_audit(splits)
    assert audit["train_max"] < audit["val_min"]
    assert audit["val_max"] < audit["test_min"]


def test_split_fractions_approximately_correct(splits):
    total = sum(len(s) for s in splits.values())
    for name, frac in CFG["split"].items():
        got = len(splits[name.replace("_frac", "")]) / total
        assert abs(got - frac) < 0.02, f"{name}: {got:.3f} vs {frac}"


def test_no_overlap_between_splits(splits):
    train_dt = set(pd.to_datetime(splits["train"]["dt"]))
    test_dt = set(pd.to_datetime(splits["test"]["dt"]))
    assert not (train_dt & test_dt)