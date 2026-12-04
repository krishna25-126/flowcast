"""Day 10 tests: dashboard imports cleanly and exposes 9 views."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard" / "app.py"


def test_app_file_exists():
    assert APP.exists()


def test_app_has_nine_views():
    text = APP.read_text(encoding="utf-8")
    # Count entries in the VIEWS dict (one line each, key: value).
    import re
    m = re.search(r"VIEWS\s*=\s*\{(.*?)\}", text, re.S)
    assert m, "VIEWS dict not found"
    entries = re.findall(r'"[^"]+"\s*:', m.group(1))
    assert len(entries) == 9, f"expected 9 views, found {len(entries)}"


def test_app_has_required_sections():
    text = APP.read_text(encoding="utf-8")
    for section in [
        "Overview", "Data Quality", "EDA", "Regression",
        "Deep Learning", "Classifiers", "Live Forecast", "CSV Upload", "About",
    ]:
        assert section in text, f"missing section: {section}"


def test_app_does_not_retrain_on_import():
    """Sanity: the app must not call fit() or train at module scope."""
    text = APP.read_text(encoding="utf-8")
    # These must never appear at module top level.
    assert ".fit(" not in text
    assert "train_lstm(" not in text