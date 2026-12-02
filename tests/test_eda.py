"""Day 4 tests: EDA runs and produces the expected artefacts."""
from pathlib import Path

import pandas as pd
import pytest

from src.eda import run
from src.utils import load_config, resolve

CFG = load_config()

EXPECTED_FIGS = [
    "fig1_missingness.png",
    "fig2_volume_distribution.png",
    "fig3_hourly_profile.png",
    "fig4_weekday_profile.png",
    "fig5_weather_volume.png",
    "fig6_congestion_mix.png",
    "fig7_correlation.png",
    "fig8_accident_rate.png",
]


@pytest.fixture(scope="module")
def df():
    return run(CFG)


def test_eda_returns_dataframe(df):
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 100_000


def test_all_figures_exist():
    fig_dir = resolve(CFG["paths"]["reports_dir"]) / "figures"
    for name in EXPECTED_FIGS:
        p: Path = fig_dir / name
        assert p.exists(), f"missing figure {name}"
        assert p.stat().st_size > 1000, f"{name} looks empty (<1 KB)"


def test_report_exists():
    report = resolve(CFG["paths"]["reports_dir"]) / "data_quality_report.md"
    assert report.exists()
    text = report.read_text(encoding="utf-8")
    assert "Data-Quality" in text
    assert "rows" in text and "cols" in text


def test_no_infinite_values_in_input(df):
    numeric = df.select_dtypes("number")
    assert not (numeric.isin([float("inf"), float("-inf")])).any().any()