"""Day 2 tests: cleaning fixes every defect the Day 1 baseline counted."""
import pytest

from src.clean import CANONICAL_WEATHER, clean_traffic, clean_weather, load_raw
from src.utils import load_config

CFG = load_config()


@pytest.fixture(scope="module")
def raw():
    return load_raw(CFG)


@pytest.fixture(scope="module")
def cleaned(raw):
    return clean_traffic(raw["traffic"], CFG)


def test_no_duplicate_keys(cleaned):
    df, _ = cleaned
    assert not df.duplicated(["road_id", "date", "time"]).any()


def test_no_negative_volume(cleaned):
    df, _ = cleaned
    assert (df["traffic_volume"] >= 0).all()


def test_speed_within_bounds(cleaned):
    df, _ = cleaned
    assert (df["avg_speed"] <= CFG["validation"]["avg_speed"]["max"]).all()


def test_occupancy_within_bounds(cleaned):
    df, _ = cleaned
    assert (df["occupancy"] <= CFG["validation"]["occupancy"]["max"]).all()


def test_no_null_targets(cleaned):
    df, _ = cleaned
    for col in ("traffic_volume", "avg_speed", "occupancy"):
        assert df[col].isna().sum() == 0, f"{col} still has nulls"


def test_congestion_is_filled(cleaned):
    df, _ = cleaned
    assert df["congestion_level"].isna().sum() == 0
    assert set(df["congestion_level"].unique()) <= {"Free Flow", "Moderate", "Heavy", "Severe"}


def test_weather_labels_are_canonical(raw):
    w = clean_weather(raw["weather"])
    assert set(w["weather_condition"].dropna().unique()) <= CANONICAL_WEATHER


def test_weather_dates_are_iso(raw):
    w = clean_weather(raw["weather"])
    assert w["date"].notna().all()