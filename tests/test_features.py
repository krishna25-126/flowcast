"""Day 3 tests: merge correctness and leakage-safety of every feature."""
import pandas as pd
import pytest

from src.features import build_features
from src.utils import load_config

CFG = load_config()


@pytest.fixture(scope="module")
def df():
    return build_features(CFG)


def test_merged_row_count_matches_traffic(df):
    # merge must not fan out rows (weather/calendar are 1:1 on the keys used)
    interim = "data/interim/traffic_clean.parquet"
    n_traffic = len(pd.read_parquet(interim))
    assert len(df) == n_traffic


def test_all_targets_present(df):
    for col in ("traffic_volume", "congestion_level", "accident_count"):
        assert col in df.columns


def test_lag_is_past_only(df):
    """lag1 at row t must equal traffic_volume at row t-1 for the same road."""
    sample = df[df["road_id"] == df["road_id"].iloc[0]].sort_values("dt").head(60)
    expected = sample["traffic_volume"].shift(1)
    # Compare where both are non-null
    mask = expected.notna() & sample["traffic_volume_lag1"].notna()
    assert (sample.loc[mask, "traffic_volume_lag1"].values
            == expected[mask].values).all()


def test_rolling_excludes_current(df):
    """roll2_mean at t must be the mean of t-1 and t-2 (closed='left')."""
    sample = df[df["road_id"] == df["road_id"].iloc[0]].sort_values("dt").head(80)
    expected = sample["traffic_volume"].shift(1).rolling(2, min_periods=1).mean()
    mask = expected.notna() & sample["traffic_volume_roll2_mean"].notna()
    diff = (sample.loc[mask, "traffic_volume_roll2_mean"].values - expected[mask].values)
    assert (abs(diff) < 1e-6).all()


def test_weather_flags_sum_to_one(df):
    flags = ["wx_clear", "wx_cloudy", "wx_rain", "wx_fog"]
    row_sums = df[flags].sum(axis=1)
    # rows where weather merged in should sum to exactly 1
    valid = df["weather_condition"].notna()
    assert (row_sums[valid] == 1).all()


def test_time_encodings_in_range(df):
    assert df["hour"].between(0, 23).all()
    assert df["dow"].between(0, 6).all()


def test_no_infinite_values(df):
    numeric = df.select_dtypes("number")
    assert not (numeric.isin([float("inf"), float("-inf")])).any().any()