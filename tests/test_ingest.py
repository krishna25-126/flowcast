"""Day 1 tests: raw files load and match the data dictionary."""
import pytest

from src.ingest import load_raw, quality_snapshot


@pytest.fixture(scope="module")
def tables():
    return load_raw()


def test_three_tables_loaded(tables):
    assert set(tables) == {"traffic", "weather", "calendar"}


def test_traffic_has_25_roads(tables):
    assert tables["traffic"]["road_id"].nunique() == 25


def test_traffic_columns_match_dictionary(tables):
    expected = {"road_id", "road_name", "latitude", "longitude", "weather_station_id", "date", "time",
                "traffic_volume", "vehicle_count", "vehicle_type_dist", "avg_speed", "occupancy",
                "congestion_level", "travel_time", "accident_count", "signal_timing", "road_capacity"}
    assert expected <= set(tables["traffic"].columns)


def test_calendar_covers_151_days(tables):
    assert len(tables["calendar"]) == 151


def test_known_defects_are_present(tables):
    q = quality_snapshot(tables["traffic"])
    assert q["duplicate_keys"] > 0 and q["blank_congestion"] > 0 and q["missing_windows"] > 0
    assert q["negative_volume"] > 0 and q["speed_over_max"] > 0 and q["occupancy_over_max"] > 0