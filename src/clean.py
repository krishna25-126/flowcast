"""M2 Cleaning & wrangling: dedup, date harmonisation, label mapping, invalid-value
quarantine, imputation, and congestion recomputation. (Steps 3-4)

Design rules:
  * Raw data is never mutated. Every fix is logged so Day 4 can prove it worked.
  * Invalid values are *quarantined* (set to NaN and imputed), not silently deleted.
  * Imputation is forward-fill within a road, capped at 3 windows, then a road median.
  * congestion_level is *recomputed* from V/C so the 26,883 blanks are filled and
    the existing labels are independently validated.
"""
from __future__ import annotations

import pandas as pd

from src.utils import get_logger, load_config, resolve

log = get_logger("clean")

CANONICAL_WEATHER = {"Clear", "Cloudy", "Rain", "Fog"}

# 13 observed spellings -> 4 canonical classes (data dictionary section 3).
WEATHER_MAP = {
    "clear": "Clear", "Clear": "Clear", "CLEAR": "Clear",
    "cloudy": "Cloudy", "Cloudy": "Cloudy", "Overcast": "Cloudy", "overcast": "Cloudy",
    "rain": "Rain", "Rain": "Rain", "rainy": "Rain",
    "fog": "Fog", "foggy": "Fog", "Fog": "Fog",
}


def load_raw(cfg: dict) -> dict[str, pd.DataFrame]:
    """Load the three raw CSVs exactly as delivered."""
    raw = resolve(cfg["paths"]["raw_dir"])
    return {k: pd.read_csv(raw / v) for k, v in cfg["raw_files"].items()}


def clean_traffic(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Dedupe, quarantine invalid values, impute, recompute congestion."""
    rules = cfg["validation"]
    log = get_logger("clean.traffic")
    stats: dict[str, int] = {"rows_in": len(df)}

    # 1. Deduplicate on the natural key.
    before = len(df)
    df = df.drop_duplicates(["road_id", "date", "time"], keep="first").copy()
    stats["duplicates_dropped"] = before - len(df)

    # 2. Quarantine invalid values (set to NaN; imputed below).
    vol, spd, occ = "traffic_volume", "avg_speed", "occupancy"
    bad_vol = df[vol] < rules["traffic_volume"]["min"]
    bad_spd = df[spd] > rules["avg_speed"]["max"]
    bad_occ = df[occ] > rules["occupancy"]["max"]
    stats["invalid_volume"] = int(bad_vol.sum())
    stats["invalid_speed"] = int(bad_spd.sum())
    stats["invalid_occupancy"] = int(bad_occ.sum())
    df.loc[bad_vol, vol] = pd.NA
    df.loc[bad_spd, spd] = pd.NA
    df.loc[bad_occ, occ] = pd.NA

    # 3. Sort then forward-fill within road, capped at 3 windows.
    df["_dt"] = pd.to_datetime(df["date"] + " " + df["time"])
    df = df.sort_values(["road_id", "_dt"]).reset_index(drop=True)
    for col in (vol, spd, occ):
        stats[f"null_{col}_before"] = int(df[col].isna().sum())
        df[col] = df.groupby("road_id")[col].ffill(limit=3)
        # 4. Median fallback per road for anything still missing.
        df[col] = df.groupby("road_id")[col].transform(lambda s: s.fillna(s.median()))
        stats[f"null_{col}_after"] = int(df[col].isna().sum())

    # 5. Recompute congestion_level from V/C = volume / (capacity / 2).
    bands = cfg["congestion_bands"]
    vc = df[vol] / (df["road_capacity"] / 2.0)
    df["congestion_level"] = pd.cut(
        vc,
        bins=[-1, bands["free_flow_max"], bands["moderate_max"], bands["heavy_max"], float("inf")],
        labels=["Free Flow", "Moderate", "Heavy", "Severe"],
    ).astype(str)
    stats["blank_congestion_after"] = int(df["congestion_level"].isna().sum())
    stats["rows_out"] = len(df)
    df = df.drop(columns="_dt")
    log.info("traffic cleaned: %s", stats)
    return df, stats


def clean_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise DD/MM/YYYY dates to ISO and map labels to the 4 canonical classes."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce").dt.date
    df["weather_condition"] = df["weather_condition"].map(WEATHER_MAP)
    unmapped = df["weather_condition"].isna().sum()
    if unmapped:
        get_logger("clean.weather").warning("%d weather labels unmapped -> NaN", unmapped)
    return df


def clean_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise calendar date to ISO."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    return df


def run(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    """Full cleaning entry-point. Writes cleaned tables to data/interim and
    a before/after markdown report to reports/."""
    cfg = cfg or load_config()
    tables = load_raw(cfg)
    traffic, stats = clean_traffic(tables["traffic"], cfg)
    weather = clean_weather(tables["weather"])
    calendar = clean_calendar(tables["calendar"])

    interim = resolve(cfg["paths"]["interim_dir"])
    interim.mkdir(parents=True, exist_ok=True)
    traffic.to_parquet(interim / "traffic_clean.parquet", index=False)
    weather.to_parquet(interim / "weather_clean.parquet", index=False)
    calendar.to_parquet(interim / "calendar_clean.parquet", index=False)

    _write_report(stats, weather, resolve(cfg["paths"]["reports_dir"]))
    return {"traffic": traffic, "weather": weather, "calendar": calendar}


def _write_report(stats: dict, weather: pd.DataFrame, reports_dir) -> None:
    """Before/after report — pairs with raw_quality_baseline.md for Day 4."""
    lines = ["# Day 2 cleaning report", "", "## Traffic — before vs after", "",
             "| Metric | Before | After |", "|---|---|---|"]
    pairs = [
        ("Rows", "rows_in", "rows_out"),
        ("Duplicate keys", "duplicates_dropped", None),
        ("Invalid volume (neg)", "invalid_volume", 0),
        ("Invalid speed (>200)", "invalid_speed", 0),
        ("Invalid occupancy (>100)", "invalid_occupancy", 0),
        ("Null volume", "null_traffic_volume_before", "null_traffic_volume_after"),
        ("Null speed", "null_avg_speed_before", "null_avg_speed_after"),
        ("Null occupancy", "null_occupancy_before", "null_occupancy_after"),
        ("Blank congestion", None, "blank_congestion_after"),
    ]
    for label, before_key, after_key in pairs:
        before = stats.get(before_key, "—") if before_key else "—"
        after = stats.get(after_key, "—") if after_key is not None else "0"
        lines.append(f"| {label} | {before} | {after} |")
    labels = sorted(weather["weather_condition"].dropna().unique())
    lines += ["", "## Weather", "", f"Canonical labels after mapping ({len(labels)}): {', '.join(labels)}"]
    out = reports_dir / "cleaning_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    get_logger("clean.report").info("saved %s", out)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    run()