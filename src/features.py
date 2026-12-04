"""M3 Feature engineering: merge cleaned tables and build leakage-safe features.

Every feature at time t uses only data available at or before t:
  * lag_k   = value at t-k windows (k >= 1)
  * rolling = closed-left windows ending at t-1 (never include t itself)
  * time encodings are deterministic calendar facts of t
This mirrors the stock report's 200-day-MA leakage rule.

Targets are the ONE deliberate forward-look: target_<col>[t] = <col>[t+1],
created in add_targets(). Keeping that in one function makes the single
forward-look trivially auditable.

Schema note: the weather table's foreign key is `station_id` and its rainfall
column is `rainfall`. The traffic table references it as `weather_station_id`.
We rename on the weather side BEFORE the join so one canonical name flows
through the whole pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import get_logger, load_config, resolve

log = get_logger("features")

TARGETS = ["traffic_volume", "congestion_level", "accident_count"]


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
def load_interim(cfg: dict) -> dict[str, pd.DataFrame]:
    """Load the three cleaned parquet tables written by Day 2."""
    interim = resolve(cfg["paths"]["interim_dir"])
    return {
        "traffic": pd.read_parquet(interim / "traffic_clean.parquet"),
        "weather": pd.read_parquet(interim / "weather_clean.parquet"),
        "calendar": pd.read_parquet(interim / "calendar_clean.parquet"),
    }


# --------------------------------------------------------------------------- #
# Merge
# --------------------------------------------------------------------------- #
def merge(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join traffic (road x 30-min) with hourly weather and daily calendar."""
    t = tables["traffic"].copy()
    t["date"] = pd.to_datetime(t["date"]).dt.date
    t["dt"] = pd.to_datetime(t["date"].astype(str) + " " + t["time"])

    # --- Weather: hourly, per station. Rename keys BEFORE joining. ----------
    w = tables["weather"].copy()
    w["dt"] = pd.to_datetime(w["date"].astype(str)) + pd.to_timedelta(
        w["time"].astype(str).str.slice(0, 2).astype(int), unit="h"
    )
    w = w.rename(columns={"station_id": "weather_station_id", "rainfall": "precipitation"})
    w = w[["weather_station_id", "dt", "weather_condition",
           "temperature", "visibility", "precipitation"]]
    t = t.merge(w, on=["weather_station_id", "dt"], how="left", suffixes=("", "_weather"))

    # --- Calendar: daily. ---------------------------------------------------
    c = tables["calendar"].copy()
    c["date"] = pd.to_datetime(c["date"]).dt.date
    cal_cols = [col for col in c.columns if col != "date"]
    t = t.merge(c[["date", *cal_cols]], on="date", how="left")

    log.info("merged shape=%s", t.shape)
    return t.sort_values(["road_id", "dt"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Feature builders
# --------------------------------------------------------------------------- #
def add_time_encodings(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic calendar facts — no look-ahead."""
    df = df.copy()
    df["hour"] = df["dt"].dt.hour
    df["minute"] = df["dt"].dt.minute
    df["dow"] = df["dt"].dt.day_of_week          # 0 = Monday (pandas 2.x name)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_rush_am"] = df["hour"].between(7, 9).astype(int)
    df["is_rush_pm"] = df["hour"].between(17, 19).astype(int)
    return df


def add_weather_flags(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot the 4 canonical weather classes + an adverse-weather flag."""
    df = df.copy()
    for label in ("Clear", "Cloudy", "Rain", "Fog"):
        df[f"wx_{label.lower()}"] = (df["weather_condition"] == label).astype(int)
    df["wx_adverse"] = ((df["wx_rain"] + df["wx_fog"]) > 0).astype(int)
    return df


def add_lag_features(df: pd.DataFrame, cols: list[str], lags: list[int]) -> pd.DataFrame:
    """Per-road lags. shift(k) guarantees no peeking at t."""
    df = df.copy()
    for col in cols:
        for k in lags:
            df[f"{col}_lag{k}"] = df.groupby("road_id")[col].shift(k)
    return df


def add_rolling_features(df: pd.DataFrame, cols: list[str], windows: list[int]) -> pd.DataFrame:
    """Per-road rolling stats over *past* windows only (closed='left')."""
    df = df.copy()
    for col in cols:
        for w in windows:
            grp = df.groupby("road_id")[col]
            df[f"{col}_roll{w}_mean"] = grp.transform(
                lambda s: s.rolling(w, closed="left", min_periods=max(2, w // 2)).mean()
            )
            df[f"{col}_roll{w}_std"] = grp.transform(
                lambda s: s.rolling(w, closed="left", min_periods=max(2, w // 2)).std()
            )
    return df


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Create next-window targets: target_<col>[t] = <col>[t+1] per road.

    This is the ONE place where we deliberately look forward — the target is
    what the model is predicting. Every *feature* remains past-only.
    """
    df = df.copy()
    for tgt in TARGETS:
        df[f"target_{tgt}"] = df.groupby("road_id")[tgt].shift(-1)
    return df


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def build_features(cfg: dict | None = None) -> pd.DataFrame:
    """End-to-end: load interim -> merge -> features -> save processed."""
    cfg = cfg or load_config()
    tables = load_interim(cfg)
    df = merge(tables)
    df = add_time_encodings(df)
    df = add_weather_flags(df)
    df = add_lag_features(df, ["traffic_volume", "avg_speed"], lags=[1, 2, 4, 48])
    df = add_rolling_features(df, ["traffic_volume"], windows=[2, 4, 48])
    df = add_targets(df)
    df = df.replace([np.inf, -np.inf], np.nan)

    out = resolve(cfg["paths"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "merged.parquet", index=False)
    log.info("saved %s  rows=%d cols=%d", out / "merged.parquet", len(df), df.shape[1])
    return df


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    df = build_features()
    print("\nShape:", df.shape)
    new_cols = [c for c in df.columns if any(
        k in c for k in ("lag", "roll", "wx_", "is_", "hour", "dow", "target_"))]
    print(f"\nNew engineered columns ({len(new_cols)}):", new_cols)
    print("\nMissing fraction (top 8):")
    print(df.isna().mean().sort_values(ascending=False).head(8).round(3))