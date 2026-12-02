
"""M1 Ingestion: load the three raw tables and measure their defects before any cleaning.

Raw data is read-only. Nothing is fixed here; Day 2 (clean.py) repairs what this module counts.
"""
import logging
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("ingest")


def _config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_raw(cfg: dict | None = None) -> dict:
    """Load traffic, weather and calendar CSVs exactly as delivered."""
    cfg = cfg or _config()
    raw_dir = ROOT / cfg["paths"]["raw_dir"]
    tables = {name: pd.read_csv(raw_dir / fname) for name, fname in cfg["raw_files"].items()}
    for name, df in tables.items():
        log.info("loaded %-8s %d rows x %d cols", name, len(df), df.shape[1])
    return tables


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, missing count, missing percent, unique values."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "unique": df.nunique(),
    })


def quality_snapshot(traffic: pd.DataFrame, cfg: dict | None = None) -> dict:
    """Count every defect listed in the data dictionary, using ranges from config.yaml."""
    cfg = cfg or _config()
    rules, d = cfg["validation"], cfg["data"]
    days = (pd.Timestamp(d["date_end"]) - pd.Timestamp(d["date_start"])).days + 1
    expected = d["n_segments"] * days * (24 * 60 // d["window_minutes"])
    unique_keys = len(traffic.drop_duplicates(["road_id", "date", "time"]))
    vol, spd, occ = traffic["traffic_volume"], traffic["avg_speed"], traffic["occupancy"]
    return {
        "rows": len(traffic),
        "roads": traffic["road_id"].nunique(),
        "duplicate_keys": len(traffic) - unique_keys,
        "missing_windows": expected - unique_keys,
        "negative_volume": int((vol < rules["traffic_volume"]["min"]).sum()),
        "speed_over_max": int((spd > rules["avg_speed"]["max"]).sum()),
        "occupancy_over_max": int((occ > rules["occupancy"]["max"]).sum()),
        "null_volume": int(vol.isna().sum()),
        "null_speed": int(spd.isna().sum()),
        "null_occupancy": int(occ.isna().sum()),
        "blank_congestion": int(traffic["congestion_level"].isna().sum()),
    }


def write_baseline(tables: dict, snap: dict, out: Path) -> None:
    """Save the 'before cleaning' numbers to a markdown file for the final report."""
    w = tables["weather"]["weather_condition"].dropna().unique()
    lines = ["# Raw data quality baseline (before cleaning)", "", "| Check | Count |", "|---|---|"]
    lines += [f"| {k} | {v:,} |" for k, v in snap.items()]
    lines += ["", f"Weather labels found ({len(w)}): {', '.join(repr(x) for x in sorted(w))}",
              f"Weather date format sample: {tables['weather']['date'].iloc[0]} (DD/MM/YYYY)",
              f"Traffic date format sample: {tables['traffic']['date'].iloc[0]} (YYYY-MM-DD)"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = _config()
    t = load_raw(cfg)
    print("\nTRAFFIC PROFILE\n", profile(t["traffic"]))
    snap = quality_snapshot(t["traffic"], cfg)
    print("\nQUALITY SNAPSHOT")
    for k, v in snap.items():
        print(f"  {k:20s} {v:,}")
    out = ROOT / cfg["paths"]["reports_dir"] / "raw_quality_baseline.md"
    write_baseline(t, snap, out)
    print(f"\nSaved baseline -> {out.relative_to(ROOT)}")