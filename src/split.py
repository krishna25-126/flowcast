"""M5a Time-based split: chronological train/val/test, never random.

The data is a time series; a random split would let the model see future
windows during training. We split per-road by *time order* using the
fractions in config.yaml (split.train_frac / val_frac / test_frac).

Row counts per road are roughly equal (151 days x 48 windows), so a global
cutoff date works. We compute the cutoffs from the sorted unique timestamps,
not from row indices, so the split is robust to a missing sensor window.
"""
from __future__ import annotations

import pandas as pd

from src.utils import get_logger, load_config, resolve

log = get_logger("split")


def load_features(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(resolve(cfg["paths"]["processed_dir"]) / "merged.parquet")


def chronological_split(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Split by timestamp cutoff, not row index. Returns {'train','val','test'}."""
    fractions = cfg["split"]
    assert abs(sum(fractions.values()) - 1.0) < 1e-6, "split fractions must sum to 1"

    dt = pd.to_datetime(df["dt"])
    uniq = pd.Series(sorted(dt.unique()))
    n = len(uniq)
    i_train = int(n * fractions["train_frac"])
    i_val = int(n * (fractions["train_frac"] + fractions["val_frac"]))
    train_end = uniq.iloc[i_train - 1]
    val_end = uniq.iloc[i_val - 1]

    train = df[dt <= train_end].copy()
    val = df[(dt > train_end) & (dt <= val_end)].copy()
    test = df[dt > val_end].copy()

    log.info("train=%d val=%d test=%d (cutoffs: train<=%s, val<=%s)",
             len(train), len(val), len(test), train_end, val_end)
    return {"train": train, "val": val, "test": test}


def leakage_audit(splits: dict[str, pd.DataFrame]) -> dict:
    """Assert no time overlap between splits. Returns a small dict of max/min timestamps."""
    t = {k: pd.to_datetime(v["dt"]) for k, v in splits.items()}
    out = {
        "train_max": str(t["train"].max()),
        "val_min": str(t["val"].min()),
        "val_max": str(t["val"].max()),
        "test_min": str(t["test"].min()),
    }
    assert t["train"].max() < t["val"].min(), "train overlaps val"
    assert t["val"].max() < t["test"].min(), "val overlaps test"
    log.info("leakage audit passed: %s", out)
    return out


def run(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    df = load_features(cfg)
    splits = chronological_split(df, cfg)
    leakage_audit(splits)

    out_dir = resolve(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_parquet(out_dir / f"split_{name}.parquet", index=False)
        log.info("saved %s  rows=%d cols=%d", out_dir / f"split_{name}.parquet",
                 len(part), part.shape[1])
    return splits


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    s = run()
    print("\nSplit summary:")
    for name, part in s.items():
        print(f"  {name:5s} {len(part):>7,} rows  {part['dt'].min()}  ->  {part['dt'].max()}")