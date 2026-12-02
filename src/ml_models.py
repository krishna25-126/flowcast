"""M6 Classical regression models for next-30-min traffic volume.

Same structure as stock report Section 5.1: a naive baseline plus four
learned models, one split, one feature set. Scalers fit on train ONLY
(never on val/test) to prevent leakage.

Features are shared with Day 5 (8 features) plus target_traffic_volume.
Models: naive (predict lag1), Ridge, RandomForest, XGBoost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.utils import get_logger, load_config, resolve

log = get_logger("ml_models")

FEATURES = [
    "traffic_volume_lag1",
    "avg_speed_lag1",
    "occupancy",
    "temperature",
    "is_rush_am",
    "is_rush_pm",
    "is_weekend",
    "wx_adverse",
]
TARGET = "target_traffic_volume"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _load_split(name: str, cfg: dict) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return X, y, raw DataFrame for a split name (train/val/test)."""
    path = resolve(cfg["paths"]["processed_dir"]) / f"split_{name}.parquet"
    df = pd.read_parquet(path)
    keep = [c for c in FEATURES + [TARGET] if c in df.columns]
    df = df[keep].dropna().reset_index(drop=True)
    X = df[FEATURES].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)
    return X, y, df


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAE, RMSE, and MAPE (safe against zeros)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else float("nan")
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def model_naive(X_train, y_train, X_test):
    """Naive: predict the lag1 value directly (zero coefficient learning)."""
    # lag1 is column 0 in FEATURES
    return X_test[:, 0]


def model_ridge(X_train, y_train, X_test, seed: int = 42):
    scaler = StandardScaler().fit(X_train)
    m = Ridge(alpha=1.0)
    m.fit(scaler.transform(X_train), y_train)
    return m.predict(scaler.transform(X_test))


def model_rf(X_train, y_train, X_test, seed: int = 42):
    m = RandomForestRegressor(
        n_estimators=200, max_depth=12, n_jobs=-1, random_state=seed
    )
    m.fit(X_train, y_train)
    return m.predict(X_test)


def model_xgb(X_train, y_train, X_test, seed: int = 42):
    m = XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        random_state=seed, n_jobs=-1, verbosity=0,
    )
    m.fit(X_train, y_train)
    return m.predict(X_test)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(cfg: dict | None = None) -> pd.DataFrame:
    """Fit all models on train, evaluate on test, return sorted leaderboard."""
    cfg = cfg or load_config()
    seed = cfg["project"]["seed"]

    X_tr, y_tr, _ = _load_split("train", cfg)
    X_te, y_te, _ = _load_split("test", cfg)
    log.info("train=%s test=%s", X_tr.shape, X_te.shape)

    rows = []
    for name, fn in [
        ("Naive (lag1)", model_naive),
        ("Ridge (α=1.0)", model_ridge),
        ("RandomForest (200)", model_rf),
        ("XGBoost (300)", model_xgb),
    ]:
        preds = fn(X_tr, y_tr, X_te, seed) if name != "Naive (lag1)" else fn(X_tr, y_tr, X_te)
        m = metrics(y_te, preds)
        m["model"] = name
        rows.append(m)
        log.info("%-22s MAE=%.3f RMSE=%.3f MAPE=%.2f%%", name, m["MAE"], m["RMSE"], m["MAPE"])

    board = pd.DataFrame(rows).set_index("model")[["MAE", "RMSE", "MAPE"]]
    board = board.sort_values("RMSE")
    _write_report(board, resolve(cfg["paths"]["reports_dir"]))
    return board


def _write_report(board: pd.DataFrame, reports_dir) -> None:
    """Leaderboard markdown, mirrors stock report Section 5.1."""
    lines = [
        "# Day 6 — Classical regression leaderboard (test split)",
        "",
        "| Model | MAE | RMSE | MAPE |",
        "|---|---|---|---|",
    ]
    for name, r in board.iterrows():
        lines.append(f"| {name} | {r['MAE']:.3f} | {r['RMSE']:.3f} | {r['MAPE']:.2f}% |")
    lines += [
        "",
        "**Interpretation (to fill in from your run).** The naive baseline predicts "
        "the lag-1 traffic volume; the learned models must beat it to be worth their "
        "complexity. The stock report's Section 5.1 found the classical models "
        "*barely* beat the naive baseline — the equivalent answer here is whether "
        "Ridge/RF/XGBoost beat the naive by a margin that justifies deployment.",
    ]
    out = reports_dir / "regression_leaderboard.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("saved %s", out)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    board = run()
    print("\nLeaderboard (sorted by RMSE):")
    print(board.round(3).to_string())