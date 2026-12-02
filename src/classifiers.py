"""M7 Classifiers: congestion (4-class) and accident risk (binary).

Same feature set as Day 6, same chronological split. Metrics chosen per the
data-quality report (Day 4):
  * congestion: macro-F1 (4 balanced-ish classes)
  * accident:   ROC-AUC (heavily imbalanced; accuracy would be misleading)
Class weights are set to 'balanced' so imbalanced classes are not ignored.
Scalers fit on train only.

Label-encoding note: XGBoost's XGBClassifier requires integer classes 0..n-1,
while LogReg and RandomForest accept strings. We encode once with LabelEncoder
and decode predictions back to strings so the leaderboard stays human-readable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from src.utils import get_logger, load_config, resolve

log = get_logger("classifiers")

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
CONGESTION_TARGET = "target_congestion_level"
ACCIDENT_TARGET = "target_accident_count"
CONGESTION_CLASSES = ["Free Flow", "Moderate", "Heavy", "Severe"]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_xy(cfg: dict, split: str, target: str):
    """Load a split and return X, y. Drops rows with missing target or features."""
    path = resolve(cfg["paths"]["processed_dir"]) / f"split_{split}.parquet"
    df = pd.read_parquet(path)
    keep = [c for c in FEATURES + [target] if c in df.columns]
    df = df[keep].dropna().reset_index(drop=True)
    X = df[FEATURES].to_numpy(dtype=float)
    y = df[target]
    return X, y, df


# --------------------------------------------------------------------------- #
# Congestion (4-class)
# --------------------------------------------------------------------------- #
def congestion_models(X_tr, y_tr, X_te):
    """Return {model_name: string predictions} for congestion classification.

    XGBoost requires integer classes, so we LabelEncode y_tr for XGBoost and
    decode predictions back. LogReg / RF accept strings directly, but we keep
    the encoder for uniform decoding of predictions back to strings.
    """
    scaler = StandardScaler().fit(X_tr)
    le = LabelEncoder().fit(y_tr)
    y_tr_int = le.transform(y_tr)
    results: dict[str, np.ndarray] = {}

    # --- Logistic Regression (accepts strings) ---
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    lr.fit(scaler.transform(X_tr), y_tr)
    results["LogReg (balanced)"] = lr.predict(scaler.transform(X_te))

    # --- RandomForest (accepts strings) ---
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced",
        n_jobs=-1, random_state=42,
    )
    rf.fit(X_tr, y_tr)
    results["RandomForest"] = rf.predict(X_te)

    # --- XGBoost (requires integer classes) ---
    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        random_state=42, n_jobs=-1, verbosity=0,
    )
    xgb.fit(X_tr, y_tr_int)
    results["XGBoost"] = le.inverse_transform(xgb.predict(X_te))

    return results


def congestion_leaderboard(y_te, predictions: dict) -> pd.DataFrame:
    """macro-F1 per model, sorted descending. Also includes accuracy for context."""
    rows = []
    for name, pred in predictions.items():
        rows.append({
            "model": name,
            "macro_f1": f1_score(y_te, pred, average="macro", zero_division=0),
            "accuracy": float((np.asarray(pred) == np.asarray(y_te)).mean()),
        })
    return pd.DataFrame(rows).set_index("model").sort_values("macro_f1", ascending=False)


# --------------------------------------------------------------------------- #
# Accident risk (binary)
# --------------------------------------------------------------------------- #
def accident_models(X_tr, y_tr, X_te):
    """Return {model_name: probability_of_accident} for ROC-AUC."""
    y_tr_bin = (y_tr > 0).astype(int).to_numpy()
    scaler = StandardScaler().fit(X_tr)
    results: dict[str, np.ndarray] = {}

    # --- Logistic Regression ---
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    lr.fit(scaler.transform(X_tr), y_tr_bin)
    results["LogReg (balanced)"] = lr.predict_proba(scaler.transform(X_te))[:, 1]

    # --- RandomForest ---
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced",
        n_jobs=-1, random_state=42,
    )
    rf.fit(X_tr, y_tr_bin)
    results["RandomForest"] = rf.predict_proba(X_te)[:, 1]

    # --- XGBoost with imbalance weighting ---
    pos = int((y_tr_bin == 1).sum())
    neg = int((y_tr_bin == 0).sum())
    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        scale_pos_weight=neg / max(1, pos),
        random_state=42, n_jobs=-1, verbosity=0,
    )
    xgb.fit(X_tr, y_tr_bin)
    results["XGBoost"] = xgb.predict_proba(X_te)[:, 1]

    return results


def accident_leaderboard(y_te_counts, proba: dict) -> pd.DataFrame:
    """ROC-AUC per model on the binarised target."""
    y_te_bin = (y_te_counts > 0).astype(int).to_numpy()
    rows = []
    for name, p in proba.items():
        try:
            auc = float(roc_auc_score(y_te_bin, p))
        except ValueError:
            auc = float("nan")
        rows.append({"model": name, "roc_auc": auc})
    return pd.DataFrame(rows).set_index("model").sort_values("roc_auc", ascending=False)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    result: dict = {}

    # --- Congestion -------------------------------------------------------
    X_tr, y_tr, _ = load_xy(cfg, "train", CONGESTION_TARGET)
    X_te, y_te, _ = load_xy(cfg, "test", CONGESTION_TARGET)
    log.info("congestion: train=%s test=%s classes=%s",
             X_tr.shape, X_te.shape, sorted(pd.unique(y_tr)))
    cong_preds = congestion_models(X_tr, y_tr, X_te)
    cong_board = congestion_leaderboard(y_te, cong_preds)
    result["congestion_board"] = cong_board

    best_cong = cong_board.index[0]
    best_cong_f1 = float(cong_board.iloc[0]["macro_f1"])
    result["best_congestion_model"] = best_cong
    result["best_congestion_macro_f1"] = best_cong_f1
    result["congestion_target_met"] = best_cong_f1 >= 0.80
    log.info("congestion: best=%s macro_f1=%.3f (target 0.80 -> %s)",
             best_cong, best_cong_f1,
             "MET" if result["congestion_target_met"] else "MISSED")

    # --- Accident --------------------------------------------------------
    X_tr_a, y_tr_a, _ = load_xy(cfg, "train", ACCIDENT_TARGET)
    X_te_a, y_te_a, _ = load_xy(cfg, "test", ACCIDENT_TARGET)
    log.info("accident: train=%s test=%s pos_rate_train=%.4f",
             X_tr_a.shape, X_te_a.shape, float((y_tr_a > 0).mean()))
    acc_proba = accident_models(X_tr_a, y_tr_a, X_te_a)
    acc_board = accident_leaderboard(y_te_a, acc_proba)
    result["accident_board"] = acc_board

    best_acc = acc_board.index[0]
    best_acc_auc = float(acc_board.iloc[0]["roc_auc"])
    result["best_accident_model"] = best_acc
    result["best_accident_roc_auc"] = best_acc_auc
    result["accident_target_met"] = best_acc_auc >= 0.75
    log.info("accident: best=%s roc_auc=%.3f (target 0.75 -> %s)",
             best_acc, best_acc_auc,
             "MET" if result["accident_target_met"] else "MISSED")

    _write_report(result, resolve(cfg["paths"]["reports_dir"]))
    return result


def _write_report(result: dict, reports_dir) -> None:
    cong = result["congestion_board"]
    acc = result["accident_board"]
    lines = [
        "# Day 7 — Classifier leaderboard (test split)",
        "",
        "## Congestion (4-class) — target: macro-F1 ≥ 0.80",
        "",
        "| Model | Macro-F1 | Accuracy |",
        "|---|---|---|",
    ]
    for name, r in cong.iterrows():
        lines.append(f"| {name} | {r['macro_f1']:.3f} | {r['accuracy']:.3f} |")
    lines += [
        "",
        f"Best: **{result['best_congestion_model']}** (macro-F1 = "
        f"{result['best_congestion_macro_f1']:.3f}) — "
        f"target **{'MET' if result['congestion_target_met'] else 'MISSED'}**.",
        "",
        "## Accident risk (binary) — target: ROC-AUC ≥ 0.75",
        "",
        "| Model | ROC-AUC |",
        "|---|---|",
    ]
    for name, r in acc.iterrows():
        lines.append(f"| {name} | {r['roc_auc']:.3f} |")
    lines += [
        "",
        f"Best: **{result['best_accident_model']}** (ROC-AUC = "
        f"{result['best_accident_roc_auc']:.3f}) — "
        f"target **{'MET' if result['accident_target_met'] else 'MISSED'}**.",
        "",
        "## Interpretation",
        "",
        "*Congestion* is a 4-class problem. macro-F1 averages per-class F1 and "
        "penalises ignoring any one class. Class weights are 'balanced' to "
        "counter the imbalance Day 4 flagged. XGBoost requires integer-encoded "
        "labels — `LabelEncoder` is fit on the train split and predictions are "
        "decoded back to strings so the leaderboard stays readable.",
        "",
        "*Accident risk* is heavily imbalanced (the positive rate is printed in "
        "the run log). ROC-AUC is used instead of accuracy for exactly the "
        "reason the stock report gives on page 5: accuracy on an imbalanced "
        "target is misleadingly high by always predicting the majority class. "
        "The `scale_pos_weight` parameter on XGBoost encodes the imbalance ratio "
        "into the loss function.",
    ]
    out = reports_dir / "classifier_leaderboard.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("saved %s", out)


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    r = run()
    print("\nCongestion leaderboard (sorted by macro-F1):")
    print(r["congestion_board"].round(3).to_string())
    print("\nAccident-risk leaderboard (sorted by ROC-AUC):")
    print(r["accident_board"].round(3).to_string())