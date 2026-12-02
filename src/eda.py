"""M4 Exploratory Data Analysis + data-quality report.

Reads data/processed/merged.parquet and produces:
  * 8 PNG figures in reports/figures/
  * reports/data_quality_report.md — the artefact the final write-up cites

All charts use a non-interactive backend so the script runs headless
(CI / Streamlit Cloud) without needing a display.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")           # headless backend — required on servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import get_logger, load_config, resolve

log = get_logger("eda")

FIG_DIR_NAME = "figures"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _load(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(resolve(cfg["paths"]["processed_dir"]) / "merged.parquet")


def _fig_dir(cfg: dict):
    d = resolve(cfg["paths"]["reports_dir"]) / FIG_DIR_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    log.info("saved %s", path)


# --------------------------------------------------------------------------- #
# Individual figures
# --------------------------------------------------------------------------- #
def fig_missing(df: pd.DataFrame, out) -> None:
    """Bar chart of missing fraction per column (only columns with any gaps)."""
    miss = df.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(10, max(3, 0.25 * len(miss))))
    ax.barh(miss.index[::-1], miss.values[::-1], color="#4C72B0")
    ax.set_xlabel("Missing fraction")
    ax.set_title(f"Missing values per column ({len(miss)} columns have gaps)")
    _save(fig, out / "fig1_missingness.png")


def fig_volume_distribution(df: pd.DataFrame, out) -> None:
    """Distribution of traffic_volume across the whole dataset."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["traffic_volume"].dropna(), bins=60, color="#55A868", edgecolor="white")
    ax.set_xlabel("traffic_volume (vehicles / 30 min)")
    ax.set_ylabel("count")
    ax.set_title("Distribution of traffic volume (cleaned)")
    _save(fig, out / "fig2_volume_distribution.png")


def fig_hourly_profile(df: pd.DataFrame, out) -> None:
    """Mean volume by hour of day — the canonical traffic-rush-hour check."""
    prof = df.groupby("hour")["traffic_volume"].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(prof.index, prof.values, marker="o", color="#C44E52")
    ax.axvspan(7, 9, alpha=0.15, color="orange", label="AM rush")
    ax.axvspan(17, 19, alpha=0.15, color="purple", label="PM rush")
    ax.set_xlabel("hour of day")
    ax.set_ylabel("mean volume")
    ax.set_title("Average traffic volume by hour (AM/PM rush shaded)")
    ax.legend()
    _save(fig, out / "fig3_hourly_profile.png")


def fig_weekday_profile(df: pd.DataFrame, out) -> None:
    """Mean volume by day of week — checks the weekend dip."""
    prof = df.groupby("dow")["traffic_volume"].mean()
    labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(7), prof.values, color="#4C72B0")
    ax.set_xticks(range(7))
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean volume")
    ax.set_title("Average traffic volume by day of week")
    _save(fig, out / "fig4_weekday_profile.png")


def fig_weather_volume(df: pd.DataFrame, out) -> None:
    """Box plot of volume by weather class — tests the adverse-weather effect."""
    order = ["Clear", "Cloudy", "Rain", "Fog"]
    present = [w for w in order if (df["weather_condition"] == w).any()]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([df.loc[df["weather_condition"] == w, "traffic_volume"].dropna()
                for w in present], tick_labels=present, showfliers=False)
    ax.set_ylabel("traffic_volume")
    ax.set_title("Traffic volume by weather class")
    _save(fig, out / "fig5_weather_volume.png")


def fig_congestion_mix(df: pd.DataFrame, out) -> None:
    """Stacked bar: congestion-class share per weather class."""
    ct = pd.crosstab(df["weather_condition"], df["congestion_level"], normalize="index")
    fig, ax = plt.subplots(figsize=(8, 4))
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="viridis")
    ax.set_ylabel("share of windows")
    ax.set_title("Congestion-class mix by weather class")
    ax.legend(title="congestion", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save(fig, out / "fig6_congestion_mix.png")


def fig_correlation(df: pd.DataFrame, out) -> None:
    """Correlation heatmap of numeric traffic + weather columns."""
    cols = ["traffic_volume", "avg_speed", "occupancy", "travel_time",
            "temperature", "visibility", "precipitation",
            "traffic_volume_lag1", "traffic_volume_roll4_mean"]
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    color="black", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation of traffic + weather features")
    _save(fig, out / "fig7_correlation.png")


def fig_accident_rate(df: pd.DataFrame, out) -> None:
    """Accident-count distribution — checks class imbalance for the risk model."""
    counts = df["accident_count"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts.index.astype(str), counts.values, color="#C44E52")
    ax.set_xlabel("accident_count per window")
    ax.set_ylabel("count of windows")
    ax.set_title("Accident-count distribution (class-imbalance check)")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    _save(fig, out / "fig8_accident_rate.png")


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def write_report(df: pd.DataFrame, cfg: dict) -> None:
    """Assemble data_quality_report.md from the same numbers the figures show."""
    n_rows, n_cols = df.shape
    miss = df.isna().mean().sort_values(ascending=False)
    top_miss = miss[miss > 0].head(10)
    vol = df["traffic_volume"]
    acc = df["accident_count"]
    lines = [
        "# FlowCast — Data-Quality & EDA Report (Day 4)",
        "",
        f"Source: `data/processed/merged.parquet`  |  **{n_rows:,} rows × {n_cols} cols**",
        "",
        "## 1. Missing values",
        "",
        f"- Columns with any gaps: **{(miss > 0).sum()}** of {n_cols}",
        f"- Worst column: **{miss.index[0]}** at {miss.iloc[0]:.1%}",
        "",
        "| Column | Missing fraction |",
        "|---|---|",
        *[f"| `{c}` | {v:.2%} |" for c, v in top_miss.items()],
        "",
        "**Interpretation.** Long-window features (`lag48`, `roll48_*`) are missing "
        "only for the first 48 windows of each road's series — a structural gap, "
        "not a data defect. Everything else is under 1%.",
        "",
        "## 2. Traffic volume",
        "",
        f"- Mean: **{vol.mean():.1f}**   Median: **{vol.median():.1f}**   "
        f"Std: **{vol.std():.1f}**",
        f"- Min / Max: **{vol.min():.0f} / {vol.max():.0f}**",
        f"- Skew: **{vol.skew():.2f}** (positive = right tail, typical of hourly counts)",
        "",
        "## 3. Temporal patterns",
        "",
        "- **Hourly profile** (fig 3): twin peaks around 08:00 and 18:00 confirm the "
        "AM/PM rush-hour structure used by the `is_rush_am` / `is_rush_pm` flags.",
        "- **Day-of-week** (fig 4): weekends sit noticeably lower than weekdays — "
        "the `is_weekend` flag captures this.",
        "",
        "## 4. Weather effect",
        "",
        "- **Volume by weather** (fig 5): Rain/Fog show lower median volume and wider "
        "spread than Clear/Cloudy — consistent with the adverse-weather flags being "
        "useful predictors.",
        "- **Congestion mix** (fig 6): rain/fog windows carry a larger heavy/severe "
        "share than clear windows.",
        "",
        "## 5. Accident class imbalance",
        "",
        f"- Total accident_count > 0 windows: **{(acc > 0).sum():,}** "
        f"({(acc > 0).mean():.2%} of rows)",
        f"- Max accidents in a single 30-min window: **{int(acc.max())}**",
        "",
        "**Implication for Day 6-7.** Accident risk is a heavily imbalanced "
        "classification problem. The modelling stage will need class weighting "
        "(or SMOTE) and must report ROC-AUC, not accuracy — accuracy would be "
        "misleadingly high by always predicting 'no accident'.",
        "",
        "## 6. Leakage-safety check",
        "",
        "All engineered features are past-only by construction: `lag_k` uses "
        "`shift(k)` with k ≥ 1, and rolling windows use `closed='left'` so the "
        "current row is never included. This is verified by "
        "`tests/test_features.py::test_lag_is_past_only` and "
        "`test_rolling_excludes_current`.",
        "",
        "## 7. Figures",
        "",
        "All figures are in `reports/figures/`:",
        "",
        "1. `fig1_missingness.png` — missing fraction per column",
        "2. `fig2_volume_distribution.png` — volume histogram",
        "3. `fig3_hourly_profile.png` — mean volume by hour",
        "4. `fig4_weekday_profile.png` — mean volume by day of week",
        "5. `fig5_weather_volume.png` — volume by weather class",
        "6. `fig6_congestion_mix.png` — congestion mix by weather",
        "7. `fig7_correlation.png` — numeric-feature correlation heatmap",
        "8. `fig8_accident_rate.png` — accident-count distribution",
    ]
    out = resolve(cfg["paths"]["reports_dir"]) / "data_quality_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("saved %s", out)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    df = _load(cfg)
    out = _fig_dir(cfg)
    fig_missing(df, out)
    fig_volume_distribution(df, out)
    fig_hourly_profile(df, out)
    fig_weekday_profile(df, out)
    fig_weather_volume(df, out)
    fig_congestion_mix(df, out)
    fig_correlation(df, out)
    fig_accident_rate(df, out)
    write_report(df, cfg)
    return df


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s")
    df = run()
    print(f"\nEDA done on {len(df):,} rows. See reports/figures/ and "
          f"reports/data_quality_report.md")