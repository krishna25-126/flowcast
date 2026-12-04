"""FlowCast dashboard — 9 views.

Run locally:
    streamlit run dashboard/app.py
Reads pre-computed artefacts from data/processed/ and reports/ — no model
retraining on page load, so it's fast and reliable.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make `src` importable when running via `streamlit run dashboard/app.py`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.utils import load_config, resolve

CFG = load_config()
DATA = resolve(CFG["paths"]["processed_dir"])
REPORTS = resolve(CFG["paths"]["reports_dir"])
FIGURES = REPORTS / "figures"


# --------------------------------------------------------------------------- #
# Data loaders (cached so they're read once per session)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_processed() -> pd.DataFrame | None:
    p = DATA / "merged.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_report(name: str) -> str:
    p = REPORTS / name
    return p.read_text(encoding="utf-8") if p.exists() else "*(report not generated yet)*"


@st.cache_data(show_spinner=False)
def load_split(name: str) -> pd.DataFrame | None:
    p = DATA / f"split_{name}.parquet"
    return pd.read_parquet(p) if p.exists() else None


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #
def view_overview():
    st.header("Overview")
    df = load_processed()
    if df is None:
        st.warning("Run `python -m src.features` first.")
        return
    st.markdown(
        f"""
**Dataset** — {len(df):,} rows × {df.shape[1]} columns
**Roads** — {df['road_id'].nunique()}
**Date range** — {df['dt'].min().date()} → {df['dt'].max().date()}
**Window length** — 30 minutes
"""
    )
    st.subheader("Pipeline status")
    stages = [
        ("Day 1  Raw ingestion",      "reports/raw_quality_baseline.md"),
        ("Day 2  Cleaning",            "reports/cleaning_report.md"),
        ("Day 3  Feature engineering", "reports/feature_dictionary.md"),
        ("Day 4  EDA",                 "reports/data_quality_report.md"),
        ("Day 5  Linear regression",   "reports/linreg_verification.md"),
        ("Day 6  Classical ML",        "reports/regression_leaderboard.md"),
        ("Day 7  Classifiers",         "reports/classifier_leaderboard.md"),
        ("Day 8  LSTM",                "reports/dl_leaderboard.md"),
        ("Day 9  Final leaderboard",   "reports/final_model_leaderboard.md"),
    ]
    for label, p in stages:
        exists = (ROOT / p).exists()
        st.markdown(f"- {'✅' if exists else '⬜'} **{label}** — `{p}`")


def view_data_quality():
    st.header("Data quality & EDA")
    st.markdown(load_report("data_quality_report.md"))
    st.divider()
    st.subheader("Figures")
    for fig_name in [
        "fig1_missingness.png", "fig2_volume_distribution.png",
        "fig3_hourly_profile.png", "fig4_weekday_profile.png",
        "fig5_weather_volume.png", "fig6_congestion_mix.png",
        "fig7_correlation.png", "fig8_accident_rate.png",
    ]:
        p = FIGURES / fig_name
        if p.exists():
            st.image(str(p), caption=fig_name.replace("_", " ").replace(".png", ""),
                     use_container_width=True)


def view_eda():
    st.header("EDA — temporal & weather patterns")
    df = load_processed()
    if df is None:
        st.warning("Run `python -m src.features` first.")
        return
    st.subheader("Mean volume by hour")
    hourly = df.groupby("hour")["traffic_volume"].mean()
    st.bar_chart(hourly)

    st.subheader("Mean volume by day of week")
    dow = df.groupby("dow")["traffic_volume"].mean()
    dow.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    st.bar_chart(dow)

    st.subheader("Mean volume by weather class")
    wx = df.groupby("weather_condition")["traffic_volume"].mean().sort_values()
    st.bar_chart(wx)


def view_regression():
    st.header("Classical regression leaderboard (Day 6)")
    st.markdown(load_report("regression_leaderboard.md"))


def view_deep_learning():
    st.header("Deep-learning leaderboard (Day 8 + Day 9)")
    st.markdown(load_report("final_model_leaderboard.md"))
    st.divider()
    st.subheader("LSTM verification (Day 8)")
    st.markdown(load_report("dl_leaderboard.md"))


def view_classifiers():
    st.header("Classifier leaderboard (Day 7)")
    st.markdown(load_report("classifier_leaderboard.md"))


def view_live_forecast():
    st.header("Live forecast (per road)")
    df = load_processed()
    if df is None:
        st.warning("Run `python -m src.features` first.")
        return
    road = st.selectbox("Pick a road", sorted(df["road_id"].unique()))
    g = df[df["road_id"] == road].sort_values("dt").tail(200)
    st.line_chart(g.set_index("dt")[["traffic_volume", "avg_speed", "occupancy"]])
    last = g.iloc[-1]
    st.markdown(
        f"**Latest window** — {last['dt']}  \n"
        f"Volume: **{last['traffic_volume']:.0f}**  |  "
        f"Speed: **{last['avg_speed']:.1f}**  |  "
        f"Occupancy: **{last['occupancy']:.1f}**  |  "
        f"Congestion: **{last['congestion_level']}**  |  "
        f"Weather: **{last['weather_condition']}**"
    )
    st.caption("For a true forecast, run `python -m src.dl_tuning` and load "
               "its predictions; this view shows recent history, not a live "
               "model inference on page load (cached-artefacts design).")


def view_upload():
    st.header("Upload a CSV")
    st.caption("The uploaded file must have the same columns as "
               "`data/raw/traffic_sensor_log.csv`.")
    up = st.file_uploader("Drop a traffic_sensor_log-style CSV here", type="csv")
    if up is None:
        return
    try:
        df = pd.read_csv(up)
    except Exception as e:
        st.error(f"Could not parse CSV: {e}")
        return
    st.write(f"Loaded **{len(df):,}** rows × {df.shape[1]} cols.")
    st.dataframe(df.head(20))

    if st.button("Validate"):
        checks = {
            "duplicates (road+date+time)": int(df.duplicated(["road_id", "date", "time"]).sum())
                if {"road_id", "date", "time"} <= set(df.columns) else "n/a",
            "negative volume": int((df["traffic_volume"] < 0).sum())
                if "traffic_volume" in df.columns else "n/a",
            "speed > 200": int((df["avg_speed"] > 200).sum())
                if "avg_speed" in df.columns else "n/a",
            "occupancy > 100": int((df["occupancy"] > 100).sum())
                if "occupancy" in df.columns else "n/a",
        }
        st.json(checks)


def view_about():
    st.header("About FlowCast")
    st.markdown(
        """
**FlowCast** predicts traffic volume, congestion level, travel time, and
accident risk per 30-minute window across the 25-segment Northline Corridor.

**Pipeline** —
raw ingestion → cleaning → feature engineering → EDA → linear regression →
classical ML → classifiers → LSTM → GRU sweep → dashboard.

**Methodology** — leakage-safe features (past-only lags and rolling windows),
time-based train/val/test split (70/15/15), scalers fit on train only,
`macro-F1` for congestion, `ROC-AUC` for accident risk.

**Live results** — see the *Deep Learning* and *Regression* tabs.
"""
    )
    st.link_button("GitHub", "https://github.com/krishna25-126/flowcast")


VIEWS = {
    "Overview": view_overview,
    "Data Quality": view_data_quality,
    "EDA": view_eda,
    "Regression": view_regression,
    "Deep Learning": view_deep_learning,
    "Classifiers": view_classifiers,
    "Live Forecast": view_live_forecast,
    "CSV Upload": view_upload,
    "About": view_about,
}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    st.set_page_config(page_title="FlowCast", page_icon="🚦", layout="wide")
    st.title("🚦 FlowCast — AI-Powered Smart Traffic Flow Prediction")
    st.caption("Northline Corridor · 25 road segments · 30-minute windows")
    choice = st.sidebar.radio("View", list(VIEWS.keys()))
    VIEWS[choice]()


if __name__ == "__main__":
    main()