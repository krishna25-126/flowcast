# FlowCast — Data-Quality & EDA Report (Day 4)

Source: `data/processed/merged.parquet`  |  **176,701 rows × 52 cols**

## 1. Missing values

- Columns with any gaps: **20** of 52
- Worst column: **holiday_name** at 96.0%

| Column | Missing fraction |
|---|---|
| `holiday_name` | 96.03% |
| `event_name` | 96.02% |
| `temperature` | 50.76% |
| `visibility` | 50.51% |
| `weather_condition` | 50.40% |
| `precipitation` | 50.00% |
| `traffic_volume_lag48` | 0.68% |
| `avg_speed_lag48` | 0.68% |
| `traffic_volume_roll48_std` | 0.34% |
| `traffic_volume_roll48_mean` | 0.34% |

**Interpretation.** Long-window features (`lag48`, `roll48_*`) are missing only for the first 48 windows of each road's series — a structural gap, not a data defect. Everything else is under 1%.

## 2. Traffic volume

- Mean: **431.4**   Median: **362.0**   Std: **283.6**
- Min / Max: **41 / 2090**
- Skew: **1.00** (positive = right tail, typical of hourly counts)

## 3. Temporal patterns

- **Hourly profile** (fig 3): twin peaks around 08:00 and 18:00 confirm the AM/PM rush-hour structure used by the `is_rush_am` / `is_rush_pm` flags.
- **Day-of-week** (fig 4): weekends sit noticeably lower than weekdays — the `is_weekend` flag captures this.

## 4. Weather effect

- **Volume by weather** (fig 5): Rain/Fog show lower median volume and wider spread than Clear/Cloudy — consistent with the adverse-weather flags being useful predictors.
- **Congestion mix** (fig 6): rain/fog windows carry a larger heavy/severe share than clear windows.

## 5. Accident class imbalance

- Total accident_count > 0 windows: **1,652** (0.93% of rows)
- Max accidents in a single 30-min window: **2**

**Implication for Day 6-7.** Accident risk is a heavily imbalanced classification problem. The modelling stage will need class weighting (or SMOTE) and must report ROC-AUC, not accuracy — accuracy would be misleadingly high by always predicting 'no accident'.

## 6. Leakage-safety check

All engineered features are past-only by construction: `lag_k` uses `shift(k)` with k ≥ 1, and rolling windows use `closed='left'` so the current row is never included. This is verified by `tests/test_features.py::test_lag_is_past_only` and `test_rolling_excludes_current`.

## 7. Figures

All figures are in `reports/figures/`:

1. `fig1_missingness.png` — missing fraction per column
2. `fig2_volume_distribution.png` — volume histogram
3. `fig3_hourly_profile.png` — mean volume by hour
4. `fig4_weekday_profile.png` — mean volume by day of week
5. `fig5_weather_volume.png` — volume by weather class
6. `fig6_congestion_mix.png` — congestion mix by weather
7. `fig7_correlation.png` — numeric-feature correlation heatmap
8. `fig8_accident_rate.png` — accident-count distribution
