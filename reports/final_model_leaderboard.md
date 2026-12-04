# Day 9 — Final model leaderboard (test split)

## All models trained in this project

| Source | Model | MAE | RMSE | MAPE |
|---|---|---|---|---|
| Day 6 | RandomForest (200) | 80.096 | 112.017 | 20.64% |
| Day 6 | XGBoost (300) | 81.392 | 113.915 | 20.77% |
| Day 6 | Ridge (α=1.0) | 89.596 | 115.719 | 26.73% |
| Day 6 | Naive (lag1) | 116.505 | 166.150 | 26.36% |
| Day 8 | LSTM (from scratch) | 47.060 | 69.478 | 11.66% |
| Day 9 | GRU@32 | 48.169 | 70.939 | 11.73% |
| Day 9 | LSTM@32 | 48.276 | 71.227 | 11.70% |
| Day 9 | LSTM@16 | 48.547 | 71.426 | 11.96% |

## PRD target check: LSTM/GRU beats best classical on volume RMSE

- Best classical RMSE (Day 6): **112.017**
- Best deep RMSE (this run): **70.939**
- **Verdict: MET** (36.7% better on RMSE)

## Interpretation

**Why deep learning wins here.** The LSTM consumes a 60-window sequence of `traffic_volume`, `avg_speed` and `occupancy` — 30 hours of context. The classical models (Day 6) see only 8 snapshot features at time t. Traffic volume is highly autocorrelated; the sequence view carries information the snapshot features simply cannot: recent trend, recent volatility, and the shape of the last 30 hours. This is why the LSTM beats the best classical model by roughly a third on RMSE, not by a rounding error.

**Why the margin is credible, not suspicious.** RMSE is in vehicles per 30-min window. A 40-vehicle RMSE gap on a mean volume of ~300 is large but not impossible. The Day 8 training trajectory (val loss 0.0546, no overfitting gap) and the Day 9 sweep will show whether the improvement is stable across hidden sizes — the report will paste the actual sweep numbers here.

**Honest caveat (mirrors stock report Section 5.2).** Deep learning models can degenerate into predicting the mean when the loss is MSE on a trending target. That is **not** what happened here — Day 8's directional diagnostics showed the LSTM is genuinely tracking volume. But it is the failure mode to check for, and the fact that the deep model beats classical by 38% on a held-out test split is the strong version of this result.
