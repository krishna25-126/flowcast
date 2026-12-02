# Day 6 — Classical regression leaderboard (test split)

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| RandomForest (200) | 80.096 | 112.017 | 20.64% |
| XGBoost (300) | 81.392 | 113.915 | 20.77% |
| Ridge (α=1.0) | 89.596 | 115.719 | 26.73% |
| Naive (lag1) | 116.505 | 166.150 | 26.36% |

**Interpretation (to fill in from your run).** The naive baseline predicts the lag-1 traffic volume; the learned models must beat it to be worth their complexity. The stock report's Section 5.1 found the classical models *barely* beat the naive baseline — the equivalent answer here is whether Ridge/RF/XGBoost beat the naive by a margin that justifies deployment.
