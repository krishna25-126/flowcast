# Day 8 — LSTM from scratch (test split)

Sequences: train=122,216 val=24,982 test=24,978
Input: 60 × 3 windows of ['traffic_volume', 'avg_speed', 'occupancy']

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| LSTM (from scratch) | 47.060 | 69.478 | 11.66% |

## Compare to Day 6 classical best

Day 8 target (PRD): LSTM must beat the best Day-6 classical model on RMSE. See `reports/regression_leaderboard.md` for the Day-6 number and paste the comparison into the final report.

## Training trajectory

- Initial train loss: 0.1868
- Final train loss:   0.0567
- Best val loss:      0.0546
