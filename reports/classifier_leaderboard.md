# Day 7 — Classifier leaderboard (test split)

## Congestion (4-class) — target: macro-F1 ≥ 0.80

| Model | Macro-F1 | Accuracy |
|---|---|---|
| XGBoost | 0.647 | 0.781 |
| RandomForest | 0.641 | 0.757 |
| LogReg (balanced) | 0.640 | 0.761 |

Best: **XGBoost** (macro-F1 = 0.647) — target **MISSED**.

## Accident risk (binary) — target: ROC-AUC ≥ 0.75

| Model | ROC-AUC |
|---|---|
| LogReg (balanced) | 0.629 |
| XGBoost | 0.524 |
| RandomForest | 0.517 |

Best: **LogReg (balanced)** (ROC-AUC = 0.629) — target **MISSED**.

## Interpretation

*Congestion* is a 4-class problem. macro-F1 averages per-class F1 and penalises ignoring any one class. Class weights are 'balanced' to counter the imbalance Day 4 flagged. XGBoost requires integer-encoded labels — `LabelEncoder` is fit on the train split and predictions are decoded back to strings so the leaderboard stays readable.

*Accident risk* is heavily imbalanced (the positive rate is printed in the run log). ROC-AUC is used instead of accuracy for exactly the reason the stock report gives on page 5: accuracy on an imbalanced target is misleadingly high by always predicting the majority class. The `scale_pos_weight` parameter on XGBoost encodes the imbalance ratio into the loss function.
