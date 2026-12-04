\# LSTM model card



\- \*\*File:\*\* `src/dl\_model.py`

\- \*\*Task:\*\* Next 30-minute traffic volume forecast

\- \*\*Input:\*\* 60-window sequence × 3 channels (`traffic\_volume`, `avg\_speed`, `occupancy`)

\- \*\*Architecture:\*\* 2-layer LSTM implemented from scratch in PyTorch (3 gates: forget, input, output)

\- \*\*Training:\*\* 20 epochs, Adam lr=1e-3, MSE loss, early stopping patience=5

\- \*\*Test metrics:\*\* MAE 47.06 · RMSE 69.48 · MAPE 11.66%

\- \*\*Training data:\*\* `split\_train.parquet` (122,216 sequences after dropping NaN targets)

\- \*\*Limitations:\*\* Sequence model uses 30 hours of context but does not model spatial adjacency between roads. Performs well but lacks interpretability.

