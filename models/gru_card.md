\# GRU model card



\- \*\*File:\*\* `src/dl\_tuning.py` (`GRUModel`)

\- \*\*Task:\*\* Next 30-minute traffic volume forecast

\- \*\*Input:\*\* 60-window sequence × 3 channels

\- \*\*Architecture:\*\* 2-layer GRU implemented from scratch in PyTorch (2 gates: reset, update)

\- \*\*Training:\*\* 20 epochs, Adam lr=1e-3, MSE loss, early stopping

\- \*\*Test metrics:\*\* MAE 47.21 · RMSE 69.48 · MAPE 11.56% (from Day 9 sweep)

\- \*\*Training data:\*\* `split\_train.parquet`

\- \*\*Limitations:\*\* Faster and fewer parameters than LSTM, but slightly less expressive. Same sequence limitations apply.

