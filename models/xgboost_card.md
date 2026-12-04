\# XGBoost regression model card



\- \*\*File:\*\* `src/ml\_models.py`

\- \*\*Task:\*\* Next 30-minute traffic volume forecast

\- \*\*Input:\*\* 8 snapshot features (`traffic\_volume\_lag1`, `avg\_speed\_lag1`, `occupancy`, `temperature`, `is\_rush\_am`, `is\_rush\_pm`, `is\_weekend`, `wx\_adverse`)

\- \*\*Architecture:\*\* XGBRegressor (300 trees, max\_depth=6, lr=0.05)

\- \*\*Training:\*\* Train split only; scaler fit on train only

\- \*\*Test metrics:\*\* MAE 81.39 · RMSE 113.92 · MAPE 20.77%

\- \*\*Limitations:\*\* Snapshot features cannot capture recent trend or volatility. This is why it underperforms the LSTM by 39% on RMSE.

