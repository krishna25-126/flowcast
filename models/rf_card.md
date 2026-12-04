\# RandomForest regression model card



\- \*\*File:\*\* `src/ml\_models.py`

\- \*\*Task:\*\* Next 30-minute traffic volume forecast

\- \*\*Input:\*\* 8 snapshot features

\- \*\*Architecture:\*\* RandomForestRegressor (200 estimators, max\_depth=12)

\- \*\*Training:\*\* Train split only

\- \*\*Test metrics:\*\* MAE 80.10 · RMSE 112.02 · MAPE 20.64%

\- \*\*Limitations:\*\* Similar limitations to XGBoost — the snapshot view loses the time-series structure.

