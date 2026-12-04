\# FlowCast Dashboard



Interactive Streamlit dashboard for the FlowCast project. Reads

pre-computed artefacts from `data/processed/` and `reports/` — no model

retraining on page load.



\## Run locally



&#x20;   streamlit run dashboard/app.py



Then open http://localhost:8501.



\## Views



1\. Overview — dataset summary and pipeline status

2\. Data Quality — Day-4 EDA figures + data-quality report

3\. EDA — hourly, weekday, weather profiles (live from the merged data)

4\. Regression — Day-6 classical leaderboard

5\. Deep Learning — Day-8 LSTM + Day-9 sweep

6\. Classifiers — Day-7 congestion + accident-risk results

7\. Live Forecast — per-road recent history

8\. CSV Upload — validate an uploaded traffic CSV

9\. About — project summary



\## Deploy



Push to GitHub, connect the repo to Streamlit Community Cloud, set the

main file to `dashboard/app.py`. See the top-level README for details.

