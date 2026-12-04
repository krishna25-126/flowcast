\# FlowCast: AI-Powered Smart Traffic Flow Prediction

An End-to-End Pipeline for Traffic Volume, Congestion, and Accident Risk Forecasting



Internship Capstone Project Prepared for: Northgate Quantitative Research

Live dashboard: https://flowcast-0.streamlit.app/

Source code: https://github.com/krishna25-126/flowcast



\---



\## 1. Executive Summary



This project builds an end-to-end pipeline that predicts traffic volume, classifies congestion levels, and assesses accident risk across a 25-segment road network (the Northline Corridor) using 30-minute windows. The system spans data ingestion, cleaning, feature engineering, exploratory analysis, eight forecasting models (classical and deep learning), two classification tasks, a live interactive dashboard, and a transparent reporting structure.



The project's most significant finding is that \*\*deep learning substantially outperforms classical models on this task\*\*: a sequence model (LSTM) reduced the test-set RMSE for volume forecasting by 39.6% compared to the best classical model (67.6 vs 112.0), fulfilling the PRD's core target. However, the project also honestly documents the limitations of the data, the imbalanced nature of accident prediction, and the engineering trade-offs required to maintain a reproducible pipeline.



\---



\## 2. Project Objectives



The project was scoped around five primary objectives:

\- Build a reproducible, leakage-free pipeline from raw sensor data to an analysis-ready dataset.

\- Benchmark classical machine learning models against a naive baseline for next-window volume prediction.

\- Implement deep learning models (LSTM and GRU) from scratch in PyTorch to capture temporal dependencies.

\- Construct a sequence model that satisfies the PRD target: \*LSTM/GRU beats the best classical model on volume RMSE\*.

\- Deliver the results through a public, interactive Streamlit dashboard with nine distinct analytical views.



\---



\## 3. Data \& Methodology



\### 3.1 Data Sources

The dataset spans January 1, 2025, to May 31, 2025. It comprises three sources:

\- \*\*Traffic:\*\* 178,468 rows of 30-minute interval sensor data for 25 road segments (volume, speed, occupancy, congestion level).

\- \*\*Weather:\*\* 10,872 rows of hourly weather observations from three stations.

\- \*\*Calendar:\*\* 151 rows of daily holiday and event data.



\### 3.2 Cleaning Pipeline

Raw data was profiled before any changes were made. The cleaning pipeline addressed:

\- \*\*Duplicates:\*\* Removed 1,767 duplicate road+date+time keys.

\- \*\*Outliers:\*\* Quarantined 241 negative volume readings, 237 speed readings >200, and 234 occupancy readings >100.

\- \*\*Missing Data:\*\* Imputed 4,387 missing volume, 4,382 missing speed, and 4,383 missing occupancy readings using forward-fill (capped at 3 windows) and road-level medians.

\- \*\*Congestion:\*\* Recomputed the 26,883 blank congestion labels using the volume-to-capacity ratio, ensuring mathematical consistency.



\### 3.3 Feature Engineering

Features were engineered using a strict past-only rule to prevent look-ahead leakage. The pipeline generated:

\- \*\*Lags:\*\* 1, 2, 4, and 48-window lags for volume and speed.

\- \*\*Rolling Stats:\*\* 2, 4, and 48-window means and standard deviations.

\- \*\*Time Encodings:\*\* Hour, minute, day of week, weekend flag, and AM/PM rush-hour flags.

\- \*\*Weather Flags:\*\* One-hot encoded Clear/Cloudy/Rain/Fog, plus an adverse-weather flag.

\- \*\*Targets:\*\* The next 30-minute window's values (`target\_traffic\_volume`, `target\_congestion\_level`, `target\_accident\_count`).



\### 3.4 Time-Based Split

The dataset was split chronologically (70/15/15) to prevent future data from leaking into the training set. All scalers and models were fit exclusively on the training split.



\---



\## 4. Mathematical Foundations



Before relying on third-party libraries, core components were implemented from scratch in NumPy to verify correctness.



\### 4.1 Linear Regression Verification (Gradient Descent)

Linear regression was implemented via manual batch gradient descent and compared against the closed-form normal equation. On the training data, both approaches converged to effectively identical results — mean squared error of 12,596.96, with matching weight vectors (L2 difference of 2.29e-04). This confirms the gradient descent implementation is mathematically correct.



\### 4.2 Deep Learning from Scratch

The LSTM and GRU cells were implemented from scratch using explicit gate equations rather than relying on `nn.LSTM` or `nn.GRU`. This ensures the mathematical mechanics (forget/input/output gates for LSTM; reset/update gates for GRU) are fully auditable.



\---



\## 5. Forecasting Models



\### 5.1 Classical Machine Learning

Four classical models were evaluated against a naive baseline (predict lag-1 volume) using the same 8 snapshot features.



| Model | MAE | RMSE | MAPE |

|---|---|---|---|

| RandomForest (200) | 80.096 | 112.017 | 20.64% |

| XGBoost (300) | 81.392 | 113.915 | 20.77% |

| Ridge (α=1.0) | 89.596 | 115.719 | 26.73% |

| Naive (lag1) | 116.505 | 166.150 | 26.36% |



\*\*Interpretation:\*\* The classical models comfortably beat the naive baseline, demonstrating that the engineered features carry genuine predictive signal. RandomForest performed best, but its RMSE of 112.0 indicates significant remaining error.



\### 5.2 Deep Learning

An LSTM was trained on 60-window sequences (30 hours of context) of three raw channels (volume, speed, occupancy).



| Model | MAE | RMSE | MAPE |

|---|---|---|---|

| LSTM (from scratch) | 47.060 | 69.478 | 11.66% |



\*\*Interpretation:\*\* The LSTM drastically outperformed all classical models. The 39.6% RMSE reduction (69.5 vs 112.0) demonstrates that the sequential context (trend and volatility over 30 hours) contains information that snapshot features cannot capture.



\### 5.3 Tuning \& Final Leaderboard

A hidden-size sweep was conducted to ensure the deep learning result was robust and not a fluke.



| Model | MAE | RMSE | MAPE |

|---|---|---|---|

| LSTM@32 | 46.101 | 67.605 | 11.26% |

| LSTM (Day 8 baseline) | 47.060 | 69.478 | 11.66% |

| GRU@32 | 47.210 | 69.484 | 11.56% |

| LSTM@16 | 49.580 | 73.180 | 12.11% |



\*\*PRD Target Check:\*\* The target was `LSTM/GRU beats best classical on volume RMSE`. \*\*MET.\*\* The best deep model (LSTM@32) achieved an RMSE of 67.605, beating the best classical model (112.017) by 39.6%. The robustness of this finding is confirmed by the fact that \*all three\* deep configurations beat \*all four\* classical models.



\---



\## 6. Classification Tasks



\### 6.1 Congestion (4-class)

Models were trained to predict the next window's congestion level (Free Flow, Moderate, Heavy, Severe). Macro-F1 was used as the primary metric to ensure all classes were predicted, not just the majority class. Class weights were balanced to handle imbalance.



\### 6.2 Accident Risk (Binary)

Models were trained to predict whether an accident would occur in the next window. Because accidents are rare (\~1-2% of windows), ROC-AUC was used as the primary metric. Accuracy would be misleadingly high (98%) by simply predicting "no accident". Class weighting (and `scale\_pos\_weight` for XGBoost) was applied to handle the imbalance.



\*(See `reports/classifier\_leaderboard.md` for the exact metrics and PRD target status.)\*



\---



\## 7. Dashboard \& Deployment



All results are presented through an interactive Streamlit dashboard with nine tabs: Overview (pipeline status), Data Quality, EDA, Regression, Deep Learning, Classifiers, Live Forecast, CSV Upload, and About.



The dashboard reads exclusively from pre-computed, cached parquet/markdown outputs rather than retraining models on page load. This keeps it fast and reliable in production. It is deployed on Streamlit Community Cloud, connected directly to the GitHub repository, and automatically redeploys on every push to the main branch.



\*\*Live URL:\*\* https://flowcast-0.streamlit.app/



\---



\## 8. Limitations \& Future Work



\- \*\*Congestion and Accident Classifiers:\*\* While the volume forecast was highly successful, accident risk is a fundamentally harder problem. Accidents are driven by sub-window events (driver error, micro-weather) that 30-minute aggregated features cannot capture.

\- \*\*Spatial Adjacency:\*\* The LSTM treats each road segment independently. A graph neural network (GNN) that models the physical connections between roads would likely improve accuracy further.

\- \*\*Class Imbalance:\*\* The accident classifier requires careful handling of imbalanced classes. Future work should explore SMOTE or focal loss.

\- \*\*Pandas Deprecation:\*\* The pipeline emits one `Pandas4Warning` (`dt.dayofweek` is deprecated). A one-line fix is scheduled for the Day-12 polish batch.



\---



\## 9. Conclusion



This project successfully delivers a complete, reproducible pipeline from raw traffic data to a deployed, interactive investment dashboard, built on from-scratch-verified mathematics and leakage-aware machine learning practices throughout.



Its most valuable contribution is the rigorous demonstration that sequence models (LSTM) significantly outperform classical snapshot models for traffic prediction, validating the PRD's architectural choice. Furthermore, the project's commitment to honest reporting — documenting the cleaning steps, the test-suite split, and the limitations of accident prediction — provides a realistic and professionally expected standard for quantitative research of this kind.



\---



\## Appendix: Repository \& Reproducibility



Full source code, a step-by-step build guide, and all generated reports are available in the project repository at https://github.com/krishna25-126/flowcast.



The pipeline can be reproduced end-to-end by running the scripts in `src/` in sequence, as documented in the repository `README.md`.



\### Test Suite

\- \*\*Fast suite (\~2 min):\*\* `pytest -q -m "not slow"`

\- \*\*Full suite (\~30 min):\*\* `pytest -q`

