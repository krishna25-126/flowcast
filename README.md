# 🚦 FlowCast: AI-Powered Smart Traffic Flow Prediction

Predicts **traffic volume, congestion level, travel time, and accident risk** for the 25-segment Northline Corridor on 30-minute windows. Serves predictions through a 9-view interactive Streamlit dashboard.

**🚀 Live dashboard:** https://flowcast-0.streamlit.app/  
**📦 Source code:** https://github.com/krishna25-126/flowcast

## Targets (PRD §3.3)

| Task | Metric | Target | Result |
|---|---|---|---|
| Volume forecast | MAPE | ≤ 12% | **11.26%** ✅ |
| Congestion (4-class) | Macro-F1 | ≥ 0.80 | **see `reports/classifier_leaderboard.md`** |
| Accident risk | ROC-AUC | ≥ 0.75 | **see `reports/classifier_leaderboard.md`** |
| Deep vs classical | Volume RMSE | LSTM/GRU beats best | **MET** (67.6 vs 112.0, −39.6%) ✅ |

## Project structure

    data/raw/          source tables (read-only)
    data/interim/      cleaned (generated)
    data/processed/    analysis-ready (generated)
    src/               ingest → clean → features → ml_models → classifiers → dl_model → dl_tuning
    dashboard/         Streamlit app (9 views)
    tests/             61 tests, fast/slow split
    reports/           markdown artefacts + figures
    docs/              PRD, data dictionary, roadmap
    models/            model cards (LSTM, GRU, XGBoost, RandomForest)

## Quick start

```bash
git clone https://github.com/krishna25-126/flowcast.git
cd flowcast
python -m venv .venv
# Windows:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu  # CPU-only PyTorch

# Run the pipeline
python -m src.features
python -m src.split
python -m src.linreg
python -m src.ml_models
python -m src.classifiers
python -m src.dl_model
python -m src.dl_tuning

# Launch dashboard locally
streamlit run dashboard/app.py