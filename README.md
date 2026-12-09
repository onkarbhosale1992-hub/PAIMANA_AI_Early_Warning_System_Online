# PAIMANA AI Early Warning System (Prototype)

Streamlit dashboard prototype for forecasting infrastructure project cost overruns and schedule delays, assigning a risk score, and surfacing high-risk projects.

## Features
- Synthetic project dataset included for safe demonstration
- Random Forest cost-overrun and delay regression models
- Risk score and Low/Medium/High classification
- Sector filter, portfolio KPIs, project table and project detail
- Reproducible training script

## Setup (Windows)
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```
## Setup (Linux/macOS)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Train models
```bash
python -m src.train
```

## Dataset note
`data/projects.csv` contains generated synthetic examples only. It is not PAIMANA data and must not be used for government decisions. Replace with authorized CUF data, document field mappings, address missingness, and validate on temporal holdouts before production.

## Recommended production validation
- Compare baseline linear regression with Random Forest/Gradient Boosting
- Use time-based split and ministry/sector-stratified evaluation
- Report MAE, RMSE, R², calibration, recall at alert threshold, and lead time
- Prevent target leakage: predictors must be available at the prediction date
- Include explainability (e.g. SHAP), data drift checks, and human review
