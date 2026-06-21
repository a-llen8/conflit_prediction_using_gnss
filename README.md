# Conflict Prediction from GNSS/ADS-B Anomalies

A machine learning pipeline that predicts armed conflict at the grid-cell/month level using GNSS jamming and ADS-B anomaly signals, extending the approach in Pik et al. (2025).

## Overview

GNSS spoofing/jamming and ADS-B signal anomalies have been shown to correlate with conflict activity. This project builds on that idea with a fuller feature set and an ensemble modeling approach:

- **Feature engineering**: log-transformed GPS anomaly densities, extended temporal lags (T-1 to T-6), rolling 6-month means, spatial neighborhood aggregates (max/std/neighbor conflict rate), and conflict-history features (persistence, cumulative sum).
- **Models**: Random Forest, XGBoost, LightGBM, and a stacking ensemble (RF + XGB + LGB → logistic regression meta-learner).
- **Validation**: temporal train/test split (last 20% of periods held out) with walk-forward cross-validation.
- **Interpretability**: SHAP value analysis (beeswarm, bar, dependence plots) on the best tree-based model.
- **Robustness checks**: ablation study (GPS-only vs. conflict-history-only vs. combined features) and a nonzero-anomaly subset model to isolate the GPS signal from background noise.

## Results (summary)

| Metric | Value |
|---|---|
| Best model (Stacking Ensemble) — ROC-AUC | 0.798 |
| Best model — Average Precision | 0.573 |
| Random Forest (primary model) — ROC-AUC | 0.789 |
| GPS-only features — ROC-AUC (ablation) | 0.742 |
| Conflict-history-only — ROC-AUC (ablation) | 0.720 |

See the notebook for full metrics, calibration thresholds, confusion matrices, and SHAP outputs.

## Data

The notebook expects a CSV of monthly GNSS anomaly and conflict data (e.g. ACLED-style), with one row per grid cell per month, containing GPS anomaly counts, flight counts, and a binary conflict label. Update the `DATA_PATH` variable in the **Configuration** section of the notebook to point to your local file.

> Note: the dataset itself is not included in this repo. Bring your own GNSS anomaly + conflict dataset, or contact the author for the version used here.

## Setup

```bash
git clone <this-repo-url>
cd <repo-folder>
pip install -r requirements.txt
jupyter notebook conflict_prediction_final.ipynb
```

## Project Structure

```
.
├── conflict_prediction_final.ipynb   # full pipeline: EDA → features → models → SHAP → ablation
├── requirements.txt
└── README.md
```

## Acknowledgements

Builds on and extends the modeling approach in Pik et al. (2025) on GNSS-anomaly-based conflict prediction.
