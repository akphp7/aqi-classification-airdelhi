# Direct Spatiotemporal AQI Classifier

**Severity-aware multi-class Air Quality Index (AQI) classification on the [AirDelhi dataset](https://huggingface.co/datasets/sachin-iitd/DelhiPollDataset)** — M.Tech Research Project, NIT Rourkela.

Every prior study on AirDelhi predicts a continuous PM2.5 value and bins it into AQI categories post-hoc. This work trains classifiers **directly** on the 6-class AQI target, proves why regression systematically fails on skewed data, and measures performance under properly **leakage-free** spatiotemporal validation.

---

## Key Findings

| | |
|---|---|
| **Best leak-free Macro-F1** | **52.28%** (RF Direct, Spatial-blocked CV) |
| **Gain over regression baseline** | **+11.79 pp F1** (Spatial) · **+12.58 pp F1** (Temporal) |
| **Data leakage in official split** | 94.3% location overlap · 99.2% timestamp overlap |
| **Feature engineering data retention** | +620% rows retained (74k vs 11.8k) via 1 km grid binning |
| **Top feature group** | Meteorology (+32.5 pp F1 over coordinates alone) |

---

## Why Direct Classification?

Regression models minimise MSE, which compresses predictions towards the mean when uncertain. In our data the true PM2.5 standard deviation is **108.8 µg/m³**, but the regressor's predictions compress to **78.2 µg/m³**. When thresholded, this causes rare and extreme AQI categories to systematically under-predict:

- Satisfactory recall: **58.9% (direct) vs 42.7% (regression)** — +16.2 pp
- Severe recall: **84.2% (direct) vs 78.7% (regression)** — +5.5 pp

Since AQI categories (not raw PM2.5 values) trigger health advisories and school closures, this recall gap is the practical core of the contribution.

---

## Results Summary

### Table 1 — Macro-F1 Across All Splits

| Model & Approach | Random K-Fold (Leaked) | Spatial CV (Leak-Free) | Temporal CV (Leak-Free) | Official Benchmark (Leaked) |
|:---|:---:|:---:|:---:|:---:|
| RF — Direct Classification | **61.30%** | **52.28%** | **51.39%** | **64.82%** |
| RF — Regression+Threshold | 48.04% | 40.49% | 38.81% | 64.86% |
| XGBoost — Direct | **51.91%** | **45.62%** | **46.25%** | **58.64%** |
| XGBoost — Regression | 39.36% | 36.87% | 36.15% | 51.55% |
| LightGBM — Direct | **57.84%** | **48.22%** | **49.13%** | **47.74%** |
| LightGBM — Regression | 40.68% | 37.45% | 37.36% | 42.85% |
| MLP — Direct | **34.29%** | **35.95%** | **28.97%** | **46.08%** |
| MLP — Regression | 31.58% | 30.17% | 28.78% | 33.43% |

> **Note:** Random K-Fold and the official benchmark split both exhibit data leakage (explained below). Spatial- and temporal-blocked splits are the only leakage-free evaluation.

### Table 2 — Feature Ablation (Benchmark Split, Random Forest)

| Feature Set | RF Macro-F1 | LightGBM Macro-F1 |
|:---|:---:|:---:|
| Coordinates only | 27.79% | 28.77% |
| Coordinates + Lags | 55.35% | 45.33% |
| Coordinates + Weather | 60.32% | 46.85% |
| Full feature set | **63.77%** | **54.12%** |

---

## The Data Leakage Finding

We ran a diagnostic on the official `train.csv`/`test.csv` split and found:

- **94.3%** of test-set GPS coordinates already appear in the training set
- **99.2%** of test-set timestamps already appear in the training set

This means the official split is a random row-shuffle, not a genuine held-out generalization test. Any work evaluated solely on this split may overestimate real-world performance. Our spatial- and temporal-blocked splits are designed to measure true generalization to **unseen locations** and **future time windows** respectively.

---

## AQI Categories (CPCB Scheme)

| Category | PM2.5 (µg/m³) | PM10 (µg/m³) |
|---|---|---|
| Good | 0–30 | 0–50 |
| Satisfactory | 31–60 | 51–100 |
| Moderately Polluted | 61–90 | 101–250 |
| Poor | 91–120 | 251–350 |
| Very Poor | 121–250 | 351–430 |
| Severe | >250 | >430 |

---

## Project Structure

```
.
├── data/
│   ├── raw/            # place downloaded AirDelhi CSVs here (gitignored)
│   └── processed/      # cached feature-engineered data (gitignored)
├── src/
│   ├── labels.py           # PM2.5 → AQI category mapping (CPCB breakpoints)
│   ├── real_data_loader.py # data loading, lag feature engineering, grid binning
│   ├── models.py           # model definitions (RF, XGBoost, LightGBM, MLP)
│   ├── train.py            # training entrypoint with all split strategies
│   ├── regression_baseline.py  # regression-then-threshold baseline pipeline
│   ├── ablation_study.py   # feature group ablation experiments
│   └── explain.py          # SHAP explainability plots
├── results/            # metrics, confusion matrices, SHAP plots (gitignored CSVs/JSONs)
├── notebooks/
│   └── 01_eda_and_baseline.ipynb
├── docs/
│   └── roadmap.md
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Data

Download from Hugging Face:
```bash
# Option A: Hugging Face CLI
pip install huggingface_hub
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='sachin-iitd/DelhiPollDataset', filename='train.csv', repo_type='dataset', local_dir='data/raw'); hf_hub_download(repo_id='sachin-iitd/DelhiPollDataset', filename='test.csv', repo_type='dataset', local_dir='data/raw')"
```
Or manually download `train.csv` and `test.csv` from [sachin-iitd/DelhiPollDataset](https://huggingface.co/datasets/sachin-iitd/DelhiPollDataset) and place them in `data/raw/`.

---

## Usage

```bash
# Train direct classifiers — spatial-blocked CV (leakage-free)
python -m src.train --data data/raw/train.csv --impute median --split_strategy spatial

# Train direct classifiers — temporal-blocked CV (leakage-free)
python -m src.train --data data/raw/train.csv --impute median --split_strategy temporal

# Train direct classifiers — official benchmark split
python -m src.train --data data/raw/train.csv --test_data data/raw/test.csv --impute median --split_strategy benchmark

# Run regression baseline across all splits
python -m src.regression_baseline --data data/raw/train.csv --test_data data/raw/test.csv --impute median --split_strategy benchmark

# Feature ablation study
python -m src.ablation_study --data data/raw/train.csv --impute median

# SHAP explainability plots (saved to results/)
python -m src.explain --data data/raw/train.csv --impute median
```

All results (metrics JSON, confusion matrices CSV, SHAP plots) are written to `results/`.

---

## SHAP Explainability

SHAP TreeExplainer was applied to the best-performing LightGBM classifier. Key findings:
- **Relative humidity** and **surface pressure** are the top drivers of Severe-class predictions, consistent with atmospheric science (inversion layers trap particulate matter during winter months in Delhi).
- **Spatiotemporal lag features** (PM2.5 from the same grid cell 1 h, 6 h, 24 h prior) are the top overall contributors.

SHAP plots are saved to `results/shap_summary_bar.png`, `results/shap_severe_beeswarm.png`, and `results/shap_severe_humidity_dependence.png`.

---

## Technologies

Python · Scikit-Learn · LightGBM · XGBoost · SHAP · Pandas · NumPy · Matplotlib · imbalanced-learn

---

## References

- Chauhan et al., *AirDelhi: Fine-Grained Particulate Composition Dataset for Metro City*, NeurIPS 2023.
- Sharma, *Machine Learning for Urban Air Quality Classification*, arXiv:2506.10332, 2025.
- CPCB, *National Ambient Air Quality Standards*, India, 2009.
