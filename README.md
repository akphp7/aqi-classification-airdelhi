# Beyond Regression: Severity-Aware Multi-Class AQI Classification on the AirDelhi Dataset

M.Tech research project — direct multi-class classification of Air Quality
Index (AQI) categories on the AirDelhi dataset, under the guidance of
Prof. Manmath Narayan Sahoo, NIT Rourkela.

## Background

Prior work on AirDelhi (Chauhan et al., NeurIPS 2023; Sharma, 2025/2026)
treats AQI prediction as a regression problem and derives 6-class AQI
category accuracy only as a secondary, post-hoc metric. This project trains
classifiers **directly** on the 6-class AQI categorization task, with
imbalance-aware training and per-class evaluation.

See `docs/proposal.md` for the full problem statement, related work, and
methodology (mirrors the proposal document shared with the guide).

## AQI Categories (CPCB scheme)

| Category | PM2.5 (µg/m³) | PM10 (µg/m³) |
|---|---|---|
| Good | 0–30 | 0–50 |
| Satisfactory | 31–60 | 51–100 |
| Moderately Polluted | 61–90 | 101–250 |
| Poor | 91–120 | 251–350 |
| Very Poor | 121–250 | 351–430 |
| Severe | >250 | >430 |

## Project Structure

```
.
├── data/
│   ├── raw/            # place downloaded AirDelhi CSVs here (gitignored)
│   └── processed/       # cached processed/feature-engineered data (gitignored)
├── src/
│   ├── labels.py        # PM -> AQI category mapping (CPCB breakpoints)
│   ├── preprocess.py     # spatial/temporal grid binning, cleaning
│   ├── features.py       # feature engineering (lags, traffic proxy, IDW impute)
│   ├── models.py         # model definitions (RF, XGBoost/LightGBM, NN)
│   ├── train.py          # training entrypoint (K-fold, class weighting/SMOTE)
│   └── evaluate.py        # per-class metrics, confusion matrix, macro-F1
├── notebooks/
│   └── 01_eda_and_baseline.ipynb   # exploratory analysis + first baseline run
├── results/               # metrics, plots, confusion matrices (gitignored except .gitkeep)
├── docs/
│   └── proposal.md        # full written proposal (same content as the .docx)
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Download the AirDelhi dataset from https://www.cse.iitd.ac.in/pollutiondata
or https://huggingface.co/datasets/sachin-iitd/DelhiPollDataset and place
the raw CSV(s) in `data/raw/`.

## Usage

```bash
# 1. Preprocess raw data into spatio-temporal grid cells
python -m src.preprocess --input data/raw/ --output data/processed/

# 2. Train and evaluate all models with 5-fold CV
python -m src.train --data data/processed/ --imbalance class_weight
python -m src.train --data data/processed/ --imbalance smote   # ablation

# 3. Metrics/confusion matrices are written to results/
```

## Status

- [x] Literature survey complete
- [x] Problem statement finalized
- [x] Repo scaffolded
- [ ] Data downloaded and preprocessed
- [ ] Baseline reproduction (Sharma et al. regression-derived classification)
- [ ] Direct classifier training (RF, XGBoost/LightGBM, NN)
- [ ] Imbalance handling comparison (class-weighting vs SMOTE)
- [ ] Per-class evaluation and writeup

## References

See `docs/proposal.md` for full citations:
Chauhan et al. (NeurIPS 2023), Sharma (arXiv:2506.10332),
Mustafa et al. (Sustainability, 2026), Verma & Sharma (IJRASET, 2025),
Saminathan & Malathy (Frontiers in Big Data, 2023).
