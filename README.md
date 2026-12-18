<div align="center">

# Beyond Regression: Leak-Aware Direct and Graph-Based AQI Classification on the AirDelhi Dataset

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GNN-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-active_research-brightgreen)
![License](https://img.shields.io/badge/license-see_LICENSE-lightgrey)

**M.Tech Research Project I · CS6995 · Dept. of CSE · National Institute of Technology Rourkela**

Alok Kumar (225CS1005) · Wireless Networks & Computing Laboratory
Guide: Dr. Manmath N. Sahoo

</div>

<br>

> Prior work on the [AirDelhi dataset](https://huggingface.co/datasets/sachin-iitd/DelhiPollDataset) treats the AQI *category* as a byproduct of PM2.5 *regression*, and none audits whether its own evaluation protocol can be trusted. This project treats *"does direct classification help? does a graph help?"* and *"can this result be trusted?"* as one problem. Every leakage-free result is backed by paired bootstrap significance testing, and every graph-evaluation claim is stress-tested with a 3-seed robustness check before being reported.

<br>

## Highlights

<table>
<tr>
<td width="33%" valign="top">

**Direct classification wins**
+6.8 to +18.4 pp macro-F1 over regression-then-threshold, all 12 leak-free model × split comparisons statistically significant.

</td>
<td width="33%" valign="top">

**The benchmark leaks**
94.3% of test coordinates and 99.2% of test timestamps already sit in the training set — the "official" split is a random shuffle, not a holdout.

</td>
<td width="33%" valign="top">

**One claim survives, one doesn't**
A 3-seed check confirms the graph adds real signal (+0.8–1.8pp, 11/12 significant) — and correctly rejects a look-alike "leak" claim that doesn't replicate.

</td>
</tr>
<tr>
<td width="33%" valign="top">

**316.7× cheaper hardware**
$30 low-cost sensor vs. $9,500 reference instrument — holds at every deployment scale checked, from a single grid to all of Delhi-NCR.

</td>
<td width="33%" valign="top">

**SHAP, corrected**
Hour-of-day and the 3-day PM2.5 lag dominate Severe-class predictions — not humidity, as an earlier version of this analysis had concluded.

</td>
<td width="33%" valign="top">

**An honest null result**
The direct-classification advantage disappears at a 24h-ahead forecast horizon — reported as a scope boundary, not hidden.

</td>
</tr>
</table>

<br>

## Table of Contents

[Problem & Dataset](#problem--dataset) · [System Design](#system-design) · [Results](#results) · [Reproducibility Notes](#reproducibility-notes) · [Repository Structure](#repository-structure) · [Setup & Usage](#setup--usage) · [Limitations & Future Work](#limitations--future-work) · [References](#references)

---

## Problem & Dataset

Delhi's AQI governs real public-health decisions — school closures, traffic restrictions — via **category**, not a raw PM2.5 number. Yet continuous reference-grade monitoring is too expensive to cover the area that matters: **$9,500** per reference instrument vs. **$30** per low-cost sensor, which is why Delhi-NCR's 55,000 km² has only ~81 official stations. Low-cost mobile networks like AirDelhi's 13-bus fleet make dense coverage affordable but sparse (a median of just 14.7% of ~265 grid cells report in any given hour). Every prior study on this dataset regresses PM2.5 and thresholds it afterward; none audits its own split for leakage, and none checks whether a graph model's evaluation protocol leaks through message-passing.

**Research questions**

1. Does direct classification beat regression-then-threshold once every protocol is leakage-audited — at both same-timestamp and a forecast horizon?
2. Does a graph neural network add genuine signal once a graph-specific leakage channel is checked for — and does that check survive multi-seed replication?
3. Does the resulting statistical picture support a concrete economic deployment argument?

**Dataset — [AirDelhi](https://huggingface.co/datasets/sachin-iitd/DelhiPollDataset)** (Chauhan et al., NeurIPS 2023): 74,148 train / 18,537 test rows — `lat, long, dateTime, pressure, temperature, humidity, pm1_0, pm2_5, pm10`. The label is the 6-class CPCB AQI category, computed once from PM2.5 breakpoints and never from a model's own output.

| Category | PM2.5 (µg/m³) | Share of data |
|---|:---:|:---:|
| Good | 0–30 | 0.005% |
| Satisfactory | 31–60 | 2.78% |
| Moderately Polluted | 61–90 | 7.69% |
| Poor | 91–120 | 13.42% |
| Very Poor | 121–250 | 51.53% |
| Severe | >250 | 24.58% |

Over three-quarters of readings fall in the two most severe categories — Delhi's winter smog, not a sampling artifact, and the reason class-weighted training is used throughout.

> **Scope note:** AirDelhi's own benchmarking protocol is day-wise K-fold CV, not a fixed split. `train.csv`/`test.csv` is a convenience release — shown leaked in [Results](#results).

---

## System Design

#### 1 · End-to-end pipeline

One shared preprocessing step feeds every downstream experiment in this project. After feature engineering and a per-fold-only imputation fit (the leak-fix in [Reproducibility Notes](#reproducibility-notes)), the same features branch into direct classification, the regression-then-threshold baseline, graph construction for the GNN, feature ablation/SHAP, economic feasibility, and the Beijing cross-dataset replication.

```mermaid
flowchart TD
    A["AirDelhi raw CSV\n74,148 / 18,537 rows"]:::data --> B["Feature Engineering\n9 features: location, time,\nweather, 4x PM lag"]:::process
    B --> C{"Split Strategy"}:::decision
    C -->|"K-Fold / Spatial /\nTemporal / Official"| E["Per-fold median imputation\nfit on TRAIN fold only"]:::process
    E --> F1["Direct Classification\nRF / XGBoost / LightGBM / MLP\nclass-weighted"]:::process
    E --> F2["Regression -> Threshold\nsame 4 models"]:::process
    F1 & F2 --> G["Paired Bootstrap Test\n1000 resamples, 95% CI"]:::stats
    E --> H["Graph Construction\nKNN, cKDTree, k=5, ~265 nodes"]:::process
    H --> I["GNN: GCN / GraphSAGE\n3 eval. modes x 3 seeds"]:::process
    F1 --> K["Feature Ablation + SHAP"]:::process
    G & I --> M["Economic Feasibility"]:::econ
    B --> N["Cross-Dataset Replication\nBeijing UCI dataset"]:::econ

    classDef data fill:#e8f0fe,stroke:#1a73e8,color:#1a3a6b
    classDef process fill:#ece8fd,stroke:#5b3eb3,color:#2e1f61
    classDef decision fill:#ece8fd,stroke:#5b3eb3,color:#2e1f61
    classDef stats fill:#fef7e0,stroke:#b06000,color:#5c3c00
    classDef econ fill:#e6f4ea,stroke:#137333,color:#0b4723
```

#### 2 · Feature engineering & data flow

How the three raw columns (location, time, weather) become the 9-feature vector. The same 1km × 1km grid binning does double duty: it's what makes the 1/2/3/7-day PM2.5 lag features possible, and those same grid cells are reused directly as the GNN's graph nodes in diagram 4.

```mermaid
flowchart LR
    subgraph Raw["Raw reading"]
        R1["lat, long, dateTime"]:::data
        R2["pressure, temperature, humidity"]:::data
    end

    R1 --> L["Label computation\nCPCB breakpoints on pm2_5\nnever from model output"]:::keep
    R1 --> T["Temporal features\nhour-of-day, day-of-week"]:::process
    R1 --> GRID["1km x 1km grid binning\nlag-matching AND GNN nodes\n~265 cells"]:::process
    GRID --> LAG["Lagged PM2.5 / PM10\n1, 2, 3, 7 days\nsame cell, same rounded hour"]:::process
    R2 --> MET["Meteorological state"]:::process

    T & MET & LAG --> FV["9-feature vector per reading"]:::process
    FV --> IMP["Per-fold median imputation\nfixed leak: was fit on full\ndataset before splitting"]:::fixed
    IMP --> MODELS["Tabular models"]:::process
    GRID --> GNODE["Graph node = 1 grid cell\nmedian 14.7% report/hour"]:::process

    classDef data fill:#e8f0fe,stroke:#1a73e8,color:#1a3a6b
    classDef process fill:#ece8fd,stroke:#5b3eb3,color:#2e1f61
    classDef keep fill:#e6f4ea,stroke:#137333,color:#0b4723
    classDef fixed fill:#fef7e0,stroke:#b06000,color:#5c3c00
```

#### 3 · Validation protocols

Four same-timestamp protocols, arranged by increasing rigor: random K-Fold and the dataset's own "official" split both permit leakage (red), while spatial- and temporal-blocked splits hold out entire regions or time windows instead of individual rows. A separate embargo-gap protocol covers the 24h-ahead forecast, and a matched-fold protocol is used wherever a tree model and the GNN need to be compared on identical folds.

```mermaid
flowchart TD
    subgraph Same["Same-timestamp — increasing rigor"]
        direction LR
        P1["Random K-Fold\nPERMITS leakage"]:::risk --> P2["Spatial-Blocked\nStratifiedGroupKFold"]:::process --> P3["Temporal-Blocked\nTimeSeriesSplit"]:::process --> P4["Official Benchmark\nSHOWN LEAKED"]:::risk
    end
    subgraph Forecast["24h-ahead"]
        P5["Embargo-Gap Temporal Split"]:::process
    end
    subgraph Matched["Cross-model-family"]
        P6["Matched-Fold Protocol\nshared across GNN & tree models"]:::process
    end

    P1 -.->|"~9-10pp optimistic bias"| P2
    P2 & P3 & P4 --> SIG["Paired Bootstrap Test\nsignificant only if CI excludes 0"]:::stats

    classDef process fill:#ece8fd,stroke:#5b3eb3,color:#2e1f61
    classDef risk fill:#fce8e6,stroke:#c5221f,color:#6b1411
    classDef stats fill:#fef7e0,stroke:#b06000,color:#5c3c00
```

#### 4 · GNN graph construction & evaluation modes

*This is the diagram that matters most — it's the project's central methodological result.* The same ~265 grid cells from diagram 2 become graph nodes connected by a KNN graph; the three evaluation modes (naive, inductive, no-graph) isolate whether an apparent gain is real graph signal or a leak through message-passing. Only the 3-seed check (not a single-seed result) can tell the two apart — see the Results table below for exactly which comparison survived and which didn't.

```mermaid
flowchart TD
    A["~265 sensor nodes\n1km grid cells"]:::data --> B["KNN graph\ncKDTree, k=5"]:::process
    B --> C{"Evaluation Mode"}:::decision
    C -->|"Naive"| M1["Transductive:\nfull graph, test-node\nedges visible"]:::process
    C -->|"Inductive"| M2["Test-node edges REMOVED\nbefore message passing"]:::process
    C -->|"No-graph"| M3["Identity adjacency\nevery node isolated"]:::process

    M1 -. "Naive - Inductive\ncandidate LEAK signal" .-> T1["3-seed check:\nNOT CONFIRMED\nsign flips, 0-2/3 sig."]:::risk
    M1 -. "Naive - No-graph\ncandidate GRAPH VALUE" .-> T2["3-seed check:\nCONFIRMED ROBUST\n11/12 significant"]:::keep

    classDef data fill:#e8f0fe,stroke:#1a73e8,color:#1a3a6b
    classDef process fill:#ece8fd,stroke:#5b3eb3,color:#2e1f61
    classDef decision fill:#ece8fd,stroke:#5b3eb3,color:#2e1f61
    classDef risk fill:#fce8e6,stroke:#c5221f,color:#6b1411
    classDef keep fill:#e6f4ea,stroke:#137333,color:#0b4723
```

---

## Results

### Direct Classification vs. Regression-then-Threshold

| Model | Split | Direct F1 | Regression F1 | Gap (pp) | 95% CI | Sig. |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Random Forest | K-Fold | 61.30% | 48.07% | **+13.22** | [12.69, 13.98] | ✓ |
| Random Forest | Spatial | 52.27% | 40.56% | **+11.71** | [11.13, 12.28] | ✓ |
| Random Forest | Temporal | 51.25% | 38.63% | **+12.62** | [11.95, 13.32] | ✓ |
| Random Forest | Official* | 64.65% | 64.93% | −0.28 | — | — |
| XGBoost | K-Fold | 51.09% | 39.57% | **+11.61** | [11.06, 12.27] | ✓ |
| XGBoost | Spatial | 45.88% | 37.04% | **+8.84** | [8.74, 9.88] | ✓ |
| XGBoost | Temporal | 45.63% | 36.18% | **+9.45** | [9.02, 10.27] | ✓ |
| LightGBM | K-Fold | 59.06% | 40.64% | **+18.42** | [17.88, 19.21] | ✓ |
| LightGBM | Spatial | 50.55% | 37.40% | **+13.15** | [12.54, 13.77] | ✓ |
| LightGBM | Temporal | 50.64% | 37.74% | **+12.90** | [12.31, 13.51] | ✓ |
| MLP | K-Fold | 46.37% | 34.61% | **+11.76** | [11.20, 12.38] | ✓ |
| MLP | Spatial | 41.82% | 33.41% | **+8.41** | [7.84, 8.94] | ✓ |
| MLP | Temporal | 37.94% | 31.13% | **+6.81** | [6.22, 7.40] | ✓ |

*\*Official split is not bootstrap-tested — shown leaked below. Random Forest's near-parity there (−0.28pp) is evidence the naive split, not the model, drives that anomaly: an unblocked split lets near-duplicate rows "leak" into both train and test.*

**Per-class recall — the practical core of this finding:**

| Category | Gain from direct classification |
|---|---|
| Satisfactory | **+17.6 to +62.9 pp**, every split, every model |
| Moderately Polluted | **+21.5 to +44.7 pp**, every split, every model |
| Severe (Random Forest) | **+9.9 / +9.5 / +10.3 pp** on K-Fold / Spatial / Temporal — loses only on the leaked official split (−3.8pp) |

*Mechanism:* regression minimizes MSE, which compresses predictions toward the mode (true PM2.5 std = 108.8 µg/m³, regressor's predicted std = 78.2 µg/m³) — blurring the narrow Satisfactory band and the Severe boundary.

### Leakage Audit

| Metric | Overlap |
|---|:---:|
| Test coordinates already in training | **94.34%** |
| Test timestamps already in training | **99.17%** |

Consistent with a random row-shuffle, not a genuine spatial/temporal holdout.

### 24-Hour-Ahead Forecast — An Honest Null Result

| Model | Direct | Regression | Gap | Sig. |
|---|:---:|:---:|:---:|:---:|
| Random Forest | 21.34% | 20.55% | +0.79 | No |
| XGBoost | 21.26% | 21.41% | −0.16 | No |
| LightGBM | 21.32% | 20.95% | +0.37 | No |
| MLP | 21.63% | 21.70% | −0.06 | No |

**No gap is significant.** Reported as an honest scope boundary: the direct-classification advantage is a same-timestamp effect; at 24h, forecasting difficulty itself is the binding constraint, not the modeling choice.

### Feature Ablation

| Feature Set | Random Forest | LightGBM |
|---|:---:|:---:|
| Coordinates only | 30.66% | 28.77% |
| + Lags | 54.26% | 45.15% |
| + Weather | 59.60% | 46.85% |
| **Full feature set** | **61.88%** | **53.08%** |

Weather gives the largest single jump — consistent with atmospheric-inversion conditions governing Delhi's winter AQI.

### Interpretability (SHAP) — Corrected

> **An earlier version of this analysis identified humidity as the top Severe-class driver.** A corrected, code-verified SHAP analysis found a different picture.

**Hour-of-day and the 3-day PM2.5 lag dominate**; humidity and pressure contribute only as secondary drivers. A humidity-dependence threshold effect below ~20% relative humidity is still real and holds as a secondary finding.

### Graph Neural Network Extension

**Matched-fold comparison (identical folds, both model families):**

| Horizon | GNN | RF | GNN | RF − GNN | Sig. |
|---|---|:---:|:---:|:---:|:---:|
| Same-timestamp | GCN | 61.52% | 26.21% | +35.31 | ✓ |
| Same-timestamp | GraphSAGE | 61.52% | 28.20% | +33.31 | ✓ |
| 24h forecast | GCN | 51.89% | 23.78% | +28.10 | ✓ |
| 24h forecast | GraphSAGE | 51.89% | 25.83% | +26.06 | ✓ |

RF wins decisively at both horizons — a model-maturity gap (small hand-rolled GNN vs. mature ensemble), **not** evidence against graph structure.

**The central methodological result — two look-alike claims, checked across 3 seeds (42, 7, 123):**

| Comparison | Verdict | Detail |
|---|:---:|---|
| Naive vs. Inductive *(candidate leak)* | ❌ **Not confirmed** | Sign flips across seeds; significant in only 0–2/3 cases |
| Naive vs. No-graph *(graph value)* | ✅ **Confirmed robust** | Positive in 12/12 seed×model×horizon cells, significant in 11/12 |

Two comparisons that looked equally clean and significant at a single seed (42) were **not** equally real — only the 3-seed check told them apart.

**Smaller follow-up ablations:**

- RBF distance-weighted KNN edges add **no benefit** over simple binary edges (GCN measurably worse, +0.14pp binary-ahead, significant).
- Connectivity beyond **k≈5** shows diminishing, slightly negative returns — a sparse graph is already near-optimal.

### Economic Feasibility

| Scenario | Nodes | Low-cost | Reference-grade | Ratio |
|---|:---:|:---:|:---:|:---:|
| CPCB's 81-station equivalent | 81 | $2,430 | $769,500 | 316.7× |
| Delhi-NCR, recommended density | 55,000 | $1.65M | $522.5M | 316.7× |

The 316.7× cost ratio holds at every scale checked. Combined with the k-sensitivity result, a sparse (k≈3–5), low-cost deployment is statistically and economically defensible **for same-timestamp advisory use only** — the 24h null result means this should not yet extend to forecasting.

### Cross-Dataset Generalization

Two distinct experiments, kept separate so they aren't conflated:

**(a) Methodology replication — scripted, results on disk.** `beijing_pipeline.py` ports the exact AirDelhi methodology onto UCI Beijing data (12 fixed stations), retrained fresh:

| Model | K-Fold | Spatial | Temporal |
|---|:---:|:---:|:---:|
| Random Forest | 73.7% | 67.9% | 32.2% |
| LightGBM | 61.0% | 58.6% | 33.4% |

Same qualitative leakage pattern as AirDelhi — supports that the *methodology*, not just the dataset, drives the leakage finding.

**(b) Zero-shot "generalization gradient" — train once, no retraining.** The November SIRE deck reports a degradation from same-conditions (59.6%) → different city (50.5%) → different sensor (37.7%) → different country (16.2%/5.2%).

> ⚠️ **Caveat:** experiment (b) does not yet have a reproducible script or methodology write-up in this repository. Treat these figures as preliminary and not independently re-verified until that exists.

---

## Reproducibility Notes

<details>
<summary><strong>Fixed during internal self-audit</strong> (click to expand — full before/after in <code>leakage_and_baseline_results.md</code> §D)</summary>
<br>

| Issue | Fix | Effect |
|---|---|---|
| MLP had no feature scaling | Added standard scaling | **+11.4pp** macro-F1 |
| Imputer fit on full dataset before splitting | Fit per-training-fold only | Removed a train→test leak channel |
| `class_weight` only ever wired up for Random Forest | Per-model fix: native `class_weight` (RF/LightGBM), `sample_weight` (XGBoost), oversampling (MLP) | All 4 models now genuinely imbalance-aware |
| Regression target misaligned via a `pandas.merge` index bug | Fixed synchronization | R² rose from **−0.071 to 0.659** |
| Environment drift (even with `requirements-lock.txt` pinned) | Documented, not eliminated | RF's own numbers move 2–4pp across machines/days with zero code changes — used as a same-run control throughout |

**Retracted claims, corrected rather than left stale:** the SHAP "humidity" finding (see Results), and an earlier claim that Severe-class recall was inconsistent for direct classification (it isn't, post class-weighting fix).

</details>

<details>
<summary><strong>Known open items</strong></summary>
<br>

- Random Forest / LightGBM lack a single fixed seed project-wide (~2pp run-to-run variation possible).
- The zero-shot generalization-gradient study (Results §Cross-Dataset Generalization, item b) needs its own methodology write-up before being treated as a confirmed, citable result.

</details>

---

## Repository Structure

<details>
<summary><strong>Directory layout</strong> (click to expand)</summary>

```
├── data/raw/, data/processed/      # AirDelhi CSVs (gitignored)
├── src/
│   ├── labels.py, real_data_loader.py, features.py, models.py   # core data/feature/model defs
│   ├── train.py, regression_baseline.py, evaluate.py            # direct & regression pipelines
│   ├── train_forecast.py                                        # 24h embargo-gap forecast
│   ├── ablation_study.py, explain.py, analyze_good_class.py     # ablation, SHAP, transparency
│   ├── graph_utils.py, gnn_models.py                             # KNN graph, GCN/SAGE layers
│   ├── train_gnn*.py                                             # GNN training (3 modes, forecast)
│   ├── gnn_vs_tree_matched.py, gnn_seed_robustness.py            # matched-fold + 3-seed checks
│   ├── gnn_k_sensitivity.py, edge_weighting_ablation.py          # connectivity + edge ablations
│   └── coverage_cost_analysis.py                                 # economic feasibility
├── beijing_pipeline.py             # cross-dataset replication (UCI Beijing)
├── results/, results_beijing/      # metrics JSON, confusion matrices, SHAP/GNN plots
├── docs/                           # proposal, roadmap, manuscript draft, OAIC_2026 paper + deck
├── help_docs/                      # working notes, reference papers
├── leakage_and_baseline_results.md # authoritative, most-corrected results narrative
├── requirements.txt / -lock.txt
└── README.md
```

</details>

---

## Setup & Usage

<details open>
<summary><strong>Setup</strong></summary>

```bash
python -m venv venv && venv\Scripts\activate   # or source venv/bin/activate
pip install -r requirements.txt                 # or requirements-lock.txt to match reported numbers

pip install huggingface_hub
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='sachin-iitd/DelhiPollDataset', filename='train.csv', repo_type='dataset', local_dir='data/raw'); hf_hub_download(repo_id='sachin-iitd/DelhiPollDataset', filename='test.csv', repo_type='dataset', local_dir='data/raw')"
```

</details>

<details>
<summary><strong>Run the tabular pipeline</strong></summary>

```bash
python -m src.train --data data/raw/train.csv --impute median --split_strategy spatial   # or temporal / benchmark (add --test_data)
python -m src.regression_baseline --data data/raw/train.csv --test_data data/raw/test.csv --impute median --split_strategy benchmark
python -m src.ablation_study --data data/raw/train.csv --impute median
python -m src.explain --data data/raw/train.csv --impute median
python -m src.train_forecast --data data/raw/train.csv --impute median
```

</details>

<details>
<summary><strong>Run the graph neural network extension</strong></summary>

```bash
python -m src.train_gnn_spatial --data data/raw/train.csv --k 5
python -m src.gnn_vs_tree_matched --data data/raw/train.csv
python -m src.gnn_seed_robustness --data data/raw/train.csv --seeds 42 7 123
python -m src.gnn_k_sensitivity --data data/raw/train.csv --k 2 3 5 7
python -m src.edge_weighting_ablation --data data/raw/train.csv
```

</details>

<details>
<summary><strong>Economic feasibility & cross-dataset replication</strong></summary>

```bash
python -m src.coverage_cost_analysis
python beijing_pipeline.py --raw_dir raw --out_dir results_beijing   # from a dir with extracted UCI Beijing CSVs
```

</details>

All results (metrics JSON, confusion matrices, plots) are written to `results/` (or `results_beijing/`).

---

## Limitations & Future Work

**Limitations:** RF/LightGBM aren't seed-fixed project-wide. The GNN is intentionally small and minimally tuned — the RF-vs-GNN gap reflects these implementations, not a ceiling on graph methods. The 3-seed check is informative but not exhaustive. The edge-weighting ablation was scoped to one seed/horizon only. All primary results are specific to AirDelhi/Delhi-NCR's winter window — the Beijing replication supports that the *methodology* transfers, not that the *trained model* does.

**Future work:** fix a project-wide random seed · write up the zero-shot generalization-gradient study as a source-traceable doc · port the Beijing replication to XGBoost/MLP and the GNN · a larger seed sweep (10+) · a larger/pretrained GNN architecture · GAT as a third architecture · temporal-blocked CV for the graph model.

---

## References

1. Chauhan, Patel, Ranu, Sen & Batra (2023). *AirDelhi.* NeurIPS 2023, Datasets & Benchmarks.
2. Sharma (2025). *Air in Your Neighborhood.* arXiv:2506.10332.
3. Mustafa et al. (2026). *A Hybrid ML Framework for Multi-Pollutant AQ Assessment.* Sustainability, 18(4).
4. Verma & Sharma (2025). *AQI Prediction Using ML/DL.* IJRASET, 10.22214/ijraset.2025.71616.
5. Saminathan & Malathy (2023). *Ensemble-based PM2.5 classification.* Frontiers in Big Data, 6.
6. Kipf & Welling (2017). *GCN.* ICLR · Hamilton, Ying & Leskovec (2017). *GraphSAGE.* NeurIPS.
7. Roberts et al. (2017). *Cross-validation for spatial/temporal/hierarchical data.* Ecography, 40(8).
8. UCI ML Repository. *Beijing Multi-Site Air-Quality Data Set.* · CPCB. *National Ambient Air Quality Standards*, India, 2009.

---

<div align="center">

*M.Tech Research Project I (CS6995) · Wireless Networks & Computing Laboratory, Dept. of CSE, NIT Rourkela.*

</div>
