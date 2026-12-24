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

### [Open the live app: delhi-air-yz91.onrender.com](https://delhi-air-yz91.onrender.com)

<a href="https://delhi-air-yz91.onrender.com"><img src="docs/images/explore.png" alt="Front page of the Delhi Air app: a map of Delhi in 1 km squares coloured by air quality category, with sensors marked by circles" width="100%"></a>

<sub>Hosted on a free server that sleeps when idle, so the first load can take about a minute.</sub>

</div>

<br>

> Prior work on the [AirDelhi dataset](https://huggingface.co/datasets/sachin-iitd/DelhiPollDataset) treats the AQI *category* as a byproduct of PM2.5 *regression*, and none audits whether its own evaluation protocol can be trusted. This project treats *"does direct classification help? does a graph help?"* and *"can this result be trusted?"* as one problem. Direct-versus-regression results are backed by paired bootstrap tests, and every graph-evaluation claim is stress-tested with a 3-seed robustness check before being reported.

<br>

## The app: Delhi Air

The research method running as a product. A direct classifier fills in the air quality category of 1 km squares in Delhi that have no working sensor, using the ones that do. You can switch off real sensors and check its answers, change its inputs, and see how accuracy, coverage and device cost change with the number of sensors. It replays January 2021, a month it was not trained on.

```bash
pip install -r console/requirements.txt
python console/server.py          # opens http://localhost:8000
```

Details, results and API: [`console/README.md`](console/README.md)

<br>

## Highlights

<table>
<tr>
<td width="33%" valign="top">

**Direct classification wins in new places**
In places not seen in training: +11.0 to +17.5 pp macro-F1 across four models, and +8.1 to +12.3 pp when both methods weight rare categories equally. On later dates the lead mostly disappears.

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

**Interpretability**
Hour-of-day and the 3-day PM2.5 lag dominate Severe-class predictions; humidity and pressure are only secondary drivers.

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
    A["AirDelhi raw CSV\n74,148 / 18,537 rows"]:::data --> B["Feature Engineering\n15 features: location, time,\nweather, 8 PM lags"]:::process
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

How the three raw columns (location, time, weather) become the 15-feature vector. The same 1km × 1km grid binning does double duty: it's what makes the 1/2/3/7-day PM2.5 lag features possible, and those same grid cells are reused directly as the GNN's graph nodes in diagram 4.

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

    T & MET & LAG --> FV["15-feature vector per reading"]:::process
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

#### 5 · How the app works

The [live app](https://delhi-air-yz91.onrender.com) uses the same direct classification idea with one new classifier. It is trained once, on November and December. While the app runs, it only sees January, which it was not trained on. A square with a sensor shows its real category; the classifier fills in the rest, and leaves a square empty if no sensor is within 4 km.

```mermaid
flowchart TD
    J["January 2021 readings\nnever used in training"]:::data --> S{"Sensor in this\nsquare now?"}:::decision
    S -->|"No"| K{"Working sensor\nwithin 4 km?"}:::decision
    S -->|"Yes"| R["Show the real category"]:::keep
    K -->|"Yes"| F["Build 19 inputs\nnearby sensors, city, place,\ntime, weather"]:::process
    K -->|"No"| X["Leave the square empty"]:::risk
    A["Nov-Dec 2020 readings\nfrom 13 buses"]:::data --> B["Train once: hide sensors at\nrandom, learn to classify them"]:::process
    F & B --> M["Direct classifier\nLightGBM"]:::process
    M --> O["Category + confidence\n+ Severe alert"]:::keep
    R & O & X --> W["Map in the browser\nFastAPI + MapLibre"]:::econ
    W --> T["Test it live: switch off real sensors,\nclassify them, compare with the truth"]:::stats

    classDef data fill:#e8f0fe,stroke:#1a73e8,color:#1a3a6b
    classDef process fill:#ece8fd,stroke:#5b3eb3,color:#2e1f61
    classDef decision fill:#ece8fd,stroke:#5b3eb3,color:#2e1f61
    classDef keep fill:#e6f4ea,stroke:#137333,color:#0b4723
    classDef risk fill:#fce8e6,stroke:#c5221f,color:#6b1411
    classDef stats fill:#fef7e0,stroke:#b06000,color:#5c3c00
    classDef econ fill:#e6f4ea,stroke:#137333,color:#0b4723
```

---

## Results

### Direct Classification vs. Regression-then-Threshold

| Model | Test | Direct F1 | Regression F1 | Gap (pp) | 95% CI | Sig. |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Random Forest | Unseen places | 64.9% | 52.2% | **+12.7** | [11.1, 14.5] | ✓ |
| LightGBM | Unseen places | 64.5% | 47.1% | **+17.5** | [15.7, 19.2] | ✓ |
| XGBoost | Unseen places | 58.9% | 46.8% | **+12.1** | [10.3, 13.8] | ✓ |
| MLP | Unseen places | 52.8% | 41.8% | **+11.0** | [9.6, 12.5] | ✓ |
| Random Forest | Later dates | 30.0% | 28.9% | +1.0 | [-0.3, 2.2] | No |
| LightGBM | Later dates | 29.6% | 28.1% | **+1.5** | [0.4, 2.6] | ✓ |
| XGBoost | Later dates | 29.3% | 27.7% | **+1.6** | [0.1, 3.0] | ✓ |
| MLP | Later dates | 28.4% | 28.2% | +0.2 | [-1.3, 1.6] | No |
| Random Forest | Official* | 76.8% | 63.2% | **+13.6** | [11.9, 15.7] | ✓ |
| LightGBM | Official* | 75.0% | 51.4% | **+23.6** | [21.3, 26.2] | ✓ |
| XGBoost | Official* | 65.9% | 50.4% | **+15.5** | [13.4, 17.6] | ✓ |
| MLP | Official* | 61.6% | 41.9% | **+19.7** | [17.6, 21.9] | ✓ |

*\*The official split leaks (see below), so it flatters both methods. Macro-F1 averages five categories: Good has 4 readings in 92,685, too few to score.*

*Corrected in December 2026. An earlier version of this table had labels on the wrong rows for the Temporal and Official tests. See [Reproducibility Notes](#reproducibility-notes).*

**No model is useful on later dates.** Random Forest is right 46.9% of the time there, while always answering Very Poor is right 52.4%.

**With equal class weights.** The table above weights rare categories in the classifiers but not in the regressors. Giving both the same weights shrinks the lead in unseen places, but it stays clear. Later dates show no reliable difference.

| Model | Test | Direct F1 | Regression F1 | Gap (pp) | 95% CI | Sig. |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Random Forest | Unseen places | 64.9% | 56.8% | **+8.1** | [6.9, 9.5] | ✓ |
| LightGBM | Unseen places | 63.6% | 51.4% | **+12.3** | [10.8, 13.8] | ✓ |
| Random Forest | Later dates | 29.7% | 29.3% | +0.4 | [-0.9, 1.6] | No |
| LightGBM | Later dates | 29.2% | 29.8% | -0.6 | [-1.7, 0.5] | No |

**Share of each category found, in unseen places:**

| Category | Direct (Random Forest) | Regression (Random Forest) | Gain, all four models |
|---|:---:|:---:|:---:|
| Satisfactory | 64% | 21% | +43 to +52 pp |
| Moderately Polluted | 57% | 29% | +29 to +36 pp |
| Poor | 55% | 31% | +23 to +30 pp |
| Very Poor | 73% | 88% | -27 to -13 pp |
| Severe | 81% | 71% | +10 to +15 pp |

*Mechanism:* regression pulls predictions towards the middle of the range, so it answers Very Poor too often and misses the categories on either side. That is also why it finds more of the Very Poor readings.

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

| Feature set, unseen places | Random Forest | LightGBM |
|---|:---:|:---:|
| Place only | 19.4% | 20.4% |
| Place + earlier pollution | 40.9% | 39.1% |
| Place + weather and time | 58.2% | 53.7% |
| **All inputs** | **64.9%** | **63.6%** |

Weather and time add more than earlier pollution. Using both is best.

### Interpretability (SHAP)

**Hour-of-day and the 3-day PM2.5 lag dominate Severe-class predictions**; humidity and pressure contribute only as secondary drivers. A humidity-dependence threshold effect below ~20% relative humidity is still real and holds as a secondary finding.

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

**(b) Zero-shot "generalization gradient" — train once, no retraining.** Performance degrades from same-conditions (59.6%) → different city (50.5%) → different sensor (37.7%) → different country (16.2%/5.2%).

---

## Reproducibility Notes

<details>
<summary><strong>Fixed during internal self-audit</strong> (click to expand — full before/after in <code>leakage_and_baseline_results.md</code> §D)</summary>
<br>

| Issue | Fix | Effect |
|---|---|---|
| Adding lag features re-sorted the rows after the train/test mask and time order were made, so labels no longer matched their rows | The split marker and timestamp now travel with each row (`demo_app_v2/scripts/evaluate_models.py`) | Random Forest on the official split rose from 64.7% to 76.8%; its lead on later dates fell from 12.6 to 1.0 pp |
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

- `src/train.py`, `src/regression_baseline.py` and `src/ablation_study.py` still have the row-order bug for their `temporal` and `benchmark` options. Use the corrected scripts under [Setup & Usage](#setup--usage).
- The GNN and 24-hour results split after the re-sort, so the bug does not affect them.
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
├── console/                        # Delhi Air: map app, API, tests, classifier
├── demo_app_v2/                    # earlier Streamlit dashboard
├── render.yaml                     # puts console/ online on Render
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
<summary><strong>Reproduce the corrected results</strong></summary>

```bash
python demo_app_v2/scripts/evaluate_models.py       # direct vs regression, four models, three tests
python console/scripts/score_research_checks.py     # equal class weights, feature sets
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

**Limitations:** No model here is reliable on dates it has not seen, unless it also has readings from nearby sensors in the same hour. RF/LightGBM aren't seed-fixed project-wide. The GNN is intentionally small and minimally tuned — the RF-vs-GNN gap reflects these implementations, not a ceiling on graph methods. The 3-seed check is informative but not exhaustive. The edge-weighting ablation was scoped to one seed/horizon only. All primary results are specific to AirDelhi/Delhi-NCR's winter window — the Beijing replication supports that the *methodology* transfers, not that the *trained model* does.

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
