# Beyond Regression: Severity-Aware Multi-Class AQI Classification on the AirDelhi Dataset

Research Proposal — M.Tech CSE, NIT Rourkela

## 1. Problem Statement

The AirDelhi dataset (Chauhan et al., NeurIPS 2023) provides large-scale,
fine-grained PM2.5/PM10 measurements from Delhi-NCR, collected via low-cost
sensors mounted on public buses. Prior work on this dataset — including the
original benchmarking study and a subsequent deep-learning extension
(Sharma, 2025/2026) — treats air quality prediction purely as a regression
problem, converting numeric PM2.5 predictions into the standard 6-class Air
Quality Index (AQI) category scheme (Good, Satisfactory, Moderately
Polluted, Poor, Very Poor, Severe) only as a secondary, post-hoc metric.

No prior work trains classifiers directly for this 6-class categorization
task on the AirDelhi dataset. This proposal addresses that gap: we train
multiple classifiers directly on the AQI categorization objective, apply
imbalance-aware training given Delhi's pollution distribution skew toward
higher-severity classes, and evaluate using per-class metrics that expose
weaknesses masked by aggregate accuracy alone.

## 2. Related Work

### 2.1 Base Papers (AirDelhi Dataset)

**Chauhan, S., Patel, Z. B., Ranu, S., Sen, R., & Batra, N. (2023).**
AirDelhi: Fine-Grained Spatio-Temporal Particulate Matter Dataset From
Delhi For ML-Based Modeling. NeurIPS 2023, Datasets and Benchmarks Track.

Introduces the dataset (12.5M+ samples, 91 days, 559 km², bus-mounted
sensors) and benchmarks classical spatio-temporal interpolation and
forecasting models — Mean Predictor, IDW, Random Forest, XGBoost, NSGP,
GraphSage, ARIMA, N-BEATS — using 5-fold cross-validation. Key finding:
traditional ML (RF, XGBoost) outperforms deep/Bayesian alternatives on this
dataset. Best reported RMSE: 22.24 (interpolation, RF), 84.15 (forecasting,
XGBoost).

**Sharma, A. (2025/2026).** Air in Your Neighborhood: Fine-Grained AQI
Forecasting Using Mobile Sensor Data. arXiv:2506.10332.

Extends AirDelhi with GRU, RNN, GCN, GAT, and Convolutional GRU
architectures for 24-hour PM forecasting, substantially reducing RMSE
(from ~90–98 baseline to 18.9–21.8). Defines a "Test" vs "Extended"
(unseen-coordinate) evaluation split and reports 6-class AQI category
accuracy (~97–98%) as a derived metric from regression output, without
training a model directly for classification. Note: this is a solo-author
preprint (course project), not a peer-reviewed publication — cited for its
methodology and results, not institutional authority.

### 2.2 Supporting Literature

**Mustafa, M., Akhtar, M., Ahmad, A., Javaid, F., Haldar, B., & Nisar, B.
(2026).** A Hybrid Machine Learning Framework for Multi-Pollutant Air
Quality Assessment in Urban Environments. Sustainability, 18(4), 2148.

Compares RF, SVM, LSTM, and Bi-LSTM for 6-class NAQI classification on
Indian CPCB monitoring-station data (not AirDelhi). RF achieves 99.7% test
accuracy; the paper is explicit that this reflects clean threshold-based
separability of NAQI classes from pollutant concentrations rather than
genuine modeling difficulty — a caution this proposal adopts. Establishes a
strong methodological template: time-blocked (non-random) train/
validation/test splits, explicit leakage control (excluding the numeric AQI
value used to derive labels), and a full evaluation suite — macro-F1,
weighted-F1, balanced accuracy, Cohen's κ, MCC, calibration (Brier score),
and confusion-matrix analysis of adjacent-class errors.

**Verma, A., & Sharma, V. (2025).** Air Quality Index (AQI) Prediction
Using Machine Learning and Deep Learning Approaches. IJRASET, DOI:
10.22214/ijraset.2025.71616.

Compares KNN, XGBoost, and a tuned neural network on CPCB 2023 data for the
same 6-class scheme; tuned NN reaches 98.17% accuracy. Published in a
low-barrier, non-selective venue — cited for its explicitly stated research
gaps (metric inconsistency across AQI studies, limited use of
explainability methods, geographic/urban-rural bias, computational cost for
edge deployment) rather than as a methodological authority.

**Saminathan, S., & Malathy, C. (2023).** Ensemble-based classification
approach for PM2.5 concentration forecasting using meteorological data.
Frontiers in Big Data, 6, DOI: 10.3389/fdata.2023.1175259.

Addresses class imbalance directly in multiclass PM2.5 classification using
SMOTE oversampling; a Random Forest classifier with SMOTE achieved 92.4%
accuracy, a 6.3 percentage-point improvement over the same model without
balancing. This result motivates the imbalance-handling component of the
proposed methodology.

## 3. Proposed Methodology

### 3.1 Dataset and Preprocessing

> **Implementation note (added after initial data audit):** this section
> describes the *originally proposed* preprocessing, matched to Chauhan et
> al. (2023) / Sharma (2025/2026)'s raw-data pipeline. The results actually
> reported in this project use the pre-aggregated Hugging Face release
> (`sachin-iitd/DelhiPollDataset` `train.csv`/`test.csv`) directly via
> `src/real_data_loader.py`, **not** `src/preprocess.py` against raw
> per-day files. That pre-aggregated release spans **Nov 1, 2020 – Jan 30,
> 2021, all 24 hours of the day**, gridded to **1 km × 1 km × 1 hour**
> (confirmed: every timestamp in `train.csv`/`test.csv` falls exactly on
> the hour) — not the Nov 12–Jan 30 / 5:30 AM–10 PM / 30-minute window
> described below, which remains implemented in `preprocess.py` for the
> raw-file path but was not the path actually used to produce results.
> This is a preprocessing scope difference from prior work, not an error,
> but it means the "matching prior work for comparability" claim below
> applies to the original plan, not the executed pipeline, and should be
> described that way in the manuscript.

- Dataset: AirDelhi (Chauhan et al., 2023), restricted to Nov 12, 2020 –
  Jan 30, 2021 and 5:30 AM–10 PM IST, matching prior work for comparability.
  *(See implementation note above — the executed pipeline instead uses the
  full Nov 1–Jan 30, all-hours, 1-hour-grid Hugging Face release.)*
- Spatial discretization: 1 km × 1 km grid cells; temporal discretization:
  30-minute intervals; PM values averaged per spatio-temporal cell.
  *(Executed pipeline: 1-hour grid, inherited from the Hugging Face release
  — see note above.)*
- Labels: 6-class AQI category (Good, Satisfactory, Moderately Polluted,
  Poor, Very Poor, Severe) computed from PM2.5 concentration using standard
  CPCB breakpoints. Labels are computed once from raw sensor readings and
  are not derived from any model output, avoiding label leakage.

### 3.2 Feature Set

- Spatial/temporal: latitude, longitude, time-of-day, day-of-week
- Historical: lagged PM2.5/PM10 values (1-day, 2-day, 3-day, 7-day)
- Traffic proxy: distinct device (bus) count per spatio-temporal cell
- Optional: IDW-based imputation for sparse cells, following the same
  approach used in prior work to keep results comparable

### 3.3 Models

- Random Forest Classifier
- XGBoost / LightGBM Classifier
- A compact feed-forward neural network (softmax output, 6-way
  classification)

All models are trained directly on the classification objective
(cross-entropy / Gini impurity), in contrast to prior AirDelhi-based work
which trains for regression and derives classification labels afterward.

### 3.4 Handling Class Imbalance

Delhi's PM distribution is skewed toward higher-severity categories. Two
approaches will be compared:

- Class-weighted loss functions (primary method)
- SMOTE-based oversampling (secondary/ablation comparison), following the
  approach and result reported by Saminathan & Malathy (2023)

### 3.5 Train/Test Split

K-fold cross-validation (K=5), consistent with the original AirDelhi
benchmarking protocol, to preserve comparability with baseline numbers. As
an additional robustness check, a sparse-vs-dense coverage split will
optionally be constructed from the dataset's own spatial coverage heat map
(locations with fewer than 2 readings/day vs. well-covered locations) —
this split is our own construction, not drawn from any cited paper, and
will be clearly labeled as such.

### 3.6 Evaluation Metrics

- Overall accuracy (for direct comparability with prior AirDelhi-based work)
- Per-class precision, recall, and F1-score
- Macro-averaged F1
- Confusion matrix, with specific attention to adjacent-class errors (e.g.,
  Very Poor vs. Severe)

## 4. Expected Contribution

This work will be the first to train classifiers directly for AQI
categorization on the AirDelhi dataset, rather than deriving classification
performance as a byproduct of regression. It will additionally provide a
class-imbalance-aware evaluation that reveals per-category model behavior —
particularly for rare but high-consequence categories such as Severe —
which is not addressed by any existing AirDelhi-based publication.

## 5. References

1. Chauhan, S., Patel, Z. B., Ranu, S., Sen, R., & Batra, N. (2023).
   AirDelhi: Fine-Grained Spatio-Temporal Particulate Matter Dataset From
   Delhi For ML-Based Modeling. *Advances in Neural Information Processing
   Systems*, 36, 75455–75468.
2. Sharma, A. (2025). Air in Your Neighborhood: Fine-Grained AQI
   Forecasting Using Mobile Sensor Data. arXiv:2506.10332.
3. Mustafa, M., Akhtar, M., Ahmad, A., Javaid, F., Haldar, B., & Nisar, B.
   (2026). A Hybrid Machine Learning Framework for Multi-Pollutant Air
   Quality Assessment in Urban Environments. *Sustainability*, 18(4), 2148.
4. Verma, A., & Sharma, V. (2025). Air Quality Index (AQI) Prediction Using
   Machine Learning and Deep Learning Approaches. *IJRASET*. DOI:
   10.22214/ijraset.2025.71616.
5. Saminathan, S., & Malathy, C. (2023). Ensemble-based classification
   approach for PM2.5 concentration forecasting using meteorological data.
   *Frontiers in Big Data*, 6. DOI: 10.3389/fdata.2023.1175259.
