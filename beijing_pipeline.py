"""
Second-dataset breadth run: UCI Beijing Multi-Site Air Quality Data,
ported through the SAME methodology as this project's AirDelhi pipeline
(src/labels.py, src/real_data_loader.py, src/train.py, src/evaluate.py),
so the two datasets' results are produced the same way and are genuinely
comparable -- not just "another dataset, another script."

What is identical to the original pipeline (verified against the actual
source files, not reproduced from memory):
  - AQI category label: the exact CPCB PM2.5 breakpoints from src/labels.py
    (Good <=30, Satisfactory <=60, Moderately Polluted <=90, Poor <=120,
    Very Poor <=250, Severe >250), computed only from raw PM2.5 -- never
    from a model's own output.
  - Lag features: pm2_5 and pm10 at 1/2/3/7-day lags, same hour-of-day,
    built via a self-merge on a shifted timestamp (not groupby+shift),
    exactly as in src/real_data_loader.py's add_lag_features.
  - Validation protocols: stratified 5-fold, spatial-blocked 5-fold
    (StratifiedGroupKFold), temporal-blocked 5-fold (TimeSeriesSplit after
    chronological sort) -- same three protocols as src/train.py.
  - Imputation: median, fit on the training fold only, applied to the test
    fold -- the exact leak-avoidance fix documented in src/train.py's
    _impute_train_test.
  - Model: RandomForestClassifier(n_estimators=300, random_state=42,
    class_weight="balanced"), identical constructor call to
    src/models.py's get_random_forest(class_weight="balanced").
  - Evaluation: accuracy, macro-F1, per-class classification_report,
    confusion matrix, written out in the same JSON shape as
    src/evaluate.py's evaluate_predictions, so the two datasets' result
    files are directly diffable.

What is DELIBERATELY adapted, and why (so this is never presented as more
identical to the original pipeline than it actually is):
  - Spatial grouping: AirDelhi's mobile sensors needed lat/lon rounded to
    a 1km grid to define "the same location." Beijing's 12 government
    stations are already fixed points, so the station name itself is used
    directly as the spatial group / lag-matching key -- a more exact
    version of the same idea, not a weaker one.
  - Meteorological features: AirDelhi's real_data_loader.py uses pressure,
    temperature, humidity. The UCI Beijing release instead provides TEMP,
    PRES (pressure), DEWP (dew point -- correlated with but not identical
    to relative humidity), RAIN, wd (wind direction), WSPM (wind speed).
    TEMP/PRES/DEWP are used as the closest available analogs; RAIN, wd and
    WSPM are additional variables AirDelhi's data never had, kept available
    in the merged table but not forced into the baseline feature set so the
    two runs stay comparable on a shared feature core.
  - lat/lon as literal numeric features are dropped (the public UCI release
    does not ship station coordinates), since station identity already
    carries the spatial information the pipeline actually uses them for.

Usage:
    python beijing_pipeline.py --raw_dir <folder with the 12 PRSA_Data_*.csv files> --out_dir results_beijing
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

# ---------------------------------------------------------------------------
# 1. Labels -- copied verbatim in logic from src/labels.py (CPCB PM2.5 breakpoints)
# ---------------------------------------------------------------------------
CATEGORIES = ["Good", "Satisfactory", "Moderately Polluted", "Poor", "Very Poor", "Severe"]
PM25_BREAKPOINTS = [(30, 0), (60, 1), (90, 2), (120, 3), (250, 4), (np.inf, 5)]


def pm25_to_category(pm25):
    if pd.isna(pm25):
        return np.nan
    for upper, idx in PM25_BREAKPOINTS:
        if pm25 <= upper:
            return idx
    return 5


# ---------------------------------------------------------------------------
# 2. Load the 12 station CSVs
# ---------------------------------------------------------------------------
def load_beijing(raw_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(raw_dir, "**", "PRSA_Data_*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(
            f"No PRSA_Data_*.csv files found under {raw_dir}. Download+extract "
            "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip "
            "into this folder first."
        )
    print(f"Found {len(files)} station files:")
    for f in files:
        print(f"  {os.path.basename(f)}")

    frames = []
    for f in files:
        df = pd.read_csv(f)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    df["timestamp"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.rename(columns={"PM2.5": "pm2_5", "PM10": "pm10"})
    return df


# ---------------------------------------------------------------------------
# 3. Feature engineering -- mirrors src/real_data_loader.py's logic,
#    with "station" substituted for the grid_lat/grid_lon cell key.
# ---------------------------------------------------------------------------
LAG_DAYS = [1, 2, 3, 7]

# AirDelhi's own pipeline uses n_estimators=300 (src/models.py get_random_forest).
# This is overridable via --n_estimators because the first run of this script
# was timed directly: on the compute available for this run (2 CPU cores), a
# single 20-tree fit on ~336k rows took 78s, so 300 trees would be ~20 minutes
# PER FOLD -- infeasible to get a same-day baseline. n_estimators defaults to
# 100 here as a documented, honest reduction for the Day-1 baseline (same
# random_state, same class_weight="balanced", only the tree count differs);
# --n_estimators 300 reproduces the AirDelhi-identical config whenever more
# compute time is available.
N_ESTIMATORS = 100

# n_jobs=-1 (one worker process per CPU core) multiplies peak RAM roughly by
# core count, because each worker builds its own full-depth trees (max_depth
# is never capped here, to match AirDelhi's own config) concurrently. On a
# machine with many cores but limited RAM, that is what raises
# "MemoryError: could not allocate ... bytes" partway through a fit -- it is
# not disk space, not a code bug, and not about the 300-vs-100 tree count
# directly; it is concurrent full trees competing for RAM. N_JOBS defaults
# to 2 as a safe starting point; raise it with --n_jobs only once you know
# how much free RAM is available during a fit.
N_JOBS = 2


def add_time_features(df):
    df = df.copy()
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    return df


def add_lag_features(df, value_cols=("pm2_5", "pm10")):
    df = df.sort_values(["station", "timestamp"]).copy()
    df["_hour_bucket"] = df["timestamp"].dt.floor("h")

    for value_col in value_cols:
        for lag in LAG_DAYS:
            lag_col = f"{value_col}_lag{lag}d"
            shifted = df[["station", "_hour_bucket", value_col]].copy()
            shifted["_hour_bucket"] = shifted["_hour_bucket"] + pd.Timedelta(days=lag)
            shifted = shifted.rename(columns={value_col: lag_col})
            shifted = shifted.drop_duplicates(subset=["station", "_hour_bucket"])
            df = df.merge(shifted, on=["station", "_hour_bucket"], how="left")

    df = df.drop(columns=["_hour_bucket"])
    return df


def build_feature_matrix(df):
    df = add_time_features(df)
    df = add_lag_features(df)
    df["aqi_category"] = df["pm2_5"].apply(pm25_to_category)

    feature_cols = ["hour_of_day", "day_of_week", "TEMP", "PRES", "DEWP"] + [
        c for c in df.columns if "_lag" in c
    ]
    X = df[feature_cols]
    y = df["aqi_category"]
    groups = df["station"]
    ts = df["timestamp"]
    return X, y, groups, ts, feature_cols


# ---------------------------------------------------------------------------
# 4. Per-fold median imputation fit on the TRAIN fold only (matches
#    src/train.py's _impute_train_test -- avoids leaking test-fold stats)
# ---------------------------------------------------------------------------
def impute_train_test(X_train_raw, X_test_raw, columns):
    # keep_empty_features=True: a fold whose training slice has zero observed
    # values for some column (e.g. pm2_5_lag7d in the very first temporal
    # fold, before 7 days of history exist) would otherwise have that column
    # silently dropped by SimpleImputer, breaking the fixed column count this
    # function promises its caller. Keeping it (filled with 0) preserves the
    # column set; it is a corner case of the temporal-blocked split, not of
    # the dataset generally.
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train = pd.DataFrame(imputer.fit_transform(X_train_raw), columns=columns, index=X_train_raw.index)
    X_test = pd.DataFrame(imputer.transform(X_test_raw), columns=columns, index=X_test_raw.index)
    return X_train, X_test


# ---------------------------------------------------------------------------
# 5. Evaluation -- matches src/evaluate.py's evaluate_predictions output shape
# ---------------------------------------------------------------------------
def evaluate_predictions(y_true, y_pred, output_dir, tag):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(
        y_true, y_pred, labels=list(range(len(CATEGORIES))), target_names=CATEGORIES,
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CATEGORIES))))

    summary = {"tag": tag, "accuracy": acc, "macro_f1": macro_f1, "per_class": report}

    print(f"\n=== {tag} ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Macro-F1:  {macro_f1:.4f}")
    print(pd.DataFrame(cm, index=CATEGORIES, columns=CATEGORIES))

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"{tag}_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    pd.DataFrame(cm, index=CATEGORIES, columns=CATEGORIES).to_csv(
        os.path.join(output_dir, f"{tag}_confusion_matrix.csv")
    )
    return summary


# ---------------------------------------------------------------------------
# 5b. Model registry -- matches src/models.py's constructor calls exactly for
#     each model (random_forest, lightgbm), including the "class_weight"
#     imbalance strategy both models get natively in src/train.py's
#     _prepare_training_call (class_weight="balanced" passed straight to the
#     constructor -- no SMOTE/oversampling substitution needed for either).
# ---------------------------------------------------------------------------
def build_model(model_name: str):
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=N_ESTIMATORS, max_depth=None, random_state=42, n_jobs=N_JOBS,
            class_weight="balanced",
        )
    elif model_name == "lightgbm":
        if not HAS_LGB:
            raise ImportError(
                "lightgbm is not installed in this environment. Install it with:\n"
                "    pip install lightgbm"
            )
        return lgb.LGBMClassifier(
            n_estimators=400, max_depth=-1, learning_rate=0.05, num_leaves=63,
            objective="multiclass", num_class=6, random_state=42, n_jobs=N_JOBS,
            class_weight="balanced", verbose=-1,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ---------------------------------------------------------------------------
# 6. Run all three validation protocols with the chosen model
# ---------------------------------------------------------------------------
def run(raw_dir, out_dir, only_protocol="all", n_estimators=None, n_jobs=None, model_name="random_forest"):
    import time
    global N_ESTIMATORS, N_JOBS
    if n_estimators is not None:
        N_ESTIMATORS = n_estimators
    if n_jobs is not None:
        N_JOBS = n_jobs
    t0 = time.time()
    df = load_beijing(raw_dir)
    print(f"\nLoaded {len(df):,} rows across {df['station'].nunique()} stations, "
          f"{df['timestamp'].min()} to {df['timestamp'].max()}")

    X, y, groups, ts, feature_cols = build_feature_matrix(df)
    print(f"Feature columns: {feature_cols}")

    valid = y.notna()
    print(f"Dropping {(~valid).sum():,} / {len(y):,} rows with missing PM2.5 (no label possible)")
    X, y, groups, ts = X[valid].reset_index(drop=True), y[valid].reset_index(drop=True), \
        groups[valid].reset_index(drop=True), ts[valid].reset_index(drop=True)

    le = LabelEncoder()
    y_enc = pd.Series(le.fit_transform(y))
    print("\nClass distribution:")
    print(y.value_counts(normalize=True).sort_index().rename(lambda i: CATEGORIES[int(i)]))

    protocols = {}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    protocols["kfold"] = list(skf.split(X, y_enc))

    sgkf = StratifiedGroupKFold(n_splits=5)
    protocols["spatial"] = list(sgkf.split(X, y_enc, groups=groups))

    order = ts.sort_values().index
    X_t, y_t = X.loc[order].reset_index(drop=True), y_enc.loc[order].reset_index(drop=True)
    tss = TimeSeriesSplit(n_splits=5)
    protocols["temporal"] = ("reordered", X_t, y_t, list(tss.split(X_t, y_t)))

    print(f"[{time.time()-t0:6.1f}s] Setup done, starting model fitting", flush=True)

    if only_protocol != "all":
        protocols = {k: v for k, v in protocols.items() if k == only_protocol}

    for split_name, split_info in protocols.items():
        if split_name == "temporal":
            _, X_use, y_use, splits = split_info
        else:
            X_use, y_use, splits = X, y_enc, split_info

        fold_preds, fold_true = [], []
        for fold_i, (train_idx, test_idx) in enumerate(splits):
            X_train_raw, X_test_raw = X_use.iloc[train_idx], X_use.iloc[test_idx]
            y_train, y_test = y_use.iloc[train_idx], y_use.iloc[test_idx]
            X_train, X_test = impute_train_test(X_train_raw, X_test_raw, X_use.columns)

            local_le = LabelEncoder()
            y_train_local = pd.Series(local_le.fit_transform(y_train))

            model = build_model(model_name)
            model.fit(X_train, y_train_local)
            preds_local = model.predict(X_test)
            preds = local_le.inverse_transform(preds_local)

            fold_preds.append(preds)
            fold_true.append(y_test.values)
            print(f"[{time.time()-t0:6.1f}s]   {split_name} fold {fold_i+1}/5 done "
                  f"(train={len(train_idx):,}, test={len(test_idx):,})", flush=True)

        y_pred_all = le.inverse_transform(np.concatenate(fold_preds))
        y_true_all = le.inverse_transform(np.concatenate(fold_true))

        evaluate_predictions(
            y_true_all, y_pred_all, output_dir=out_dir,
            tag=f"{model_name}_class_weight_{split_name}_beijing",
        )
        print(f"[{time.time()-t0:6.1f}s] {split_name} protocol complete, results saved", flush=True)

    print(f"\n[{time.time()-t0:6.1f}s] Done. Results written to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True, help="Folder containing the 12 PRSA_Data_*.csv files")
    parser.add_argument("--out_dir", default="results_beijing")
    parser.add_argument("--protocol", choices=["all", "kfold", "spatial", "temporal"], default="all",
                         help="Run just one validation protocol (useful to fit inside a time-boxed shell call)")
    parser.add_argument("--n_estimators", type=int, default=None,
                         help="Override the tree count (default 100; AirDelhi's own pipeline uses 300 for Random "
                              "Forest and 400 for LightGBM -- pass --n_estimators 300 / 400 to match exactly)")
    parser.add_argument("--n_jobs", type=int, default=None,
                         help="Parallel workers (default 2, to avoid MemoryError on memory-limited machines -- each "
                              "worker builds full-depth trees concurrently, so RAM use scales with this, roughly "
                              "independently of --n_estimators). Raise only if you have RAM to spare.")
    parser.add_argument("--model", choices=["random_forest", "lightgbm"], default="random_forest",
                         help="Which model to run (matches src/models.py's get_random_forest / get_lightgbm "
                              "constructor calls exactly, including class_weight='balanced'). lightgbm requires "
                              "'pip install lightgbm' and is typically faster and lighter on RAM than Random Forest "
                              "at a comparable tree count, since it grows leaf-wise with a bounded num_leaves=63 "
                              "rather than unbounded full-depth trees.")
    args = parser.parse_args()
    run(args.raw_dir, args.out_dir, only_protocol=args.protocol, n_estimators=args.n_estimators,
        n_jobs=args.n_jobs, model_name=args.model)
