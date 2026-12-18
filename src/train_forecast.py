"""
Month 3 deliverable, per the SUBMITTED Research Project I proposal (S.No.5
Abstract / S.No.6 Plan of Work, NIT Rourkela CS6995 submission form): the
matched 24-hour-ahead forecasting extension.

Everything else in this codebase so far -- Phase 0 (train.py,
regression_baseline.py) and the graph work (train_gnn.py,
train_gnn_spatial.py, gnn_k_sensitivity.py) -- evaluates the SAME-TIMESTAMP
task: features and label come from the same moment. This script asks the
other question the submitted abstract explicitly promises: can this
project's already-audited direct-classification approach predict a
location's AQI category `horizon_hours` in advance, using only information
that would genuinely be available at forecast time -- and does the
direct-vs-regression advantage Phase 0 already found change with lead time?

Two design choices flow directly from "genuinely available at forecast
time," both named in the submitted abstract text:

  - Lag-only feature set: contemporaneous pressure/temperature/humidity are
    DROPPED. Phase 0's same-timestamp pipeline can use them because the
    label and the weather reading are from the same instant; a real
    24h-ahead forecast does not have tomorrow's weather at a location
    without a separate weather forecast this project doesn't have, so
    keeping them would silently leak future information into the feature
    set. What survives: location (lat/lon), the FORECAST TARGET's own
    hour-of-day/day-of-week (calendar facts, knowable in advance -- not
    observations), and the existing backward-looking PM lag columns
    (already computed relative to the CURRENT row, so still legitimately
    historical).

  - Embargo-gap temporal CV: plain TimeSeriesSplit (used elsewhere in this
    project, e.g. train.py --split_strategy temporal) is not sufficient
    once the label is shifted forward in time. A training row sitting
    right at the train/test boundary has a target `horizon_hours` in its
    OWN future -- if that target's timestamp falls inside the test period,
    the model would be trained on an outcome that the test fold exists to
    hold out. The fix (embargo_split below) is a purged/embargo scheme:
    drop any training row whose forecast-target time falls at or after the
    test fold's start. Default embargo width equals the forecast horizon,
    which is exactly sufficient to close that specific leak channel (a
    wider buffer would be more conservative but would also throw away
    training data for no additional protection against THIS leak).

Deliberately NOT covered here, matching the submitted plan's own
sequencing ("evaluated on the best baseline model(s) [tree/MLP],
extended to the graph model only if ahead of schedule"): this script is
tabular-only (Random Forest / XGBoost / LightGBM / MLP, both direct and
regression-then-threshold). A graph-model forecasting variant is a
separate, later step, not started here -- see the project's open punch
list, not this file.

Usage:
    python -m src.train_forecast --data data/raw/train.csv --horizon_hours 24
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder

from src.evaluate import evaluate_predictions
from src.labels import add_aqi_category, pm25_to_category
from src.models import MODEL_REGISTRY
from src.real_data_loader import KM_PER_DEG_LAT, KM_PER_DEG_LON, add_lag_features, load_split
from src.regression_baseline import get_regressors
from src.train import _impute_train_test, _prepare_training_call

N_FOLDS = 5
HORIZON_HOURS = 24
# Must be >= HORIZON_HOURS (see module docstring: this is what closes the
# forecast-horizon leak). Kept EQUAL to it by default rather than a larger,
# more conservative buffer, to keep as much training data as the horizon
# being tested actually allows.
EMBARGO_HOURS = HORIZON_HOURS


def add_forecast_target(df: pd.DataFrame, horizon_hours: int, pm_col: str = "pm2_5") -> pd.DataFrame:
    """
    Build the y(t + horizon_hours) label at the SAME 1km grid cell as each
    row's own features -- the mirror image of real_data_loader.py's
    add_lag_features (which shifts a value BACKWARD N days to become a lag
    feature of the current row; this shifts pm2_5 FORWARD by horizon_hours
    to become the current row's forecast target instead). Uses the same
    grid-cell definition as add_lag_features so the join is consistent with
    the rest of the pipeline.
    """
    df = df.copy()
    df["grid_lat"] = ((df["lat"] * KM_PER_DEG_LAT).round(0) / KM_PER_DEG_LAT).astype("float32")
    df["grid_lon"] = ((df["lon"] * KM_PER_DEG_LON).round(0) / KM_PER_DEG_LON).astype("float32")
    grid_cols = ["grid_lat", "grid_lon"]

    df["_hour_bucket"] = df["timestamp"].dt.floor("h")

    future = df[grid_cols + ["_hour_bucket", pm_col]].copy()
    future["_hour_bucket"] = future["_hour_bucket"] - pd.Timedelta(hours=horizon_hours)
    future = future.rename(columns={pm_col: f"{pm_col}_future"})
    future = future.drop_duplicates(subset=grid_cols + ["_hour_bucket"])

    df = df.merge(future, on=grid_cols + ["_hour_bucket"], how="left")
    df = df.drop(columns=["grid_lat", "grid_lon", "_hour_bucket"])
    return df


def build_forecast_feature_matrix(df: pd.DataFrame, horizon_hours: int = HORIZON_HOURS):
    """
    Lag-only feature set (see module docstring). Returns X, y (categorical
    forecast target), y_numeric (the raw future PM2.5, for the regression
    baseline below), feature_cols, and the row-aligned timestamps of each
    row's OWN observation time (used by embargo_split, not the target time).
    """
    df = add_lag_features(df)  # existing backward-looking PM lag columns, relative to each row's own timestamp
    df = add_forecast_target(df, horizon_hours=horizon_hours, pm_col="pm2_5")

    target_time = df["timestamp"] + pd.Timedelta(hours=horizon_hours)
    df["target_hour"] = target_time.dt.hour + target_time.dt.minute / 60.0
    df["target_day_of_week"] = target_time.dt.dayofweek

    df = add_aqi_category(df, pm_col="pm2_5_future", out_col="aqi_category_forecast")

    feature_cols = ["lat", "lon", "target_hour", "target_day_of_week"]
    feature_cols += [c for c in df.columns if "_lag" in c]

    X = df[feature_cols].reset_index(drop=True)
    y = df["aqi_category_forecast"].reset_index(drop=True)
    y_numeric = df["pm2_5_future"].reset_index(drop=True)
    timestamps = df["timestamp"].reset_index(drop=True)
    return X, y, y_numeric, feature_cols, timestamps


def embargo_split(timestamps: pd.Series, n_splits: int = N_FOLDS, embargo_hours: int = EMBARGO_HOURS):
    """
    TimeSeriesSplit on chronologically-sorted row order, then purge any
    training row whose OWN timestamp falls within embargo_hours of the
    test fold's start -- i.e. whose forecast target could land inside the
    test period (see module docstring). add_lag_features leaves rows
    grouped by grid cell rather than strictly time-sorted, so this sorts
    explicitly via argsort rather than assuming input row order is
    chronological.

    Returns a list of (train_idx, test_idx, n_purged) tuples of POSITIONAL
    indices into the (arbitrarily-ordered) `timestamps` input.
    """
    order = np.argsort(timestamps.values)
    ts_sorted = timestamps.values[order]
    tss = TimeSeriesSplit(n_splits=n_splits)

    splits = []
    for train_pos, test_pos in tss.split(np.zeros(len(ts_sorted))):
        test_start = pd.Timestamp(ts_sorted[test_pos[0]])
        embargo_cutoff = test_start - pd.Timedelta(hours=embargo_hours)
        keep = ts_sorted[train_pos] < np.datetime64(embargo_cutoff)
        purged_train_pos = train_pos[keep]
        n_purged = len(train_pos) - len(purged_train_pos)
        splits.append((order[purged_train_pos], order[test_pos], n_purged))
    return splits


def _paired_bootstrap_macro_f1_diff(y_true, y_pred_a, y_pred_b, n_boot: int = 1000, seed: int = 42):
    """
    Paired bootstrap on macro-F1(a) - macro-F1(b). Mirrors
    train_gnn_spatial.py's helper of the same name (duplicated here rather
    than imported, to keep this tabular-only script independent of the
    GNN module's torch dependency) -- factoring this into evaluate.py as a
    shared utility is a reasonable follow-up, not done here to avoid
    touching an existing file as part of this change.

    Valid only when y_pred_a and y_pred_b are predictions on the EXACT SAME
    rows in the SAME order, which holds here since both the direct and
    regression-then-threshold models below are evaluated on the identical
    embargo_split folds.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    observed = f1_score(y_true, y_pred_a, average="macro") - f1_score(y_true, y_pred_b, average="macro")

    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1_a = f1_score(y_true[idx], y_pred_a[idx], average="macro")
        f1_b = f1_score(y_true[idx], y_pred_b[idx], average="macro")
        diffs[i] = f1_a - f1_b

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    frac_le_0 = float(np.mean(diffs <= 0))
    return observed * 100, ci_low * 100, ci_high * 100, frac_le_0


def run(data_path: str, horizon_hours: int, embargo_hours: int, output_dir: str, imbalance: str):
    print(f"Loading {data_path} ...")
    df = load_split(data_path)

    X, y, y_numeric, feature_cols, timestamps = build_forecast_feature_matrix(df, horizon_hours=horizon_hours)

    n_before = len(X)
    mask = (y.notna() & y_numeric.notna()).to_numpy()
    X = X[mask].reset_index(drop=True)
    y = y[mask].reset_index(drop=True)
    y_numeric = y_numeric[mask].reset_index(drop=True)
    timestamps = timestamps[mask].reset_index(drop=True)
    print(f"Dropped {n_before - len(X):,} / {n_before:,} rows with no reading {horizon_hours}h ahead "
          f"at the same grid cell ({len(X):,} remaining)")

    le = LabelEncoder()
    y_encoded = pd.Series(le.fit_transform(y))

    splits = embargo_split(timestamps, n_splits=N_FOLDS, embargo_hours=embargo_hours)
    print(f"\n--- {horizon_hours}h-ahead forecast, {N_FOLDS}-fold embargo-gap temporal CV "
          f"(embargo={embargo_hours}h) ---")

    fold_data = []
    for fold_idx, (train_idx, test_idx, n_purged) in enumerate(splits):
        print(f"  fold {fold_idx + 1}/{N_FOLDS}: {len(train_idx):,} train / {len(test_idx):,} test rows "
              f"({n_purged:,} training rows purged by the embargo gap)")
        X_train_raw, X_test_raw = X.iloc[train_idx], X.iloc[test_idx]
        X_train, X_test = _impute_train_test(X_train_raw, X_test_raw, X.columns)
        fold_data.append((X_train, X_test, train_idx, test_idx))

    # --- Direct classification ---
    direct_preds_by_model = {}
    for model_name, get_model in MODEL_REGISTRY.items():
        try:
            _ = get_model()
        except ImportError as e:
            print(f"\nSkipping {model_name}: {e}")
            continue

        fold_preds, fold_true = [], []
        for X_train, X_test, train_idx, test_idx in fold_data:
            y_train, y_test = y_encoded.iloc[train_idx], y_encoded.iloc[test_idx]
            local_le = LabelEncoder()
            y_train_local = pd.Series(local_le.fit_transform(y_train))

            model, X_train_res, y_train_res, fit_kwargs = _prepare_training_call(
                model_name, get_model, imbalance, X_train, y_train_local
            )
            model.fit(X_train_res, y_train_res, **fit_kwargs)
            preds_local = model.predict(X_test)
            preds = local_le.inverse_transform(preds_local)

            fold_preds.append(preds)
            fold_true.append(y_test.values)

        y_pred_all = le.inverse_transform(np.concatenate(fold_preds))
        y_true_all = le.inverse_transform(np.concatenate(fold_true))

        tag = f"{model_name}_{imbalance}_forecast{horizon_hours}h_direct"
        evaluate_predictions(y_true_all, y_pred_all, output_dir=output_dir, tag=tag)
        direct_preds_by_model[model_name] = (y_true_all, y_pred_all)

    # --- Regression-then-threshold, same horizon, same embargo splits ---
    regression_preds_by_model = {}
    regressors = get_regressors()
    for model_name, get_model in regressors.items():
        fold_preds_cat, fold_true_cat = [], []
        for X_train, X_test, train_idx, test_idx in fold_data:
            y_train_num = y_numeric.iloc[train_idx]
            y_test_cat = y.iloc[test_idx]

            model = get_model()
            model.fit(X_train, y_train_num)
            preds_num = model.predict(X_test)
            preds_cat = pd.Series(preds_num).apply(pm25_to_category).values

            fold_preds_cat.append(preds_cat)
            fold_true_cat.append(y_test_cat.values)

        y_pred_all = np.concatenate(fold_preds_cat)
        y_true_all = np.concatenate(fold_true_cat)

        tag = f"{model_name}_regression_derived_forecast{horizon_hours}h"
        evaluate_predictions(y_true_all, y_pred_all, output_dir=output_dir, tag=tag)
        regression_preds_by_model[model_name] = (y_true_all, y_pred_all)

    # --- The comparison the submitted abstract actually promises: does the
    # direct-vs-regression advantage found in Phase 0 (same timestamp) hold,
    # shrink, or grow at a real forecast horizon? Paired bootstrap on
    # macro-F1, same discipline as train_gnn_spatial.py's headline stats. ---
    print(f"\n=== Direct vs. Regression-then-Threshold at {horizon_hours}h horizon (macro-F1) ===")
    gap_rows = []
    for model_name in direct_preds_by_model:
        if model_name not in regression_preds_by_model:
            continue
        y_true_direct, y_pred_direct = direct_preds_by_model[model_name]
        y_true_reg, y_pred_reg = regression_preds_by_model[model_name]
        if not np.array_equal(y_true_direct, y_true_reg):
            print(f"  {model_name}: skipping paired stats -- true-label arrays don't align "
                  f"(should not happen, since both use the same embargo_split folds)")
            continue

        f1_direct = f1_score(y_true_direct, y_pred_direct, average="macro")
        f1_reg = f1_score(y_true_reg, y_pred_reg, average="macro")
        gap_pp, ci_low, ci_high, frac_le_0 = _paired_bootstrap_macro_f1_diff(
            y_true_direct, y_pred_direct, y_pred_reg
        )
        sig = "significant" if (ci_low > 0 or ci_high < 0) else "NOT significant (95% CI includes 0)"
        print(f"  {model_name}: direct={f1_direct*100:.2f}%  regression={f1_reg*100:.2f}%  "
              f"gap={gap_pp:+.2f}pp  95% CI [{ci_low:+.2f}, {ci_high:+.2f}]pp  -> {sig}")
        gap_rows.append({
            "model": model_name, "horizon_hours": horizon_hours,
            "direct_macro_f1": f1_direct, "regression_macro_f1": f1_reg,
            "gap_pp": gap_pp, "ci_low_pp": ci_low, "ci_high_pp": ci_high,
            "frac_bootstrap_diff_le_0": frac_le_0, "significant": bool(ci_low > 0 or ci_high < 0),
        })

    os.makedirs(output_dir, exist_ok=True)
    gap_path = os.path.join(output_dir, f"forecast{horizon_hours}h_direct_vs_regression_gap.csv")
    pd.DataFrame(gap_rows).to_csv(gap_path, index=False)
    print(f"\nSaved: {gap_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to train.csv (real AirDelhi split)")
    parser.add_argument("--horizon_hours", type=int, default=HORIZON_HOURS,
                         help="How far ahead to forecast (submitted proposal: 24)")
    parser.add_argument("--embargo_hours", type=int, default=None,
                         help="Embargo width; defaults to --horizon_hours if not set (see module docstring "
                              "for why it must be >= horizon_hours)")
    parser.add_argument("--imbalance", choices=["none", "class_weight", "smote"], default="class_weight")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    embargo_hours = args.embargo_hours if args.embargo_hours is not None else args.horizon_hours
    if embargo_hours < args.horizon_hours:
        raise ValueError(
            f"--embargo_hours ({embargo_hours}) must be >= --horizon_hours ({args.horizon_hours}) "
            "or forecast-horizon leakage across the train/test boundary is not actually closed."
        )
    run(args.data, args.horizon_hours, embargo_hours, args.output, args.imbalance)
