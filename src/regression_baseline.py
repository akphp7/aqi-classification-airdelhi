"""
Train and evaluate regression models on PM2.5, then convert predicted values
to AQI categories post-hoc using CPCB breakpoints. This is the standard
baseline (Regression-then-Threshold) used in prior AirDelhi work.

Usage:
    python -m src.regression_baseline --data data/raw/train.csv --impute median
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.evaluate import evaluate_predictions
from src.real_data_loader import load_split
from src.labels import pm25_to_category

N_FOLDS = 5


def get_regressors():
    regressors = {}

    # 1. Random Forest Regressor
    from sklearn.ensemble import RandomForestRegressor
    regressors["random_forest"] = lambda: RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
    )

    # 2. XGBoost Regressor
    try:
        import xgboost as xgb
        regressors["xgboost"] = lambda: xgb.XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            eval_metric="rmse",
        )
    except ImportError:
        print("XGBoost not installed. Skipping XGBoost Regressor.")

    # 3. LightGBM Regressor
    try:
        import lightgbm as lgb
        regressors["lightgbm"] = lambda: lgb.LGBMRegressor(
            n_estimators=400,
            max_depth=-1,
            learning_rate=0.05,
            num_leaves=63,
            objective="regression",
            random_state=42,
            n_jobs=-1,
        )
    except ImportError:
        print("LightGBM not installed. Skipping LightGBM Regressor.")

    # 4. MLP Regressor
    # Same scale-sensitivity issue as the MLP classifier in models.py --
    # wrap in a Pipeline with StandardScaler, fit fresh per training fold.
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    regressors["mlp"] = lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=200,
            early_stopping=True,
            random_state=42,
        )),
    ])

    return regressors


def build_feature_matrix_with_numeric(df: pd.DataFrame, use_lags: bool = True):
    from src.real_data_loader import add_time_features, add_lag_features
    from src.labels import add_aqi_category

    df = add_time_features(df)
    if use_lags:
        df = add_lag_features(df)

    feature_cols = [
        "lat",
        "lon",
        "hour",
        "day_of_week",
        "pressure",
        "temperature",
        "humidity",
    ]
    if use_lags:
        feature_cols += [c for c in df.columns if "_lag" in c]

    df = add_aqi_category(df, pm_col="pm2_5", out_col="aqi_category")
    df = df.reset_index(drop=True)

    X = df[feature_cols]
    y = df["aqi_category"]
    y_numeric = df["pm2_5"]
    return X, y, y_numeric, feature_cols, df


def _impute_train_test(X_train_raw, X_test_raw, columns):
    """
    Fit SimpleImputer(median) on the TRAINING split only, then transform
    both train and test with those statistics. See train.py's identical
    helper for why this replaced the previous full-dataset-before-split fit.
    """
    from sklearn.impute import SimpleImputer

    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(
        imputer.fit_transform(X_train_raw), columns=columns, index=X_train_raw.index
    )
    X_test = pd.DataFrame(
        imputer.transform(X_test_raw), columns=columns, index=X_test_raw.index
    )
    return X_train, X_test


def run(data_path: str, output_dir: str = "results", impute_strategy: str = "median", split_strategy: str = "kfold", test_path: str = None):
    # 1. Benchmark Split Strategy (train.csv / test.csv official split)
    if split_strategy == "benchmark":
        if not test_path or not os.path.exists(test_path):
            raise ValueError(f"test_path is required and must exist for benchmark strategy (got: {test_path})")

        df_train = load_split(data_path)
        df_test = load_split(test_path)

        # Tag so we can split back after computing lag features
        df_train["_is_test"] = False
        df_test["_is_test"] = True
        df_all = pd.concat([df_train, df_test], ignore_index=True)

        X_all, y_all, y_all_numeric, feature_cols, df_all = build_feature_matrix_with_numeric(df_all)
        is_test_mask = df_all["_is_test"].values

        if impute_strategy == "drop":
            mask = X_all.notna().all(axis=1) & y_all.notna() & y_all_numeric.notna()
            X_all = X_all[mask].reset_index(drop=True)
            y_all = y_all[mask].reset_index(drop=True)
            y_all_numeric = y_all_numeric[mask].reset_index(drop=True)
            is_test_mask = is_test_mask[mask.values]
            X_train = X_all[~is_test_mask].reset_index(drop=True)
            y_train_num = y_all_numeric[~is_test_mask].reset_index(drop=True)
            X_test = X_all[is_test_mask].reset_index(drop=True)
            y_test_cat = y_all[is_test_mask].reset_index(drop=True)
        elif impute_strategy == "median":
            X_train_raw = X_all[~is_test_mask].reset_index(drop=True)
            X_test_raw = X_all[is_test_mask].reset_index(drop=True)
            y_train_num = y_all_numeric[~is_test_mask].reset_index(drop=True)
            y_test_cat = y_all[is_test_mask].reset_index(drop=True)
            X_train, X_test = _impute_train_test(X_train_raw, X_test_raw, X_all.columns)

        print(f"\n--- Benchmark Split (Regression): Train on {len(X_train):,} rows, Test on {len(X_test):,} rows ---")
        print("(median imputer fit on training rows only, then applied to test rows)")

        regressors = get_regressors()
        for model_name, get_model in regressors.items():
            model = get_model()
            model.fit(X_train, y_train_num)
            preds_num = model.predict(X_test)
            preds_cat = pd.Series(preds_num).apply(pm25_to_category).values

            evaluate_predictions(
                y_test_cat.values, preds_cat, output_dir=output_dir, tag=f"{model_name}_regression_derived_benchmark"
            )
        return

    # 2. Cross-Validation Split Strategies (kfold, spatial, temporal)
    df = load_split(data_path)
    if split_strategy == "temporal":
        df = df.sort_values("timestamp").reset_index(drop=True)

    X, y, y_numeric, feature_cols, df = build_feature_matrix_with_numeric(df)

    n_before = len(X)
    if impute_strategy == "drop":
        mask = X.notna().all(axis=1) & y.notna() & y_numeric.notna()
        X = X[mask].reset_index(drop=True)
        y = y[mask].reset_index(drop=True)
        y_numeric = y_numeric[mask].reset_index(drop=True)
        print(f"Dropped {n_before - len(X):,} / {n_before:,} rows with missing features "
              f"({len(X):,} remaining)")
    elif impute_strategy == "median":
        print(f"Using per-fold median imputation (fit on the training fold only, "
              f"retaining all {n_before:,} rows) -- avoids leaking test-fold statistics "
              f"into imputed training values")

    if split_strategy == "kfold":
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
        splits = list(skf.split(X, y))
        print(f"\n--- Running 5-Fold Stratified CV (Regression, {len(X):,} rows) ---")
    elif split_strategy == "spatial":
        from sklearn.model_selection import StratifiedGroupKFold
        sgkf = StratifiedGroupKFold(n_splits=5)
        spatial_groups = (X['lat'].round(1).astype(str) + "_" + X['lon'].round(1).astype(str))
        splits = list(sgkf.split(X, y, groups=spatial_groups))
        print(f"\n--- Running 5-Fold Spatial-Blocked CV (Regression, {len(X):,} rows, unseen coordinates) ---")
    elif split_strategy == "temporal":
        from sklearn.model_selection import TimeSeriesSplit
        tss = TimeSeriesSplit(n_splits=5)
        splits = list(tss.split(X, y))
        print(f"\n--- Running 5-Fold Temporal CV (Regression, {len(X):,} rows) ---")
    else:
        raise ValueError(f"Unknown split strategy: {split_strategy}")

    regressors = get_regressors()
    for model_name, get_model in regressors.items():
        fold_preds_cat, fold_true_cat = [], []

        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            X_train_raw, X_test_raw = X.iloc[train_idx], X.iloc[test_idx]
            y_train_num = y_numeric.iloc[train_idx]
            y_test_cat = y.iloc[test_idx]

            if impute_strategy == "median":
                X_train, X_test = _impute_train_test(X_train_raw, X_test_raw, X.columns)
            else:
                X_train, X_test = X_train_raw, X_test_raw

            model = get_model()
            model.fit(X_train, y_train_num)
            preds_num = model.predict(X_test)
            preds_cat = pd.Series(preds_num).apply(pm25_to_category).values

            fold_preds_cat.append(preds_cat)
            fold_true_cat.append(y_test_cat.values)

        y_pred_all = np.concatenate(fold_preds_cat)
        y_true_all = np.concatenate(fold_true_cat)

        evaluate_predictions(
            y_true_all, y_pred_all, output_dir=output_dir, tag=f"{model_name}_regression_derived_{split_strategy}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to train.csv (real AirDelhi split)")
    parser.add_argument("--test_data", default="data/raw/test.csv", help="Path to test.csv (only used in benchmark strategy)")
    parser.add_argument(
        "--impute",
        choices=["drop", "median"],
        default="median",
        help="How to handle missing lag and weather features (drop or median imputation)",
    )
    parser.add_argument(
        "--split_strategy",
        choices=["benchmark", "kfold", "spatial", "temporal"],
        default="kfold",
        help="Spatio-temporal split strategy for validation",
    )
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    run(args.data, args.output, args.impute, args.split_strategy, args.test_data)
