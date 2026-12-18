"""
Train and evaluate direct AQI classifiers with K-fold cross-validation,
using the real AirDelhi train.csv (from Hugging Face:
sachin-iitd/DelhiPollDataset).

Usage:
    python -m src.train --data data/raw/train.csv --imbalance class_weight
    python -m src.train --data data/raw/train.csv --imbalance smote
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from src.evaluate import evaluate_predictions
from src.real_data_loader import load_split, build_feature_matrix
from src.models import MODEL_REGISTRY

N_FOLDS = 5


def get_resampled(X_train, y_train, method: str):
    if method == "smote":
        from imblearn.over_sampling import SMOTE

        # Calculate the size of the smallest class in the current training fold
        class_counts = pd.Series(y_train).value_counts()
        min_samples = class_counts.min()

        # SMOTE requires k_neighbors <= min_samples - 1.
        # If any class has only 1 sample, we fallback to k_neighbors=1 (will warn/duplicate).
        k_neighbors = min(5, max(1, min_samples - 1))

        sm = SMOTE(random_state=42, k_neighbors=k_neighbors)
        return sm.fit_resample(X_train, y_train)
    return X_train, y_train


def _impute_train_test(X_train_raw, X_test_raw, columns):
    """
    Fit SimpleImputer(median) on the TRAINING split only, then transform
    both train and test with those statistics.

    NOTE: earlier versions of this pipeline fit the imputer on the full
    dataset (train+test, or all CV folds combined) before splitting, which
    leaks test-fold statistics into the values used to fill missing
    training features -- a small-scale version of the same spatiotemporal
    leakage this project's spatial/temporal splits were built to catch.
    This helper fixes that for every split strategy (kfold, spatial,
    temporal, benchmark) so the fix is applied consistently rather than
    selectively.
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


def _prepare_training_call(model_name, get_model, imbalance, X_train, y_train):
    """
    Returns (model, X_fit, y_fit, fit_kwargs) for a given model + imbalance
    strategy. Implemented ONCE, used by both the benchmark path and the
    CV path below -- this replaces logic that used to be hand-duplicated
    in both places, which is how "class_weight" ended up only ever wired
    up correctly for random_forest (fixed in this pass; see
    leakage_and_baseline_results.md for the audit history).

    Each model gets "class_weight" imbalance handling the way its own
    library actually supports weighting -- these are NOT interchangeable,
    so the branches below are deliberately different per model, not a bug:
      - random_forest, lightgbm: native class_weight="balanced" constructor arg
      - xgboost: XGBClassifier has no class_weight constructor arg at all;
        balanced weights are computed and passed as sample_weight at
        fit() time instead
      - mlp: sklearn's MLPClassifier supports neither class_weight nor
        sample_weight (a real library limitation, not an oversight here),
        so "class_weight" mode instead applies random oversampling to the
        training fold before fitting -- the closest available equivalent
        for this model type. This is a documented substitution: it should
        be described as "oversampling used in place of class weighting for
        MLP" wherever MLP's class_weight results are reported, not as
        identical treatment to the other three models.
    """
    fit_kwargs = {}

    if imbalance == "smote":
        X_fit, y_fit = get_resampled(X_train, y_train, "smote")
        model = get_model()

    elif imbalance == "class_weight":
        if model_name in ("random_forest", "lightgbm"):
            model = get_model(class_weight="balanced")
            X_fit, y_fit = X_train, y_train
        elif model_name == "xgboost":
            model = get_model()
            X_fit, y_fit = X_train, y_train
            fit_kwargs["sample_weight"] = compute_sample_weight("balanced", y_train)
        elif model_name == "mlp":
            from imblearn.over_sampling import RandomOverSampler
            ros = RandomOverSampler(random_state=42)
            X_fit, y_fit = ros.fit_resample(X_train, y_train)
            model = get_model()
        else:
            model = get_model()
            X_fit, y_fit = X_train, y_train

    else:  # "none"
        model = get_model()
        X_fit, y_fit = X_train, y_train

    return model, X_fit, y_fit, fit_kwargs


def run(data_path: str, imbalance: str, output_dir: str = "results", impute_strategy: str = "median", split_strategy: str = "kfold", test_path: str = None):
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

        X_all, y_all, feature_cols = build_feature_matrix(df_all)
        is_test_mask = df_all["_is_test"].values

        if impute_strategy == "drop":
            mask = X_all.notna().all(axis=1) & y_all.notna()
            X_all = X_all[mask].reset_index(drop=True)
            y_all = y_all[mask].reset_index(drop=True)
            is_test_mask = is_test_mask[mask.values]
            X_train = X_all[~is_test_mask].reset_index(drop=True)
            y_train = y_all[~is_test_mask].reset_index(drop=True)
            X_test = X_all[is_test_mask].reset_index(drop=True)
            y_test = y_all[is_test_mask].reset_index(drop=True)
        elif impute_strategy == "median":
            X_train_raw = X_all[~is_test_mask].reset_index(drop=True)
            X_test_raw = X_all[is_test_mask].reset_index(drop=True)
            y_train = y_all[~is_test_mask].reset_index(drop=True)
            y_test = y_all[is_test_mask].reset_index(drop=True)
            X_train, X_test = _impute_train_test(X_train_raw, X_test_raw, X_all.columns)

        print(f"\n--- Benchmark Split: Train on {len(X_train):,} rows, Test on {len(X_test):,} rows ---")
        print("(median imputer fit on training rows only, then applied to test rows)")

        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        le.fit(y_all)
        y_train_enc = pd.Series(le.transform(y_train))
        y_test_enc = pd.Series(le.transform(y_test))

        for model_name, get_model in MODEL_REGISTRY.items():
            try:
                _ = get_model()
            except ImportError as e:
                print(f"\nSkipping {model_name}: {e}")
                continue

            model, X_tr, y_tr, fit_kwargs = _prepare_training_call(
                model_name, get_model, imbalance, X_train, y_train_enc
            )
            model.fit(X_tr, y_tr, **fit_kwargs)
            preds_enc = model.predict(X_test)
            preds = le.inverse_transform(preds_enc)

            evaluate_predictions(
                y_test.values, preds, output_dir=output_dir, tag=f"{model_name}_{imbalance}_benchmark"
            )
        return

    # 2. Cross-Validation Split Strategies (kfold, spatial, temporal)
    df = load_split(data_path)
    if split_strategy == "temporal":
        # Sort chronologically before building lags so TimeSeriesSplit matches time sequence
        df = df.sort_values("timestamp").reset_index(drop=True)

    X, y, feature_cols = build_feature_matrix(df)

    n_before = len(X)
    if impute_strategy == "drop":
        mask = X.notna().all(axis=1) & y.notna()
        X, y = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)
        print(f"Dropped {n_before - len(X):,} / {n_before:,} rows with missing lag features "
              f"({len(X):,} remaining)")
    elif impute_strategy == "median":
        print(f"Using per-fold median imputation (fit on the training fold only, "
              f"retaining all {n_before:,} rows) -- avoids leaking test-fold statistics "
              f"into imputed training values")

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_encoded = pd.Series(le.fit_transform(y))

    # NOTE: split grouping/ordering below uses X['lat']/X['lon']/timestamps, which
    # are never missing, so it is safe to compute splits on the pre-imputation X.
    if split_strategy == "kfold":
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
        splits = list(skf.split(X, y_encoded))
        print(f"\n--- Running 5-Fold Stratified CV ({len(X):,} rows) ---")
    elif split_strategy == "spatial":
        from sklearn.model_selection import StratifiedGroupKFold
        sgkf = StratifiedGroupKFold(n_splits=5)
        # Round coordinates to 1 decimal place (~11km zones) to define spatial groups
        spatial_groups = (X['lat'].round(1).astype(str) + "_" + X['lon'].round(1).astype(str))
        splits = list(sgkf.split(X, y_encoded, groups=spatial_groups))
        print(f"\n--- Running 5-Fold Spatial-Blocked CV ({len(X):,} rows, unseen coordinates) ---")
    elif split_strategy == "temporal":
        from sklearn.model_selection import TimeSeriesSplit
        tss = TimeSeriesSplit(n_splits=5)
        splits = list(tss.split(X, y_encoded))
        print(f"\n--- Running 5-Fold Temporal (Time-Blocked) CV ({len(X):,} rows) ---")
    else:
        raise ValueError(f"Unknown split strategy: {split_strategy}")

    # Precompute per-fold (imputed) train/test feature matrices ONCE, shared
    # across all models below -- the imputation step doesn't depend on the
    # model, so there's no need to refit it once per model per fold.
    fold_data = []
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        X_train_raw, X_test_raw = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y_encoded.iloc[train_idx], y_encoded.iloc[test_idx]

        if impute_strategy == "median":
            X_train_fold, X_test_fold = _impute_train_test(X_train_raw, X_test_raw, X.columns)
        else:
            X_train_fold, X_test_fold = X_train_raw, X_test_raw

        fold_data.append((X_train_fold, X_test_fold, y_train, y_test))

    for model_name, get_model in MODEL_REGISTRY.items():
        try:
            _ = get_model()
        except ImportError as e:
            print(f"\nSkipping {model_name}: {e}")
            continue

        fold_preds, fold_true = [], []

        for X_train, X_test, y_train, y_test in fold_data:
            # Use local LabelEncoder in case some classes are missing in the training set of this fold (e.g. rare class 'Good' in spatial split)
            from sklearn.preprocessing import LabelEncoder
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

        y_pred_all_enc = np.concatenate(fold_preds)
        y_true_all_enc = np.concatenate(fold_true)

        y_pred_all = le.inverse_transform(y_pred_all_enc)
        y_true_all = le.inverse_transform(y_true_all_enc)

        evaluate_predictions(
            y_true_all, y_pred_all, output_dir=output_dir, tag=f"{model_name}_{imbalance}_{split_strategy}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to train.csv (real AirDelhi split)")
    parser.add_argument("--test_data", default="data/raw/test.csv", help="Path to test.csv (only used in benchmark strategy)")
    parser.add_argument(
        "--imbalance",
        choices=["none", "class_weight", "smote"],
        default="class_weight",
    )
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
    run(args.data, args.imbalance, args.output, args.impute, args.split_strategy, args.test_data)
