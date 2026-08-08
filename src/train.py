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
        
        if impute_strategy == "drop":
            mask = X_all.notna().all(axis=1) & y_all.notna()
            X_all = X_all[mask].reset_index(drop=True)
            y_all = y_all[mask].reset_index(drop=True)
            is_test_mask = df_all.loc[mask, "_is_test"].values
            X_train = X_all[~is_test_mask].reset_index(drop=True)
            y_train = y_all[~is_test_mask].reset_index(drop=True)
            X_test = X_all[is_test_mask].reset_index(drop=True)
            y_test = y_all[is_test_mask].reset_index(drop=True)
        elif impute_strategy == "median":
            from sklearn.impute import SimpleImputer
            imputer = SimpleImputer(strategy="median")
            X_all_imp = pd.DataFrame(imputer.fit_transform(X_all), columns=X_all.columns)
            is_test_mask = df_all["_is_test"].values
            X_train = X_all_imp[~is_test_mask].reset_index(drop=True)
            y_train = y_all[~is_test_mask].reset_index(drop=True)
            X_test = X_all_imp[is_test_mask].reset_index(drop=True)
            y_test = y_all[is_test_mask].reset_index(drop=True)
            
        print(f"\n--- Benchmark Split: Train on {len(X_train):,} rows, Test on {len(X_test):,} rows ---")
        
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        le.fit(y_all)
        y_train_enc = pd.Series(le.transform(y_train))
        y_test_enc = pd.Series(le.transform(y_test))
        
        for model_name, get_model in MODEL_REGISTRY.items():
            try:
                if model_name == "random_forest":
                    _ = get_model(class_weight="balanced")
                else:
                    _ = get_model()
            except ImportError as e:
                print(f"\nSkipping {model_name}: {e}")
                continue
                
            if imbalance == "smote":
                X_tr, y_tr = get_resampled(X_train, y_train_enc, "smote")
                model = get_model() if model_name != "random_forest" else get_model(class_weight=None)
            elif imbalance == "class_weight" and model_name == "random_forest":
                model = get_model(class_weight="balanced")
                X_tr, y_tr = X_train, y_train_enc
            else:
                model = get_model()
                X_tr, y_tr = X_train, y_train_enc
                
            model.fit(X_tr, y_tr)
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
        from sklearn.impute import SimpleImputer
        print(f"Imputing missing lag/weather features using median strategy (retaining all {n_before:,} rows)")
        imputer = SimpleImputer(strategy="median")
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
 
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_encoded = pd.Series(le.fit_transform(y))
 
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
 
    for model_name, get_model in MODEL_REGISTRY.items():
        try:
            if model_name == "random_forest":
                _ = get_model(class_weight="balanced")
            else:
                _ = get_model()
        except ImportError as e:
            print(f"\nSkipping {model_name}: {e}")
            continue
 
        fold_preds, fold_true = [], []
 
        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y_encoded.iloc[train_idx], y_encoded.iloc[test_idx]
 
            # Use local LabelEncoder in case some classes are missing in the training set of this fold (e.g. rare class 'Good' in spatial split)
            from sklearn.preprocessing import LabelEncoder
            local_le = LabelEncoder()
            y_train_local = pd.Series(local_le.fit_transform(y_train))
 
            if imbalance == "smote":
                X_train_res, y_train_res = get_resampled(X_train, y_train_local, "smote")
                model = get_model() if model_name != "random_forest" else get_model(class_weight=None)
            elif imbalance == "class_weight" and model_name == "random_forest":
                model = get_model(class_weight="balanced")
                X_train_res, y_train_res = X_train, y_train_local
            else:
                model = get_model()
                X_train_res, y_train_res = X_train, y_train_local
 
            model.fit(X_train_res, y_train_res)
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
