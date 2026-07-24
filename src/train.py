"""
Train and evaluate direct AQI classifiers with K-fold cross-validation.

Usage:
    python -m src.train --data data/processed/airdelhi_processed.parquet --imbalance class_weight
    python -m src.train --data data/processed/airdelhi_processed.parquet --imbalance smote
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.evaluate import evaluate_predictions
from src.features import build_feature_matrix
from src.models import MODEL_REGISTRY

N_FOLDS = 5


def get_resampled(X_train, y_train, method: str):
    if method == "smote":
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=42)
        return sm.fit_resample(X_train, y_train)
    return X_train, y_train


def run(data_path: str, imbalance: str, output_dir: str = "results"):
    df = pd.read_parquet(data_path)
    X, y, feature_cols = build_feature_matrix(df)

    # drop rows with missing lag features for this simple baseline;
    # a real run should compare this against IDW-imputed cells.
    mask = X.notna().all(axis=1) & y.notna()
    X, y = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    for model_name, get_model in MODEL_REGISTRY.items():
        fold_preds, fold_true = [], []

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            if imbalance == "smote":
                X_train, y_train = get_resampled(X_train, y_train, "smote")
                model = get_model() if model_name != "random_forest" else get_model(class_weight=None)
            elif imbalance == "class_weight" and model_name == "random_forest":
                model = get_model(class_weight="balanced")
            else:
                model = get_model()

            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            fold_preds.append(preds)
            fold_true.append(y_test.values)

        y_pred_all = np.concatenate(fold_preds)
        y_true_all = np.concatenate(fold_true)

        evaluate_predictions(
            y_true_all, y_pred_all, output_dir=output_dir, tag=f"{model_name}_{imbalance}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to processed parquet file")
    parser.add_argument(
        "--imbalance",
        choices=["none", "class_weight", "smote"],
        default="class_weight",
    )
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    run(args.data, args.imbalance, args.output)
