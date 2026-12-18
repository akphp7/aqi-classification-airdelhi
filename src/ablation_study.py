"""
Run feature ablation experiments on the direct classification models
to evaluate the contribution of spatio-temporal coordinates, meteorology, and lag features.

Usage:
    python -m src.ablation_study --data data/raw/train.csv --test_data data/raw/test.csv --impute median --split_strategy benchmark
"""

import argparse
import os

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from src.real_data_loader import load_split, build_feature_matrix
from src.train import get_resampled


def _impute_train_test(X_train_raw, X_test_raw, columns):
    """
    Fit SimpleImputer(median) on the TRAINING split only, then transform
    both train and test with those statistics.

    Mirrors src/train.py's _impute_train_test -- see that docstring for why
    this matters. ablation_study.py previously imputed on the combined
    train+test (or all-folds) data before splitting, which is the same
    leakage bug fixed elsewhere in the pipeline; this brings it in line.
    """
    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(
        imputer.fit_transform(X_train_raw), columns=columns, index=X_train_raw.index
    )
    X_test = pd.DataFrame(
        imputer.transform(X_test_raw), columns=columns, index=X_test_raw.index
    )
    return X_train, X_test


def run_ablation(data_path: str, test_data_path: str, output_dir: str = "results", impute_strategy: str = "median", split_strategy: str = "benchmark"):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Data
    print("Loading datasets...")
    df_train = load_split(data_path)
    df_test = load_split(test_data_path) if test_data_path else None

    # Combine train and test to align lags consistently
    if split_strategy == "benchmark" and df_test is not None:
        df_train["_is_test"] = False
        df_test["_is_test"] = True
        df_all = pd.concat([df_train, df_test], ignore_index=True)
    else:
        df_all = df_train

    X_all, y_all, feature_cols = build_feature_matrix(df_all)

    # Define feature sets (columns picked from the raw, not-yet-imputed matrix)
    coord_cols = ["lat", "lon", "hour", "day_of_week"]
    weather_cols = ["pressure", "temperature", "humidity"]
    lag_cols = [c for c in X_all.columns if "_lag" in c]

    feature_sets = {
        "Set_A (Coords Only)": coord_cols,
        "Set_B (Coords + Weather)": coord_cols + weather_cols,
        "Set_C (Coords + Lags)": coord_cols + lag_cols,
        "Set_D (Full Feature Set)": coord_cols + weather_cols + lag_cols
    }

    models_to_test = {
        "Random_Forest": lambda: RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced"),
        "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced", verbose=-1)
    }

    results = []

    if split_strategy == "benchmark" and df_test is not None:
        # 2a. Drop-NaN strategy: build encoder + mask on y first (no fitted
        # statistics involved, so no leakage risk either way).
        if impute_strategy != "median":
            mask = X_all.notna().all(axis=1) & y_all.notna()
            X_all = X_all[mask].reset_index(drop=True)
            y_all = y_all[mask].reset_index(drop=True)
            df_all = df_all[mask].reset_index(drop=True)

        le = LabelEncoder()
        y_encoded = pd.Series(le.fit_transform(y_all))

        # 2b. Split BEFORE imputing, then impute using train-fold statistics only.
        is_test_mask = df_all["_is_test"].values
        X_train_raw = X_all[~is_test_mask].reset_index(drop=True)
        X_test_raw = X_all[is_test_mask].reset_index(drop=True)
        y_train = y_encoded[~is_test_mask].reset_index(drop=True)
        y_test = y_encoded[is_test_mask].reset_index(drop=True)

        if impute_strategy == "median":
            X_train_full, X_test_full = _impute_train_test(X_train_raw, X_test_raw, X_all.columns)
        else:
            X_train_full, X_test_full = X_train_raw, X_test_raw

        for set_name, cols in feature_sets.items():
            print(f"\n--- Evaluating {set_name} (Total Features: {len(cols)}) ---")
            X_train = X_train_full[cols]
            X_test = X_test_full[cols]

            for model_name, get_model in models_to_test.items():
                model = get_model()
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

                acc = accuracy_score(y_test, preds)
                macro_f1 = f1_score(y_test, preds, average="macro")

                print(f"{model_name}: Accuracy = {acc:.4f}, Macro-F1 = {macro_f1:.4f}")
                results.append({
                    "Feature_Set": set_name,
                    "Model": model_name,
                    "Accuracy": acc,
                    "Macro_F1": macro_f1
                })
    else:
        # Revert to standard 5-Fold Stratified CV if not benchmark.
        # Imputation (when enabled) is fit per-fold, on the training fold only.
        from sklearn.model_selection import StratifiedKFold

        if impute_strategy != "median":
            mask = X_all.notna().all(axis=1) & y_all.notna()
            X_all = X_all[mask].reset_index(drop=True)
            y_all = y_all[mask].reset_index(drop=True)

        le = LabelEncoder()
        y_encoded = pd.Series(le.fit_transform(y_all))

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_splits = list(skf.split(X_all, y_encoded))

        for set_name, cols in feature_sets.items():
            print(f"\n--- Evaluating {set_name} (Total Features: {len(cols)}) ---")

            for model_name, get_model in models_to_test.items():
                fold_accs, fold_f1s = [], []

                for train_idx, test_idx in fold_splits:
                    X_tr_raw, X_te_raw = X_all.iloc[train_idx], X_all.iloc[test_idx]
                    y_tr, y_te = y_encoded.iloc[train_idx], y_encoded.iloc[test_idx]

                    if impute_strategy == "median":
                        X_tr_full, X_te_full = _impute_train_test(X_tr_raw, X_te_raw, X_all.columns)
                    else:
                        X_tr_full, X_te_full = X_tr_raw, X_te_raw

                    X_tr, X_te = X_tr_full[cols], X_te_full[cols]

                    model = get_model()
                    model.fit(X_tr, y_tr)
                    preds = model.predict(X_te)

                    fold_accs.append(accuracy_score(y_te, preds))
                    fold_f1s.append(f1_score(y_te, preds, average="macro"))

                mean_acc = pd.Series(fold_accs).mean()
                mean_f1 = pd.Series(fold_f1s).mean()

                print(f"{model_name} (5-Fold CV): Accuracy = {mean_acc:.4f}, Macro-F1 = {mean_f1:.4f}")
                results.append({
                    "Feature_Set": set_name,
                    "Model": model_name,
                    "Accuracy": mean_acc,
                    "Macro_F1": mean_f1
                })

    # Save results to CSV
    res_df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "ablation_study_results.csv")
    res_df.to_csv(csv_path, index=False)
    print(f"\nAblation study results successfully saved to {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to train.csv")
    parser.add_argument("--test_data", default="data/raw/test.csv", help="Path to test.csv (only used in benchmark strategy)")
    parser.add_argument(
        "--impute",
        choices=["drop", "median"],
        default="median",
    )
    parser.add_argument(
        "--split_strategy",
        choices=["benchmark", "kfold"],
        default="benchmark",
    )
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    run_ablation(args.data, args.test_data, args.output, args.impute, args.split_strategy)
