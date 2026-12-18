"""
Statistical-rigor retrofit for Phase 0's flagship comparison (direct
classification vs. regression-then-threshold), across the leak-free split
strategies already reported in README.md / leakage_and_baseline_results.md.

Why this exists: every macro-F1 number in Phase 0's tables today is a
single point estimate. RP_Publication_Strength_Strategy.md names this as
the single cheapest, highest-value fix available -- "a day of work...
meaningfully raises the credibility of every table you already have" -- and
train_gnn_spatial.py / gnn_k_sensitivity.py already apply this discipline
to the new graph results. This script closes the same gap for the
ORIGINAL Phase 0 tables, so the project's actual flagship finding (direct
beats regression-then-threshold) gets the same scrutiny as the new work,
instead of staying the one part of the paper without an answer to "is that
gap even real, or within noise?"

Both arms (direct classification, regression-then-threshold) are trained
on the IDENTICAL folds -- same splits object, same fold order, same
underlying row order (see the assert in run_cv_strategy) -- so a paired
bootstrap on macro-F1(direct) - macro-F1(regression) is valid, using the
same helper as train_gnn_spatial.py and train_forecast.py (duplicated here
rather than imported, to keep this tabular-only script independent of the
GNN module's torch dependency -- factoring it into evaluate.py as a shared
utility is a reasonable follow-up, not done here to avoid an unrelated
edit to an existing file as part of this change).

Scope note: this covers the three CV-based, leak-free-or-diagnostic splits
(kfold, spatial, temporal) -- NOT the "benchmark" split, since that split
is already established elsewhere in this project as leaking (94.3%
location / 99.2% timestamp overlap) and was never the headline "leak-free"
claim these tables exist to support. Adding it is a straightforward
follow-up in the same shape as run_cv_strategy below, left out here to
keep this pass fast, per the priority of finishing the rigor pass on the
splits that actually carry the paper's claim.

Usage:
    python -m src.bootstrap_phase0_significance --data data/raw/train.csv --split_strategy spatial
    python -m src.bootstrap_phase0_significance --data data/raw/train.csv --split_strategy all
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

from src.labels import pm25_to_category
from src.models import MODEL_REGISTRY
from src.real_data_loader import build_feature_matrix, load_split
from src.regression_baseline import build_feature_matrix_with_numeric, get_regressors
from src.train import _impute_train_test, _prepare_training_call

CV_SPLIT_STRATEGIES = ["kfold", "spatial", "temporal"]


def _paired_bootstrap_macro_f1_diff(y_true, y_pred_a, y_pred_b, n_boot: int = 1000, seed: int = 42):
    """Same helper as train_gnn_spatial.py / train_forecast.py -- see this
    module's docstring for why it's duplicated rather than imported."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    observed = f1_score(y_true, y_pred_a, average="macro") - f1_score(y_true, y_pred_b, average="macro")

    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = (f1_score(y_true[idx], y_pred_a[idx], average="macro")
                    - f1_score(y_true[idx], y_pred_b[idx], average="macro"))

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    frac_le_0 = float(np.mean(diffs <= 0))
    return observed * 100, ci_low * 100, ci_high * 100, frac_le_0


def _build_splits(X: pd.DataFrame, y_encoded: pd.Series, split_strategy: str):
    if split_strategy == "kfold":
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        return list(skf.split(X, y_encoded))
    elif split_strategy == "spatial":
        from sklearn.model_selection import StratifiedGroupKFold
        sgkf = StratifiedGroupKFold(n_splits=5)
        groups = X["lat"].round(1).astype(str) + "_" + X["lon"].round(1).astype(str)
        return list(sgkf.split(X, y_encoded, groups=groups))
    elif split_strategy == "temporal":
        from sklearn.model_selection import TimeSeriesSplit
        tss = TimeSeriesSplit(n_splits=5)
        return list(tss.split(X, y_encoded))
    else:
        raise ValueError(f"Unknown split_strategy: {split_strategy}")


def run_cv_strategy(data_path: str, split_strategy: str, imbalance: str):
    df = load_split(data_path)
    if split_strategy == "temporal":
        df = df.sort_values("timestamp").reset_index(drop=True)

    # Both feature matrices are built from the SAME df via the SAME
    # deterministic add_lag_features call inside each builder, so row order
    # matches between the two without needing to derive splits twice --
    # verified explicitly below rather than just assumed.
    X, y, feature_cols = build_feature_matrix(df)
    X_num, y_cat_check, y_numeric, feature_cols_num, _ = build_feature_matrix_with_numeric(df)
    assert feature_cols == feature_cols_num, "feature column mismatch between the two feature builders"
    assert y.reset_index(drop=True).equals(y_cat_check.reset_index(drop=True)), (
        "row-order mismatch between direct and regression feature matrices -- "
        "paired bootstrap below would not be valid"
    )

    le = LabelEncoder()
    y_encoded = pd.Series(le.fit_transform(y))
    splits = _build_splits(X, y_encoded, split_strategy)
    print(f"\n--- {split_strategy}: {len(X):,} rows, {len(splits)} folds ---")

    regressors = get_regressors()
    rows = []
    for model_name, get_model in MODEL_REGISTRY.items():
        try:
            _ = get_model()
        except ImportError as e:
            print(f"  Skipping {model_name} (direct): {e}")
            continue
        if model_name not in regressors:
            print(f"  Skipping {model_name}: no regressor counterpart available")
            continue

        fold_true, fold_pred_direct, fold_pred_reg = [], [], []
        for train_idx, test_idx in splits:
            X_train_raw, X_test_raw = X.iloc[train_idx], X.iloc[test_idx]
            X_train, X_test = _impute_train_test(X_train_raw, X_test_raw, X.columns)
            y_train_enc, y_test_enc = y_encoded.iloc[train_idx], y_encoded.iloc[test_idx]
            y_train_num = y_numeric.iloc[train_idx]

            # Direct classification, same imbalance-handling helper as train.py
            local_le = LabelEncoder()
            y_train_local = pd.Series(local_le.fit_transform(y_train_enc))
            model, X_tr, y_tr, fit_kwargs = _prepare_training_call(
                model_name, get_model, imbalance, X_train, y_train_local
            )
            model.fit(X_tr, y_tr, **fit_kwargs)
            preds_direct = local_le.inverse_transform(model.predict(X_test))

            # Regression-then-threshold, same model family, same fold
            reg_model = regressors[model_name]()
            reg_model.fit(X_train, y_train_num)
            preds_num = reg_model.predict(X_test)
            preds_reg_cat = pd.Series(preds_num).apply(pm25_to_category).values
            preds_reg_enc = le.transform(preds_reg_cat)

            fold_true.append(y_test_enc.values)
            fold_pred_direct.append(preds_direct)
            fold_pred_reg.append(preds_reg_enc)

        y_true_all = np.concatenate(fold_true)
        y_pred_direct_all = np.concatenate(fold_pred_direct)
        y_pred_reg_all = np.concatenate(fold_pred_reg)

        f1_direct = f1_score(y_true_all, y_pred_direct_all, average="macro")
        f1_reg = f1_score(y_true_all, y_pred_reg_all, average="macro")
        gap_pp, ci_low, ci_high, frac_le_0 = _paired_bootstrap_macro_f1_diff(
            y_true_all, y_pred_direct_all, y_pred_reg_all
        )
        sig = "significant" if (ci_low > 0 or ci_high < 0) else "NOT significant (95% CI includes 0)"
        print(f"  {model_name}: direct={f1_direct*100:.2f}%  regression={f1_reg*100:.2f}%  "
              f"gap={gap_pp:+.2f}pp  95% CI [{ci_low:+.2f}, {ci_high:+.2f}]pp  -> {sig}")

        rows.append({
            "split_strategy": split_strategy, "model": model_name,
            "direct_macro_f1": f1_direct, "regression_macro_f1": f1_reg,
            "gap_pp": gap_pp, "ci_low_pp": ci_low, "ci_high_pp": ci_high,
            "frac_bootstrap_diff_le_0": frac_le_0, "significant": bool(ci_low > 0 or ci_high < 0),
        })
    return rows


def run(data_path: str, split_strategy: str, imbalance: str, output_dir: str):
    strategies = CV_SPLIT_STRATEGIES if split_strategy == "all" else [split_strategy]
    all_rows = []
    for strat in strategies:
        all_rows.extend(run_cv_strategy(data_path, strat, imbalance))

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "phase0_direct_vs_regression_bootstrap_significance.csv")
    pd.DataFrame(all_rows).to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to train.csv (real AirDelhi split)")
    parser.add_argument("--imbalance", choices=["none", "class_weight", "smote"], default="class_weight")
    parser.add_argument("--split_strategy", choices=CV_SPLIT_STRATEGIES + ["all"], default="all")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    run(args.data, args.split_strategy, args.imbalance, args.output)
