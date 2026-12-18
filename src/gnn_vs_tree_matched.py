"""
Gap 2 (docs/RP_Path_To_Publication.md, Section 4): a valid, matched-fold
comparison between Random Forest (Phase 0's simplest, strongest tabular
baseline) and the GNN (naive mode) -- at BOTH the same-timestamp task and
the 24h-ahead forecast task.

Why this didn't already exist: train.py's spatial-CV folds group rows by
~11km-rounded coordinates; train_gnn_spatial.py's / train_gnn_forecast.py's
folds group by node_id (1km grid cells). Different groupings, different
held-out row sets -- so no valid paired test has ever compared the two
model families. This script builds ONE shared node_id-grouped 5-fold split
per horizon and trains BOTH model families on it, so the resulting paired
bootstrap is actually valid.

Design choice: everything here is freshly retrained inside this one script,
rather than reusing train_gnn_spatial.py's / train_gnn_forecast.py's saved
outputs (which use a different, unrelated fold instantiation, and
train_gnn_forecast.py in particular saves no per-row predictions at all).
Retraining the GNN here at the same hyperparameters/seed as those scripts
should reproduce very similar -- not necessarily bit-identical -- macro-F1
numbers, which doubles as a reproducibility cross-check, while guaranteeing,
by construction, that the Random Forest and GNN arms of this comparison see
IDENTICAL held-out rows in IDENTICAL order per fold, which is the one thing
a paired bootstrap actually requires.

Only GCN and SAGE's "naive" mode is compared here (not inductive/no_graph):
the question this script answers is "how does the graph model's normal,
as-reported performance compare to the tree baseline," not a repeat of the
leakage-methodology question train_gnn_spatial.py / train_gnn_forecast.py
already answer.

Feature sets are matched to each task exactly as the rest of this project
already defines them: same-timestamp uses graph_utils.prepare_graph_dataframe's
full feature set (lat/lon/hour/day_of_week/weather/lags -- identical to
real_data_loader.build_feature_matrix's, since prepare_graph_dataframe was
built specifically to keep node features feature-for-feature consistent
with the tabular baselines). The 24h-ahead comparison drops contemporaneous
weather and same-timestamp hour/day_of_week in favor of target_hour /
target_day_of_week, mirroring train_forecast.py's tabular design exactly
(see that script's module docstring for why: tomorrow's weather isn't
knowable at forecast time, but the calendar position of the target hour is).

Usage:
    python -m src.gnn_vs_tree_matched --data data/raw/train.csv --k 5 --epochs 60 --horizon_hours 24

Runtime note: 2 horizons x (1 Random Forest + 2 GNN models x 5 folds, naive
mode only) = 20 GNN fold-trainings total plus 10 fast Random Forest fits --
roughly two-thirds the GNN training volume of a single train_gnn_spatial.py
run (which does 3 modes, not 1). Expect somewhere in the 15-30 minute range.
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.evaluate import evaluate_predictions
from src.graph_utils import (
    build_knn_adjacency,
    build_node_feature_snapshots,
    build_node_index,
    mean_aggregation_matrix,
    prepare_graph_dataframe,
)
from src.models import get_random_forest
from src.real_data_loader import load_split
from src.train import _impute_train_test
from src.train_gnn import _impute_snapshot, _standardize_snapshot
from src.train_gnn_forecast import add_forecast_labels, build_node_pm25_lookup
from src.train_gnn_spatial import (
    MODEL_TYPES,
    N_FOLDS,
    _paired_bootstrap_macro_f1_diff,
    run_one_model_dual,
)

NUM_CLASSES = 6


def build_forecast_target_time_features(df: pd.DataFrame, horizon_hours: int) -> pd.DataFrame:
    """
    target_hour / target_day_of_week -- the two forecast-specific calendar
    features train_forecast.py's tabular pipeline uses in place of
    same-timestamp hour/day_of_week (see that script's module docstring:
    these are knowable in advance, unlike contemporaneous weather).
    """
    df = df.copy()
    target_time = df["timestamp"] + pd.Timedelta(hours=horizon_hours)
    df["target_hour"] = target_time.dt.hour + target_time.dt.minute / 60.0
    df["target_day_of_week"] = target_time.dt.dayofweek
    return df


def run_rf_matched_folds(X: pd.DataFrame, y: np.ndarray, splits, feature_cols: list, label: str):
    """
    Random Forest (class_weight='balanced', same config as
    src.models.get_random_forest) on the exact node_id-grouped folds the
    GNN arm below also uses. Per-fold median imputation (fit on train fold
    only), matching src.train.py's discipline for the tabular baselines.
    Returns (y_true_all, y_pred_all), concatenated in the same fold order
    the GNN loop uses, so the two prediction arrays end up row-for-row
    aligned without any explicit re-sorting or merging.
    """
    fold_preds, fold_true = [], []
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        X_train_raw, X_test_raw = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        X_train, X_test = _impute_train_test(X_train_raw, X_test_raw, feature_cols)

        model = get_random_forest(class_weight="balanced")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        fold_preds.append(preds)
        fold_true.append(y_test)
        print(f"    [{label}] RF fold {fold_idx + 1}/{len(splits)}: "
              f"{len(train_idx):,} train / {len(test_idx):,} test rows")

    return np.concatenate(fold_true), np.concatenate(fold_preds)


def run_gnn_naive_matched_folds(snapshots, full_adjacency, row_lookup, splits,
                                 hidden_dim, epochs, lr, label: str):
    """
    Naive-mode GNN (A_train == A_eval == the full graph, i.e. the standard,
    as-usually-reported evaluation) on the SAME splits list passed in --
    reuses run_one_model_dual unchanged. Returns
    {model_type: (y_true_all, y_pred_all)}, fold-concatenated in the same
    order run_rf_matched_folds uses for the same `splits`, so every
    (RF, gcn), (RF, sage) pair below is a genuine paired comparison.
    """
    bucket_idx_all = row_lookup["hour_bucket_idx"].to_numpy()
    node_id_all = row_lookup["node_id"].to_numpy()
    y_all = row_lookup["aqi_category"].to_numpy().astype(np.int64)

    out = {}
    for model_type in MODEL_TYPES:
        fold_preds, fold_true = [], []
        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            train_mask = np.zeros(len(y_all), dtype=bool)
            train_mask[train_idx] = True
            test_mask = np.zeros(len(y_all), dtype=bool)
            test_mask[test_idx] = True

            snapshots_imputed = _impute_snapshot(
                snapshots, bucket_idx_all[train_mask], node_id_all[train_mask]
            )
            snapshots_ready = _standardize_snapshot(
                snapshots_imputed, bucket_idx_all[train_mask], node_id_all[train_mask]
            )

            A_eval = full_adjacency[model_type]  # naive mode: same matrix for training and eval
            preds, true = run_one_model_dual(
                model_type, snapshots_ready, A_eval, A_eval, row_lookup,
                train_mask, test_mask, hidden_dim, epochs, lr, NUM_CLASSES,
            )
            fold_preds.append(preds)
            fold_true.append(true)
            print(f"    [{label}] {model_type.upper()} fold {fold_idx + 1}/{len(splits)}: "
                  f"{train_mask.sum():,} train / {test_mask.sum():,} test rows")

        out[model_type] = (np.concatenate(fold_true), np.concatenate(fold_preds))
    return out


def compare_and_report(horizon_label: str, rf_true, rf_pred, gnn_results: dict, output_dir: str):
    rf_f1 = f1_score(rf_true, rf_pred, average="macro")
    evaluate_predictions(rf_true, rf_pred, output_dir=output_dir, tag=f"random_forest_matched_{horizon_label}")

    print(f"\n=== {horizon_label}: Random Forest vs. GNN (naive), matched node_id folds ===")
    print(f"  random_forest: macro-F1 = {rf_f1 * 100:.2f}%")

    rows = []
    for model_type, (gnn_true, gnn_pred) in gnn_results.items():
        evaluate_predictions(gnn_true, gnn_pred, output_dir=output_dir,
                              tag=f"{model_type}_matched_{horizon_label}")

        if not np.array_equal(rf_true, gnn_true):
            print(f"  {model_type}: SKIPPING bootstrap -- true-label arrays don't match between the "
                  f"RF and GNN arms (this should not happen; both were built from identical folds)")
            continue

        gnn_f1 = f1_score(gnn_true, gnn_pred, average="macro")
        gap_pp, ci_low, ci_high, frac_le_0 = _paired_bootstrap_macro_f1_diff(rf_true, rf_pred, gnn_pred)
        sig = "significant" if (ci_low > 0 or ci_high < 0) else "NOT significant (95% CI includes 0)"
        direction = "RF ahead" if gap_pp > 0 else "GNN ahead"
        print(f"  {model_type}: macro-F1={gnn_f1*100:.2f}%  RF-minus-{model_type}={gap_pp:+.2f}pp  "
              f"95% CI [{ci_low:+.2f}, {ci_high:+.2f}]pp  -> {sig} ({direction})")
        rows.append({
            "horizon": horizon_label, "gnn_model": model_type,
            "random_forest_macro_f1": rf_f1, "gnn_macro_f1": gnn_f1,
            "rf_minus_gnn_pp": gap_pp, "ci_low_pp": ci_low, "ci_high_pp": ci_high,
            "frac_bootstrap_diff_le_0": frac_le_0,
            "significant": bool(ci_low > 0 or ci_high < 0),
        })

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"gnn_vs_tree_matched_{horizon_label}.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved: {path}")
    return rows


def run(data_path: str, k: int, hidden_dim: int, epochs: int, lr: float, horizon_hours: int, output_dir: str):
    print(f"Loading {data_path} ...")
    df = load_split(data_path)
    df, feature_cols = prepare_graph_dataframe(df)
    n_before = len(df)
    df = df.dropna(subset=["aqi_category"]).reset_index(drop=True)
    if len(df) != n_before:
        print(f"Dropped {n_before - len(df):,} rows with missing aqi_category (missing pm2_5)")

    nodes = build_node_index(df)
    n_nodes = len(nodes)
    A_sym, A_norm_full, edge_index = build_knn_adjacency(nodes, k=k)
    A_mean_full = mean_aggregation_matrix(A_sym)
    full_adjacency = {"gcn": A_norm_full, "sage": A_mean_full}
    print(f"Nodes: {n_nodes}  |  Edges: {edge_index.shape[1]} (k={k})")

    # Node FEATURE snapshots are shared, unchanged, across both horizons --
    # only the LABEL differs for the forecast comparison (same discipline
    # train_gnn_forecast.py already established: features stay same-
    # timestamp, since a real forecast is only ever asked to predict a
    # FUTURE label from PAST/current information).
    snapshots, hour_buckets, row_lookup = build_node_feature_snapshots(df, feature_cols, nodes)
    row_lookup["aqi_category"] = row_lookup["aqi_category"].astype(int)
    print(f"Snapshot tensor: {snapshots.shape}  |  labeled rows: {len(row_lookup):,}")

    all_result_rows = []

    # ---------------- Same-timestamp comparison ----------------
    y_now = row_lookup["aqi_category"].to_numpy()
    node_groups_now = row_lookup["node_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS)
    splits_now = list(sgkf.split(np.zeros(len(y_now)), y_now, groups=node_groups_now))
    print(f"\n--- Same-timestamp: {N_FOLDS}-fold node_id-grouped spatial CV, {len(y_now):,} rows ---")

    X_now = df[feature_cols]
    print("  Training Random Forest on matched folds...")
    rf_true_now, rf_pred_now = run_rf_matched_folds(X_now, y_now, splits_now, feature_cols, "same_timestamp")
    print("  Training GNN (naive) on the SAME matched folds...")
    gnn_now = run_gnn_naive_matched_folds(snapshots, full_adjacency, row_lookup, splits_now,
                                           hidden_dim, epochs, lr, "same_timestamp")
    all_result_rows += compare_and_report("same_timestamp", rf_true_now, rf_pred_now, gnn_now, output_dir)

    # ---------------- 24h-ahead forecast comparison ----------------
    node_pm25 = build_node_pm25_lookup(df, nodes)
    row_lookup_fc = add_forecast_labels(
        row_lookup[["hour_bucket_idx", "node_id", "aqi_category"]].copy(),
        hour_buckets, node_pm25, horizon_hours,
    )
    keep_mask = row_lookup_fc["aqi_category_forecast"].notna().to_numpy()
    n_before_fc = len(row_lookup_fc)
    print(f"\n--- {horizon_hours}h-ahead forecast: dropped {n_before_fc - int(keep_mask.sum()):,} / "
          f"{n_before_fc:,} rows with no reading {horizon_hours}h ahead at the same node "
          f"({int(keep_mask.sum()):,} remaining) ---")

    df_fc = df[keep_mask].reset_index(drop=True)
    df_fc = build_forecast_target_time_features(df_fc, horizon_hours)
    row_lookup_fc = row_lookup_fc[keep_mask].reset_index(drop=True)
    row_lookup_fc["aqi_category_same_timestamp"] = row_lookup_fc["aqi_category"]
    row_lookup_fc["aqi_category"] = row_lookup_fc["aqi_category_forecast"].astype(int)

    forecast_feature_cols = ["lat", "lon", "target_hour", "target_day_of_week"] + \
        [c for c in feature_cols if "_lag" in c]
    X_fc = df_fc[forecast_feature_cols]
    y_fc = row_lookup_fc["aqi_category"].to_numpy()
    node_groups_fc = row_lookup_fc["node_id"].to_numpy()

    sgkf_fc = StratifiedGroupKFold(n_splits=N_FOLDS)
    splits_fc = list(sgkf_fc.split(np.zeros(len(y_fc)), y_fc, groups=node_groups_fc))
    print(f"--- {horizon_hours}h-ahead: {N_FOLDS}-fold node_id-grouped spatial CV, {len(y_fc):,} rows ---")

    print("  Training Random Forest on matched folds...")
    rf_true_fc, rf_pred_fc = run_rf_matched_folds(X_fc, y_fc, splits_fc, forecast_feature_cols,
                                                   f"forecast{horizon_hours}h")
    print("  Training GNN (naive) on the SAME matched folds...")
    gnn_fc = run_gnn_naive_matched_folds(snapshots, full_adjacency, row_lookup_fc, splits_fc,
                                          hidden_dim, epochs, lr, f"forecast{horizon_hours}h")
    all_result_rows += compare_and_report(f"forecast{horizon_hours}h", rf_true_fc, rf_pred_fc, gnn_fc, output_dir)

    os.makedirs(output_dir, exist_ok=True)
    combined_path = os.path.join(output_dir, "gnn_vs_tree_matched_all.csv")
    pd.DataFrame(all_result_rows).to_csv(combined_path, index=False)
    print(f"\nSaved combined: {combined_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--horizon_hours", type=int, default=24)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    run(args.data, args.k, args.hidden_dim, args.epochs, args.lr, args.horizon_hours, args.output)
