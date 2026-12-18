"""
Tier-1 graph forecasting extension (docs/RP_Path_To_Publication.md): does
the naive-vs-inductive spatial leakage finding -- and the graph's positive
contribution over a no_graph control -- hold when the label is shifted
HORIZON_HOURS ahead, not just at the same timestamp as train_gnn_spatial.py
tests?

Why no embargo gap is needed here, unlike src/train_forecast.py's tabular
version: that script's CV boundary is TEMPORAL (train on earlier rows, test
on later ones), so a training row's shifted target can fall inside the test
window -- its embargo purges exactly that. This script's CV boundary is
SPATIAL (StratifiedGroupKFold on node_id, identical to train_gnn_spatial.py):
held-in nodes contribute training examples from ANY point in time,
regardless of whether the label is same-timestamp or shifted forward, since
there is no chronological train/test split for a shifted label to leak
across. The only thing that must stay unseen during training is the
held-out NODE's own edges/features -- which the existing inductive
machinery (_zero_test_nodes, recomputed propagation matrices, imported
unchanged from train_gnn_spatial.py) already guarantees.

Everything except the label itself is reused directly from
train_gnn_spatial.py: adjacency construction, the snapshot tensor, the
naive/inductive/no_graph dual-mode trainer, the paired bootstrap
significance test. The only new logic is build_node_pm25_lookup +
add_forecast_labels below, which replace row_lookup's same-timestamp
aqi_category with the HORIZON_HOURS-ahead category at the SAME node.

Usage:
    python -m src.train_gnn_forecast --data data/raw/train.csv --k 5 --horizon_hours 24 --epochs 60

Runtime note: same shape as train_gnn_spatial.py (2 models x 3 modes x 5
folds = 30 fold-trainings, plus a cheap bootstrap pass) -- expect a similar
30-90 minute range, since the only change is which label array is used.
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.evaluate import evaluate_predictions
from src.graph_utils import (
    build_knn_adjacency,
    build_node_feature_snapshots,
    build_node_index,
    mean_aggregation_matrix,
    prepare_graph_dataframe,
)
from src.labels import CATEGORIES, add_aqi_category
from src.real_data_loader import load_split
from src.train_gnn import _impute_snapshot, _standardize_snapshot
from src.train_gnn_spatial import (
    MODEL_TYPES,
    N_FOLDS,
    PROP_FN,
    _paired_bootstrap_macro_f1_diff,
    _zero_test_nodes,
    run_one_model_dual,
)

HORIZON_HOURS = 24


def build_node_pm25_lookup(df: pd.DataFrame, nodes: pd.DataFrame) -> pd.Series:
    """
    Mean pm2_5 per (hour_bucket, node_id) -- the same averaging discipline
    graph_utils.build_node_feature_snapshots uses for its feature tensor
    ("average if >1 reading lands in the same cell"). Built separately here
    because pm2_5 itself is deliberately excluded from
    graph_utils.BASE_FEATURE_COLS and never reaches that function's output,
    but IS needed here to construct a genuinely future label. Returns a
    Series with a (hour_bucket, node_id) MultiIndex.
    """
    df = df.copy()
    df["hour_bucket"] = df["timestamp"].dt.floor("h")
    node_lookup = nodes.set_index(["grid_lat", "grid_lon"])["node_id"]
    df = df.join(node_lookup, on=["grid_lat", "grid_lon"])
    return df.groupby(["hour_bucket", "node_id"])["pm2_5"].mean()


def add_forecast_labels(
    row_lookup: pd.DataFrame,
    hour_buckets: pd.DatetimeIndex,
    node_pm25: pd.Series,
    horizon_hours: int,
) -> pd.DataFrame:
    """
    Add an `aqi_category_forecast` column: the horizon_hours-ahead AQI
    category AT THE SAME NODE as each row (see module docstring for why no
    embargo gap is required in this spatially-blocked pipeline). Rows with
    no reading at that node horizon_hours later come back NaN and are
    dropped by the caller, mirroring train_forecast.py's identical
    drop-on-missing-target behaviour for the tabular pipeline. The original
    same-timestamp `aqi_category` column is left untouched.
    """
    row_lookup = row_lookup.copy()
    target_bucket = hour_buckets[row_lookup["hour_bucket_idx"].to_numpy()] + pd.Timedelta(hours=horizon_hours)
    row_lookup["target_bucket"] = target_bucket

    future = (
        node_pm25.rename("pm2_5_future")
        .reset_index()
        .rename(columns={"hour_bucket": "target_bucket"})
    )
    row_lookup = row_lookup.merge(future, on=["target_bucket", "node_id"], how="left")
    row_lookup = add_aqi_category(row_lookup, pm_col="pm2_5_future", out_col="aqi_category_forecast")
    return row_lookup


def run(data_path: str, k: int, horizon_hours: int, hidden_dim: int, epochs: int, lr: float, output_dir: str):
    print(f"Loading {data_path} ...")
    df = load_split(data_path)
    df, feature_cols = prepare_graph_dataframe(df)

    nodes = build_node_index(df)
    n_nodes = len(nodes)
    print(f"Nodes: {n_nodes}")

    A_sym, A_norm_full, edge_index = build_knn_adjacency(nodes, k=k)
    A_mean_full = mean_aggregation_matrix(A_sym)
    full_adjacency = {"gcn": A_norm_full, "sage": A_mean_full}
    print(f"Edges: {edge_index.shape[1]}  (k={k})")

    snapshots, hour_buckets, row_lookup = build_node_feature_snapshots(df, feature_cols, nodes)

    node_pm25 = build_node_pm25_lookup(df, nodes)
    row_lookup = add_forecast_labels(row_lookup, hour_buckets, node_pm25, horizon_hours)

    n_before = len(row_lookup)
    row_lookup = row_lookup.dropna(subset=["aqi_category_forecast"]).reset_index(drop=True)
    print(f"Dropped {n_before - len(row_lookup):,} / {n_before:,} rows with no reading {horizon_hours}h ahead "
          f"at the same node ({len(row_lookup):,} remaining)")

    # Keep the same-timestamp label around for reference/debugging, but
    # overwrite the column run_one_model_dual actually reads with the
    # shifted target -- this is the ONLY behavioural change relative to
    # train_gnn_spatial.py's run().
    row_lookup["aqi_category_same_timestamp"] = row_lookup["aqi_category"]
    row_lookup["aqi_category"] = row_lookup["aqi_category_forecast"].astype(int)

    y = row_lookup["aqi_category"].to_numpy()
    node_groups = row_lookup["node_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS)
    splits = list(sgkf.split(np.zeros(len(y)), y, groups=node_groups))
    print(f"Spatial-blocked CV: {N_FOLDS} folds, grouped by node_id "
          f"(same discipline as train_gnn_spatial.py; label is now {horizon_hours}h-ahead)")

    num_classes = len(CATEGORIES)
    bucket_idx_all = row_lookup["hour_bucket_idx"].to_numpy()
    node_id_all = row_lookup["node_id"].to_numpy()

    results = {}       # (model_type, mode) -> macro_f1
    predictions = {}   # (model_type, mode) -> (y_true_all, y_pred_all)
    I_n = np.eye(n_nodes, dtype=np.float32)

    for model_type in MODEL_TYPES:
        for mode in ("naive", "inductive", "no_graph"):
            print(f"\n=== {model_type.upper()} / {mode}: 5-Fold Spatial-Blocked CV ({horizon_hours}h forecast) ===")
            fold_preds, fold_true = [], []

            for fold_idx, (train_idx, test_idx) in enumerate(splits):
                train_mask = np.zeros(len(y), dtype=bool)
                train_mask[train_idx] = True
                test_mask = np.zeros(len(y), dtype=bool)
                test_mask[test_idx] = True

                test_node_ids = np.unique(node_id_all[test_mask])

                snapshots_imputed = _impute_snapshot(
                    snapshots, bucket_idx_all[train_mask], node_id_all[train_mask]
                )
                snapshots_ready = _standardize_snapshot(
                    snapshots_imputed, bucket_idx_all[train_mask], node_id_all[train_mask]
                )

                if mode == "no_graph":
                    A_eval = I_n
                    A_train = I_n
                else:
                    A_eval = full_adjacency[model_type]
                    if mode == "naive":
                        A_train = A_eval
                    else:
                        A_sym_train = _zero_test_nodes(A_sym, test_node_ids)
                        A_train = PROP_FN[model_type](A_sym_train)

                print(f"  fold {fold_idx + 1}/{N_FOLDS}: {train_mask.sum():,} train / {test_mask.sum():,} test rows "
                      f"({len(test_node_ids)} held-out nodes)")
                preds, true = run_one_model_dual(
                    model_type, snapshots_ready, A_train, A_eval, row_lookup,
                    train_mask, test_mask, hidden_dim, epochs, lr, num_classes,
                )
                fold_preds.append(preds)
                fold_true.append(true)

            y_pred_all = np.concatenate(fold_preds)
            y_true_all = np.concatenate(fold_true)
            tag = f"{model_type}_spatial_forecast{horizon_hours}h_{mode}"
            summary = evaluate_predictions(y_true_all, y_pred_all, output_dir=output_dir, tag=tag)
            results[(model_type, mode)] = summary["macro_f1"]
            predictions[(model_type, mode)] = (y_true_all, y_pred_all)

    print(f"\n=== Naive vs. Inductive leakage gap, and Naive vs. No-Graph control "
          f"({horizon_hours}h forecast, macro-F1) ===")
    stat_rows = []
    for model_type in MODEL_TYPES:
        naive_f1 = results[(model_type, "naive")]
        inductive_f1 = results[(model_type, "inductive")]
        no_graph_f1 = results[(model_type, "no_graph")]
        y_true_naive, y_pred_naive = predictions[(model_type, "naive")]
        _, y_pred_inductive = predictions[(model_type, "inductive")]
        _, y_pred_no_graph = predictions[(model_type, "no_graph")]

        print(f"  {model_type.upper()}: naive={naive_f1*100:.2f}%  inductive={inductive_f1*100:.2f}%  "
              f"no_graph={no_graph_f1*100:.2f}%")

        gap_pp = (naive_f1 - inductive_f1) * 100
        obs, lo, hi, frac_le_0 = _paired_bootstrap_macro_f1_diff(y_true_naive, y_pred_naive, y_pred_inductive)
        sig = "significant" if (lo > 0 or hi < 0) else "NOT significant (95% CI includes 0)"
        print(f"    naive - inductive = {gap_pp:+.2f} pp  |  95% bootstrap CI [{lo:+.2f}, {hi:+.2f}] pp  -> {sig}")
        stat_rows.append({
            "model": model_type, "comparison": "naive_vs_inductive", "horizon_hours": horizon_hours,
            "diff_pp": obs, "ci_low_pp": lo, "ci_high_pp": hi, "frac_bootstrap_diff_le_0": frac_le_0,
        })

        graph_gap_pp = (naive_f1 - no_graph_f1) * 100
        obs2, lo2, hi2, frac_le_0_2 = _paired_bootstrap_macro_f1_diff(y_true_naive, y_pred_naive, y_pred_no_graph)
        sig2 = "significant" if (lo2 > 0 or hi2 < 0) else "NOT significant (95% CI includes 0)"
        print(f"    naive - no_graph  = {graph_gap_pp:+.2f} pp  |  95% bootstrap CI [{lo2:+.2f}, {hi2:+.2f}] pp  -> {sig2}")
        stat_rows.append({
            "model": model_type, "comparison": "naive_vs_no_graph", "horizon_hours": horizon_hours,
            "diff_pp": obs2, "ci_low_pp": lo2, "ci_high_pp": hi2, "frac_bootstrap_diff_le_0": frac_le_0_2,
        })

    os.makedirs(output_dir, exist_ok=True)
    gap_rows = [{
        "model": mt, "horizon_hours": horizon_hours,
        "naive_macro_f1": results[(mt, "naive")],
        "inductive_macro_f1": results[(mt, "inductive")],
        "no_graph_macro_f1": results[(mt, "no_graph")],
        "naive_minus_inductive_pp": (results[(mt, "naive")] - results[(mt, "inductive")]) * 100,
        "naive_minus_no_graph_pp": (results[(mt, "naive")] - results[(mt, "no_graph")]) * 100,
    } for mt in MODEL_TYPES]
    gap_path = os.path.join(output_dir, f"gnn_forecast{horizon_hours}h_leakage_gap.csv")
    stat_path = os.path.join(output_dir, f"gnn_forecast{horizon_hours}h_bootstrap_significance.csv")
    pd.DataFrame(gap_rows).to_csv(gap_path, index=False)
    pd.DataFrame(stat_rows).to_csv(stat_path, index=False)
    print(f"\nSaved: {gap_path}")
    print(f"Saved: {stat_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--horizon_hours", type=int, default=HORIZON_HOURS)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    run(args.data, args.k, args.horizon_hours, args.hidden_dim, args.epochs, args.lr, args.output)
