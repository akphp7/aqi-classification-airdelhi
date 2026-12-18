"""
Gap 5 (docs/RP_Path_To_Publication.md, Section 4): does edge WEIGHTING matter,
holding the edge SET fixed? Every prior graph experiment in this project uses
a binary (0/1) KNN adjacency -- an edge either exists or doesn't, with no
notion of "how close." This script builds a second adjacency over the exact
same k-nearest-neighbor edge set, but weights each edge by an RBF/Gaussian
kernel of the physical distance between the two nodes (closer neighbors get
a larger propagation weight, farther ones smaller), then compares naive-mode
macro-F1 between the two.

Isolating the right variable, on purpose: the edge SET (which nodes are
connected at all) is identical between the two runs -- only the WEIGHT on
each existing edge differs. This is what makes it a clean weighting
ablation rather than a confounded "different graph" comparison.

Scope, deliberately kept lean (this is the project's lowest-priority,
most-cuttable gap, per the plan doc, and the goal here is a fast, honest
answer, not an exhaustive study):
  - Same-timestamp only, not both horizons -- the weighting question is
    about spatial structure, which doesn't interact with the forecast
    horizon in any way the same-timestamp result wouldn't already reveal.
  - naive mode only, single seed (42, matching every other script's
    default) -- this is an ablation on a model that Gap 2 already showed
    loses decisively to Random Forest either way, so a full multi-seed,
    multi-mode replication isn't warranted; the question is narrowly
    "does this one design choice move the needle," not a new headline
    result.

Bandwidth choice: the RBF kernel's sigma is set to the median distance
across all KNN edges (a standard, data-driven bandwidth heuristic -- avoids
an arbitrary constant that would make the comparison depend on a made-up
hyperparameter).

Usage:
    python -m src.edge_weighting_ablation --data data/raw/train.csv --k 5 --hidden_dim 32 --epochs 60 --output results

Runtime note: 2 models x 2 weightings x 5 folds, single seed, same-timestamp
only = 20 fold-trainings -- a fraction of the other gap scripts. Expect well
under an hour on CPU.
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.evaluate import evaluate_predictions
from src.graph_utils import (
    KM_PER_DEG_LAT,
    KM_PER_DEG_LON,
    build_node_feature_snapshots,
    build_node_index,
    mean_aggregation_matrix,
    normalize_adjacency,
    prepare_graph_dataframe,
)
from src.real_data_loader import load_split
from src.train_gnn import _impute_snapshot, _standardize_snapshot
from src.train_gnn_spatial import (
    MODEL_TYPES,
    N_FOLDS,
    _paired_bootstrap_macro_f1_diff,
    run_one_model_dual,
)

SEED = 42


def build_weighted_knn_adjacency(nodes: pd.DataFrame, k: int = 5):
    """
    Same KNN edge SET as graph_utils.build_knn_adjacency (identical
    cKDTree query, same k, same km-space coordinates), but each edge is
    weighted by an RBF kernel of physical distance instead of a flat 1.0.
    Returns (A_sym_weighted, A_norm_weighted, A_mean_weighted, sigma_km).
    """
    n = len(nodes)
    x_km = (nodes["grid_lon"].to_numpy() * KM_PER_DEG_LON)
    y_km = (nodes["grid_lat"].to_numpy() * KM_PER_DEG_LAT)
    coords_km = np.stack([x_km, y_km], axis=1)

    tree = cKDTree(coords_km)
    k_query = min(k + 1, n)
    dists, idxs = tree.query(coords_km, k=k_query)
    if idxs.ndim == 1:
        idxs = idxs[:, None]
        dists = dists[:, None]

    rows = np.repeat(np.arange(n), idxs.shape[1])
    cols = idxs.ravel()
    dvals = dists.ravel()
    keep = rows != cols  # drop self-matches, same as the binary builder

    edge_dists = dvals[keep]
    sigma = float(np.median(edge_dists)) if len(edge_dists) else 1.0
    sigma = sigma if sigma > 1e-6 else 1.0
    weights = np.exp(-(edge_dists ** 2) / (2 * sigma ** 2))

    A = np.zeros((n, n), dtype=np.float32)
    A[rows[keep], cols[keep]] = weights.astype(np.float32)

    # Symmetrize by taking the max of the two directions, same convention
    # graph_utils.build_knn_adjacency uses for the binary case -- an edge's
    # weight is the stronger of the two directional KNN weights.
    A_sym = np.maximum(A, A.T)
    A_norm = normalize_adjacency(A_sym)
    A_mean = mean_aggregation_matrix(A_sym)
    return A_sym, A_norm, A_mean, sigma


def run(data_path: str, k: int, hidden_dim: int, epochs: int, lr: float, output_dir: str):
    print(f"Loading {data_path} ...")
    df = load_split(data_path)
    df, feature_cols = prepare_graph_dataframe(df)
    n_before = len(df)
    df = df.dropna(subset=["aqi_category"]).reset_index(drop=True)
    if len(df) != n_before:
        print(f"Dropped {n_before - len(df):,} rows with missing aqi_category (missing pm2_5)")

    nodes = build_node_index(df)
    n_nodes = len(nodes)
    print(f"Nodes: {n_nodes}")

    from src.graph_utils import build_knn_adjacency
    A_sym_bin, A_norm_bin, edge_index = build_knn_adjacency(nodes, k=k)
    A_mean_bin = mean_aggregation_matrix(A_sym_bin)
    A_sym_w, A_norm_w, A_mean_w, sigma = build_weighted_knn_adjacency(nodes, k=k)
    print(f"Edges: {edge_index.shape[1]} (k={k})  |  RBF bandwidth sigma={sigma:.3f} km")

    adjacency_variants = {
        "binary": {"gcn": A_norm_bin, "sage": A_mean_bin},
        "distance_weighted": {"gcn": A_norm_w, "sage": A_mean_w},
    }

    snapshots, hour_buckets, row_lookup = build_node_feature_snapshots(df, feature_cols, nodes)
    row_lookup["aqi_category"] = row_lookup["aqi_category"].astype(int)
    print(f"Snapshot tensor: {snapshots.shape}  |  labeled rows: {len(row_lookup):,}")

    y = row_lookup["aqi_category"].to_numpy()
    node_groups = row_lookup["node_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS)
    splits = list(sgkf.split(np.zeros(len(y)), y, groups=node_groups))
    print(f"Spatial-blocked CV: {N_FOLDS} folds, grouped by node_id (same splits for both weightings)")

    num_classes = int(y.max()) + 1
    bucket_idx_all = row_lookup["hour_bucket_idx"].to_numpy()
    node_id_all = row_lookup["node_id"].to_numpy()

    predictions = {}  # (model_type, variant) -> (y_true_all, y_pred_all)
    results_rows = []

    for model_type in MODEL_TYPES:
        for variant_name, adjacency in adjacency_variants.items():
            print(f"\n=== {model_type.upper()} / {variant_name}: naive mode, {N_FOLDS}-fold spatial CV ===")
            A = adjacency[model_type]
            fold_preds, fold_true = [], []
            for fold_idx, (train_idx, test_idx) in enumerate(splits):
                train_mask = np.zeros(len(y), dtype=bool)
                train_mask[train_idx] = True
                test_mask = np.zeros(len(y), dtype=bool)
                test_mask[test_idx] = True

                snapshots_imputed = _impute_snapshot(
                    snapshots, bucket_idx_all[train_mask], node_id_all[train_mask]
                )
                snapshots_ready = _standardize_snapshot(
                    snapshots_imputed, bucket_idx_all[train_mask], node_id_all[train_mask]
                )

                preds, true = run_one_model_dual(
                    model_type, snapshots_ready, A, A, row_lookup,
                    train_mask, test_mask, hidden_dim, epochs, lr, num_classes,
                    seed=SEED,
                )
                fold_preds.append(preds)
                fold_true.append(true)
                print(f"  fold {fold_idx + 1}/{N_FOLDS}: {train_mask.sum():,} train / {test_mask.sum():,} test rows")

            y_true_all = np.concatenate(fold_true)
            y_pred_all = np.concatenate(fold_preds)
            tag = f"{model_type}_edgeweight_{variant_name}"
            summary = evaluate_predictions(y_true_all, y_pred_all, output_dir=output_dir, tag=tag)
            predictions[(model_type, variant_name)] = (y_true_all, y_pred_all)
            results_rows.append({
                "model": model_type, "variant": variant_name,
                "macro_f1": summary["macro_f1"], "seed": SEED,
            })

    print(f"\n=== Binary vs. distance-weighted KNN, naive mode, same-timestamp (seed={SEED}) ===")
    comparison_rows = []
    for model_type in MODEL_TYPES:
        y_true_bin, y_pred_bin = predictions[(model_type, "binary")]
        y_true_w, y_pred_w = predictions[(model_type, "distance_weighted")]
        assert np.array_equal(y_true_bin, y_true_w), "folds should be identical across variants"

        f1_bin = f1_score(y_true_bin, y_pred_bin, average="macro")
        f1_w = f1_score(y_true_w, y_pred_w, average="macro")
        gap_pp, ci_low, ci_high, frac_le_0 = _paired_bootstrap_macro_f1_diff(y_true_bin, y_pred_bin, y_pred_w)
        sig = "significant" if (ci_low > 0 or ci_high < 0) else "NOT significant (95% CI includes 0)"
        direction = "binary ahead" if gap_pp > 0 else "distance-weighted ahead"
        print(f"  {model_type.upper()}: binary={f1_bin*100:.2f}%  distance_weighted={f1_w*100:.2f}%  "
              f"binary-minus-weighted={gap_pp:+.2f}pp  95% CI [{ci_low:+.2f}, {ci_high:+.2f}]pp  "
              f"-> {sig} ({direction})")
        comparison_rows.append({
            "model": model_type, "binary_macro_f1": f1_bin, "distance_weighted_macro_f1": f1_w,
            "binary_minus_weighted_pp": gap_pp, "ci_low_pp": ci_low, "ci_high_pp": ci_high,
            "significant": bool(ci_low > 0 or ci_high < 0), "seed": SEED,
        })

    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "edge_weighting_ablation_macro_f1.csv")
    comparison_path = os.path.join(output_dir, "edge_weighting_ablation_comparison.csv")
    pd.DataFrame(results_rows).to_csv(results_path, index=False)
    pd.DataFrame(comparison_rows).to_csv(comparison_path, index=False)
    print(f"\nSaved: {results_path}\nSaved: {comparison_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    run(args.data, args.k, args.hidden_dim, args.epochs, args.lr, args.output)
