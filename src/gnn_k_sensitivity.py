"""
k-sensitivity sweep for the naive-vs-inductive spatial leakage gap
(src/train_gnn_spatial.py's headline experiment), matching Sharma (2025)'s
own ablation range (k=2-7) and RP_Research_Proposal_GNN_Extension.md's
Phase D ("light sensitivity check on k... not exhaustive tuning").

Why this matters beyond "does k=5 hold up": the naive-vs-inductive gap
measured at k=5 was a well-powered null (95% CI tightly around zero, not an
underpowered non-result -- see results/gnn_bootstrap_significance.csv from
train_gnn_spatial.py). More neighbors per node means more potential leak
exposure per training example, so sweeping k turns a single flat "no leak
found at k=5" into a dose-response check: does the gap stay near zero as k
grows, or does it start appearing past some point? Either answer is a
stronger, more defensible claim than the single k=5 result alone.

The no_graph control is NOT repeated here -- it doesn't depend on k (it's
the identity adjacency), so the k=5 run's no_graph numbers already cover
it; re-running it at every k would just burn CPU time re-measuring the same
thing.

Usage:
    python -m src.gnn_k_sensitivity --data data/raw/train.csv --k_values 2,3,5,7 --epochs 40

Runtime note: with the defaults (4 k-values x 2 models x 2 modes x 5 folds
= 80 fold-trainings at epochs=40), expect roughly 1-2 hours depending on
your machine -- this is a genuinely large sweep, not a quick check. Reduce
--k_values (e.g. "3,5") or --epochs if you want a faster first look; you
can always widen it later since timeline isn't the binding constraint here.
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
from src.labels import CATEGORIES
from src.real_data_loader import load_split
from src.train_gnn import _impute_snapshot, _standardize_snapshot
from src.train_gnn_spatial import (
    MODEL_TYPES,
    PROP_FN,
    N_FOLDS,
    _paired_bootstrap_macro_f1_diff,
    _zero_test_nodes,
    run_one_model_dual,
)


def run(data_path: str, k_values: list, hidden_dim: int, epochs: int, lr: float, output_dir: str):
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

    snapshots, hour_buckets, row_lookup = build_node_feature_snapshots(df, feature_cols, nodes)
    row_lookup["aqi_category"] = row_lookup["aqi_category"].astype(int)
    print(f"Snapshot tensor: {snapshots.shape}  |  labeled rows: {len(row_lookup):,}")

    y = row_lookup["aqi_category"].to_numpy()
    node_groups = row_lookup["node_id"].to_numpy()
    # Splits depend only on node_id groupings, not on k -- computed once,
    # reused for every k so the same held-out nodes are compared across the
    # sweep (apples to apples).
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS)
    splits = list(sgkf.split(np.zeros(len(y)), y, groups=node_groups))
    print(f"Spatial-blocked CV: {N_FOLDS} folds, grouped by node_id (same splits reused for every k)")

    num_classes = len(CATEGORIES)
    bucket_idx_all = row_lookup["hour_bucket_idx"].to_numpy()
    node_id_all = row_lookup["node_id"].to_numpy()

    sweep_rows = []

    for k in k_values:
        print(f"\n{'#' * 60}\n# k = {k}\n{'#' * 60}")
        A_sym, A_norm_full, edge_index = build_knn_adjacency(nodes, k=k)
        A_mean_full = mean_aggregation_matrix(A_sym)
        full_adjacency = {"gcn": A_norm_full, "sage": A_mean_full}
        avg_degree = A_sym.sum(axis=1).mean()
        print(f"Edges: {edge_index.shape[1]}  (k={k}, mean degree after symmetrizing: {avg_degree:.2f})")

        for model_type in MODEL_TYPES:
            preds_by_mode = {}
            for mode in ("naive", "inductive"):
                print(f"\n=== k={k} / {model_type.upper()} / {mode}: 5-Fold Spatial-Blocked CV ===")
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

                    A_eval = full_adjacency[model_type]
                    if mode == "naive":
                        A_train = A_eval
                    else:
                        A_sym_train = _zero_test_nodes(A_sym, test_node_ids)
                        A_train = PROP_FN[model_type](A_sym_train)

                    print(f"  fold {fold_idx + 1}/{N_FOLDS}: {train_mask.sum():,} train / "
                          f"{test_mask.sum():,} test rows ({len(test_node_ids)} held-out nodes)")
                    preds, true = run_one_model_dual(
                        model_type, snapshots_ready, A_train, A_eval, row_lookup,
                        train_mask, test_mask, hidden_dim, epochs, lr, num_classes,
                    )
                    fold_preds.append(preds)
                    fold_true.append(true)

                y_pred_all = np.concatenate(fold_preds)
                y_true_all = np.concatenate(fold_true)
                tag = f"{model_type}_spatial_k{k}_{mode}"
                summary = evaluate_predictions(y_true_all, y_pred_all, output_dir=output_dir, tag=tag)
                preds_by_mode[mode] = (y_true_all, y_pred_all, summary["macro_f1"])

            y_true_naive, y_pred_naive, naive_f1 = preds_by_mode["naive"]
            _, y_pred_inductive, inductive_f1 = preds_by_mode["inductive"]
            gap_pp, ci_low, ci_high, frac_le_0 = _paired_bootstrap_macro_f1_diff(
                y_true_naive, y_pred_naive, y_pred_inductive
            )
            significant = bool(ci_low > 0 or ci_high < 0)
            print(f"\n  >>> k={k} {model_type.upper()}: naive={naive_f1*100:.2f}%  inductive={inductive_f1*100:.2f}%  "
                  f"gap={gap_pp:+.2f}pp  95% CI [{ci_low:+.2f}, {ci_high:+.2f}]pp  "
                  f"-> {'SIGNIFICANT' if significant else 'not significant'}")

            sweep_rows.append({
                "k": k,
                "model": model_type,
                "mean_degree": avg_degree,
                "naive_macro_f1": naive_f1,
                "inductive_macro_f1": inductive_f1,
                "gap_pp": gap_pp,
                "ci_low_pp": ci_low,
                "ci_high_pp": ci_high,
                "significant": significant,
            })

    os.makedirs(output_dir, exist_ok=True)
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_path = os.path.join(output_dir, "gnn_k_sensitivity.csv")
    sweep_df.to_csv(sweep_path, index=False)

    print(f"\n{'=' * 70}")
    print("k-sensitivity summary: naive-vs-inductive leakage gap by k")
    print(f"{'=' * 70}")
    print(sweep_df.to_string(index=False))
    print(f"\nSaved: {sweep_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--k_values", default="2,3,5,7", help="Comma-separated list of k values to sweep")
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    k_values = [int(x) for x in args.k_values.split(",")]
    run(args.data, k_values, args.hidden_dim, args.epochs, args.lr, args.output)
