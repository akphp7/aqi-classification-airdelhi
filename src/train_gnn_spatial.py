"""
Phase C, headline experiment (per RP_Publication_Strength_Strategy.md's
reordered priority): quantify how much naive (transductive) spatial CV
overstates a graph model's ability to generalize to unseen sensor
locations, versus a correctly inductive evaluation, for both GCN and
GraphSAGE.

Two modes, same splits, same models -- only the adjacency used DURING
TRAINING differs:

  - naive (transductive): the model trains using the FULL graph -- test-
    fold nodes' edges are present throughout training, so a training
    example at a node adjacent to a held-out node can have that held-out
    node's contemporaneous features folded into its own representation via
    message passing. Row-level labels are still correctly excluded from the
    loss, but the graph topology used to reach those predictions was never
    "unseen" during training. This is exactly the extra leak channel
    RP_Research_Proposal_GNN_Extension.md Section 2 flags as specific to
    graph models -- row-level spatial blocking (already used for the
    tree/MLP baselines) does not close it.

  - inductive (correctly blocked): for each fold, held-out nodes' edges are
    REMOVED from the graph used during training (their rows/columns zeroed
    in the raw adjacency, then the GCN/SAGE propagation matrices are
    RECOMPUTED from that reduced graph -- never reused stale from the full
    graph) -- so training never routes information through a held-out node,
    directly or indirectly. Evaluation uses the FULL graph (all real
    edges) instead, so the held-out node can aggregate from its actual
    neighbors to produce a prediction -- the whole point of an inductive
    architecture: generalize to a new node using its real neighbors,
    without having trained on it.

Spatial grouping here uses each row's own node_id (its 1km grid cell)
directly as the StratifiedGroupKFold group -- every row from a given node
lands entirely in one fold. This is a tighter, more natural grouping than
the tabular pipeline's ~11km coordinate-rounding trick (src/train.py),
since the graph already has an explicit node concept the tabular pipeline
never needed.

A third mode, no_graph, is included as a control: both A_train and A_eval
are set to the identity matrix, which (see normalize_adjacency /
mean_aggregation_matrix on an identity input) collapses each layer to an
ordinary per-node linear transform with zero cross-node information flow.
This answers a question the naive-vs-inductive gap alone can't: if that gap
is small, is it because there's genuinely little extra leak, or because the
graph isn't contributing much signal in the first place (in which case a
small leak on a weak signal isn't surprising either way)? Comparing naive
against no_graph tells you whether the edges are doing anything at all.

A paired bootstrap on macro-F1 is run at the end for both comparisons
(naive vs inductive, naive vs no_graph), per model -- see
_paired_bootstrap_macro_f1_diff. This is not optional decoration: a few
tenths of a percentage point of difference on a single run is not
distinguishable from noise without it, and RP_Publication_Strength_Strategy.md
flags exactly this as a priority-1 gap in the project's rigor so far.

Usage:
    python -m src.train_gnn_spatial --data data/raw/train.csv --k 5 --epochs 60

Runtime note: this runs 2 models x 3 modes x 5 folds = 30 fold-trainings,
plus a cheap bootstrap pass at the end (a few seconds, no retraining) --
expect somewhere in the 30-90 minute range depending on your machine.
Reduce --epochs if needed; this is still a first pass, not the final tuned
number.
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.evaluate import evaluate_predictions
from src.gnn_models import GCNLayer, GraphClassifier, SAGELayer
from src.graph_utils import (
    build_knn_adjacency,
    build_node_feature_snapshots,
    build_node_index,
    mean_aggregation_matrix,
    normalize_adjacency,
    prepare_graph_dataframe,
)
from src.labels import CATEGORIES
from src.real_data_loader import load_split
from src.train_gnn import (
    _balanced_class_weights,
    _forward_gather,
    _impute_snapshot,
    _standardize_snapshot,
)

N_FOLDS = 5
MODEL_TYPES = {"gcn": GCNLayer, "sage": SAGELayer}
PROP_FN = {
    "gcn": normalize_adjacency,        # D_hat^(-1/2)(A+I)D_hat^(-1/2)
    "sage": mean_aggregation_matrix,   # row-stochastic neighbor mean, no self-loop
}


def _zero_test_nodes(A_sym: np.ndarray, test_node_ids: np.ndarray) -> np.ndarray:
    """
    Remove a set of nodes from the raw adjacency entirely (zero their rows
    AND columns) -- the input to inductive-mode propagation. Done on the
    raw 0/1 adjacency BEFORE normalization, so the degree normalization
    downstream reflects the actual training-only edge structure, not a
    stale full-graph value.
    """
    A_train = A_sym.copy()
    A_train[test_node_ids, :] = 0.0
    A_train[:, test_node_ids] = 0.0
    return A_train


def run_one_model_dual(
    model_type: str,
    snapshots_ready: np.ndarray,
    A_train: np.ndarray,
    A_eval: np.ndarray,
    row_lookup: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    hidden_dim: int,
    epochs: int,
    lr: float,
    num_classes: int,
    seed: int = 42,
):
    """
    Same training loop as train_gnn.run_one_model, except training forward
    passes use A_train and the final evaluation forward pass uses A_eval --
    naive mode passes the same matrix for both, inductive mode passes two
    genuinely different ones (see module docstring).
    """
    torch.manual_seed(seed)
    device = torch.device("cpu")

    X = torch.tensor(snapshots_ready, dtype=torch.float32, device=device)
    A_train_t = torch.tensor(A_train, dtype=torch.float32, device=device)
    A_eval_t = torch.tensor(A_eval, dtype=torch.float32, device=device)

    layer_cls = MODEL_TYPES[model_type]
    in_dim = snapshots_ready.shape[-1]
    model = GraphClassifier(layer_cls, in_dim, hidden_dim, num_classes).to(device)

    y_all = row_lookup["aqi_category"].to_numpy().astype(np.int64)
    bucket_idx_all = row_lookup["hour_bucket_idx"].to_numpy().astype(np.int64)
    node_id_all = row_lookup["node_id"].to_numpy().astype(np.int64)

    y_train = y_all[train_mask]
    class_weights = _balanced_class_weights(y_train, num_classes)
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        logits_train = _forward_gather(model, X, A_train_t, bucket_idx_all[train_mask], node_id_all[train_mask])
        loss = criterion(logits_train, y_train_t)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % max(1, epochs // 5) == 0 or epoch == 0:
            print(f"      [{model_type}] epoch {epoch + 1:>4}/{epochs}  train loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        logits_test = _forward_gather(model, X, A_eval_t, bucket_idx_all[test_mask], node_id_all[test_mask])
        preds_test = logits_test.argmax(dim=1).cpu().numpy()

    return preds_test, y_all[test_mask]


def _paired_bootstrap_macro_f1_diff(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray,
                                     n_boot: int = 1000, seed: int = 42):
    """
    Paired bootstrap on macro-F1(a) - macro-F1(b), resampling row indices
    (with replacement) jointly across y_true/y_pred_a/y_pred_b -- valid
    because a and b are predictions on the EXACT SAME rows in the SAME
    order (both modes iterate the same `splits` object in run() below), so
    this is a real paired comparison, not two independent samples.

    Returns (observed_diff_pp, ci_low_pp, ci_high_pp, frac_boot_diff_le_0).
    The CI is the 2.5th/97.5th percentile of the bootstrap distribution
    (percentile bootstrap). frac_boot_diff_le_0 is a quick one-sided
    significance read: how often the bootstrap said "b was at least as
    good as a" -- small (e.g. < 0.025) means a is reliably better.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    observed = f1_score(y_true, y_pred_a, average="macro") - f1_score(y_true, y_pred_b, average="macro")

    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1_a = f1_score(y_true[idx], y_pred_a[idx], average="macro")
        f1_b = f1_score(y_true[idx], y_pred_b[idx], average="macro")
        diffs[i] = f1_a - f1_b

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    frac_le_0 = float(np.mean(diffs <= 0))
    return observed * 100, ci_low * 100, ci_high * 100, frac_le_0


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

    A_sym, A_norm_full, edge_index = build_knn_adjacency(nodes, k=k)
    A_mean_full = mean_aggregation_matrix(A_sym)
    full_adjacency = {"gcn": A_norm_full, "sage": A_mean_full}
    print(f"Edges: {edge_index.shape[1]}  (k={k})")

    snapshots, hour_buckets, row_lookup = build_node_feature_snapshots(df, feature_cols, nodes)
    row_lookup["aqi_category"] = row_lookup["aqi_category"].astype(int)
    print(f"Snapshot tensor: {snapshots.shape}  |  labeled rows: {len(row_lookup):,}")

    y = row_lookup["aqi_category"].to_numpy()
    node_groups = row_lookup["node_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS)
    splits = list(sgkf.split(np.zeros(len(y)), y, groups=node_groups))
    print(f"Spatial-blocked CV: {N_FOLDS} folds, grouped by node_id (unseen 1km grid cells per fold)")

    num_classes = len(CATEGORIES)
    bucket_idx_all = row_lookup["hour_bucket_idx"].to_numpy()
    node_id_all = row_lookup["node_id"].to_numpy()

    results = {}       # (model_type, mode) -> macro_f1
    predictions = {}   # (model_type, mode) -> (y_true_all, y_pred_all), row-aligned across modes
    I_n = np.eye(n_nodes, dtype=np.float32)  # identity adjacency for the no_graph control

    for model_type in MODEL_TYPES:
        for mode in ("naive", "inductive", "no_graph"):
            print(f"\n=== {model_type.upper()} / {mode}: 5-Fold Spatial-Blocked CV ===")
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
                    A_train = I_n  # no cross-node information flow at all, in training or eval
                else:
                    A_eval = full_adjacency[model_type]
                    if mode == "naive":
                        A_train = A_eval  # SAME matrix for training and eval -- the leak being measured
                    else:
                        A_sym_train = _zero_test_nodes(A_sym, test_node_ids)
                        A_train = PROP_FN[model_type](A_sym_train)  # recomputed, not reused stale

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
            tag = f"{model_type}_spatial_{mode}"
            summary = evaluate_predictions(y_true_all, y_pred_all, output_dir=output_dir, tag=tag)
            results[(model_type, mode)] = summary["macro_f1"]
            predictions[(model_type, mode)] = (y_true_all, y_pred_all)

            os.makedirs(output_dir, exist_ok=True)
            pd.DataFrame({"y_true": y_true_all, "y_pred": y_pred_all}).to_csv(
                os.path.join(output_dir, f"{tag}_predictions.csv"), index=False
            )

    print("\n=== Naive vs. Inductive leakage gap, and Naive vs. No-Graph control (macro-F1) ===")
    print("(all splits are row-identical across modes for a given model, so the bootstrap below is a valid paired test)\n")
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
            "model": model_type, "comparison": "naive_vs_inductive",
            "diff_pp": obs, "ci_low_pp": lo, "ci_high_pp": hi,
            "frac_bootstrap_diff_le_0": frac_le_0,
        })

        graph_gap_pp = (naive_f1 - no_graph_f1) * 100
        obs2, lo2, hi2, frac_le_0_2 = _paired_bootstrap_macro_f1_diff(y_true_naive, y_pred_naive, y_pred_no_graph)
        sig2 = "significant" if (lo2 > 0 or hi2 < 0) else "NOT significant (95% CI includes 0)"
        print(f"    naive - no_graph  = {graph_gap_pp:+.2f} pp  |  95% bootstrap CI [{lo2:+.2f}, {hi2:+.2f}] pp  -> {sig2}")
        stat_rows.append({
            "model": model_type, "comparison": "naive_vs_no_graph",
            "diff_pp": obs2, "ci_low_pp": lo2, "ci_high_pp": hi2,
            "frac_bootstrap_diff_le_0": frac_le_0_2,
        })

    os.makedirs(output_dir, exist_ok=True)
    gap_rows = [{
        "model": mt,
        "naive_macro_f1": results[(mt, "naive")],
        "inductive_macro_f1": results[(mt, "inductive")],
        "no_graph_macro_f1": results[(mt, "no_graph")],
        "naive_minus_inductive_pp": (results[(mt, "naive")] - results[(mt, "inductive")]) * 100,
        "naive_minus_no_graph_pp": (results[(mt, "naive")] - results[(mt, "no_graph")]) * 100,
    } for mt in MODEL_TYPES]
    gap_df = pd.DataFrame(gap_rows)
    gap_path = os.path.join(output_dir, "gnn_naive_vs_inductive_leakage_gap.csv")
    gap_df.to_csv(gap_path, index=False)

    stat_df = pd.DataFrame(stat_rows)
    stat_path = os.path.join(output_dir, "gnn_bootstrap_significance.csv")
    stat_df.to_csv(stat_path, index=False)

    print(f"\nSaved: {gap_path}")
    print(f"Saved: {stat_path}")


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
