"""
Phase B (Month 2's first step, per RP_Research_Proposal_GNN_Extension.md
Section 5): train a GCN and a GraphSAGE model end-to-end under plain random
K-Fold, as a sanity check -- confirms the pipeline trains correctly and CPU
training time is manageable. NOT a headline result.

Why random K-Fold, and why that's fine here: message passing at this step
legitimately draws on OTHER nodes' contemporaneous feature readings as
neighbor context, even when those nodes belong to this fold's test set at a
different hour. That is not label leakage -- it's features, not labels, and
a different node than the one being scored -- and it mirrors exactly how
this project's existing tabular K-Fold baseline has always been used: an
intentionally leaky reference point, never the number used to claim
generalization (see README.md / leakage_and_baseline_results.md). The
inductive, leak-free version (edge removal for held-out nodes, per
RP_Publication_Strength_Strategy.md's reordered priority) is Phase C, a
separate script -- this one does not implement it.

Usage:
    python -m src.train_gnn --data data/raw/train.csv --k 5 --epochs 60
"""

import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

from src.evaluate import evaluate_predictions
from src.gnn_models import GCNLayer, GraphClassifier, SAGELayer
from src.graph_utils import (
    build_knn_adjacency,
    build_node_feature_snapshots,
    build_node_index,
    mean_aggregation_matrix,
    prepare_graph_dataframe,
)
from src.labels import CATEGORIES
from src.real_data_loader import load_split

N_FOLDS = 5
MODEL_TYPES = {"gcn": GCNLayer, "sage": SAGELayer}


def _impute_snapshot(snapshots: np.ndarray, train_bucket_idx: np.ndarray, train_node_id: np.ndarray) -> np.ndarray:
    """
    Fit a per-feature median on the snapshot cells belonging to THIS FOLD'S
    TRAINING rows only, then fill every NaN in the full snapshot tensor with
    those training-only statistics. Same discipline as src/train.py's
    _impute_train_test (fit on train, apply broadly to fill remaining gaps
    including cells this fold never scores) -- extended here to the graph
    setting instead of a flat feature matrix.
    """
    train_cells = snapshots[train_bucket_idx, train_node_id, :]  # (n_train_rows, F)
    medians = np.nanmedian(train_cells, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)  # guard: a feature all-NaN even in train

    out = snapshots.copy()
    nan_mask = np.isnan(out)
    fill = np.broadcast_to(medians, out.shape)
    out[nan_mask] = fill[nan_mask]
    return out


def _standardize_snapshot(snapshots_imputed: np.ndarray, train_bucket_idx: np.ndarray, train_node_id: np.ndarray) -> np.ndarray:
    """
    Fit per-feature mean/std on THIS FOLD'S TRAINING rows only (post-
    imputation, so no NaNs remain), then apply (x - mean) / std to the
    whole tensor. Unlike the tree models, a GCN/SAGE is a neural net and is
    exactly as scale-sensitive as the MLP already is elsewhere in this
    project (models.py's get_mlp() wraps it in a StandardScaler for
    precisely this reason -- see its docstring). Without this, raw feature
    magnitudes (pressure ~1000, lag PM values up to ~900+) blow up the
    initial logits and loss; skipping this step is not a viable option, not
    a stylistic choice.
    """
    train_cells = snapshots_imputed[train_bucket_idx, train_node_id, :]  # (n_train_rows, F)
    mean = train_cells.mean(axis=0)
    std = train_cells.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)  # guard against a constant feature in this fold

    out = (snapshots_imputed - mean) / std
    return out.astype(np.float32)


def _forward_gather(model, X: torch.Tensor, A: torch.Tensor, bucket_idx: np.ndarray, node_id: np.ndarray) -> torch.Tensor:
    """Full-batch forward pass over the whole snapshot tensor (small enough
    at this graph size, see module docstring / smoke-test timing note),
    then gather logits at the specific (bucket, node) rows requested."""
    logits_all = model(X, A)  # (n_buckets, n_nodes, n_classes)
    b = torch.as_tensor(bucket_idx, dtype=torch.long)
    n = torch.as_tensor(node_id, dtype=torch.long)
    return logits_all[b, n]  # (len(bucket_idx), n_classes)


def _balanced_class_weights(y_train: np.ndarray, num_classes: int) -> np.ndarray:
    """
    sklearn's compute_class_weight errors if a requested class has zero
    training examples -- a real risk here for 'Good' (4 samples total in
    the whole dataset, per README.md; a 5-way stratified split can and will
    leave it absent from some folds' training set entirely). Weight only
    the classes actually present; absent classes get a harmless placeholder
    weight of 1.0 since they never appear as a target in this fold's loss.
    """
    weights = np.ones(num_classes, dtype=np.float32)
    present = np.unique(y_train)
    present_weights = compute_class_weight("balanced", classes=present, y=y_train)
    for cls, w in zip(present, present_weights):
        weights[int(cls)] = w
    return weights


def run_one_model(
    model_type: str,
    snapshots_imputed: np.ndarray,
    A: np.ndarray,
    row_lookup: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    hidden_dim: int,
    epochs: int,
    lr: float,
    num_classes: int,
    seed: int = 42,
):
    torch.manual_seed(seed)
    device = torch.device("cpu")

    X = torch.tensor(snapshots_imputed, dtype=torch.float32, device=device)
    A_t = torch.tensor(A, dtype=torch.float32, device=device)

    layer_cls = MODEL_TYPES[model_type]
    in_dim = snapshots_imputed.shape[-1]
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
        logits_train = _forward_gather(model, X, A_t, bucket_idx_all[train_mask], node_id_all[train_mask])
        loss = criterion(logits_train, y_train_t)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch == 0:
            print(f"    [{model_type}] epoch {epoch + 1:>4}/{epochs}  train loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        logits_test = _forward_gather(model, X, A_t, bucket_idx_all[test_mask], node_id_all[test_mask])
        preds_test = logits_test.argmax(dim=1).cpu().numpy()

    return preds_test, y_all[test_mask]


def run(data_path: str, k: int, hidden_dim: int, epochs: int, lr: float, output_dir: str, split_strategy: str):
    if split_strategy != "kfold":
        raise NotImplementedError(
            "Only --split_strategy kfold is implemented in this sanity-check script "
            "(Phase B). Leak-free spatial/temporal graph CV is Phase C, a separate "
            "script -- inductive edge removal changes the adjacency per fold, which "
            "this simple full-batch trainer does not yet handle."
        )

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

    A_sym, A_norm, edge_index = build_knn_adjacency(nodes, k=k)
    print(f"Edges: {edge_index.shape[1]}  (k={k})")

    # GraphSAGE's mean aggregator: pure row-normalized neighbor mean, no
    # self-loop (SAGELayer's self_linear handles the self term separately).
    A_mean = mean_aggregation_matrix(A_sym)

    snapshots, hour_buckets, row_lookup = build_node_feature_snapshots(df, feature_cols, nodes)
    row_lookup["aqi_category"] = row_lookup["aqi_category"].astype(int)
    print(f"Snapshot tensor: {snapshots.shape}  |  labeled rows: {len(row_lookup):,}")

    y = row_lookup["aqi_category"].to_numpy()
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(len(y)), y))

    num_classes = len(CATEGORIES)
    adjacency_by_model = {"gcn": A_norm, "sage": A_mean}

    for model_type in MODEL_TYPES:
        print(f"\n=== {model_type.upper()}: 5-Fold Stratified CV (random, transductive -- sanity check only) ===")
        A = adjacency_by_model[model_type]
        fold_preds, fold_true = [], []

        bucket_idx_all = row_lookup["hour_bucket_idx"].to_numpy()
        node_id_all = row_lookup["node_id"].to_numpy()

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

            print(f"  fold {fold_idx + 1}/{N_FOLDS}: {train_mask.sum():,} train / {test_mask.sum():,} test rows")
            preds, true = run_one_model(
                model_type, snapshots_ready, A, row_lookup, train_mask, test_mask,
                hidden_dim, epochs, lr, num_classes,
            )
            fold_preds.append(preds)
            fold_true.append(true)

        y_pred_all = np.concatenate(fold_preds)
        y_true_all = np.concatenate(fold_true)
        evaluate_predictions(y_true_all, y_pred_all, output_dir=output_dir, tag=f"{model_type}_kfold_sanity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--split_strategy", default="kfold", choices=["kfold"])
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    run(args.data, args.k, args.hidden_dim, args.epochs, args.lr, args.output, args.split_strategy)
