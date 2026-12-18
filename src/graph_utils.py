"""
Graph construction for the GNN extension (RP_Research_Proposal_GNN_Extension.md,
Section 4.1). This is Month 1's "begin graph construction (KDTree adjacency,
node/edge feature tensors)" deliverable from the submitted research plan.

Design, matching Section 4.1 of the proposal exactly:
  - Nodes: the ~265 distinct 1km grid cells real_data_loader.py already uses
    for lag-matching -- NOT raw GPS points. Reusing that exact grid keeps this
    module consistent with the rest of the (audited) pipeline rather than
    introducing a second, competing notion of "location".
  - Edges: k-nearest-neighbor graph over node centroids via
    scipy.spatial.cKDTree, k=5 default (matches Sharma 2025's ablation range
    of 2-7), symmetrized (undirected), self-loops added, then normalized as
    D_hat^(-1/2) (A + I) D_hat^(-1/2) -- the exact propagation matrix named in
    the proposal's Section 4.2 formula, ready to plug into a GCN forward pass.
  - Node features: the SAME engineered feature set already in production in
    real_data_loader.py (lat/lon, hour, day_of_week, pressure, temperature,
    humidity, 8 lag columns) -- no new feature engineering, reusing verified,
    audited code. This module calls real_data_loader's own helper functions
    directly rather than duplicating their logic.

What this module deliberately does NOT do (out of scope for "begin graph
construction", left for the Month 2 training script):
  - No missing-node imputation. A grid cell with no reading in a given hour
    bucket is left as NaN in the snapshot tensor. Imputing here would risk
    repeating this project's own earlier leakage bug (the median imputer that
    used to be fit before the train/test split, fixed in train.py /
    regression_baseline.py) -- imputation must be fit per training fold, which
    only the training script knows about.
  - No GCN/GAT model code, no train/val/test split. Construction only.

Usage (smoke test):
    python -m src.graph_utils --data data/raw/train.csv --k 5
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.real_data_loader import (
    KM_PER_DEG_LAT,
    KM_PER_DEG_LON,
    add_lag_features,
    add_time_features,
    load_split,
)
from src.labels import add_aqi_category

BASE_FEATURE_COLS = [
    "lat",
    "lon",
    "hour",
    "day_of_week",
    "pressure",
    "temperature",
    "humidity",
]


def add_grid_cell(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign each row to a 1km x 1km grid cell (grid_lat, grid_lon).

    This must produce IDENTICAL cells to real_data_loader.add_lag_features's
    internal binning (its lines computing grid_lat/grid_lon), since node
    identity here has to match the grid lag-matching already relies on. It is
    reimplemented here (rather than imported) only because add_lag_features
    drops these two columns before returning; the formula itself is copied
    verbatim from there, not re-derived, to avoid any drift risk.
    """
    df = df.copy()
    df["grid_lat"] = ((df["lat"] * KM_PER_DEG_LAT).round(0) / KM_PER_DEG_LAT).astype("float32")
    df["grid_lon"] = ((df["lon"] * KM_PER_DEG_LON).round(0) / KM_PER_DEG_LON).astype("float32")
    return df


def prepare_graph_dataframe(df: pd.DataFrame):
    """
    Run the same audited feature engineering real_data_loader.build_feature_matrix
    uses, but keep the full DataFrame (timestamp + grid cell columns included)
    instead of narrowing to X only -- graph construction needs every row's
    (node, hour-bucket) address, which build_feature_matrix's return value
    (X, y, feature_cols) doesn't preserve.

    Returns (df, feature_cols) where feature_cols is IDENTICAL to what
    real_data_loader.build_feature_matrix produces (base cols + lag cols),
    so node features here are feature-for-feature the same as the tabular
    baselines' features.
    """
    df = add_time_features(df)
    df = add_lag_features(df)  # adds *_lagNd columns; internally grids+drops grid_lat/grid_lon
    df = add_grid_cell(df)     # recompute the same grid cell columns for node mapping
    df = add_aqi_category(df, pm_col="pm2_5", out_col="aqi_category")

    feature_cols = BASE_FEATURE_COLS + [c for c in df.columns if "_lag" in c]
    return df, feature_cols


def build_node_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicate grid cells into a node table: columns [node_id, grid_lat, grid_lon].
    df must already have grid_lat/grid_lon (see prepare_graph_dataframe / add_grid_cell).
    """
    nodes = (
        df[["grid_lat", "grid_lon"]]
        .drop_duplicates()
        .sort_values(["grid_lat", "grid_lon"])
        .reset_index(drop=True)
    )
    nodes["node_id"] = nodes.index.astype(int)
    return nodes[["node_id", "grid_lat", "grid_lon"]]


def normalize_adjacency(A_sym: np.ndarray) -> np.ndarray:
    """
    D_hat^(-1/2) (A + I) D_hat^(-1/2) -- the GCN propagation matrix (Kipf &
    Welling), factored out from build_knn_adjacency so Phase C's inductive
    spatial CV can recompute this for a TRAINING-ONLY subgraph (held-out
    nodes' edges zeroed out first) using the exact same formula the full
    graph uses here, rather than reusing a stale normalization computed
    from a different edge set.
    """
    n = A_sym.shape[0]
    A_hat = A_sym + np.eye(n, dtype=np.float32)
    deg = A_hat.sum(axis=1)
    deg_inv_sqrt = np.zeros_like(deg)
    nonzero = deg > 0
    deg_inv_sqrt[nonzero] = np.power(deg[nonzero], -0.5)
    D_inv_sqrt = np.diag(deg_inv_sqrt)
    return (D_inv_sqrt @ A_hat @ D_inv_sqrt).astype(np.float32)


def mean_aggregation_matrix(A_sym: np.ndarray) -> np.ndarray:
    """
    Row-stochastic neighbor-mean matrix (NO self-loop) for GraphSAGE's mean
    aggregator -- SAGELayer adds the self term separately via its own
    self_linear. Factored out the same way normalize_adjacency is, for the
    same reason: Phase C needs to recompute this for a training-only
    subgraph, not just reuse the full-graph version.
    """
    deg = A_sym.sum(axis=1, keepdims=True)
    deg = np.where(deg == 0, 1.0, deg)  # guarded; graph_utils guarantees deg >= k >= 1 in practice
    return (A_sym / deg).astype(np.float32)


def build_knn_adjacency(nodes: pd.DataFrame, k: int = 5):
    """
    KNN graph over node centroids, in km-space (not raw degrees -- lat/lon
    degrees aren't equal-distance, so ranking neighbors in degree-space would
    be a real distortion at this latitude). Returns:
      - A_sym       : (n, n) symmetrized 0/1 adjacency (no self-loops), float32
      - A_norm      : (n, n) normalized propagation matrix, via normalize_adjacency()
      - edge_index  : (2, num_edges) COO edge list (from A_sym, excl. self-loops),
                      the format a hand-rolled PyTorch GCN/GAT forward pass will want
    """
    n = len(nodes)
    x_km = (nodes["grid_lon"].to_numpy() * KM_PER_DEG_LON)
    y_km = (nodes["grid_lat"].to_numpy() * KM_PER_DEG_LAT)
    coords_km = np.stack([x_km, y_km], axis=1)

    tree = cKDTree(coords_km)
    k_query = min(k + 1, n)  # +1 to include the point itself, capped at n
    _, idxs = tree.query(coords_km, k=k_query)
    if idxs.ndim == 1:  # cKDTree squeezes when k_query == 1
        idxs = idxs[:, None]

    A = np.zeros((n, n), dtype=np.float32)
    rows = np.repeat(np.arange(n), idxs.shape[1])
    cols = idxs.ravel()
    keep = rows != cols  # drop self-matches from the KNN query
    A[rows[keep], cols[keep]] = 1.0

    A_sym = np.maximum(A, A.T)  # undirected: an edge if either direction was a KNN edge
    A_norm = normalize_adjacency(A_sym)

    edge_index = np.array(np.nonzero(A_sym), dtype=np.int64)  # shape (2, num_edges)

    return A_sym, A_norm, edge_index


def build_node_feature_snapshots(df: pd.DataFrame, feature_cols: list, nodes: pd.DataFrame):
    """
    Build an (n_hour_buckets, n_nodes, n_features) tensor: one node-feature
    snapshot per hour bucket, hour buckets floored the same way
    real_data_loader.add_lag_features already does internally.

    Any (node, hour_bucket) with no reading is left as NaN -- see module
    docstring for why imputation is deliberately NOT done here.

    Returns:
      - snapshots   : np.ndarray, shape (n_buckets, n_nodes, n_features), float32
      - hour_buckets: pd.DatetimeIndex, length n_buckets, snapshots[i] <-> hour_buckets[i]
      - row_lookup  : DataFrame, one row per original data row, columns
                      [hour_bucket, hour_bucket_idx, node_id, aqi_category] --
                      lets a training script map any labeled example to its
                      (snapshot, node) position for a GCN forward pass.
    """
    df = df.copy()
    df["hour_bucket"] = df["timestamp"].dt.floor("h")

    node_lookup = nodes.set_index(["grid_lat", "grid_lon"])["node_id"]
    df = df.join(node_lookup, on=["grid_lat", "grid_lon"])

    hour_buckets = pd.DatetimeIndex(sorted(df["hour_bucket"].unique()))
    bucket_pos = {b: i for i, b in enumerate(hour_buckets)}

    n_buckets = len(hour_buckets)
    n_nodes = len(nodes)
    n_feats = len(feature_cols)
    snapshots = np.full((n_buckets, n_nodes, n_feats), np.nan, dtype=np.float32)

    # Average if >1 reading lands in the same (node, hour) cell (rare; kept
    # simple and explicit rather than picking first-arbitrary).
    grouped = df.groupby(["hour_bucket", "node_id"])[feature_cols].mean()
    b_pos = grouped.index.get_level_values("hour_bucket").map(bucket_pos).to_numpy()
    n_pos = grouped.index.get_level_values("node_id").to_numpy().astype(int)
    snapshots[b_pos, n_pos, :] = grouped.to_numpy(dtype=np.float32)

    row_lookup = df[["hour_bucket", "node_id", "aqi_category"]].copy()
    row_lookup["hour_bucket_idx"] = row_lookup["hour_bucket"].map(bucket_pos)
    row_lookup = row_lookup.reset_index(drop=True)

    return snapshots, hour_buckets, row_lookup


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/train.csv")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    print(f"Loading {args.data} ...")
    df = load_split(args.data)
    df, feature_cols = prepare_graph_dataframe(df)
    print(f"Rows: {len(df):,}  |  feature columns ({len(feature_cols)}): {feature_cols}")

    nodes = build_node_index(df)
    print(f"\nNodes (unique 1km grid cells): {len(nodes)}")

    A_sym, A_norm, edge_index = build_knn_adjacency(nodes, k=args.k)
    print(f"KNN adjacency: k={args.k}  |  edges (directed, symmetrized): {edge_index.shape[1]}")
    print(f"Normalized propagation matrix A_norm shape: {A_norm.shape}")
    deg_check = A_sym.sum(axis=1)
    print(f"Degree stats (post-symmetrize, no self-loop): min={deg_check.min():.0f} "
          f"mean={deg_check.mean():.2f} max={deg_check.max():.0f}")

    snapshots, hour_buckets, row_lookup = build_node_feature_snapshots(df, feature_cols, nodes)
    print(f"\nSnapshot tensor shape (hour_buckets, nodes, features): {snapshots.shape}")

    # Coverage sanity check -- should land close to the abstract's claim of a
    # median of ~39/265 (14.7%) cells reporting per hour, as an independent
    # cross-check that this construction matches the dataset's known sparsity.
    reporting_mask = ~np.isnan(snapshots[:, :, 0])  # col 0 = lat, always present if node has any row
    per_hour_coverage = reporting_mask.sum(axis=1)
    print(f"\nCoverage per hour bucket over {len(hour_buckets)} buckets:")
    print(f"  median cells reporting: {np.median(per_hour_coverage):.0f} / {len(nodes)} "
          f"({100 * np.median(per_hour_coverage) / len(nodes):.1f}%)")
    print(f"  mean:   {per_hour_coverage.mean():.1f}")
    print(f"  min/max: {per_hour_coverage.min():.0f} / {per_hour_coverage.max():.0f}")
    print(f"\nrow_lookup: {len(row_lookup):,} rows, columns {list(row_lookup.columns)}")
