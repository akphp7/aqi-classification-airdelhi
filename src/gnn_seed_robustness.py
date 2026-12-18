"""
Gap 1 (docs/RP_Path_To_Publication.md, Section 4): is the naive-vs-inductive
spatial-leakage gap -- and, if included via --modes, the naive-vs-no_graph
graph-contribution gap -- a stable finding, or an artifact of the single
random seed (seed=42) every prior GNN run in this project has used?

Motivation, precisely: train_gnn_spatial.py's same-timestamp naive-vs-
inductive gap was already flagged (v1 of the plan doc) as sign-unstable
across k in earlier experimentation -- a classic single-seed noise
signature. train_gnn_forecast.py's 24h-ahead run then produced a small but
*significant and consistent* naive-vs-inductive gap (+0.18pp, both
architectures) -- the first time this specific comparison has come out
clean rather than noisy. One seed answering "significant" is not enough
evidence that this is a real, forecast-specific leak rather than this
particular seed landing on the significant side by chance. This script
re-runs the same comparison across several different random seeds, with
the fold structure held fixed, so the only thing varying between runs is
the GNN's weight initialization and training stochasticity -- exactly what
a seed-variance check needs to isolate.

Design (kept lean given how much this multiplies compute):
  - Folds are built ONCE per horizon (deterministic StratifiedGroupKFold,
    node_id-grouped, unshuffled -- identical discipline to
    train_gnn_spatial.py / train_gnn_forecast.py), then reused unchanged
    across every seed. Only run_one_model_dual's `seed` argument changes,
    which only affects torch.manual_seed (weight init + training-time
    stochasticity) -- so any spread across seeds in the results below is
    attributable to the model's own training randomness, not to a
    different train/test partition.
  - Per-fold imputation/standardization is computed ONCE per fold (it only
    depends on the fold's train mask, not on the seed) and reused across
    seeds, to avoid redundant recomputation.
  - By default only ("naive", "inductive") are swept across seeds -- this
    is the specific comparison flagged as needing a robustness check. The
    naive-vs-no_graph comparison (does the graph contribute signal at all)
    was NOT flagged as unstable and has already been computed once per
    horizon (results/gnn_naive_vs_inductive_leakage_gap.csv,
    results/gnn_forecast24h_leakage_gap.csv) -- pass
    --modes naive,inductive,no_graph to additionally sweep it here too, at
    roughly 1.5x the compute cost.
  - Both same-timestamp and the 24h-ahead forecast horizon are covered in
    one run, sharing one graph construction and one node-feature snapshot
    tensor (same discipline as gnn_vs_tree_matched.py), since only the
    LABEL differs between the two.

Usage:
    python -m src.gnn_seed_robustness --data data/raw/train.csv --k 5 \
        --epochs 60 --horizon_hours 24 --seeds 42,7,123

Runtime note: fold-trainings = 2 models x len(modes) x 5 folds x len(seeds)
x 2 horizons. At the default (2 modes, 3 seeds): 2*2*5*3*2 = 120
fold-trainings -- roughly 4x a single train_gnn_spatial.py run, so budget
somewhere in the 2-6 hour range on CPU depending on your machine (comfortably
unattended; nothing here needs to be watched). Adding no_graph or more seeds
scales this up further; the planned fold-training count is printed before
training starts so you can gauge it up front.
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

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
from src.train_gnn_forecast import add_forecast_labels, build_node_pm25_lookup
from src.train_gnn_spatial import (
    MODEL_TYPES,
    N_FOLDS,
    PROP_FN,
    _paired_bootstrap_macro_f1_diff,
    _zero_test_nodes,
    run_one_model_dual,
)

NUM_CLASSES = len(CATEGORIES)
DEFAULT_SEEDS = [42, 7, 123]
DEFAULT_MODES = ["naive", "inductive"]


def _build_folds(row_lookup: pd.DataFrame):
    y = row_lookup["aqi_category"].to_numpy()
    node_groups = row_lookup["node_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS)
    return list(sgkf.split(np.zeros(len(y)), y, groups=node_groups)), y


def sweep_horizon(horizon_label: str, snapshots, full_adjacency, A_sym, n_nodes,
                   row_lookup, hidden_dim, epochs, lr, seeds, modes, output_dir):
    """
    Runs the naive/inductive/no_graph dual-mode trainer across every
    (model_type, mode, seed) combination on ONE fixed set of folds for this
    horizon, then reports per-seed macro-F1, per-seed paired-bootstrap
    significance of naive-vs-inductive (and naive-vs-no_graph if requested),
    and the cross-seed mean/std/sign-consistency summary that answers the
    actual robustness question.
    """
    splits, y = _build_folds(row_lookup)
    bucket_idx_all = row_lookup["hour_bucket_idx"].to_numpy()
    node_id_all = row_lookup["node_id"].to_numpy()
    I_n = np.eye(n_nodes, dtype=np.float32)

    print(f"\n{'=' * 70}\n{horizon_label}: {len(y):,} rows, {N_FOLDS} node_id-grouped folds "
          f"(fixed across all seeds), modes={modes}, seeds={seeds}\n{'=' * 70}")

    per_seed_rows = []
    predictions = {}  # (model_type, mode, seed) -> (y_true_all, y_pred_all)

    for model_type in MODEL_TYPES:
        for mode in modes:
            fold_preds_by_seed = {s: [] for s in seeds}
            fold_true = []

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
                    A_train = A_eval = I_n
                else:
                    A_eval = full_adjacency[model_type]
                    if mode == "naive":
                        A_train = A_eval
                    else:
                        A_sym_train = _zero_test_nodes(A_sym, test_node_ids)
                        A_train = PROP_FN[model_type](A_sym_train)

                for seed in seeds:
                    preds, true = run_one_model_dual(
                        model_type, snapshots_ready, A_train, A_eval, row_lookup,
                        train_mask, test_mask, hidden_dim, epochs, lr, NUM_CLASSES,
                        seed=seed,
                    )
                    fold_preds_by_seed[seed].append(preds)
                fold_true.append(true)
                print(f"  [{model_type}/{mode}] fold {fold_idx + 1}/{N_FOLDS} done "
                      f"({len(seeds)} seeds x this fold)")

            y_true_all = np.concatenate(fold_true)
            for seed in seeds:
                y_pred_all = np.concatenate(fold_preds_by_seed[seed])
                macro_f1 = f1_score(y_true_all, y_pred_all, average="macro")
                predictions[(model_type, mode, seed)] = (y_true_all, y_pred_all)
                per_seed_rows.append({
                    "horizon": horizon_label, "model": model_type, "mode": mode,
                    "seed": seed, "macro_f1": macro_f1,
                })
                print(f"    {model_type}/{mode}/seed={seed}: macro-F1={macro_f1*100:.2f}%")

    # ---- cross-seed comparisons ----
    summary_rows = []
    bootstrap_rows = []
    comparisons = [("naive_vs_inductive", "naive", "inductive")]
    if "no_graph" in modes:
        comparisons.append(("naive_vs_no_graph", "naive", "no_graph"))

    for model_type in MODEL_TYPES:
        for comp_name, mode_a, mode_b in comparisons:
            if mode_a not in modes or mode_b not in modes:
                continue
            gaps_pp = []
            for seed in seeds:
                y_true_a, y_pred_a = predictions[(model_type, mode_a, seed)]
                y_true_b, y_pred_b = predictions[(model_type, mode_b, seed)]
                assert np.array_equal(y_true_a, y_true_b), \
                    "true-label arrays differ between modes -- folds should be identical"
                obs, lo, hi, frac_le_0 = _paired_bootstrap_macro_f1_diff(y_true_a, y_pred_a, y_pred_b)
                sig = bool(lo > 0 or hi < 0)
                gaps_pp.append(obs)
                bootstrap_rows.append({
                    "horizon": horizon_label, "model": model_type, "comparison": comp_name,
                    "seed": seed, "diff_pp": obs, "ci_low_pp": lo, "ci_high_pp": hi,
                    "significant": sig,
                })

            gaps_pp = np.array(gaps_pp)
            n_sig = sum(r["significant"] for r in bootstrap_rows
                        if r["horizon"] == horizon_label and r["model"] == model_type
                        and r["comparison"] == comp_name)
            n_pos = int(np.sum(gaps_pp > 0))
            n_neg = int(np.sum(gaps_pp < 0))
            all_agree = (n_pos == len(seeds)) or (n_neg == len(seeds))

            print(f"\n  {model_type.upper()} {comp_name}: per-seed gaps = "
                  f"{', '.join(f'{g:+.2f}pp' for g in gaps_pp)}")
            print(f"    mean={gaps_pp.mean():+.2f}pp  std={gaps_pp.std():.2f}pp  "
                  f"significant in {n_sig}/{len(seeds)} seeds  "
                  f"sign: {n_pos} positive / {n_neg} negative "
                  f"-> {'CONSISTENT' if all_agree else 'SIGN FLIPS ACROSS SEEDS'}")

            summary_rows.append({
                "horizon": horizon_label, "model": model_type, "comparison": comp_name,
                "n_seeds": len(seeds), "mean_gap_pp": gaps_pp.mean(), "std_gap_pp": gaps_pp.std(),
                "min_gap_pp": gaps_pp.min(), "max_gap_pp": gaps_pp.max(),
                "n_seeds_significant": n_sig, "n_seeds_positive": n_pos, "n_seeds_negative": n_neg,
                "sign_consistent_across_seeds": all_agree,
            })

    os.makedirs(output_dir, exist_ok=True)
    per_seed_path = os.path.join(output_dir, f"gnn_seed_robustness_{horizon_label}_per_seed.csv")
    summary_path = os.path.join(output_dir, f"gnn_seed_robustness_{horizon_label}_summary.csv")
    bootstrap_path = os.path.join(output_dir, f"gnn_seed_robustness_{horizon_label}_bootstrap.csv")
    pd.DataFrame(per_seed_rows).to_csv(per_seed_path, index=False)
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    pd.DataFrame(bootstrap_rows).to_csv(bootstrap_path, index=False)
    print(f"\nSaved: {per_seed_path}\nSaved: {summary_path}\nSaved: {bootstrap_path}")

    return summary_rows


def run(data_path: str, k: int, hidden_dim: int, epochs: int, lr: float,
        horizon_hours: int, seeds: list, modes: list, output_dir: str):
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

    n_fold_trainings = 2 * len(modes) * N_FOLDS * len(seeds) * 2  # x2 for both horizons
    print(f"Planned fold-trainings across both horizons: {n_fold_trainings} "
          f"(2 models x {len(modes)} modes x {N_FOLDS} folds x {len(seeds)} seeds x 2 horizons)")

    snapshots, hour_buckets, row_lookup = build_node_feature_snapshots(df, feature_cols, nodes)
    row_lookup["aqi_category"] = row_lookup["aqi_category"].astype(int)
    print(f"Snapshot tensor: {snapshots.shape}  |  labeled rows: {len(row_lookup):,}")

    all_summary = []

    # ---------------- Same-timestamp ----------------
    all_summary += sweep_horizon(
        "same_timestamp", snapshots, full_adjacency, A_sym, n_nodes, row_lookup,
        hidden_dim, epochs, lr, seeds, modes, output_dir,
    )

    # ---------------- 24h-ahead forecast ----------------
    node_pm25 = build_node_pm25_lookup(df, nodes)
    row_lookup_fc = add_forecast_labels(
        row_lookup[["hour_bucket_idx", "node_id", "aqi_category"]].copy(),
        hour_buckets, node_pm25, horizon_hours,
    )
    n_before_fc = len(row_lookup_fc)
    row_lookup_fc = row_lookup_fc.dropna(subset=["aqi_category_forecast"]).reset_index(drop=True)
    print(f"\n{horizon_hours}h-ahead: dropped {n_before_fc - len(row_lookup_fc):,} / {n_before_fc:,} "
          f"rows with no reading {horizon_hours}h ahead at the same node ({len(row_lookup_fc):,} remaining)")
    row_lookup_fc["aqi_category_same_timestamp"] = row_lookup_fc["aqi_category"]
    row_lookup_fc["aqi_category"] = row_lookup_fc["aqi_category_forecast"].astype(int)

    horizon_label = f"forecast{horizon_hours}h"
    all_summary += sweep_horizon(
        horizon_label, snapshots, full_adjacency, A_sym, n_nodes, row_lookup_fc,
        hidden_dim, epochs, lr, seeds, modes, output_dir,
    )

    combined_path = os.path.join(output_dir, "gnn_seed_robustness_all.csv")
    pd.DataFrame(all_summary).to_csv(combined_path, index=False)
    print(f"\nSaved combined: {combined_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--horizon_hours", type=int, default=24)
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS),
                         help="Comma-separated list of random seeds, e.g. 42,7,123")
    parser.add_argument("--modes", default=",".join(DEFAULT_MODES),
                         help="Comma-separated subset of naive,inductive,no_graph")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    run(args.data, args.k, args.hidden_dim, args.epochs, args.lr, args.horizon_hours,
        seeds, modes, args.output)
