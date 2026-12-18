"""
Gap 4 (docs/RP_Path_To_Publication.md, Section 4 / RP_Skeleton_Economic_Feasibility.md
Sections 4.3, 6, 7): the coverage-cost feasibility argument, built entirely
from figures already sourced in the economic-feasibility skeleton doc plus
this project's own already-computed k-sensitivity sweep -- no new model
training, no new infill simulation.

Two things this script deliberately does NOT do, on purpose (matching the
plan doc's own instruction for this gap): it does not build a new
sparsity/infill ablation model (that would mean literally re-running the
graph pipeline with sensors removed -- a materially bigger, separate piece
of work the plan doc explicitly recommends against for this gap), and it
does not invent new cost figures -- every dollar amount, station count, and
area figure below is one already sourced and cited in
docs/RP_Skeleton_Economic_Feasibility.md (Sections 1 and 4.3; see that
doc's Section 12 for citations, including which figures are marked
[TO VERIFY] there).

Two pieces, combined into one feasibility argument:

1. COVERAGE-COST TABLE: for a range of target coverage fractions of the
   study area, what would a low-cost sensor network (AirDelhi's own
   $30/node figure) cost vs. a reference-grade network (TSI DustTrak,
   $9,500/node) to reach that same density -- both at this project's own
   265-grid-cell study footprint, and at the CPCB's own recommended density
   (~1 node/km^2) scaled to the full 55,000 km^2 Delhi-NCR area they are
   actually meant to cover. This directly answers
   RP_Skeleton_Economic_Feasibility.md Section 4.3's "coverage-cost
   comparison" deliverable.

2. DIMINISHING-RETURNS CURVE: reuses results/gnn_k_sensitivity.csv (already
   computed, no retraining) to show how the graph model's own macro-F1
   changes as its KNN graph gets denser (mean_degree, k=2..7). Mean degree
   is the closest thing this project has to "how much spatial neighbor
   information is available," so its relationship to accuracy is direct
   supporting evidence for (or against) the claim that a genuinely sparse
   network is "enough": if macro-F1 saturates quickly as mean_degree grows,
   that is evidence the model does not need a dense network to extract most
   of its achievable spatial value -- exactly the claim the coverage-cost
   table needs to be more than a cost table in isolation.

Usage:
    python -m src.coverage_cost_analysis --k_sensitivity_csv results/gnn_k_sensitivity.csv --output results

Runtime: seconds -- this is pure arithmetic plus one existing CSV, no model
training. Safe to run any time, including in parallel with a GNN training
job (e.g. gnn_seed_robustness.py), since it touches no torch/GPU/CPU-heavy
code at all.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---- Every figure below is sourced in docs/RP_Skeleton_Economic_Feasibility.md ----
LOW_COST_PER_NODE_USD = 30            # AirDelhi paper's own bus-mounted sensor unit cost
REFERENCE_COST_PER_NODE_USD = 9500    # TSI DustTrak reference-grade instrument, same paper
STUDY_AREA_GRID_CELLS = 265           # distinct 1km grid cells the AirDelhi fleet has covered
MEDIAN_HOURLY_COVERAGE_FRACTION = round(39 / 265, 4)  # verified against the raw data, this project
CPCB_STATIONS = 81                    # real-time CPCB/DPCC stations, Delhi-NCR
CPCB_AREA_KM2 = 55000                 # Delhi-NCR area these 81 stations are meant to cover
RECOMMENDED_DENSITY_PER_KM2 = 1.0     # AirDelhi authors' own cited recommended density
TARGET_COVERAGE_FRACTIONS = sorted(set([
    0.05, 0.10, MEDIAN_HOURLY_COVERAGE_FRACTION, 0.25, 0.50, 0.75, 1.00
]))


def build_coverage_cost_table() -> pd.DataFrame:
    rows = []
    for frac in TARGET_COVERAGE_FRACTIONS:
        nodes_needed = frac * STUDY_AREA_GRID_CELLS
        low_cost_total = nodes_needed * LOW_COST_PER_NODE_USD
        reference_total = nodes_needed * REFERENCE_COST_PER_NODE_USD
        rows.append({
            "scenario": "study_area_265_cells",
            "target_coverage_fraction": frac,
            "nodes_needed": nodes_needed,
            "low_cost_network_usd": low_cost_total,
            "reference_network_usd": reference_total,
            "savings_usd": reference_total - low_cost_total,
            "cost_ratio_reference_over_low_cost": REFERENCE_COST_PER_NODE_USD / LOW_COST_PER_NODE_USD,
        })

    # Scale-up scenario: CPCB's own recommended density (~1 node/km^2) over
    # the full 55,000 km^2 Delhi-NCR area they are meant to cover -- the
    # headline order-of-magnitude comparison from the skeleton doc's Section 1.
    nodes_needed_recommended = RECOMMENDED_DENSITY_PER_KM2 * CPCB_AREA_KM2
    rows.append({
        "scenario": "delhi_ncr_recommended_density",
        "target_coverage_fraction": np.nan,  # a full-region target, not a fraction of the study area
        "nodes_needed": nodes_needed_recommended,
        "low_cost_network_usd": nodes_needed_recommended * LOW_COST_PER_NODE_USD,
        "reference_network_usd": nodes_needed_recommended * REFERENCE_COST_PER_NODE_USD,
        "savings_usd": nodes_needed_recommended * (REFERENCE_COST_PER_NODE_USD - LOW_COST_PER_NODE_USD),
        "cost_ratio_reference_over_low_cost": REFERENCE_COST_PER_NODE_USD / LOW_COST_PER_NODE_USD,
    })

    # Reference point: CPCB's ACTUAL current deployment (81 stations), for
    # comparison against what those same 81 units would cost as a low-cost
    # network instead -- illustrates the per-node cost gap at CPCB's own
    # real scale, not just a hypothetical target.
    rows.append({
        "scenario": "cpcb_actual_81_stations_equivalent",
        "target_coverage_fraction": np.nan,
        "nodes_needed": CPCB_STATIONS,
        "low_cost_network_usd": CPCB_STATIONS * LOW_COST_PER_NODE_USD,
        "reference_network_usd": CPCB_STATIONS * REFERENCE_COST_PER_NODE_USD,
        "savings_usd": CPCB_STATIONS * (REFERENCE_COST_PER_NODE_USD - LOW_COST_PER_NODE_USD),
        "cost_ratio_reference_over_low_cost": REFERENCE_COST_PER_NODE_USD / LOW_COST_PER_NODE_USD,
    })

    return pd.DataFrame(rows)


def build_marginal_value_table(k_sensitivity: pd.DataFrame) -> pd.DataFrame:
    """
    For each model, sort by mean_degree and compute the naive-mode macro-F1
    gain per unit increase in mean_degree between successive k values --
    the diminishing-returns evidence the coverage-cost argument leans on.
    """
    rows = []
    for model, g in k_sensitivity.sort_values("mean_degree").groupby("model"):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            prev, cur = g.iloc[i - 1], g.iloc[i]
            d_degree = cur["mean_degree"] - prev["mean_degree"]
            d_f1_pp = (cur["naive_macro_f1"] - prev["naive_macro_f1"]) * 100
            rows.append({
                "model": model,
                "k_from": int(prev["k"]), "k_to": int(cur["k"]),
                "mean_degree_from": prev["mean_degree"], "mean_degree_to": cur["mean_degree"],
                "naive_macro_f1_from": prev["naive_macro_f1"], "naive_macro_f1_to": cur["naive_macro_f1"],
                "macro_f1_gain_pp": d_f1_pp,
                "macro_f1_gain_pp_per_unit_degree": d_f1_pp / d_degree if d_degree else np.nan,
            })
    return pd.DataFrame(rows)


def plot_diminishing_returns(k_sensitivity: pd.DataFrame, output_path: str):
    fig, ax = plt.subplots(figsize=(7, 5))
    for model, g in k_sensitivity.sort_values("mean_degree").groupby("model"):
        ax.plot(g["mean_degree"], g["naive_macro_f1"] * 100, marker="o", label=model.upper())
    ax.set_xlabel("Mean node degree (KNN graph connectivity, k=2..7)")
    ax.set_ylabel("Naive-mode macro-F1 (%)")
    ax.set_title("Graph connectivity vs. macro-F1: diminishing returns\n"
                  "(same-timestamp classification, node_id-grouped spatial CV)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run(k_sensitivity_csv: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    print("=== Coverage-cost table ===")
    cost_table = build_coverage_cost_table()
    print(cost_table.to_string(index=False))
    cost_path = os.path.join(output_dir, "coverage_cost_table.csv")
    cost_table.to_csv(cost_path, index=False)
    print(f"\nSaved: {cost_path}")

    headline_row = cost_table[
        (cost_table["scenario"] == "study_area_265_cells") &
        (cost_table["target_coverage_fraction"] == MEDIAN_HOURLY_COVERAGE_FRACTION)
    ].iloc[0]
    recommended_row = cost_table[cost_table["scenario"] == "delhi_ncr_recommended_density"].iloc[0]
    print("\nHeadline numbers:")
    print(f"  At this project's own achieved median hourly coverage "
          f"({MEDIAN_HOURLY_COVERAGE_FRACTION*100:.1f}% of {STUDY_AREA_GRID_CELLS} cells = "
          f"{headline_row['nodes_needed']:.0f} nodes): low-cost network "
          f"${headline_row['low_cost_network_usd']:,.0f} vs. reference-grade "
          f"${headline_row['reference_network_usd']:,.0f} "
          f"({headline_row['cost_ratio_reference_over_low_cost']:.0f}x cheaper)")
    print(f"  At CPCB's own recommended density scaled to all of Delhi-NCR "
          f"({recommended_row['nodes_needed']:,.0f} nodes): low-cost network "
          f"${recommended_row['low_cost_network_usd']:,.0f} vs. reference-grade "
          f"${recommended_row['reference_network_usd']:,.0f}")

    print("\n=== Diminishing-returns check (graph connectivity vs. macro-F1) ===")
    if os.path.exists(k_sensitivity_csv):
        k_sens = pd.read_csv(k_sensitivity_csv)
        marginal = build_marginal_value_table(k_sens)
        print(marginal.to_string(index=False))
        marginal_path = os.path.join(output_dir, "coverage_cost_marginal_value.csv")
        marginal.to_csv(marginal_path, index=False)
        print(f"\nSaved: {marginal_path}")

        fig_path = os.path.join(output_dir, "coverage_cost_diminishing_returns.png")
        plot_diminishing_returns(k_sens, fig_path)
        print(f"Saved figure: {fig_path}")
    else:
        print(f"  {k_sensitivity_csv} not found -- skipping the diminishing-returns curve "
              f"(the coverage-cost table above does not depend on it and was still produced).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k_sensitivity_csv", default="results/gnn_k_sensitivity.csv")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    run(args.k_sensitivity_csv, args.output)
