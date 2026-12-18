"""
Good-class transparency report.

The "Good" AQI category has only 4 samples in the entire ~74k-row training
set (this is Delhi in winter -- "Good" air quality essentially never
occurs in this window). Every model gets 0% recall/F1 on it, unavoidably,
and since macro-F1 averages all 6 classes equally, this one unmodelable
class permanently caps every reported macro-F1 number.

This script does NOT retrain anything. It reads the per-class F1 already
saved in every results/*_metrics.json file and recomputes macro-F1 over
the other 5 classes, so both numbers can be reported side by side with
full transparency about why they differ.

Usage:
    python -m src.analyze_good_class --results_dir results --out results/good_class_transparency.csv
"""

import argparse
import glob
import json
import os

import pandas as pd

CATEGORIES = ["Good", "Satisfactory", "Moderately Polluted", "Poor", "Very Poor", "Severe"]


def analyze(results_dir: str) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*_metrics.json"))):
        with open(path) as f:
            d = json.load(f)
        pc = d.get("per_class", {})
        if not pc or "Good" not in pc:
            continue

        f1s = {c: pc[c]["f1-score"] for c in CATEGORIES if c in pc}
        support = {c: pc[c]["support"] for c in CATEGORIES if c in pc}
        macro_f1_6class = d.get("macro_f1")
        other5 = [f1s[c] for c in CATEGORIES[1:] if c in f1s]
        macro_f1_5class = sum(other5) / len(other5) if other5 else None

        rows.append({
            "tag": d.get("tag"),
            "n_good_samples": support.get("Good"),
            "good_recall": pc["Good"]["recall"],
            "macro_f1_6class_incl_good": macro_f1_6class,
            "macro_f1_5class_excl_good": macro_f1_5class,
            "delta_pp": None if macro_f1_5class is None or macro_f1_6class is None
                        else round((macro_f1_5class - macro_f1_6class) * 100, 2),
        })

    df = pd.DataFrame(rows).sort_values("tag").reset_index(drop=True)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--out", default="results/good_class_transparency.csv")
    args = parser.parse_args()

    df = analyze(args.results_dir)
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 140)
    pd.set_option("display.max_rows", None)
    print(df.to_string(index=False))
    print(f"\nSaved to {args.out}")
    print(f"\n'Good' has only {df['n_good_samples'].iloc[0]:.0f} total samples in the dataset across every "
          f"tag above -- statistically unmodelable. Report both macro-F1 columns in the paper "
          f"with a footnote explaining why.")
