"""
Evaluation for AQI category classification.

Reports overall accuracy (for comparability with prior AirDelhi-based work)
plus per-class precision/recall/F1 and a confusion matrix, since aggregate
accuracy alone hides how well a model handles rare, high-consequence
categories like "Severe" -- the core motivation for this project.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.labels import CATEGORIES


def evaluate_predictions(y_true, y_pred, output_dir: str = None, tag: str = "model"):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CATEGORIES))),
        target_names=CATEGORIES,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CATEGORIES))))

    summary = {
        "tag": tag,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": report,
    }

    print(f"\n=== {tag} ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Macro-F1:  {macro_f1:.4f}")
    print(pd.DataFrame(cm, index=CATEGORIES, columns=CATEGORIES))

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, f"{tag}_metrics.json"), "w") as f:
            json.dump(summary, f, indent=2, default=float)
        pd.DataFrame(cm, index=CATEGORIES, columns=CATEGORIES).to_csv(
            os.path.join(output_dir, f"{tag}_confusion_matrix.csv")
        )

    return summary
