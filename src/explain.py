"""
Perform SHAP (SHapley Additive exPlanations) analysis on the best direct classifier
(LightGBM) to understand global feature importances and directional effects.

Usage:
    python -m src.explain --data data/raw/train.csv --impute median --sample_size 2000
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.real_data_loader import load_split, build_feature_matrix

# Try importing shap and install if missing
try:
    import shap
except ImportError:
    print("SHAP package not found. Installing 'shap'...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "shap"])
    import shap


def run(data_path: str, output_dir: str = "results", impute_strategy: str = "median", sample_size: int = 2000):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load and Preprocess Data
    print("Loading data...")
    df = load_split(data_path)
    X, y, feature_cols = build_feature_matrix(df)
    
    if impute_strategy == "median":
        from sklearn.impute import SimpleImputer
        print("Imputing missing features...")
        imputer = SimpleImputer(strategy="median")
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    else:
        # Drop rows with NaNs
        mask = X.notna().all(axis=1) & y.notna()
        X, y = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # 2. Train the Best Classifier (LightGBM)
    print("Training LightGBM classifier...")
    import lightgbm as lgb
    model = lgb.LGBMClassifier(
        n_estimators=100,  # Slightly fewer estimators for faster SHAP computation
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y_encoded)
    
    # 3. Compute SHAP Values
    print(f"Initializing SHAP TreeExplainer and explaining {sample_size} samples...")
    explainer = shap.TreeExplainer(model)
    
    # Sample subset for speed
    if len(X) > sample_size:
        X_sample = X.sample(n=sample_size, random_state=42).reset_index(drop=True)
    else:
        X_sample = X
        
    shap_values = explainer.shap_values(X_sample)
    
    # 4. Generate & Save SHAP Summary Bar Plot (Multiclass)
    print("Generating SHAP summary bar plot...")
    from src.labels import CATEGORIES
    class_names = [CATEGORIES[c] for c in le.classes_]
    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_sample,
        plot_type="bar",
        class_names=class_names,
        show=False
    )
    plt.title("SHAP Global Feature Importance across AQI Classes", fontsize=14, pad=20)
    plt.tight_layout()
    summary_path = os.path.join(output_dir, "shap_summary_bar.png")
    plt.savefig(summary_path, dpi=300)
    plt.close()
    print(f"Saved SHAP summary bar plot to {summary_path}")
    
    # 5. Generate & Save SHAP Beeswarm Plot for the Worst Class ('Severe' / Code 5)
    if 5 in le.classes_:
        severe_idx = list(le.classes_).index(5)
        print(f"Generating SHAP beeswarm plot for the 'Severe' class (Class Index: {severe_idx})...")
        
        # Robustly extract the slice of shap_values for the 'Severe' class (needs shape matching X_sample: [n_samples, n_features])
        if isinstance(shap_values, list):
            shap_severe = shap_values[severe_idx]
        elif isinstance(shap_values, np.ndarray):
            if len(shap_values.shape) == 3:
                # Shape could be (n_samples, n_features, n_classes) or (n_samples, n_classes, n_features)
                if shap_values.shape[2] == len(le.classes_):
                    shap_severe = shap_values[:, :, severe_idx]
                elif shap_values.shape[1] == len(le.classes_):
                    shap_severe = shap_values[:, severe_idx, :]
                else:
                    shap_severe = shap_values[..., severe_idx]
            else:
                shap_severe = shap_values
        else:
            # Handle SHAP Explanation object or custom formats
            try:
                if len(shap_values.shape) == 3:
                    shap_severe = shap_values[:, :, severe_idx]
                else:
                    shap_severe = shap_values
            except Exception:
                shap_severe = shap_values
                
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_severe,
            X_sample,
            show=False
        )
        plt.title("SHAP Feature Impact Details for 'Severe' AQI Class", fontsize=14, pad=20)
        plt.tight_layout()
        beeswarm_path = os.path.join(output_dir, "shap_severe_beeswarm.png")
        plt.savefig(beeswarm_path, dpi=300)
        plt.close()
        print(f"Saved SHAP beeswarm plot to {beeswarm_path}")
        
        # 6. Generate & Save SHAP Dependence Plot for Humidity (Severe Class)
        if "humidity" in X_sample.columns:
            print("Generating SHAP dependence plot for 'humidity'...")
            plt.figure(figsize=(8, 6))
            shap.dependence_plot(
                "humidity",
                shap_severe,
                X_sample,
                show=False,
                interaction_index="temperature" if "temperature" in X_sample.columns else "auto"
            )
            plt.title("SHAP Dependence Plot: Humidity vs. Impact on 'Severe' Class", fontsize=12, pad=15)
            plt.tight_layout()
            dep_path = os.path.join(output_dir, "shap_severe_humidity_dependence.png")
            plt.savefig(dep_path, dpi=300)
            plt.close()
            print(f"Saved SHAP dependence plot to {dep_path}")
        
    print("SHAP explainability analysis completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to train.csv (real AirDelhi split)")
    parser.add_argument(
        "--impute",
        choices=["drop", "median"],
        default="median",
        help="How to handle missing lag and weather features (drop or median imputation)",
    )
    parser.add_argument("--sample_size", type=int, default=2000, help="Number of samples to run SHAP on")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    run(args.data, args.output, args.impute, args.sample_size)
