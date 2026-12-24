"""
Two checks behind the results in the root README, on correctly aligned rows:

  weights    does going direct still win when both methods weight rare
             categories equally?
  features   which inputs matter, in places not seen in training?

Usage (from the repo root):  python console/scripts/score_research_checks.py
Needs data/raw/train.csv and test.csv. Takes about 2 hours on 2 cores, mostly
for the neural network. Older scikit-learn versions weight Random Forest
differently; these results use 1.10.
"""
import json, sys, warnings
from pathlib import Path

import lightgbm as lgb, numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP.parent), str(APP.parent / "demo_app_v2"), str(APP.parent / "demo_app_v2" / "scripts")]
from evaluate_models import RF_SIZE, aligned_frame, gap_ci, score, time_folds, to_category
from src.models import MODEL_REGISTRY
from src.regression_baseline import get_regressors

warnings.filterwarnings("ignore")
LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=42, verbose=-1)
FAMILIES = ("random_forest", "lightgbm", "xgboost", "mlp")
PLACE, WEATHER = ["lat", "lon"], ["pressure", "temperature", "humidity"]


def classifier(family):
    return RandomForestClassifier(**RF_SIZE) if family == "random_forest" else lgb.LGBMClassifier(**LGB)


def regressor(family):
    return RandomForestRegressor(**RF_SIZE) if family == "random_forest" else lgb.LGBMRegressor(**LGB)


def fit_equal(kind, family, X, target, y, w):
    """Give a model balanced weights. The neural network can't take weights, so
    its rare categories are repeated instead, the same rows for both methods."""
    if family == "mlp":
        rng, top = np.random.default_rng(42), np.bincount(y).max()
        rows = np.concatenate([np.r_[k, rng.choice(k, top - len(k))] for k in (np.flatnonzero(y == c) for c in np.unique(y))])
        m = MODEL_REGISTRY["mlp"]() if kind == "direct" else get_regressors()["mlp"]()
        return m.fit(X.iloc[rows], np.asarray(target)[rows])
    if family == "xgboost":
        m = MODEL_REGISTRY["xgboost"]() if kind == "direct" else get_regressors()["xgboost"]()
        return m.fit(X, np.asarray(target), sample_weight=w)
    return (classifier if kind == "direct" else regressor)(family).fit(X, target, sample_weight=w)


def fold(df, F, a, b):
    A, B = df.iloc[a], df.iloc[b]
    med = A[F].median()
    y = np.maximum(A["category"].to_numpy(), 1)  # Good has 4 readings in all, so it joins Satisfactory
    return A[F].fillna(med), y, compute_sample_weight("balanced", y), A["pm2_5"], B[F].fillna(med), B["category"].to_numpy(), B["timestamp"].to_numpy()


def main():
    df, F = aligned_frame()
    groups = df["lat"].round(1).astype(str) + "_" + df["lon"].round(1).astype(str)
    spatial = list(StratifiedGroupKFold(5).split(df, df["category"], groups))
    protocols = {"official": [(np.flatnonzero(~df["is_test"]), np.flatnonzero(df["is_test"]))], "spatial": spatial, "time": list(time_folds(df))}
    out = {"weights": {}, "features": {}}
    if "features" not in sys.argv[1:]:
        for proto, folds in protocols.items():
            for family in FAMILIES:
                D, R, T, H = [], [], [], []
                for a, b in folds:
                    X, y, w, pm, Z, t, h = fold(df, F, a, b)
                    codes, y0 = np.unique(y, return_inverse=True)
                    D.append(codes[np.asarray(fit_equal("direct", family, X, y0, y, w).predict(Z)).astype(int)])
                    R.append(to_category(fit_equal("regression", family, X, pm, y, w).predict(Z)))
                    T.append(t); H.append(h)
                D, R, T, H = (np.concatenate(v) for v in (D, R, T, H))
                out["weights"].setdefault(proto, {})[family] = dict(direct=score(T, D), regression=score(T, R), gap_ci=gap_ci(T, D, R, H))
                if (proto, family) == ("spatial", "random_forest"):
                    out["by_category"] = {k: confusion_matrix(T, v, labels=range(6)).tolist() for k, v in (("direct", D), ("regression", R))}
                print(proto, family, out["weights"][proto][family], flush=True)
    lags = [c for c in F if "_lag" in c]
    sets = {"Place only": PLACE, "Place + earlier pollution": PLACE + lags, "Place + weather and time": PLACE + WEATHER + ["hour", "day_of_week"], "All inputs": F}
    for name, cols in sets.items():
        for family in ("random_forest", "lightgbm"):
            D, T = [], []
            for a, b in spatial:
                X, y, w, _, Z, t, _ = fold(df, cols, a, b)
                D.append(classifier(family).fit(X, y, sample_weight=w).predict(Z)); T.append(t)
            out["features"].setdefault(name, {})[family] = score(np.concatenate(T), np.concatenate(D))
            print(name, family, out["features"][name][family], flush=True)
    path = APP / "data" / "research_checks.json"
    if path.exists():
        old = json.loads(path.read_text()); out["weights"] = out["weights"] or old["weights"]
        out.setdefault("by_category", old.get("by_category"))
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
