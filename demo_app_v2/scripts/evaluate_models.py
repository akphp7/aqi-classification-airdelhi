"""
Corrected evaluation of the project's four weather + PM-lag models.

Why this exists: src/real_data_loader.add_lag_features() re-sorts rows by
location. Any split mask or time order computed BEFORE that call no longer
matches the rows AFTER it. Here the split marker and timestamp travel with
each row, and splits are made after feature building. src/ is not modified.

Usage (from the repo root):  python demo_app_v2/scripts/evaluate_models.py
"""
import json, os, sys, time, warnings
from pathlib import Path

import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP.parent), str(APP)]
from src.models import MODEL_REGISTRY
from src.real_data_loader import add_lag_features, add_time_features, load_split
from src.regression_baseline import get_regressors
from src.train import _prepare_training_call
from virtual_sensing import CATEGORIES, to_category

warnings.filterwarnings("ignore")
RAW = APP.parent / "data" / "raw"
RF_SIZE = dict(n_estimators=120, min_samples_leaf=3, random_state=42, n_jobs=-1)  # small enough to ship


def aligned_frame():
    tr, te = load_split(RAW / "train.csv"), load_split(RAW / "test.csv")
    raw = pd.concat([tr.assign(is_test=False), te.assign(is_test=True)], ignore_index=True)
    df = add_lag_features(add_time_features(raw)).reset_index(drop=True)
    df["category"] = to_category(df["pm2_5"])
    feats = ["lat", "lon", "hour", "day_of_week", "pressure", "temperature", "humidity"]
    return df, feats + [c for c in df if "_lag" in c]


def fit_direct(name, X, y):
    le = LabelEncoder().fit(y)
    ye = pd.Series(le.transform(y))
    if name == "random_forest":
        m = RandomForestClassifier(class_weight="balanced", **RF_SIZE).fit(X, ye)
    else:
        m, Xf, yf, kw = _prepare_training_call(name, MODEL_REGISTRY[name], "class_weight", X.reset_index(drop=True), ye)
        m.fit(Xf, yf, **kw)
    return m, le


def fit_regressor(name, X, y):
    return (RandomForestRegressor(**RF_SIZE) if name == "random_forest" else get_regressors()[name]()).fit(X, y)


def f1_from_cm(cm):
    tp = cm.diagonal(axis1=-2, axis2=-1).astype(float)
    denom = cm.sum(-1) + cm.sum(-2)
    return (2 * tp / np.maximum(denom, 1))[..., 1:].mean(axis=-1)  # SCORED categories only


def gap_ci(t, a, b, hours, n=1000):
    """Bootstrap whole hours, not rows: readings in one hour are not independent."""
    _, h = np.unique(hours, return_inverse=True)
    H = h.max() + 1
    cms = []
    for p in (a, b):
        c = np.zeros((H, 6, 6)); np.add.at(c, (h, t, p), 1); cms.append(c)
    r = np.random.default_rng(0); d = []
    for _ in range(n):
        w = np.bincount(r.integers(0, H, H), minlength=H)
        d.append(f1_from_cm(np.tensordot(w, cms[0], 1)) - f1_from_cm(np.tensordot(w, cms[1], 1)))
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


# "Good" has only 4 readings in 92,685, so its F1 is noise. Macro-F1 here
# averages the five categories that have enough data to score.
SCORED = [1, 2, 3, 4, 5]


def score(t, p):
    labels = SCORED
    return dict(accuracy=float((t == p).mean()),
                macro_f1=float(f1_score(t, p, average="macro", labels=labels, zero_division=0)))


def time_folds(df, k=5):
    """Expanding window. Each fold trains strictly before the hours it tests."""
    hrs = np.sort(df["timestamp"].unique()); parts = np.array_split(hrs, k + 1)
    for i in range(1, k + 1):
        yield np.flatnonzero(df["timestamp"] < parts[i][0]), np.flatnonzero(df["timestamp"].isin(parts[i]))


def export_examples(df, F, per_class=60):
    """Real test-file readings for the 'Explain a prediction' tab. Reading,
    label and model inputs come from the same row by construction."""
    te = df[df["is_test"]]
    te = te[te[[c for c in F if "_lag" in c]].notna().any(axis=1)]
    pick = pd.concat([g.sample(min(per_class, len(g)), random_state=42) for _, g in te.groupby("category")])
    pick = pick[["timestamp", "pm2_5", "pm10", "category"] + F].sort_values("timestamp")
    assert (to_category(pick["pm2_5"]) == pick["category"]).all()
    assert (pick["timestamp"].dt.hour == pick["hour"]).all()
    pick.to_csv(APP / "data" / "example_readings.csv", index=False)


def main():
    df, F = aligned_frame()
    export_examples(df, F)
    names = sys.argv[1:] or ["random_forest", "lightgbm", "xgboost", "mlp"]
    out_path = APP / "data" / "model_results.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    groups = df["lat"].round(1).astype(str) + "_" + df["lon"].round(1).astype(str)
    folds = {
        "official": [(np.flatnonzero(~df["is_test"]), np.flatnonzero(df["is_test"]))],
        "time": list(time_folds(df)),
        "spatial": list(StratifiedGroupKFold(5).split(df, df["category"], groups)),
    }
    for proto, fs in folds.items():
        idx = np.concatenate([b for _, b in fs]); t = df["category"].to_numpy()[idx]
        base = score(t, np.full(len(t), 4)); base["rows"] = len(t)
        out.setdefault(proto, {})["always_very_poor"] = base
    for name in names:
        for proto, fs in folds.items():
            t0 = time.time(); D, R, T, H = [], [], [], []
            for a, b in fs:
                A, B = df.iloc[a], df.iloc[b]; med = A[F].median()
                XA, XB = A[F].fillna(med), B[F].fillna(med)
                m, le = fit_direct(name, XA, A["category"].to_numpy())
                D.append(le.inverse_transform(np.asarray(m.predict(XB)).astype(int)))
                R.append(to_category(fit_regressor(name, XA, A["pm2_5"]).predict(XB)))
                T.append(B["category"].to_numpy()); H.append(B["timestamp"].to_numpy())
                if proto == "official":
                    joblib.dump(dict(model=m, classes=[int(c) for c in le.classes_], features=F,
                                     medians={k: float(v) for k, v in med.items()}),
                                APP / "models" / f"{name}.joblib", compress=3)
            D, R, T, H = map(np.concatenate, (D, R, T, H))
            res = dict(direct=score(T, D), regression=score(T, R), gap_ci=gap_ci(T, D, R, H))
            res["confusion"] = confusion_matrix(T, D, labels=range(6)).tolist()
            res["confusion_regression"] = confusion_matrix(T, R, labels=range(6)).tolist()
            out[proto][name] = res
            out_path.write_text(json.dumps(out, indent=1))
            print(f"{name:14s}{proto:9s} direct F1 {res['direct']['macro_f1']:.3f} acc {res['direct']['accuracy']:.3f} | "
                  f"regress F1 {res['regression']['macro_f1']:.3f} acc {res['regression']['accuracy']:.3f} | "
                  f"gap CI {res['gap_ci'][0]*100:+.1f}..{res['gap_ci'][1]*100:+.1f}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
