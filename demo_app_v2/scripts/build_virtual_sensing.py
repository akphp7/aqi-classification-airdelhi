"""
Train and score the virtual-sensing estimator used by the map.

Train:  November-December 2020 (all reporting cells, train.csv + test.csv --
        the published split is a random shuffle, so a date cut is stricter)
Test:   January 2021, never used for fitting or tuning the ranges.
Method: hide a random share of the sensors reporting in each hour, estimate
        them from the rest, compare with what they actually read.

Usage (from the repo root):  python demo_app_v2/scripts/build_virtual_sensing.py
"""
import json, sys, warnings
from pathlib import Path

import joblib, lightgbm as lgb, numpy as np, pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, r2_score

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP.parent), str(APP)]
from src.real_data_loader import load_split
from virtual_sensing import DIST_BINS, FEATURES, MIN_SENSORS, VirtualSensor, build_features, to_category

warnings.filterwarnings("ignore")
RAW = APP.parent / "data" / "raw"
PARAMS = dict(objective="l1", n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=80,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, verbose=-1, random_state=42)


def hidden_rows(df, reps, seed, hide=None):
    rng, out = np.random.default_rng(seed), []
    for when, g in df.groupby("timestamp"):
        for _ in range(reps):
            mask = rng.random(len(g)) < (hide if hide is not None else rng.uniform(0.1, 0.9))
            if (~mask).sum() < MIN_SENSORS or not mask.any():
                continue
            f = build_features(g[mask], g[~mask], when)
            f["y"], f["when"] = g.loc[mask, "pm2_5"], when
            out.append(f)
    return pd.concat(out, ignore_index=True)


def fit(rows):
    base = np.maximum(rows["idw"], 10)
    return lgb.LGBMRegressor(**PARAMS).fit(rows[FEATURES], np.log(np.maximum(rows["y"], 5) / base))


def scores(y, p):
    t, c = to_category(y), to_category(p)
    return dict(mae=float(mean_absolute_error(y, p)), r2=float(r2_score(y, p)), accuracy=float((t == c).mean()),
                macro_f1=float(f1_score(t, c, average="macro", labels=np.unique(t), zero_division=0)),
                within_one=float((abs(t - c) <= 1).mean()), rows=int(len(y)))


def main():
    df = pd.concat([load_split(RAW / "train.csv"), load_split(RAW / "test.csv")], ignore_index=True)
    tz = df["timestamp"].dt.tz
    jan, cal = pd.Timestamp("2021-01-01", tz=tz), pd.Timestamp("2020-12-15", tz=tz)
    past, future = df[df["timestamp"] < jan], df[df["timestamp"] >= jan]
    rows = hidden_rows(past, 3, 0)

    # Error spread measured on two weeks the first model did not see, then the
    # shipped model is refitted on all of November-December.
    early, late = rows[rows["when"] < cal], rows[rows["when"] >= cal]
    m0 = fit(early)
    pred = np.maximum(late["idw"], 10) * np.exp(m0.predict(late[FEATURES]))
    resid = np.log(np.maximum(late["y"], 5) / pred)
    spread = [np.quantile(resid[pd.cut(late["dist1"], DIST_BINS, labels=False) == b], np.linspace(.005, .995, 100)).tolist()
              for b in range(len(DIST_BINS) - 1)]
    vs = VirtualSensor(fit(rows), spread)
    joblib.dump(dict(model=vs.model, spread=spread), APP / "models" / "virtual_sensor.joblib", compress=3)

    res = {"by_hidden": [], "by_distance": [], "examples": []}
    for hide in (0.2, 0.5, 0.8, 0.9):
        te = hidden_rows(future, 1, 7, hide); e = vs.estimate(te[FEATURES])
        row = dict(hidden=hide, model=scores(te["y"], e["pm2_5"]), idw=scores(te["y"], te["idw"]),
                   nearest=scores(te["y"], te["near1"]), network=scores(te["y"], te["net_mean"]))
        row["range_coverage"] = float(((te["y"] >= e["low"]) & (te["y"] <= e["high"])).mean())
        res["by_hidden"].append(row)
        print(hide, {k: (round(v["mae"], 1), round(v["accuracy"], 3), round(v["macro_f1"], 3)) for k, v in row.items() if isinstance(v, dict)}, "80% range covers", round(row["range_coverage"], 3))
        if hide == 0.5:
            t = to_category(te["y"]); ok = to_category(e["pm2_5"]) == t
            for lo, hi in ((0, .5), (.5, .7), (.7, .9), (.9, 1.01)):
                m = (e["confidence"] >= lo) & (e["confidence"] < hi)
                res.setdefault("calibration", []).append(dict(lo=lo, hi=min(hi, 1), stated=float(e["confidence"][m].mean()), actual=float(ok[m].mean()), rows=int(m.sum())))
            cm = np.zeros((6, 6), int); np.add.at(cm, (t, to_category(e["pm2_5"])), 1); res["confusion"] = cm.tolist()
            res["always_very_poor"] = float((t == 4).mean())
            b = pd.cut(te["dist1"], DIST_BINS, labels=False)
            for i in range(len(DIST_BINS) - 1):
                m = (b == i).to_numpy()
                res["by_distance"].append(dict(lo=DIST_BINS[i], hi=DIST_BINS[i + 1], rows=int(m.sum()), model=float(abs(e["pm2_5"][m] - te["y"][m]).mean()),
                                               idw=float(abs(te["idw"][m] - te["y"][m]).mean()), coverage=float(((te["y"] >= e["low"]) & (te["y"] <= e["high"]))[m].mean())))
            s = te.assign(est=e["pm2_5"]).sample(2500, random_state=0)
            res["scatter"] = dict(actual=s["y"].round(1).tolist(), estimate=s["est"].round(1).tolist())
    del res["examples"]
    print(pd.DataFrame(res["by_distance"]).round(2)); print(pd.DataFrame(res["calibration"]).round(3))
    (APP / "data" / "hidden_sensor_results.json").write_text(json.dumps(res, indent=1))
    cols = ["timestamp", "lat", "lon", "pm2_5", "pm10", "temperature", "humidity", "pressure"]
    future[cols].sort_values(["timestamp", "lat", "lon"]).round(4).to_csv(APP / "data" / "january_readings.csv", index=False)
    cells = df.groupby(["lat", "lon"]).size().rename("readings").reset_index().round(4)
    cells.to_csv(APP / "data" / "cells.csv", index=False)
    print("cells", len(cells), "January hours", future["timestamp"].nunique())


if __name__ == "__main__":
    main()
