"""
Train the two models the app uses and score them on January 2021.

  category_model   the research method: predict the category directly
  virtual_sensor   the usual method: predict PM2.5, then convert

Both see the same 19 inputs and the same training rows (November-December
2020, sensors hidden at random). The Severe alert level is chosen on
15-31 December, using a model that had not seen those days. January is only
ever used for scoring.

Usage (from the repo root):  python console/scripts/build_model.py
"""
import json, sys, warnings
from pathlib import Path

import joblib, lightgbm as lgb, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import average_precision_score, f1_score

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP.parent), str(APP)]
from src.real_data_loader import load_split
from virtual_sensing import (DIST_BINS, FEATURES, MIN_SENSORS, CategoryModel, VirtualSensor, build_features, distances_km, to_category)

warnings.filterwarnings("ignore")
RAW = APP.parent / "data" / "raw"
SHARED = dict(num_leaves=31, min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, verbose=-1, random_state=42)
SCORED = [1, 2, 3, 4, 5]
CATCH = 0.92  # share of Severe squares the alert should catch, on the December check


def hidden_rows(df, reps, seed, hide=None, km=None):
    rng, out = np.random.default_rng(seed), []
    for when, g in df.groupby("timestamp"):
        for _ in range(reps):
            if km:
                if len(g) < 20:
                    continue
                c = g.iloc[rng.integers(len(g))]
                mask = distances_km([c.lat], [c.lon], g.lat, g.lon)[0] <= km
            else:
                mask = rng.random(len(g)) < (hide if hide is not None else rng.uniform(0.1, 0.9))
            if (~mask).sum() < MIN_SENSORS or not mask.any():
                continue
            f = build_features(g[mask], g[~mask], when)
            f["y"], f["when"] = g.loc[mask, "pm2_5"], when
            out.append(f)
    return pd.concat(out, ignore_index=True)


def labels(y):
    return np.maximum(to_category(y), 1)


def fit_number(r):
    return lgb.LGBMRegressor(objective="l1", n_estimators=500, learning_rate=0.03, **SHARED).fit(
        r[FEATURES], np.log(np.maximum(r["y"], 5) / np.maximum(r["idw"], 10)))


def fit_category(r):
    return lgb.LGBMClassifier(n_estimators=350, learning_rate=0.04, **SHARED).fit(r[FEATURES], labels(r["y"]))


def score(t, p):
    severe = t == 5
    return dict(accuracy=float((t == p).mean()), macro_f1=float(f1_score(t, p, average="macro", labels=SCORED, zero_division=0)),
                severe_caught=float((p[severe] == 5).mean()) if severe.any() else None)


def gap_ci(t, a, b, hours, n=1000):
    """95% range for macro-F1(a) - macro-F1(b), resampling whole hours."""
    _, h = np.unique(hours, return_inverse=True)
    H, cms = h.max() + 1, []
    for p in (a, b):
        c = np.zeros((H, 6, 6)); np.add.at(c, (h, t, p), 1); cms.append(c)
    f1 = lambda c: (2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1))[1:].mean()
    rng, d = np.random.default_rng(0), []
    for _ in range(n):
        w = np.bincount(rng.integers(0, H, H), minlength=H)
        d.append(f1(np.tensordot(w, cms[0], 1)) - f1(np.tensordot(w, cms[1], 1)))
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def main():
    df = pd.concat([load_split(RAW / "train.csv"), load_split(RAW / "test.csv")], ignore_index=True)
    tz = df["timestamp"].dt.tz
    jan, check = pd.Timestamp("2021-01-01", tz=tz), pd.Timestamp("2020-12-15", tz=tz)
    past, future = df[df["timestamp"] < jan], df[df["timestamp"] >= jan]
    rows = hidden_rows(past, 3, 0)
    early, late = rows[rows["when"] < check], rows[rows["when"] >= check]

    early_number = fit_number(early)
    pred = np.maximum(late["idw"], 10) * np.exp(early_number.predict(late[FEATURES]))
    resid, b = np.log(np.maximum(late["y"], 5) / pred), pd.cut(late["dist1"], DIST_BINS, labels=False)
    spread = [np.quantile(resid[b == i], np.linspace(.005, .995, 100)).tolist() for i in range(len(DIST_BINS) - 1)]
    p_severe = CategoryModel(fit_category(early), 1).chances(late)[:, 5]
    level = float(np.quantile(p_severe[to_category(late["y"]) == 5], 1 - CATCH))
    # Fair opponent: give the usual method an alert tuned the same way.
    usual_level = float(np.quantile(VirtualSensor(early_number, spread).severe_chance(late)[to_category(late["y"]) == 5], 1 - CATCH))
    print(f"Severe alert levels chosen on December: direct {level:.2f}, usual {usual_level:.2f}")

    number, category = VirtualSensor(fit_number(rows), spread), CategoryModel(fit_category(rows), level)
    joblib.dump(dict(model=number.model, spread=spread), APP / "models" / "virtual_sensor.joblib", compress=3)
    joblib.dump(dict(model=category.model, alert_level=level), APP / "models" / "category_model.joblib", compress=3)

    med = rows[FEATURES].median()
    rf = dict(n_estimators=150, min_samples_leaf=5, max_features=0.4, n_jobs=-1, random_state=0)
    rf_cat = RandomForestClassifier(class_weight="balanced", **rf).fit(rows[FEATURES].fillna(med), labels(rows["y"]))
    rf_num = RandomForestRegressor(**rf).fit(rows[FEATURES].fillna(med), rows["y"])

    res = dict(alert_level=level, tests=[], by_distance=[], calibration=[])
    for kind, v in [("random", x) for x in (.2, .5, .8, .9)] + [("area", x) for x in (2, 3, 4, 5)]:
        te = hidden_rows(future, 2, 7, hide=v) if kind == "random" else hidden_rows(future, 5, 11, km=v)
        t, e, c = to_category(te["y"]), number.estimate(te), category.classify(te)
        usual, direct, avg = to_category(e["pm2_5"]), c["category"].to_numpy(), to_category(te["idw"])
        severe, alert = t == 5, c["alert"].to_numpy()
        ps = number.severe_chance(te); tuned = ps >= usual_level
        mae = lambda x: float(abs(x - te["y"]).mean())
        row = dict(kind=kind, value=v, rows=len(te), direct=score(t, direct), usual=score(t, usual), averaging=score(t, avg),
                   nearest=score(t, to_category(te["near1"])), always=float((t == 4).mean()),
                   mae=dict(model=mae(e["pm2_5"]), averaging=mae(te["idw"]), city=mae(te["net_mean"])),
                   within_one=float((abs(direct - t) <= 1).mean()),
                   range_holds=float(((te["y"] >= e["low"]) & (te["y"] <= e["high"])).mean()),
                   gap_ci=gap_ci(t, direct, usual, te["when"].to_numpy()),
                   alert=dict(caught=float(alert[severe].mean()), right=float(severe[alert].mean()), usual_right=float(severe[usual == 5].mean()),
                              tuned_caught=float(tuned[severe].mean()), tuned_right=float(severe[tuned].mean()),
                              ranking=float(average_precision_score(severe, c["severe"])), usual_ranking=float(average_precision_score(severe, ps))),
                   disagree=float((direct != usual).mean()))
        if (kind, v) in (("random", .5), ("area", 3)):
            X = te[FEATURES].fillna(med); a, z = rf_cat.predict(X), to_category(rf_num.predict(X))
            row["forest"] = dict(direct=score(t, a), usual=score(t, z), gap_ci=gap_ci(t, a, z, te["when"].to_numpy()))
        if (kind, v) == ("random", .5):
            ok = direct == t
            for lo, hi in ((0, .5), (.5, .7), (.7, .9), (.9, 1.01)):
                m = ((c["confidence"] >= lo) & (c["confidence"] < hi)).to_numpy()
                res["calibration"].append(dict(lo=lo, hi=min(hi, 1), stated=float(c["confidence"][m].mean()), actual=float(ok[m].mean()), rows=int(m.sum())))
            cm = np.zeros((6, 6), int); np.add.at(cm, (t, direct), 1); res["confusion"] = cm.tolist()
        res["tests"].append(row)
        al = row["alert"]
        print(f"{kind:6s} {v:<4} direct {row['direct']['accuracy']:.3f}/{row['direct']['macro_f1']:.3f}  usual {row['usual']['accuracy']:.3f}/{row['usual']['macro_f1']:.3f}  avg {row['averaging']['accuracy']:.3f}"
              f"  gap {np.round(np.array(row['gap_ci'])*100,1)} | Severe: direct {row['direct']['severe_caught']:.3f} usual {row['usual']['severe_caught']:.3f} ALERT caught {al['caught']:.3f} right {al['right']:.3f} (usual right {al['usual_right']:.3f}; TUNED usual caught {al['tuned_caught']:.3f} right {al['tuned_right']:.3f}; AP {al['ranking']:.3f} v {al['usual_ranking']:.3f}) | disagree {row['disagree']:.3f}", flush=True)
        if "forest" in row: print("   forest", row["forest"])
    print(pd.DataFrame(res["calibration"]).round(3))
    (APP / "data" / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
