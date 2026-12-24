"""
Can the category be forecast some hours ahead? Trained on November and
December, tested on January, using only what the sensors had read by then.

Usage (from the repo root):  python console/scripts/score_forecast.py
"""
import json, sys, warnings
from pathlib import Path

import lightgbm as lgb, numpy as np, pandas as pd

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP.parent), str(APP), str(APP / "scripts")]
from build_model import RAW, score
from src.real_data_loader import load_split
from virtual_sensing import distances_km, to_category

warnings.filterwarnings("ignore")
HOUR = pd.Timedelta(hours=1)


def rows(hours, city, weather, profile, ahead):
    out = []
    for target, g in hours.items():
        made = target - ahead * HOUR
        if made not in hours:
            continue
        now = hours[made]
        d = distances_km(g["lat"], g["lon"], now["lat"], now["lon"])
        w = 1 / np.maximum(d, 0.5) ** 2
        f = pd.DataFrame({"nearby": (w / w.sum(axis=1, keepdims=True)) @ now["pm2_5"].to_numpy(), "near_km": d.min(axis=1),
                          "city": now["pm2_5"].mean(), "sensors": len(now), "lat": g["lat"], "lon": g["lon"], "usual_here": g["cell"].map(profile)}, index=g.index)
        for k in (1, 3, 6, 12, 24):
            f[f"city_{k}h_before"] = city.get(made - k * HOUR, np.nan)
        for k in (24, 48):  # the target's own hour on earlier days, once that has happened
            f[f"city_{k}h_earlier"] = city.get(target - k * HOUR, np.nan) if k >= ahead else np.nan
        f["city_day"] = city.loc[made - 23 * HOUR:made].mean()
        for c in weather:
            f[c] = weather.at[made, c]
        for name, t in (("target", target), ("made", made)):
            f[f"{name}_sin"], f[f"{name}_cos"] = np.sin(2 * np.pi * t.hour / 24), np.cos(2 * np.pi * t.hour / 24)
        f["y"], f["when"], f["made"] = np.maximum(to_category(g["pm2_5"]), 1), target, made
        out.append(f)
    return pd.concat(out)


def main():
    df = pd.concat([load_split(RAW / "train.csv"), load_split(RAW / "test.csv")], ignore_index=True)
    df["cell"] = df.groupby(["lat", "lon"]).ngroup()
    df = df.drop_duplicates(["timestamp", "cell"])
    january = pd.Timestamp("2021-01-01", tz=df["timestamp"].dt.tz)
    raw = df.groupby("timestamp")["pm2_5"].mean()
    every = pd.date_range(raw.index.min(), raw.index.max(), freq="h")
    city = raw.reindex(every).ffill(limit=12)
    weather = df.groupby("timestamp")[["temperature", "humidity", "pressure"]].mean().reindex(every)
    past = df[df["timestamp"] < january]
    profile = (past["pm2_5"] / raw.loc[past["timestamp"]].to_numpy()).groupby(past["cell"]).median()
    hours = {t: g for t, g in df.groupby("timestamp") if len(g) >= 5}
    out = []
    for ahead in (1, 3, 6, 24):
        r = rows(hours, city, weather, profile, ahead)
        a, b = r[r["when"] < january], r[r["made"] >= january]
        F = [c for c in r if c not in ("y", "when", "made")]
        m = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.7, subsample_freq=1,
                               colsample_bytree=0.6, reg_lambda=10, verbose=-1, random_state=0).fit(a[F], a["y"])
        y = b["y"].to_numpy()
        out.append(dict(ahead=ahead, rows=len(b), forecast=score(y, m.predict(b[F])), unchanged=score(y, np.maximum(to_category(b["nearby"]), 1)),
                        always_very_poor=score(y, np.full(len(y), 4))))
        print({k: (round(v["accuracy"], 3) if isinstance(v, dict) else v) for k, v in out[-1].items()}, flush=True)
    (APP / "data" / "forecast_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
