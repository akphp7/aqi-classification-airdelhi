"""
How many sensors are enough? Keep only n reporting squares in each busy
January hour, classify the others, and compare with what they really read.

The checked squares are the same for every n, so sizes can be compared.
Uses the saved classifier; nothing is trained here.

Usage (from the repo root):  python console/scripts/score_network_size.py
"""
import json, sys
from pathlib import Path

import numpy as np, pandas as pd
from sklearn.metrics import f1_score

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import server
from virtual_sensing import build_features, distances_km, to_category

SIZES, REPS, BUSY = [5, 8, 10, 15, 20, 30, 40, 50], 4, 60


def main():
    server.load()
    S, rng, got = server.S, np.random.default_rng(3), {n: [] for n in SIZES}
    busy = {h: g for h, g in S["hours"].items() if len(g) >= BUSY}
    for h, g in busy.items():
        when = server.START + pd.Timedelta(hours=h)
        for _ in range(REPS):
            order = rng.permutation(len(g))
            check = g.iloc[order[max(SIZES):]]
            for n in SIZES:
                kept = g.iloc[order[:n]]
                f = build_features(check, kept, when)
                near = distances_km(S["cells"]["lat"], S["cells"]["lon"], kept["lat"], kept["lon"]).min(axis=1)
                got[n].append(pd.DataFrame({
                    "day": h // 24, "truth": to_category(check["pm2_5"]), "said": S["classifier"].classify(f)["category"].to_numpy(),
                    "answered": f["dist1"].to_numpy() <= server.MAX_KM, "map": (near <= server.MAX_KM).mean()}))
    out = dict(hours=len(busy), busy=BUSY, sizes=[])
    for n in SIZES:
        r = pd.concat(got[n]); a = r[r["answered"]]
        days = [((d["truth"] == d["said"]).sum(), len(d)) for _, d in a.groupby("day")]
        pick = rng.integers(0, len(days), (2000, len(days))); d = np.array(days)[pick].sum(axis=1)
        out["sizes"].append(dict(
            n=n, checked=len(a), right=float((a["truth"] == a["said"]).mean()), range=[float(x) for x in np.percentile(d[:, 0] / d[:, 1], [2.5, 97.5])],
            macro_f1=float(f1_score(a["truth"], a["said"], average="macro", labels=[1, 2, 3, 4, 5], zero_division=0)),
            map_covered=float(np.mean([x["map"].iloc[0] for x in got[n]]))))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["sizes"][-1].items()})
    (APP / "data" / "network_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
