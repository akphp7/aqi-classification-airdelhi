"""
Delhi Air: PM2.5 estimates between sensors.

    python console/server.py        then open http://localhost:8000

The API does the estimating; web/ is a plain HTML/JS client with no build step.
"""
import json
import socket
import threading
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from virtual_sensing import CATEGORIES, FEATURE_NAMES, FEATURES, MIN_SENSORS, CategoryModel, VirtualSensor, build_features, distances_km, nearest, to_category

ROOT = Path(__file__).resolve().parent
START, HOURS = pd.Timestamp("2021-01-01", tz="Asia/Kolkata"), 744
MAX_KM = 4.0
S = {}


def load():
    cells = pd.read_csv(ROOT / "data" / "cells.csv")[["lat", "lon"]]
    r = pd.read_csv(ROOT / "data" / "january_readings.csv")
    r["timestamp"] = pd.to_datetime(r["timestamp"])
    key = {k: i for i, k in enumerate(zip(cells["lat"], cells["lon"]))}
    r["cell"] = [key[k] for k in zip(r["lat"], r["lon"])]
    r["hour"] = ((r["timestamp"] - START).dt.total_seconds() // 3600).astype(int)
    S.update(cells=cells, sensor=VirtualSensor.load(ROOT / "models" / "virtual_sensor.joblib"),
             classifier=CategoryModel.load(ROOT / "models" / "category_model.joblib"),
             hours={h: g.set_index("cell") for h, g in r.groupby("hour")})
    S["month"] = month_payload()


LAYERS = 13  # reading, PM2.5 estimate, low, high, predicted category, chance (%) of categories 1 to 5, three nearest sensors


def month_payload() -> bytes:
    """Every cell and hour of January as int16 (-1: none). The browser gets it
    once, so moving through time needs no requests."""
    cache = ROOT / "data" / "month_v4.bin"
    parts = ("models/virtual_sensor.joblib", "models/category_model.joblib", "data/january_readings.csv", "virtual_sensing.py", "server.py")
    if cache.exists() and cache.stat().st_mtime > max((ROOT / p).stat().st_mtime for p in parts):
        return cache.read_bytes()
    cells = S["cells"]
    a = np.full((LAYERS, HOURS, len(cells)), -1, dtype="<i2")
    for h, now in S["hours"].items():
        a[0, h, now.index] = now["pm2_5"].round()
        if len(now) <= MIN_SENSORS:
            continue
        f = build_features(cells, now, START + pd.Timedelta(hours=h))
        ok = (f["dist1"] <= MAX_KM).to_numpy()
        e, p = S["sensor"].estimate(f), S["classifier"].chances(f)
        layers = [e["pm2_5"], e["low"], e["high"], p.argmax(axis=1)] + [p[:, k] * 100 for k in range(1, 6)]
        for i, v in enumerate(layers, start=1):
            a[i, h, ok] = np.round(np.asarray(v))[ok]
        a[10:13, h] = now.index.to_numpy()[nearest(cells, now)].T
    cache.write_bytes(a.tobytes())
    return a.tobytes()


@asynccontextmanager
async def lifespan(_):
    load()
    if S.get("url"):  # started with `python console/server.py`: open once the data is ready
        print(f"  Ready: {S['url']}\n  Press Ctrl+C to stop.\n", flush=True)
        threading.Timer(0.6, webbrowser.open, [S["url"]]).start()
    yield


app = FastAPI(title="Delhi Air API", version="1.0", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=2000, compresslevel=5)  # 9 is far slower and barely smaller


@app.middleware("http")
async def always_check_for_updates(request, call_next):
    """Without this a browser may mix saved files from an older version with new ones."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/health")
def health():
    return {"status": "ok", "cells": len(S["cells"]), "hours": len(S["hours"])}


@app.get("/api/meta")
def meta():
    read = lambda n: json.loads((ROOT / "data" / n).read_text())
    return {"cells": S["cells"].to_numpy().tolist(), "start": "2021-01-01T00:00", "hours": HOURS, "max_km": MAX_KM, "categories": CATEGORIES, "alert_level": S["classifier"].alert_level,
            "areas": read("areas.json"),
            "results": {"hidden": read("results.json"), "models": read("model_results.json"), "network": read("network_results.json"),
                        "checks": read("research_checks.json"), "forecast": read("forecast_results.json")}}


@app.get("/api/month")
def month():
    return Response(S["month"], media_type="application/octet-stream")


class Reading(BaseModel):
    lat: float = Field(ge=28, le=29.2)
    lon: float = Field(ge=76.5, le=78)
    pm2_5: float = Field(ge=0, le=2000)
    temperature: float = Field(ge=-10, le=60)
    humidity: float = Field(ge=0, le=100)
    pressure: float = Field(ge=900, le=1100)


class Place(BaseModel):
    lat: float = Field(ge=28, le=29.2)
    lon: float = Field(ge=76.5, le=78)


class EstimateRequest(BaseModel):
    time: datetime
    readings: list[Reading] = Field(min_length=MIN_SENSORS, max_length=2000)
    places: list[Place] = Field(min_length=1, max_length=2000)


@app.post("/api/estimate")
def estimate(q: EstimateRequest):
    """Classify any places from any set of readings taken in the same hour."""
    seen = pd.DataFrame([r.model_dump() for r in q.readings])
    f = build_features(pd.DataFrame([p.model_dump() for p in q.places]), seen, pd.Timestamp(q.time))
    c, e = S["classifier"].classify(f), S["sensor"].estimate(f)
    return [{"category": CATEGORIES[a.category], "confidence": round(a.confidence, 3), "severe_chance": round(a.severe, 3), "severe_alert": bool(a.alert),
             "pm2_5": round(b.pm2_5, 1), "low": round(b.low, 1), "high": round(b.high, 1), "nearest_km": round(d, 2)} if d <= MAX_KM
            else {"category": None, "nearest_km": round(d, 2)} for a, b, d in zip(c.itertuples(), e.itertuples(), f["dist1"])]


class PredictRequest(BaseModel):
    hour: int = Field(ge=0, lt=HOURS)
    cell: int = Field(ge=0)
    readings: dict[int, float] = {}  # sensor cell -> changed PM2.5
    hour_of_day: int | None = Field(None, ge=0, le=23)
    temperature: float | None = Field(None, ge=-10, le=60)
    humidity: float | None = Field(None, ge=0, le=100)


@app.post("/api/predict")
def predict(q: PredictRequest):
    """One row in, one category out, with the inputs open to change."""
    if q.cell >= len(S["cells"]):
        raise HTTPException(422, "No such square.")
    now = S["hours"].get(q.hour)
    if now is None or len(now) <= MIN_SENSORS:
        raise HTTPException(422, "Too few sensors were reporting in this hour. Pick another hour.")
    now, when = now.copy(), START + pd.Timedelta(hours=q.hour)
    for cell, v in q.readings.items():
        if cell in now.index:
            now.loc[cell, "pm2_5"] = min(max(v, 0), 2000)
    if q.hour_of_day is not None:
        when = when.replace(hour=q.hour_of_day)
    place = S["cells"].iloc[[q.cell]]
    f = build_features(place, now, when)
    for name in ("temperature", "humidity"):
        if getattr(q, name) is not None:
            f[name] = getattr(q, name)
    if f["dist1"].iloc[0] > MAX_KM:
        raise HTTPException(422, f"The nearest working sensor is {f['dist1'].iloc[0]:.1f} km away, too far to classify this square.")
    p, e = S["classifier"].chances(f)[0], S["sensor"].estimate(f).iloc[0]
    k = int(p.argmax())
    d = pd.Series(distances_km(place["lat"], place["lon"], now["lat"], now["lon"])[0], index=now.index)
    near = d.iloc[nearest(place, now)[0]]
    return {"category": k, "chances": [round(float(x), 4) for x in p], "severe_alert": bool(p[5] >= S["classifier"].alert_level),
            "usual": {"pm2_5": round(float(e.pm2_5)), "low": round(float(e.low)), "high": round(float(e.high)), "category": int(e.category)},
            "reasons": S["classifier"].reasons(f, k),
            "sensors": [{"cell": int(c), "km": round(float(x), 1), "pm2_5": round(float(now.loc[c, "pm2_5"]))} for c, x in near.items()],
            "row": [[FEATURE_NAMES[c], None if pd.isna(f[c].iloc[0]) else round(float(f[c].iloc[0]), 2)] for c in FEATURES]}


class Outage(BaseModel):
    hour: int = Field(ge=0, lt=HOURS)
    mode: Literal["area", "random"] = "area"
    lat: float = 28.6
    lon: float = 77.22
    radius_km: float = Field(3, ge=1, le=8)
    share: float = Field(0.5, ge=0.1, le=0.9)
    seed: int = 1


@app.post("/api/outage")
def outage(q: Outage):
    """Switch off real sensors, estimate them from the rest, compare."""
    now = S["hours"].get(q.hour)
    if now is None or len(now) <= MIN_SENSORS:
        raise HTTPException(422, "Too few sensors were reporting in this hour. Pick another hour.")
    if q.mode == "area":
        off = distances_km([q.lat], [q.lon], now["lat"], now["lon"])[0] <= q.radius_km
        if not off.any():
            raise HTTPException(422, "No sensors inside this circle. Click somewhere with sensors.")
    else:
        off = np.zeros(len(now), bool)
        off[np.random.default_rng(q.seed).permutation(len(now))[:max(1, round(len(now) * q.share))]] = True
    if (~off).sum() < MIN_SENSORS:
        raise HTTPException(422, "That switches off nearly every sensor. Use a smaller circle.")
    hidden, kept = now[off], now[~off]
    f = build_features(hidden, kept, START + pd.Timedelta(hours=q.hour))
    c, e = S["classifier"].classify(f), S["sensor"].estimate(f)
    y, t = hidden["pm2_5"].to_numpy(), to_category(hidden["pm2_5"])
    direct, usual, simple, severe = c["category"].to_numpy(), e["category"].to_numpy(), to_category(f["idw"]), t == 5
    return {"kept": kept.index.tolist(),
            "hidden": [{"cell": int(i), "actual": round(float(a)), "estimate": round(float(b)), "truth": int(g), "direct": int(k), "usual": int(u)}
                       for i, a, b, g, k, u in zip(hidden.index, y, e["pm2_5"], t, direct, usual)],
            "right": {"direct": int((direct == t).sum()), "usual": int((usual == t).sum()), "averaging": int((simple == t).sum())},
            "severe": {"total": int(severe.sum()), "alert": int(c["alert"].to_numpy()[severe].sum()), "usual": int((usual[severe] == 5).sum()),
                       "false_alerts": int(c["alert"].to_numpy()[~severe].sum())},
            "error": float(abs(e["pm2_5"] - y).mean())}


class Network(BaseModel):
    hour: int = Field(ge=0, lt=HOURS)
    sensors: int = Field(10, ge=MIN_SENSORS + 1, le=100)
    seed: int = 1


@app.post("/api/network")
def network(q: Network):
    """Keep only a few sensors, classify the rest of the map, check the ones left out."""
    now = S["hours"].get(q.hour)
    spare = 0 if now is None else len(now) - q.sensors
    if spare < 5:
        raise HTTPException(422, f"Only {0 if now is None else len(now)} squares had a reading in this hour. Choose fewer sensors or a busier hour.")
    order = np.random.default_rng(q.seed).permutation(len(now))  # same seed: a bigger network contains the smaller one
    kept, left_out = now.iloc[order[:q.sensors]], now.iloc[order[q.sensors:]]
    f = build_features(S["cells"], kept, START + pd.Timedelta(hours=q.hour))
    said = np.where(f["dist1"] <= MAX_KM, S["classifier"].classify(f)["category"], -1)
    said[kept.index] = to_category(kept["pm2_5"])
    check = said[left_out.index]
    return {"kept": kept.index.tolist(), "category": said.tolist(), "checked": int((check >= 0).sum()), "too_far": int((check < 0).sum()),
            "right": int((check == to_category(left_out["pm2_5"])).sum())}


app.mount("/", StaticFiles(directory=ROOT / "web", html=True))

if __name__ == "__main__":
    import uvicorn

    def free(p):
        with socket.socket() as k:
            return k.connect_ex(("127.0.0.1", p)) != 0

    port = next(p for p in range(8000, 8020) if free(p))
    S["url"] = f"http://localhost:{port}"
    print("\n  Delhi Air is loading...", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
