"""Run from the repository root:  python -m pytest console/tests -q"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import server
from virtual_sensing import FEATURES, build_features, to_category

CLASS, CHANCE = 4, 4  # layers of /api/month, see server.py

HOUR = 5 * 24 + 16


@pytest.fixture(scope="module")
def api():
    with TestClient(server.app) as c:
        yield c


@pytest.fixture(scope="module")
def month(api):
    n = len(api.get("/api/meta").json()["cells"])
    return np.frombuffer(api.get("/api/month").content, dtype="<i2").reshape(server.LAYERS, server.HOURS, n)


def test_health(api):
    assert api.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("pm, cat", [(0, 0), (30, 0), (30.1, 1), (60, 1), (90, 2), (120, 3), (250, 4), (250.1, 5)])
def test_category_limits(pm, cat):
    assert to_category([pm])[0] == cat


def test_every_reading_sits_on_its_own_row(month):
    """Guards against the row-order bug: each stored reading must match the
    source file at the same place and hour."""
    cells = pd.read_csv(ROOT / "data" / "cells.csv")
    raw = pd.read_csv(ROOT / "data" / "january_readings.csv").sample(800, random_state=0)
    for r in raw.itertuples():
        c = cells.index[(cells.lat == r.lat) & (cells.lon == r.lon)][0]
        h = int((pd.Timestamp(r.timestamp) - server.START).total_seconds() // 3600)
        assert month[0, h, c] == round(r.pm2_5)


def test_hidden_reading_never_reaches_the_estimate(api):
    """Changing a sensor's own value must not change what is estimated for it."""
    now = server.S["hours"][HOUR]
    when = server.START + pd.Timedelta(hours=HOUR)
    target, fake = now.iloc[[10]], now.copy()
    fake.iloc[10, fake.columns.get_loc("pm2_5")] = 1999
    a, b = (build_features(target, x, when)[FEATURES] for x in (now, fake))
    pd.testing.assert_frame_equal(a, b)


def test_no_estimate_far_from_sensors(month):
    cells = pd.read_csv(ROOT / "data" / "cells.csv")
    seen = np.flatnonzero(month[0, HOUR] >= 0)
    d = server.distances_km(cells.lat, cells.lon, cells.lat[seen], cells.lon[seen])
    d[d < 0.1] = np.inf
    assert ((month[1, HOUR] < 0) == (d.min(axis=1) > server.MAX_KM)).all()


def test_chances_belong_to_the_category_shown(month):
    c, p = month[CLASS], month[CHANCE + 1:CHANCE + 6]
    on = c >= 0
    assert (abs(p[:, on].sum(axis=0) - 100) <= 3).all()
    assert (np.take_along_axis(p, (c - 1).clip(0)[None], 0)[0][on] >= p[:, on].max(axis=0) - 1).all()


def test_predict_matches_the_map(api, month):
    """The Predict screen with nothing changed must agree with the map."""
    for cell in np.flatnonzero(month[CLASS, HOUR] >= 0)[::25]:
        r = api.post("/api/predict", json={"hour": HOUR, "cell": int(cell)}).json()
        assert r["category"] == month[CLASS, HOUR, cell] and r["usual"]["pm2_5"] == month[1, HOUR, cell]


def test_sensors_shown_are_the_ones_the_model_used(api, month):
    """Several sensors can be equally far away. The screens must show the ones in the model's row."""
    for hour in (HOUR, 135, 494):
        for cell in np.flatnonzero(month[CLASS, hour] >= 0)[::9]:
            r = api.post("/api/predict", json={"hour": hour, "cell": int(cell)}).json()
            row = dict(r["row"])
            assert [s["pm2_5"] for s in r["sensors"]] == [round(row[k]) for k in ("Nearest sensor's PM2.5", "2nd nearest PM2.5", "3rd nearest PM2.5")]
            assert [s["cell"] for s in r["sensors"]] == month[10:13, hour, cell].tolist()


def test_dirtier_neighbours_mean_a_worse_category(api):
    at = lambda v: api.post("/api/predict", json={"hour": HOUR, "cell": 193, "readings": {c: v for c in range(297)}}).json()["category"]
    assert at(50) < at(100) < at(400)


def test_outage_counts_add_up(api):
    r = api.post("/api/outage", json={"hour": HOUR, "lat": 28.533, "lon": 77.27, "radius_km": 3}).json()
    assert len(r["hidden"]) + len(r["kept"]) == len(server.S["hours"][HOUR])
    assert not {h["cell"] for h in r["hidden"]} & set(r["kept"])


def test_outage_explains_empty_area(api):
    r = api.post("/api/outage", json={"hour": HOUR, "lat": 28.9, "lon": 77.9, "radius_km": 1})
    assert r.status_code == 422 and "No sensors" in r.json()["detail"]


READING = {"lat": 28.61, "lon": 77.23, "pm2_5": 90, "temperature": 22, "humidity": 40, "pressure": 990}
BODY = {"time": "2021-01-06T16:00:00+05:30", "readings": [READING, READING | {"lat": 28.6, "pm2_5": 110}, READING | {"lon": 77.22}], "places": [{"lat": 28.615, "lon": 77.212}]}


def test_estimate(api):
    r = api.post("/api/estimate", json=BODY).json()[0]
    assert r["low"] <= r["pm2_5"] <= r["high"] and 0 <= r["confidence"] <= 1 and r["category"]


@pytest.mark.parametrize("bad", [{"temperature": 123}, {"pressure": 11251}, {"pm2_5": -5}])
def test_impossible_readings_are_refused(api, bad):
    assert api.post("/api/estimate", json=BODY | {"readings": [READING | bad] + BODY["readings"]}).status_code == 422


def test_estimate_is_fast(api):
    times = []
    for _ in range(30):
        t = time.perf_counter(); api.post("/api/estimate", json=BODY); times.append(time.perf_counter() - t)
    assert np.median(times) < 0.25


def test_small_network_uses_only_its_own_sensors(api, month):
    """Kept squares show their reading. A bigger network contains the smaller one."""
    small, big = (api.post("/api/network", json={"hour": 135, "sensors": n}).json() for n in (10, 30))
    assert len(small["kept"]) == 10 and set(small["kept"]) <= set(big["kept"])
    now = server.S["hours"][135]
    assert all(small["category"][c] == server.to_category(now.loc[c, "pm2_5"]) for c in small["kept"])
    assert small["checked"] + small["too_far"] == len(now) - 10 and small["right"] <= small["checked"]


def test_small_network_leaves_far_squares_empty(api):
    r = api.post("/api/network", json={"hour": 135, "sensors": 5}).json()
    cells = server.S["cells"]
    k = cells.iloc[r["kept"]]
    d = server.distances_km(cells["lat"], cells["lon"], k["lat"], k["lon"]).min(axis=1)
    assert ((np.array(r["category"]) < 0) == (d > server.MAX_KM)).all()


def test_network_bigger_than_the_hour_is_refused(api):
    hour = min(server.S["hours"], key=lambda h: len(server.S["hours"][h]))
    assert api.post("/api/network", json={"hour": int(hour), "sensors": 50}).status_code == 422


def test_browser_never_keeps_stale_files(api):
    assert all(api.get(u).headers["cache-control"] == "no-cache" for u in ("/", "/app.js", "/api/meta"))
