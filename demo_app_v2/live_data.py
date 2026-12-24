"""
Live data integration for the "Live Now" tab.

Pulls ONE live regional weather + air-quality snapshot from Open-Meteo and
reconstructs the exact 15-feature vector the trained models expect, for
each of a fixed set of real AirDelhi station coordinates.

Why one shared snapshot instead of a separate live reading per station:
the project's actual deployment footprint is only ~20km x 20km (lat
28.489-28.669, lon 77.120-77.314 -- the real range in
demo_app/data/sample_test.csv), and Open-Meteo's air-quality model (CAMS,
~11-45km grid resolution) was empirically confirmed to return identical or
near-identical current PM2.5/PM10 across that whole area (see
LIVE_DASHBOARD_PLAN.md's build log). Feeding each station a fake "distinct"
live reading would misrepresent the data. Instead, every station gets the
same live weather/PM snapshot; predictions still vary station-to-station
because lat/lon are real model input features -- the model learned real
spatial structure during training, so this still demonstrates something
true, just not "20 independent live sensors."

No API key needed (Open-Meteo is free/keyless for non-commercial use).
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import requests
import streamlit as st

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

# One representative point for the live regional snapshot: the centroid of
# the real study area (NOT an arbitrary place -- the midpoint of the actual
# lat/lon range in the dataset).
REGIONAL_POINT = {"lat": 28.579, "lon": 77.217}

# 16 real AirDelhi station coordinates (farthest-point-sampled from the
# actual unique lat/lon pairs in demo_app/data/sample_test.csv, so they are
# real dataset points, not invented locations), each labeled with a station
# ID and quadrant-within-study-area only -- deliberately not a specific
# neighborhood name, since reverse-geocoding wasn't available to verify one
# (see build log) and an unverified place name risks being wrong.
NODES = [
    {"id": "AQ-01", "zone": "North-East", "lat": 28.6060, "lon": 77.2326},
    {"id": "AQ-02", "zone": "South-East", "lat": 28.4890, "lon": 77.3040},
    {"id": "AQ-03", "zone": "North-West", "lat": 28.6600, "lon": 77.1204},
    {"id": "AQ-04", "zone": "North-East", "lat": 28.6510, "lon": 77.3142},
    {"id": "AQ-05", "zone": "South-West", "lat": 28.5610, "lon": 77.1612},
    {"id": "AQ-06", "zone": "South-East", "lat": 28.5610, "lon": 77.2938},
    {"id": "AQ-07", "zone": "North-East", "lat": 28.6690, "lon": 77.2224},
    {"id": "AQ-08", "zone": "North-West", "lat": 28.6060, "lon": 77.1306},
    {"id": "AQ-09", "zone": "South-West", "lat": 28.5610, "lon": 77.2122},
    {"id": "AQ-10", "zone": "South-East", "lat": 28.5250, "lon": 77.2632},
    {"id": "AQ-11", "zone": "North-East", "lat": 28.6150, "lon": 77.2836},
    {"id": "AQ-12", "zone": "North-East", "lat": 28.6690, "lon": 77.2734},
    {"id": "AQ-13", "zone": "South-East", "lat": 28.5700, "lon": 77.2530},
    {"id": "AQ-14", "zone": "North-West", "lat": 28.6330, "lon": 77.2122},
    {"id": "AQ-15", "zone": "North-West", "lat": 28.5970, "lon": 77.2020},
    {"id": "AQ-16", "zone": "North-West", "lat": 28.5970, "lon": 77.1612},
]

LAG_DAYS = [1, 2, 3, 7]

# Mirrors src/labels.py's real CPCB National AQI breakpoints (PM2.5, ug/m3).
# Duplicated here (not imported from src) because demo_app is deliberately
# kept independent of the research package's heavier dependencies -- same
# reason app.py already hardcodes its own CATEGORIES list instead of
# importing it. Keep these two lists in sync if the breakpoints ever change.
PM25_BREAKPOINTS = [
    (30, 0),      # Good
    (60, 1),      # Satisfactory
    (90, 2),      # Moderately Polluted
    (120, 3),     # Poor
    (250, 4),     # Very Poor
    (float("inf"), 5),  # Severe
]
BREAKPOINT_CATEGORY_NAMES = [
    "Good", "Satisfactory", "Moderately Polluted", "Poor", "Very Poor", "Severe",
]


def pm25_to_category_name(pm25: float) -> str:
    """What category this PM2.5 reading would bucket into directly (CPCB breakpoints) --
    used only for the honest 'live reading vs. model nowcast' comparison, never as a
    model input (the model never sees today's own PM2.5, by design)."""
    for upper, idx in PM25_BREAKPOINTS:
        if pm25 <= upper:
            return BREAKPOINT_CATEGORY_NAMES[idx]
    return BREAKPOINT_CATEGORY_NAMES[-1]


class LiveDataError(Exception):
    """Raised when the live weather/air-quality fetch fails outright."""


def _nearest_hourly_value(times: list[str], values: list[float], target: datetime) -> float | None:
    if not times:
        return None
    parsed = [datetime.fromisoformat(t) for t in times]
    diffs = [abs((t - target).total_seconds()) for t in parsed]
    idx = diffs.index(min(diffs))
    val = values[idx]
    return float(val) if val is not None else None


@st.cache_data(ttl=600, show_spinner="Fetching live weather + air quality...")
def fetch_live_snapshot(lat: float, lon: float) -> dict:
    """
    One live snapshot: current temperature/humidity/pressure + current and
    1/2/3/7-day-ago PM2.5/PM10, for a single lat/lon. Raises LiveDataError
    with a clear message on any failure (bad response, timeout, no
    internet) -- callers should catch this and show a degraded UI state
    rather than crashing.
    """
    try:
        w_resp = requests.get(
            WEATHER_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,surface_pressure",
                "timezone": "Asia/Kolkata",
            },
            timeout=10,
        )
        w_resp.raise_for_status()
        w = w_resp.json()

        aq_resp = requests.get(
            AIR_QUALITY_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "pm2_5,pm10",
                "current": "pm2_5,pm10",
                "past_days": 7,
                "timezone": "Asia/Kolkata",
            },
            timeout=15,
        )
        aq_resp.raise_for_status()
        aq = aq_resp.json()
    except requests.exceptions.RequestException as e:
        raise LiveDataError(f"Couldn't reach the live weather/air-quality service: {e}") from e

    try:
        current_time = datetime.fromisoformat(w["current"]["time"])
        temperature = float(w["current"]["temperature_2m"])
        humidity = float(w["current"]["relative_humidity_2m"])
        pressure = float(w["current"]["surface_pressure"])

        current_pm2_5 = float(aq["current"]["pm2_5"])
        current_pm10 = float(aq["current"]["pm10"])

        hourly_times = aq["hourly"]["time"]
        hourly_pm2_5 = aq["hourly"]["pm2_5"]
        hourly_pm10 = aq["hourly"]["pm10"]

        lags = {}
        for d in LAG_DAYS:
            target = current_time - timedelta(days=d)
            lags[f"pm2_5_lag{d}d"] = _nearest_hourly_value(hourly_times, hourly_pm2_5, target)
            lags[f"pm10_lag{d}d"] = _nearest_hourly_value(hourly_times, hourly_pm10, target)

        # Trim the hourly series to a trend window ending at "now" (not the
        # forecast tail Open-Meteo also returns) -- for the trend sparkline
        # only, not used as a model input. ~4 days of hourly points is enough
        # to see a real trend without a cluttered chart.
        window_start = current_time - timedelta(days=4)
        trend_times, trend_pm2_5, trend_pm10 = [], [], []
        for t_str, p25, p10 in zip(hourly_times, hourly_pm2_5, hourly_pm10):
            t = datetime.fromisoformat(t_str)
            if window_start <= t <= current_time and p25 is not None:
                trend_times.append(t)
                trend_pm2_5.append(float(p25))
                trend_pm10.append(float(p10) if p10 is not None else None)
    except (KeyError, ValueError, TypeError) as e:
        raise LiveDataError(f"Live service returned an unexpected response shape: {e}") from e

    return {
        "fetched_at": datetime.now(),
        "observation_time": current_time,
        "temperature": temperature,
        "humidity": humidity,
        "pressure": pressure,
        "current_pm2_5": current_pm2_5,
        "current_pm10": current_pm10,
        "trend_times": trend_times,
        "trend_pm2_5": trend_pm2_5,
        "trend_pm10": trend_pm10,
        **lags,
    }


def build_live_feature_frame(snapshot: dict, feature_cols: list[str]) -> pd.DataFrame:
    """
    One row per node in NODES, using the single shared live snapshot for
    every weather/PM-lag feature, and each node's own real lat/lon.
    """
    obs_time = snapshot["observation_time"]
    rows = []
    for node in NODES:
        row = {
            "lat": node["lat"],
            "lon": node["lon"],
            "hour": obs_time.hour + obs_time.minute / 60.0,
            "day_of_week": obs_time.weekday(),
            "pressure": snapshot["pressure"],
            "temperature": snapshot["temperature"],
            "humidity": snapshot["humidity"],
            "pm2_5_lag1d": snapshot["pm2_5_lag1d"],
            "pm2_5_lag2d": snapshot["pm2_5_lag2d"],
            "pm2_5_lag3d": snapshot["pm2_5_lag3d"],
            "pm2_5_lag7d": snapshot["pm2_5_lag7d"],
            "pm10_lag1d": snapshot["pm10_lag1d"],
            "pm10_lag2d": snapshot["pm10_lag2d"],
            "pm10_lag3d": snapshot["pm10_lag3d"],
            "pm10_lag7d": snapshot["pm10_lag7d"],
        }
        rows.append(row)
    df = pd.DataFrame(rows)[feature_cols]
    return df
