"""
Virtual sensing: estimate PM2.5 in a 1 km cell that is NOT reporting this
hour, from the cells that are.

Everything the estimator sees is available at the moment of the estimate:
readings from *other* cells in the same hour, their weather, distances and
the clock. The target cell's own reading and own weather are never used, so
hiding a sensor and estimating it is a genuine test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KM_LAT = 111.0
KM_LON = 111.0 * np.cos(np.radians(28.6))

CATEGORIES = ["Good", "Satisfactory", "Moderately Polluted", "Poor", "Very Poor", "Severe"]
# CPCB PM2.5 upper bounds (inclusive). Same values as src/labels.py.
UPPER = np.array([30, 60, 90, 120, 250], dtype=float)

FEATURES = [
    "lat", "lon", "hour_sin", "hour_cos", "day_of_week",
    "near1", "near2", "near3", "dist1", "dist2", "dist3",
    "idw", "net_mean", "net_std", "n_visible", "n_within_3km",
    "temperature", "humidity", "pressure",
]
FEATURE_NAMES = {
    "lat": "Latitude", "lon": "Longitude", "hour_sin": "Time of day (sin)",
    "hour_cos": "Time of day (cos)", "day_of_week": "Day of week",
    "near1": "Nearest sensor's PM2.5", "near2": "2nd nearest PM2.5", "near3": "3rd nearest PM2.5",
    "dist1": "Distance to nearest sensor", "dist2": "Distance to 2nd nearest",
    "dist3": "Distance to 3rd nearest", "idw": "Distance-weighted average",
    "net_mean": "Network average", "net_std": "Network spread",
    "n_visible": "Sensors reporting", "n_within_3km": "Sensors within 3 km",
    "temperature": "Temperature nearby", "humidity": "Humidity nearby", "pressure": "Pressure nearby",
}
MIN_SENSORS = 3


def to_category(pm25) -> np.ndarray:
    """PM2.5 (ug/m3) -> CPCB category index 0-5."""
    return np.searchsorted(UPPER, np.asarray(pm25, dtype=float), side="left")


def distances_km(lat_a, lon_a, lat_b, lon_b) -> np.ndarray:
    dy = (np.asarray(lat_a, float)[:, None] - np.asarray(lat_b, float)[None, :]) * KM_LAT
    dx = (np.asarray(lon_a, float)[:, None] - np.asarray(lon_b, float)[None, :]) * KM_LON
    return np.hypot(dx, dy)


def nearest(targets: pd.DataFrame, visible: pd.DataFrame, k: int = 3) -> np.ndarray:
    """Positions in `visible` of the k nearest sensors to each target, in the
    order build_features uses, so screens can show exactly what the model saw."""
    d = distances_km(targets["lat"], targets["lon"], visible["lat"], visible["lon"])
    return np.argsort(np.where(d < 0.1, np.inf, d), axis=1)[:, :k]


def build_features(targets: pd.DataFrame, visible: pd.DataFrame, when: pd.Timestamp) -> pd.DataFrame:
    """One feature row per target cell. `targets` needs only lat/lon; if a
    target is also in `visible` its own reading is excluded."""
    if len(visible) < MIN_SENSORS:
        raise ValueError(f"need at least {MIN_SENSORS} reporting sensors, got {len(visible)}")
    d = distances_km(targets["lat"], targets["lon"], visible["lat"], visible["lon"])
    own = d < 0.1
    d = np.where(own, np.inf, d)
    pm = visible["pm2_5"].to_numpy(float)

    w = np.where(np.isinf(d), 0.0, 1.0 / np.maximum(d, 0.5) ** 2)
    w = w / w.sum(axis=1, keepdims=True)
    keep = (~own).astype(float)
    n = keep.sum(axis=1)
    mean = keep @ pm / n
    std = np.sqrt(np.maximum(keep @ pm**2 / n - mean**2, 0))

    k = min(3, d.shape[1])
    order = np.argsort(d, axis=1)[:, :k]
    near_d, near_pm = np.take_along_axis(d, order, 1), pm[order]
    bad = np.isinf(near_d)
    near_d, near_pm = np.where(bad, np.nan, near_d), np.where(bad, np.nan, near_pm)

    hour = when.hour
    out = {
        "lat": targets["lat"].to_numpy(float), "lon": targets["lon"].to_numpy(float),
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "day_of_week": when.day_of_week,
        "idw": w @ pm, "net_mean": mean, "net_std": std,
        "n_visible": n, "n_within_3km": (d <= 3.0).sum(axis=1),
    }
    for i in range(3):
        out[f"near{i+1}"], out[f"dist{i+1}"] = near_pm[:, i], near_d[:, i]
    for c in ("temperature", "humidity", "pressure"):
        out[c] = w @ visible[c].to_numpy(float)
    return pd.DataFrame(out, index=targets.index)[FEATURES]


# ---------------------------------------------------------------- estimator
DIST_BINS = [0, 1.2, 2.2, 4, 99]  # km to the nearest reporting sensor


class VirtualSensor:
    """LightGBM correction on top of a distance-weighted average, plus an
    error spread that depends on how far the nearest sensor is. Estimate,
    range, category and confidence all come from the same distribution, so
    they can never contradict each other."""

    def __init__(self, model, spread):
        self.model = model
        self.spread = np.asarray(spread, dtype=float)  # distance bin x 100 quantiles of log error

    @classmethod
    def load(cls, path):
        import joblib
        d = joblib.load(path)
        return cls(d["model"], d["spread"])

    def estimate(self, features: pd.DataFrame) -> pd.DataFrame:
        base = np.maximum(features["idw"].to_numpy(float), 10)
        est = base * np.exp(self.model.predict(features[FEATURES]))
        b = np.clip(np.digitize(features["dist1"].to_numpy(float), DIST_BINS[1:-1], right=True), 0, len(self.spread) - 1)
        draws = est[:, None] * np.exp(self.spread[b])
        cat = to_category(est)
        probs = np.stack([(to_category(draws) == k).mean(axis=1) for k in range(6)], axis=1)
        return pd.DataFrame({
            "pm2_5": est, "low": np.quantile(draws, 0.1, axis=1), "high": np.quantile(draws, 0.9, axis=1),
            "category": cat, "confidence": probs[np.arange(len(est)), cat],
        }, index=features.index)

    def severe_chance(self, features: pd.DataFrame) -> np.ndarray:
        """Chance of Severe implied by the PM2.5 estimate and its usual error."""
        est = np.maximum(features["idw"].to_numpy(float), 10) * np.exp(self.model.predict(features[FEATURES]))
        b = np.clip(np.digitize(features["dist1"].to_numpy(float), DIST_BINS[1:-1], right=True), 0, len(self.spread) - 1)
        return (est[:, None] * np.exp(self.spread[b]) > UPPER[-1]).mean(axis=1)


# --------------------------------------------------------------- classifier
class CategoryModel:
    """The project's research method: predict the CPCB category directly,
    instead of predicting PM2.5 and converting it. Same 19 inputs as
    VirtualSensor, so the two can be compared fairly.

    'Good' has 4 readings in 92,685, too few to learn, so it is merged into
    Satisfactory for training and is never predicted."""

    def __init__(self, model, alert_level: float):
        self.model = model
        self.alert_level = float(alert_level)  # chance of Severe at which an alert is raised

    @classmethod
    def load(cls, path):
        import joblib
        d = joblib.load(path)
        return cls(d["model"], d["alert_level"])

    def chances(self, features: pd.DataFrame) -> np.ndarray:
        """Rows x 6: the chance of each category."""
        p = np.zeros((len(features), 6))
        p[:, np.asarray(self.model.classes_, dtype=int)] = self.model.predict_proba(features[FEATURES])
        return p

    def classify(self, features: pd.DataFrame) -> pd.DataFrame:
        p = self.chances(features)
        cat = p.argmax(axis=1)
        return pd.DataFrame({"category": cat, "confidence": p[np.arange(len(p)), cat], "severe": p[:, 5],
                             "alert": p[:, 5] >= self.alert_level}, index=features.index)

    def reasons(self, features: pd.DataFrame, category: int) -> dict:
        """How much each group of inputs pushed one row towards `category`
        (SHAP values, summed within the group)."""
        k = list(self.model.classes_).index(category)
        raw = np.asarray(self.model.predict(features[FEATURES], pred_contrib=True)).reshape(1, len(self.model.classes_), -1)[0, k, :-1]
        s = pd.Series(raw, index=FEATURES)
        return {name: float(s[cols].sum()) for name, cols in REASON_GROUPS.items()}


REASON_GROUPS = {
    "Nearby sensors": ["near1", "near2", "near3", "dist1", "dist2", "dist3", "idw", "n_within_3km"],
    "The city as a whole": ["net_mean", "net_std", "n_visible"],
    "The place itself": ["lat", "lon"],
    "Time and day": ["hour_sin", "hour_cos", "day_of_week"],
    "Weather": ["temperature", "humidity", "pressure"],
}
