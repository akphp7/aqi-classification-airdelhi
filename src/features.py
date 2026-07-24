"""
Feature engineering for AQI category classification.

Features (matching Sharma 2025 where possible, for comparability):
  - latitude, longitude
  - time-of-day, day-of-week
  - lagged PM2.5/PM10 (1, 2, 3, 7 days at same time-of-day per cell)
  - device_count (traffic proxy)

IDW imputation for sparse cells is left as a documented optional step
(`impute_sparse_cells`) rather than applied by default, since it changes
the geometry of the feature space and should be an explicit, ablatable
choice in experiments.
"""

import numpy as np
import pandas as pd

LAG_DAYS = [1, 2, 3, 7]


def add_time_features(df: pd.DataFrame, time_col: str = "time_bin") -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df[time_col].dt.hour + df[time_col].dt.minute / 60.0
    df["day_of_week"] = df[time_col].dt.dayofweek
    return df


def add_lag_features(
    df: pd.DataFrame,
    cell_cols=("grid_lat", "grid_lon"),
    time_col: str = "time_bin",
    value_cols=("pm2_5", "pm10"),
) -> pd.DataFrame:
    """Add lagged PM values at the same time-of-day, N days prior, per grid cell."""
    df = df.sort_values(list(cell_cols) + [time_col]).copy()

    for value_col in value_cols:
        for lag in LAG_DAYS:
            lag_col = f"{value_col}_lag{lag}d"
            shifted = df[list(cell_cols) + [time_col, value_col]].copy()
            shifted[time_col] = shifted[time_col] + pd.Timedelta(days=lag)
            shifted = shifted.rename(columns={value_col: lag_col})
            df = df.merge(shifted, on=list(cell_cols) + [time_col], how="left")

    return df


def impute_sparse_cells(df: pd.DataFrame, k_neighbors: int = 3, power: int = 3) -> pd.DataFrame:
    """
    Optional: Inverse Distance Weighting imputation for missing lag features,
    following the approach used in Sharma (2025) -- k=3 nearest neighbors,
    power=3, lat/lon over-weighted relative to time so only spatially close
    points are used.

    NOTE: this is a placeholder for the full IDW routine. Wire in
    scipy.spatial.cKDTree here before running large-scale experiments.
    """
    raise NotImplementedError(
        "Implement IDW imputation here before using --impute flag in train.py"
    )


def build_feature_matrix(df: pd.DataFrame):
    df = add_time_features(df)
    df = add_lag_features(df)

    feature_cols = [
        "grid_lat",
        "grid_lon",
        "hour",
        "day_of_week",
        "device_count",
    ] + [c for c in df.columns if "_lag" in c]

    X = df[feature_cols]
    y = df["aqi_category"]
    return X, y, feature_cols
