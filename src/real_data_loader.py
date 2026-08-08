"""
Loader + feature builder for the ACTUAL AirDelhi train.csv / test.csv files
(from https://huggingface.co/datasets/sachin-iitd/DelhiPollDataset).

Real schema confirmed from the file:
    dateTime, lat, long, pressure, temperature, humidity, pm1_0, pm2_5, pm10

This is already a cleaned, split, benchmark-ready dataset -- there is no
device_id column (so no traffic-proxy feature), but there IS real
meteorological data (pressure, temperature, humidity), which is used
instead. This replaces the need to run preprocess.py on raw per-day CSVs
if you are using this Hugging Face version of the data.
"""

import numpy as np
import pandas as pd

from src.labels import add_aqi_category

LAG_DAYS = [1, 2, 3, 7]

RAW_DTYPES = {
    "lat": "float32",
    "long": "float32",
    "pressure": "float32",
    "temperature": "float32",
    "humidity": "float32",
    "pm1_0": "float32",
    "pm2_5": "float32",
    "pm10": "float32",
}


def load_split(path: str) -> pd.DataFrame:
    """Load train.csv or test.csv with the real, confirmed column schema."""
    df = pd.read_csv(path, dtype=RAW_DTYPES, parse_dates=["dateTime"])
    df = df.rename(columns={"long": "lon", "dateTime": "timestamp"})
    return df


def add_time_features(df: pd.DataFrame, time_col: str = "timestamp") -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df[time_col].dt.hour + df[time_col].dt.minute / 60.0
    df["day_of_week"] = df[time_col].dt.dayofweek
    return df


# Approx degrees-per-km at Delhi's latitude (~28.6N)
KM_PER_DEG_LAT = 111.0
KM_PER_DEG_LON = 111.0 * np.cos(np.radians(28.6))


def add_lag_features(
    df: pd.DataFrame,
    cell_cols=("lat", "lon"),
    time_col: str = "timestamp",
    value_cols=("pm2_5", "pm10"),
) -> pd.DataFrame:
    """
    Add lagged PM values at the same location, N days prior.

    To match realistically across mobile sensor paths, coordinates are binned 
    into a 1km x 1km grid cell for matching lag values, then raw coordinates 
    are kept for features.
    """
    df = df.copy()
    
    # 1. Grid the coordinates to a 1km x 1km cell for matching lag values
    df["grid_lat"] = ((df["lat"] * KM_PER_DEG_LAT).round(0) / KM_PER_DEG_LAT).astype("float32")
    df["grid_lon"] = ((df["lon"] * KM_PER_DEG_LON).round(0) / KM_PER_DEG_LON).astype("float32")
    
    grid_cols = ["grid_lat", "grid_lon"]
    df = df.sort_values(grid_cols + [time_col])
    df["_hour_bucket"] = df[time_col].dt.floor("h")

    for value_col in value_cols:
        for lag in LAG_DAYS:
            lag_col = f"{value_col}_lag{lag}d"
            shifted = df[grid_cols + ["_hour_bucket", value_col]].copy()
            shifted["_hour_bucket"] = shifted["_hour_bucket"] + pd.Timedelta(days=lag)
            shifted = shifted.rename(columns={value_col: lag_col})
            shifted = shifted.drop_duplicates(subset=grid_cols + ["_hour_bucket"])
            df = df.merge(shifted, on=grid_cols + ["_hour_bucket"], how="left")

    df = df.drop(columns=["_hour_bucket", "grid_lat", "grid_lon"])
    return df


def build_feature_matrix(df: pd.DataFrame, use_lags: bool = True):
    df = add_time_features(df)
    if use_lags:
        df = add_lag_features(df)

    feature_cols = [
        "lat",
        "lon",
        "hour",
        "day_of_week",
        "pressure",
        "temperature",
        "humidity",
    ]
    if use_lags:
        feature_cols += [c for c in df.columns if "_lag" in c]

    df = add_aqi_category(df, pm_col="pm2_5", out_col="aqi_category")

    X = df[feature_cols]
    y = df["aqi_category"]
    return X, y, feature_cols


if __name__ == "__main__":
    # quick smoke test / column check once you've downloaded the data
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/data/train.csv"
    df = load_split(path)
    print("Columns after load:", list(df.columns))
    print("Rows:", len(df))
    print(df.head())
    X, y, feats = build_feature_matrix(df)
    print("\nFeature matrix shape:", X.shape)
    print("Features used:", feats)
    print("\nAQI category distribution:")
    print(y.value_counts(normalize=True).sort_index())
