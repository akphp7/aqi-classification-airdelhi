"""
Preprocess raw AirDelhi sensor readings into spatio-temporal grid cells.

Steps (matching Chauhan et al. 2023 / Sharma 2025 preprocessing so results
stay comparable to prior work):
  1. Restrict to Nov 12, 2020 - Jan 30, 2021 and 5:30 AM - 10 PM IST.
  2. Bin into 1km x 1km spatial grid cells.
  3. Bin into 30-minute time intervals.
  4. Average PM readings within each spatio-temporal cell.
  5. Attach the AQI category label (see labels.py).

Usage:
    python -m src.preprocess --input data/raw/ --output data/processed/
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

from src.labels import add_aqi_category

# Approx degrees-per-km at Delhi's latitude (~28.6N)
KM_PER_DEG_LAT = 111.0
KM_PER_DEG_LON = 111.0 * np.cos(np.radians(28.6))

START_DATE = "2020-11-12"
END_DATE = "2021-01-30"
DAY_START_HOUR = 5.5   # 5:30 AM IST
DAY_END_HOUR = 22.0    # 10:00 PM IST


def load_raw(input_dir: str) -> pd.DataFrame:
    files = glob.glob(os.path.join(input_dir, "*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {input_dir}. Download the AirDelhi dataset "
            "from https://www.cse.iitd.ac.in/pollutiondata and place it there."
        )
    frames = [pd.read_csv(f) for f in files]
    return pd.concat(frames, ignore_index=True)


def restrict_time_window(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    df[ts_col] = pd.to_datetime(df[ts_col])
    df = df[(df[ts_col] >= START_DATE) & (df[ts_col] <= END_DATE)]
    hour_of_day = df[ts_col].dt.hour + df[ts_col].dt.minute / 60.0
    df = df[(hour_of_day >= DAY_START_HOUR) & (hour_of_day <= DAY_END_HOUR)]
    return df


def add_grid_cells(df: pd.DataFrame, lat_col: str = "lat", lon_col: str = "lon") -> pd.DataFrame:
    df = df.copy()
    df["grid_lat"] = (df[lat_col] * KM_PER_DEG_LAT).round(0) / KM_PER_DEG_LAT
    df["grid_lon"] = (df[lon_col] * KM_PER_DEG_LON).round(0) / KM_PER_DEG_LON
    return df


def add_time_bins(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    df = df.copy()
    df["time_bin"] = df[ts_col].dt.floor("30min")
    return df


def aggregate_cells(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby(["grid_lat", "grid_lon", "time_bin"])
        .agg(
            pm2_5=("pm2_5", "mean"),
            pm10=("pm10", "mean"),
            device_count=("device_id", "nunique"),
        )
        .reset_index()
    )
    return agg


def run(input_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    df = load_raw(input_dir)
    df = restrict_time_window(df)
    df = add_grid_cells(df)
    df = add_time_bins(df)
    agg = aggregate_cells(df)
    agg = add_aqi_category(agg, pm_col="pm2_5", out_col="aqi_category")

    out_path = os.path.join(output_dir, "airdelhi_processed.parquet")
    agg.to_parquet(out_path, index=False)
    print(f"Wrote {len(agg):,} spatio-temporal cells to {out_path}")
    print(agg["aqi_category"].value_counts(normalize=True).sort_index())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Directory of raw AirDelhi CSV files")
    parser.add_argument("--output", required=True, help="Directory to write processed data")
    args = parser.parse_args()
    run(args.input, args.output)
