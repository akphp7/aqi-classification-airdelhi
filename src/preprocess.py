"""
Preprocess raw AirDelhi sensor readings into spatio-temporal grid cells.

Steps (matching Chauhan et al. 2023 / Sharma 2025 preprocessing so results
stay comparable to prior work):
  1. Restrict to Nov 12, 2020 - Jan 30, 2021 and 5:30 AM - 10 PM IST.
  2. Bin into 1km x 1km spatial grid cells.
  3. Bin into 30-minute time intervals.
  4. Average PM readings within each spatio-temporal cell.
  5. Attach the AQI category label (see labels.py).

NOT the path actually used to produce this project's reported results:
this module operates on raw per-day CSVs, which aren't part of this repo.
The actual results come from src/real_data_loader.py loading the
pre-aggregated Hugging Face release (train.csv/test.csv) directly, which
spans Nov 1-Jan 30, all 24 hours, on a 1-hour (not 30-minute) grid --
see docs/proposal.md's "Implementation note" for the discrepancy this
caused with the originally proposed methodology.

Usage:
    python -m src.preprocess --input data/raw/ --output data/processed/
"""

import argparse
import glob
import gc
import os

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

from src.labels import add_aqi_category

# Approx degrees-per-km at Delhi's latitude (~28.6N)
KM_PER_DEG_LAT = 111.0
KM_PER_DEG_LON = 111.0 * np.cos(np.radians(28.6))

START_DATE = "2020-11-12"
END_DATE = "2021-01-30"
DAY_START_HOUR = 5.5   # 5:30 AM IST
DAY_END_HOUR = 22.0    # 10:00 PM IST

# Memory-efficient dtypes for the raw per-day CSVs. Adjust column names to
# match the actual AirDelhi CSV headers if they differ.
RAW_DTYPES = {
    "lat": "float32",
    "lon": "float32",
    "pm2_5": "float32",
    "pm10": "float32",
    "device_id": "category",
}
USECOLS = ["timestamp", "lat", "lon", "pm2_5", "pm10", "device_id"]


def restrict_time_window(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    df[ts_col] = pd.to_datetime(df[ts_col])
    df = df[(df[ts_col] >= START_DATE) & (df[ts_col] <= END_DATE)]
    hour_of_day = df[ts_col].dt.hour + df[ts_col].dt.minute / 60.0
    df = df[(hour_of_day >= DAY_START_HOUR) & (hour_of_day <= DAY_END_HOUR)]
    return df


def add_grid_cells(df: pd.DataFrame, lat_col: str = "lat", lon_col: str = "lon") -> pd.DataFrame:
    df = df.copy()
    df["grid_lat"] = ((df[lat_col] * KM_PER_DEG_LAT).round(0) / KM_PER_DEG_LAT).astype("float32")
    df["grid_lon"] = ((df[lon_col] * KM_PER_DEG_LON).round(0) / KM_PER_DEG_LON).astype("float32")
    return df


def add_time_bins(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    df = df.copy()
    df["time_bin"] = df[ts_col].dt.floor("30min")
    return df


def aggregate_cells(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby(["grid_lat", "grid_lon", "time_bin"], observed=True)
        .agg(
            pm2_5=("pm2_5", "mean"),
            pm10=("pm10", "mean"),
            device_count=("device_id", "nunique"),
        )
        .reset_index()
    )
    return agg


def process_one_day(path: str) -> pd.DataFrame:
    """
    Read + aggregate a single day's raw CSV in isolation, then return only
    the small aggregated result. The raw per-reading data for that day is
    dropped from memory before returning, so peak RAM usage is bounded by
    ONE day's file, never the full 91-day dataset.
    """
    day_df = pd.read_csv(path, usecols=lambda c: c in USECOLS, dtype=RAW_DTYPES)
    day_df = restrict_time_window(day_df)
    if day_df.empty:
        return pd.DataFrame()
    day_df = add_grid_cells(day_df)
    day_df = add_time_bins(day_df)
    day_agg = aggregate_cells(day_df)
    del day_df
    return day_agg


def run(input_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {input_dir}. Download the AirDelhi dataset "
            "(one CSV per day, ~91 files) from "
            "https://www.cse.iitd.ac.in/pollutiondata and place them there."
        )

    out_path = os.path.join(output_dir, "airdelhi_processed.parquet")

    # Each day's raw CSV (the large part) is read, aggregated down to grid
    # cells, and discarded one at a time -- only the small aggregated result
    # per day is kept in the list below. Peak RAM = one raw day's CSV +
    # the running list of small aggregates, never the full raw dataset.
    daily_aggregates = []
    for path in tqdm(files, desc="Processing days"):
        day_agg = process_one_day(path)
        if not day_agg.empty:
            daily_aggregates.append(day_agg)
        gc.collect()

    final = pd.concat(daily_aggregates, ignore_index=True)
    del daily_aggregates
    gc.collect()

    final = add_aqi_category(final, pm_col="pm2_5", out_col="aqi_category")
    final.to_parquet(out_path, index=False)

    print(f"\nWrote {len(final):,} spatio-temporal cells to {out_path}")
    print(f"Output file size: {os.path.getsize(out_path) / 1e6:.1f} MB")
    print(final["aqi_category"].value_counts(normalize=True).sort_index())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Directory of raw AirDelhi per-day CSV files")
    parser.add_argument("--output", required=True, help="Directory to write processed data")
    args = parser.parse_args()
    run(args.input, args.output)
