"""
CPCB National AQI breakpoints -> 6-class category mapping.

Categories (index order used as the classification target):
    0 Good
    1 Satisfactory
    2 Moderately Polluted
    3 Poor
    4 Very Poor
    5 Severe

Labels are computed directly from raw PM2.5 concentration and are never
derived from a model's own output, to avoid label leakage.
"""

import numpy as np
import pandas as pd

CATEGORIES = [
    "Good",
    "Satisfactory",
    "Moderately Polluted",
    "Poor",
    "Very Poor",
    "Severe",
]

# (upper bound inclusive, category index) for PM2.5, ascending order.
# Values above the last bound fall into "Severe".
PM25_BREAKPOINTS = [
    (30, 0),   # Good
    (60, 1),   # Satisfactory
    (90, 2),   # Moderately Polluted
    (120, 3),  # Poor
    (250, 4),  # Very Poor
    (np.inf, 5),  # Severe
]


def pm25_to_category(pm25: float) -> int:
    """Map a single PM2.5 concentration (ug/m3) to an AQI category index (0-5)."""
    if pd.isna(pm25):
        return np.nan
    for upper, idx in PM25_BREAKPOINTS:
        if pm25 <= upper:
            return idx
    return 5


def add_aqi_category(df: pd.DataFrame, pm_col: str = "pm2_5", out_col: str = "aqi_category") -> pd.DataFrame:
    """Add an AQI category column computed from a PM2.5 column."""
    df = df.copy()
    df[out_col] = df[pm_col].apply(pm25_to_category)
    return df


if __name__ == "__main__":
    # quick sanity check
    for val in [10, 45, 75, 100, 200, 300]:
        idx = pm25_to_category(val)
        print(f"PM2.5={val:>5} -> {CATEGORIES[idx]}")
