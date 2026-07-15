"""
Merge ONI, SST anomaly, and NDVI anomaly into a single analysis DataFrame.
Computes composite averages by ENSO phase and lag correlations.
"""

import pandas as pd
import numpy as np
from pathlib import Path

CACHE = Path(__file__).parent.parent / "data" / "cache"


def load_all() -> pd.DataFrame:
    """
    Load all three time series and merge on date.
    Requires that sst_timeseries.csv and ndvi_timeseries.csv have been generated.
    ONI is fetched live.
    """
    from data.oni import fetch_oni

    oni = fetch_oni()[["date", "oni", "phase"]]

    sst = pd.read_csv(CACHE / "sst_timeseries.csv", parse_dates=["date"])[
        ["date", "sst", "sst_anom"]
    ]
    ndvi = pd.read_csv(CACHE / "ndvi_timeseries.csv", parse_dates=["date"])[
        ["date", "ndvi", "ndvi_anom"]
    ]

    df = oni.merge(sst, on="date", how="inner")
    df = df.merge(ndvi, on="date", how="inner")
    return df.sort_values("date").reset_index(drop=True)


def composite_by_phase(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mean SST and NDVI anomaly grouped by ENSO phase.
    """
    return df.groupby("phase")[["sst_anom", "ndvi_anom"]].mean().round(4)


def lag_correlation(
    df: pd.DataFrame,
    max_lag: int = 12,
) -> pd.DataFrame:
    """
    Compute Pearson correlation between SST anomaly (leading) and
    NDVI anomaly (lagging) for lags 0 to max_lag months.

    A positive lag means SST leads NDVI by that many months.
    """
    records = []
    for lag in range(0, max_lag + 1):
        sst_lead = df["sst_anom"].iloc[: len(df) - lag].values
        ndvi_lag = df["ndvi_anom"].iloc[lag:].values
        corr = np.corrcoef(sst_lead, ndvi_lag)[0, 1]
        records.append({"lag_months": lag, "correlation": round(corr, 4)})
    return pd.DataFrame(records)


def el_nino_years(df: pd.DataFrame) -> list[int]:
    """Return list of years where El Niño was the dominant phase."""
    counts = df.groupby([df["date"].dt.year, "phase"]).size().unstack(fill_value=0)
    return list(counts[counts.get("el_nino", 0) >= 6].index)


if __name__ == "__main__":
    df = load_all()
    print("=== Data shape ===")
    print(df.shape)
    print(df.head())

    print("\n=== Composite anomalies by ENSO phase ===")
    print(composite_by_phase(df))

    print("\n=== Lag correlation (SST → NDVI) ===")
    print(lag_correlation(df))

    print("\n=== El Niño years ===")
    print(el_nino_years(df))
