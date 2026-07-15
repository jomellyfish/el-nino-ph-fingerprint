"""
Download and process NOAA OISST v2.1 monthly SST for the Philippine region.

Bounding box: 4°N–22°N, 114°E–128°E (covers Philippine Sea, Sulu Sea, Celebes Sea)
Climatology baseline: 1991–2020
"""

import os
import requests
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

# Philippine bounding box
LAT_MIN, LAT_MAX = 4.0, 22.0
LON_MIN, LON_MAX = 114.0, 128.0

# OISST base URL (daily files, we'll average to monthly)
OISST_BASE = (
    "https://www.ncei.noaa.gov/data/"
    "sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/"
)

DATA_DIR = Path(__file__).parent / "cache" / "sst"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def build_monthly_url(year: int, month: int) -> str:
    """Return URL for the first day of a given month (used as monthly proxy)."""
    ym = f"{year}{month:02d}"
    fname = f"oisst-avhrr-v02r01.{year}{month:02d}01.nc"
    return f"{OISST_BASE}{ym}/{fname}"


def download_file(url: str, dest: Path) -> bool:
    """Download a file if not already cached. Returns True on success."""
    if dest.exists():
        return True
    try:
        resp = requests.get(url, timeout=60, stream=True)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        return True
    except requests.HTTPError:
        return False


def load_ph_sst(year: int, month: int) -> float | None:
    """
    Download OISST for a given month and return mean SST over PH bounding box.
    Returns None if data unavailable.
    """
    url = build_monthly_url(year, month)
    dest = DATA_DIR / f"sst_{year}{month:02d}.nc"

    if not download_file(url, dest):
        return None

    ds = xr.open_dataset(dest)
    sst = ds["sst"].sel(
        lat=slice(LAT_MIN, LAT_MAX),
        lon=slice(LON_MIN, LON_MAX),
    )
    mean_sst = float(sst.mean(skipna=True).values)
    ds.close()
    return mean_sst


def build_sst_timeseries(
    start_year: int = 1982,
    end_year: int = 2024,
) -> pd.DataFrame:
    """
    Build a monthly SST time series for the PH region.
    Computes anomaly relative to 1991-2020 climatology.
    """
    records = []
    total = (end_year - start_year + 1) * 12
    count = 0

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            count += 1
            print(f"\r  Fetching SST {year}-{month:02d}  [{count}/{total}]", end="")
            val = load_ph_sst(year, month)
            records.append({"date": pd.Timestamp(year, month, 1), "sst": val})

    print()
    df = pd.DataFrame(records).dropna()

    # Compute climatology (1991–2020)
    clim = (
        df[df["date"].dt.year.between(1991, 2020)]
        .groupby(df["date"].dt.month)["sst"]
        .mean()
        .rename("sst_clim")
    )
    df["sst_anom"] = df["sst"] - df["date"].dt.month.map(clim)

    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = build_sst_timeseries(start_year=2000, end_year=2024)
    out = Path(__file__).parent / "cache" / "sst_timeseries.csv"
    df.to_csv(out, index=False)
    print(f"Saved to {out}")
    print(df.tail(12))
