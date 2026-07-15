"""
Extract monthly MODIS NDVI anomalies for the Philippines using Google Earth Engine.

Extracts data for 4 regions: national average + Luzon, Visayas, Mindanao.

Requires:
  - earthengine-api installed: pip install earthengine-api
  - Authenticated: run `earthengine authenticate` or ee.Authenticate()
  - A GCP project with Earth Engine API enabled

Dataset: MODIS/061/MOD13A3 (monthly, 1km)
Climatology baseline: 2001–2020
"""

import ee
import pandas as pd
from pathlib import Path

MODIS_COLLECTION = "MODIS/061/MOD13A3"
NDVI_BAND = "NDVI"
NDVI_SCALE_FACTOR = 0.0001

# Region bounding boxes [lon_min, lat_min, lon_max, lat_max]
REGIONS = {
    "national": [114.0, 4.0,  128.0, 22.0],
    "luzon":    [116.0, 12.0, 122.0, 22.0],
    "visayas":  [120.0, 9.0,  126.0, 12.0],
    "mindanao": [120.0, 5.0,  127.0, 9.0],
}


def init_gee(project: str):
    """Initialize Earth Engine with your GCP project."""
    try:
        ee.Initialize(project=project)
    except ee.EEException:
        ee.Authenticate()
        ee.Initialize(project=project)


def get_region(name: str) -> ee.Geometry:
    """Return an EE geometry for a named region (call after ee.Initialize)."""
    coords = REGIONS[name]
    return ee.Geometry.Rectangle(coords)


def get_monthly_ndvi_regions(year: int, month: int) -> dict:
    """
    Return mean NDVI for all regions for a given month.
    Makes one GEE call per region, returns dict {region: value}.
    """
    start = f"{year}-{month:02d}-01"
    end_month = month + 1 if month < 12 else 1
    end_year = year if month < 12 else year + 1
    end = f"{end_year}-{end_month:02d}-01"

    results = {}
    for region_name in REGIONS:
        geom = get_region(region_name)
        col = (
            ee.ImageCollection(MODIS_COLLECTION)
            .filterDate(start, end)
            .filterBounds(geom)
            .select(NDVI_BAND)
        )
        image = col.mean()
        stats = image.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=geom,
            scale=1000,
            maxPixels=1e9,
        )
        val = stats.get(NDVI_BAND).getInfo()
        results[region_name] = float(val) * NDVI_SCALE_FACTOR if val is not None else None

    return results


def build_ndvi_timeseries(
    project: str,
    start_year: int = 2001,
    end_year: int = 2024,
) -> pd.DataFrame:
    """
    Build monthly NDVI time series for all regions.
    Computes anomaly relative to 2001-2020 climatology per region.
    """
    init_gee(project)

    records = []
    total = (end_year - start_year + 1) * 12
    count = 0

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            count += 1
            print(f"\r  Fetching NDVI {year}-{month:02d}  [{count}/{total}]", end="")
            vals = get_monthly_ndvi_regions(year, month)
            row = {"date": pd.Timestamp(year, month, 1)}
            row.update({f"ndvi_{k}": v for k, v in vals.items()})
            records.append(row)

    print()
    df = pd.DataFrame(records)

    # Compute anomaly per region
    for region in REGIONS:
        col = f"ndvi_{region}"
        df[col] = pd.to_numeric(df[col], errors="coerce")
        clim = (
            df[df["date"].dt.year.between(2001, 2020)]
            .groupby(df["date"].dt.month)[col]
            .mean()
        )
        df[f"ndvi_{region}_anom"] = df[col] - df["date"].dt.month.map(clim)

    # Keep backwards-compatible columns
    df = df.rename(columns={
        "ndvi_national": "ndvi",
        "ndvi_national_anom": "ndvi_anom",
    })

    return df.reset_index(drop=True)


if __name__ == "__main__":
    import sys

    project = sys.argv[1] if len(sys.argv) > 1 else input("Enter your GCP project ID: ")
    df = build_ndvi_timeseries(project=project, start_year=2001, end_year=2024)

    out = Path(__file__).parent / "cache" / "ndvi_timeseries.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved to {out}")
    print(df.tail(6).to_string())
