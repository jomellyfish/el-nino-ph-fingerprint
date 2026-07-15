"""
Fetch and parse the NOAA Oceanic Niño Index (ONI).
Returns a monthly DataFrame with ENSO phase classification.
"""

import io
import requests
import pandas as pd

ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"

SEASON_TO_MONTH = {
    "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4,
    "AMJ": 5, "MJJ": 6, "JJA": 7, "JAS": 8,
    "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
}


def fetch_oni() -> pd.DataFrame:
    """
    Download and parse the ONI index.

    Returns
    -------
    pd.DataFrame
        Columns: date (monthly, first of month), oni (anomaly), phase
        phase is one of: 'el_nino', 'la_nina', 'neutral'
    """
    resp = requests.get(ONI_URL, timeout=30)
    resp.raise_for_status()

    df = pd.read_csv(
        io.StringIO(resp.text),
        sep=r"\s+",
        header=0,
    )

    # Normalize column names — file has: SEAS YR ANOM or similar
    df.columns = [c.strip().upper() for c in df.columns]

    # Map season label to month number
    df["month"] = df["SEAS"].map(SEASON_TO_MONTH)
    df = df.dropna(subset=["month"])
    df["month"] = df["month"].astype(int)

    df["date"] = pd.to_datetime(
        df["YR"].astype(str) + "-" + df["month"].astype(str) + "-01"
    )

    df = df.rename(columns={"ANOM": "oni"})[["date", "oni"]].sort_values("date")
    df = df.reset_index(drop=True)

    # Classify phase (standard ±0.5°C threshold)
    df["phase"] = "neutral"
    df.loc[df["oni"] >= 0.5, "phase"] = "el_nino"
    df.loc[df["oni"] <= -0.5, "phase"] = "la_nina"

    return df


if __name__ == "__main__":
    df = fetch_oni()
    print(df.tail(24))
    print("\nPhase counts:")
    print(df["phase"].value_counts())
