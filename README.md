# El Niño Fingerprint on Philippine Land and Sea

A research tool that tracks how El Niño manifests simultaneously in sea surface temperatures and vegetation health across the Philippines.

## What it does

- Fetches the NOAA Oceanic Niño Index (ONI) to classify each month as El Niño / La Niña / neutral
- Downloads NOAA OISST sea surface temperatures for Philippine waters (Philippine Sea, Sulu Sea, Celebes Sea)
- Extracts MODIS NDVI (vegetation index) anomalies via Google Earth Engine
- Computes composite anomalies by ENSO phase
- Measures lag correlation — does SST warming precede vegetation stress, and by how many months?

## Data sources

| Source | Dataset | Access |
|--------|---------|--------|
| NOAA CPC | Oceanic Niño Index | Direct URL, no auth |
| NOAA NCEI | OISST v2.1 | Direct download, no auth |
| NASA/Google | MODIS MOD13A3 via GEE | Free GEE account required |

## Setup

```bash
pip install -r requirements.txt
```

For GEE access:
1. Sign up at https://earthengine.google.com/signup
2. Create a GCP project and enable the Earth Engine API
3. Run `earthengine authenticate` in your terminal

## Usage

**Step 1 — Fetch SST data** (downloads ~500 NetCDF files, ~800MB):
```bash
python data/sst.py
```

**Step 2 — Fetch NDVI data** (requires GEE account):
```bash
python data/ndvi.py your-gcp-project-id
```

**Step 3 — Launch dashboard:**
```bash
streamlit run viz/dashboard.py
```

**Or explore in the notebook:**
```bash
jupyter notebook notebooks/explore.ipynb
```

## Project structure

```
el-nino-ph-fingerprint/
├── data/
│   ├── oni.py          # Fetch ONI index from NOAA
│   ├── sst.py          # Download OISST for PH region
│   └── ndvi.py         # Extract MODIS NDVI via GEE
├── analysis/
│   └── anomalies.py    # Composite and lag correlation analysis
├── viz/
│   └── dashboard.py    # Streamlit interactive dashboard
└── notebooks/
    └── explore.ipynb   # Full walkthrough notebook
```

## Research questions

- Do Philippine SST anomalies during El Niño years significantly precede vegetation stress?
- Which ENSO phase produces the strongest NDVI signal — and is the La Niña recovery symmetric?
- What is the optimal lag between SST anomaly onset and NDVI anomaly peak?
