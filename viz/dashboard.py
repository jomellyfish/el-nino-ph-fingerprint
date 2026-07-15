"""
Streamlit dashboard: El Niño Fingerprint on Philippine Land and Sea

Run with:
    streamlit run viz/dashboard.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.oni import fetch_oni
from analysis.anomalies import composite_by_phase, lag_correlation

CACHE = Path(__file__).parent.parent / "data" / "cache"

PHASE_COLORS = {
    "el_nino": "#d62728",
    "la_nina": "#1f77b4",
    "neutral": "#7f7f7f",
}


# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def load_oni():
    return fetch_oni()


@st.cache_data
def load_merged():
    sst_path = CACHE / "sst_timeseries.csv"
    ndvi_path = CACHE / "ndvi_timeseries.csv"

    if not sst_path.exists() or not ndvi_path.exists():
        return None

    oni = load_oni()[["date", "oni", "phase"]]
    sst = pd.read_csv(sst_path, parse_dates=["date"])[["date", "sst", "sst_anom"]]
    ndvi = pd.read_csv(ndvi_path, parse_dates=["date"])

    df = oni.merge(sst, on="date", how="inner").merge(ndvi, on="date", how="inner")
    return df.sort_values("date").reset_index(drop=True)


# ── UI ────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="El Niño PH Fingerprint",
    page_icon="🌏",
    layout="wide",
)

st.title("El Niño Fingerprint on Philippine Land and Sea")
st.caption(
    "SST and vegetation anomalies over the Philippines, indexed to ENSO phase. "
    "Data: NOAA OISST v2.1 · MODIS MOD13A3 · NOAA ONI"
)

# ── ONI Time Series (always available) ───────────────────────────────────────

st.subheader("Oceanic Niño Index (ONI)")

oni_df = load_oni()

fig_oni = go.Figure()
fig_oni.add_trace(
    go.Scatter(
        x=oni_df["date"],
        y=oni_df["oni"],
        mode="lines",
        line=dict(color="#444", width=1),
        name="ONI",
    )
)

# Shade El Niño / La Niña using fill_between traces (much faster than vrect loop)
for phase, color in [("el_nino", PHASE_COLORS["el_nino"]), ("la_nina", PHASE_COLORS["la_nina"])]:
    mask = oni_df["phase"] == phase
    y_fill = oni_df["oni"].where(mask, 0)
    fig_oni.add_trace(go.Scatter(
        x=oni_df["date"], y=y_fill,
        fill="tozeroy", fillcolor=color,
        line=dict(width=0), opacity=0.3,
        showlegend=False, hoverinfo="skip",
    ))

fig_oni.add_hline(y=0.5, line_dash="dot", line_color=PHASE_COLORS["el_nino"], opacity=0.5)
fig_oni.add_hline(y=-0.5, line_dash="dot", line_color=PHASE_COLORS["la_nina"], opacity=0.5)
fig_oni.update_layout(
    height=250,
    margin=dict(t=10, b=10),
    yaxis_title="°C anomaly",
    xaxis_title="",
    showlegend=False,
)
st.plotly_chart(fig_oni, use_container_width=True)

# ── Main analysis (requires SST + NDVI data) ─────────────────────────────────

df = load_merged()

if df is None:
    st.info(
        "SST and NDVI data not yet generated. "
        "Run `python data/sst.py` and `python data/ndvi.py` first, "
        "then refresh this page."
    )
    st.stop()

# ── Date range filter ────────────────────────────────────────────────────────

col1, col2 = st.columns(2)
with col1:
    year_min = int(df["date"].dt.year.min())
    year_max = int(df["date"].dt.year.max())
    year_range = st.slider("Year range", year_min, year_max, (year_min, year_max))

with col2:
    phases = st.multiselect(
        "ENSO phases to show",
        ["el_nino", "la_nina", "neutral"],
        default=["el_nino", "la_nina", "neutral"],
    )

mask = (
    df["date"].dt.year.between(*year_range) &
    df["phase"].isin(phases)
)
filtered = df[mask]

# ── SST and national NDVI anomaly time series ────────────────────────────────

st.subheader("SST and NDVI Anomalies Over Time (National)")

fig = make_subplots(
    rows=2, cols=1,
    shared_xaxes=True,
    subplot_titles=("Sea Surface Temperature Anomaly (°C)", "NDVI Anomaly (National)"),
    vertical_spacing=0.08,
)

for phase, color in PHASE_COLORS.items():
    sub = filtered[filtered["phase"] == phase]
    fig.add_trace(
        go.Scatter(
            x=sub["date"], y=sub["sst_anom"],
            mode="markers+lines",
            marker=dict(color=color, size=3),
            line=dict(color=color, width=1),
            name=phase.replace("_", " ").title(),
            legendgroup=phase,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["date"], y=sub["ndvi_anom"],
            mode="markers+lines",
            marker=dict(color=color, size=3),
            line=dict(color=color, width=1),
            name=phase.replace("_", " ").title(),
            legendgroup=phase,
            showlegend=False,
        ),
        row=2, col=1,
    )

fig.update_layout(height=500, margin=dict(t=30, b=10))
st.plotly_chart(fig, use_container_width=True)

# ── Regional NDVI breakdown ───────────────────────────────────────────────────

REGION_COLS = {
    "luzon":    ("ndvi_luzon_anom",    "#2ca02c"),
    "visayas":  ("ndvi_visayas_anom",  "#ff7f0e"),
    "mindanao": ("ndvi_mindanao_anom", "#9467bd"),
}

has_regional = all(col in filtered.columns for _, (col, _) in REGION_COLS.items())

if has_regional:
    st.subheader("Regional NDVI Anomaly: Luzon vs Visayas vs Mindanao")
    st.caption("Key question: does El Niño affect Mindanao more than Luzon?")

    fig_reg = go.Figure()
    for region, (col, color) in REGION_COLS.items():
        fig_reg.add_trace(go.Scatter(
            x=filtered["date"],
            y=filtered[col],
            mode="lines",
            name=region.title(),
            line=dict(color=color, width=1.5),
        ))
    fig_reg.add_hline(y=0, line_color="#999", line_width=0.5)
    fig_reg.update_layout(
        height=350,
        margin=dict(t=10, b=10),
        yaxis_title="NDVI anomaly",
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig_reg, use_container_width=True)

    # Regional composites by ENSO phase
    st.subheader("Regional NDVI Anomaly by ENSO Phase")
    st.caption("Negative = browner/drier than normal. El Niño should hit Mindanao hardest.")

    region_comp = filtered.groupby("phase")[
        [col for _, (col, _) in REGION_COLS.items()]
    ].mean().round(4)
    region_comp.columns = ["Luzon", "Visayas", "Mindanao"]

    fig_rcomp = go.Figure()
    colors = ["#2ca02c", "#ff7f0e", "#9467bd"]
    for i, region in enumerate(["Luzon", "Visayas", "Mindanao"]):
        fig_rcomp.add_trace(go.Bar(
            name=region,
            x=region_comp.index,
            y=region_comp[region],
            marker_color=colors[i],
        ))
    fig_rcomp.update_layout(
        barmode="group",
        height=350,
        margin=dict(t=10, b=10),
        yaxis_title="Mean NDVI anomaly",
        xaxis_title="ENSO Phase",
    )
    st.plotly_chart(fig_rcomp, use_container_width=True)

    # Regional lag correlations
    st.subheader("Lag Correlation by Region: SST Anomaly → NDVI Anomaly")
    st.caption("Which region responds fastest to SST changes?")

    fig_rlag = go.Figure()
    for region, (col, color) in REGION_COLS.items():
        lags, corrs = [], []
        for lag in range(0, 13):
            sst_lead = filtered["sst_anom"].iloc[:len(filtered) - lag].values
            ndvi_lag = filtered[col].iloc[lag:].values
            valid = ~(pd.isna(sst_lead) | pd.isna(ndvi_lag))
            if valid.sum() > 10:
                corrs.append(float(np.corrcoef(sst_lead[valid], ndvi_lag[valid])[0, 1]))
            else:
                corrs.append(None)
            lags.append(lag)
        fig_rlag.add_trace(go.Scatter(
            x=lags, y=corrs,
            mode="lines+markers",
            name=region.title(),
            line=dict(color=color),
        ))
    fig_rlag.add_hline(y=0, line_color="#999", line_width=0.5)
    fig_rlag.update_layout(
        height=350,
        margin=dict(t=10, b=10),
        xaxis_title="Lag (months) — SST leads NDVI",
        yaxis_title="Pearson r",
        xaxis=dict(tickmode="linear", dtick=1),
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig_rlag, use_container_width=True)

else:
    st.info("Regional NDVI data not yet available. Re-run `python data/ndvi.py` to generate it.")

# ── Composite anomalies (national) ───────────────────────────────────────────

st.subheader("National Mean Anomalies by ENSO Phase")

comp = composite_by_phase(filtered)

col_a, col_b = st.columns(2)
with col_a:
    fig_comp_sst = go.Figure(
        go.Bar(
            x=comp.index,
            y=comp["sst_anom"],
            marker_color=[PHASE_COLORS.get(p, "#999") for p in comp.index],
        )
    )
    fig_comp_sst.update_layout(
        title="Mean SST Anomaly (°C)",
        height=300,
        margin=dict(t=40, b=10),
        yaxis_title="°C",
    )
    st.plotly_chart(fig_comp_sst, use_container_width=True)

with col_b:
    fig_comp_ndvi = go.Figure(
        go.Bar(
            x=comp.index,
            y=comp["ndvi_anom"],
            marker_color=[PHASE_COLORS.get(p, "#999") for p in comp.index],
        )
    )
    fig_comp_ndvi.update_layout(
        title="Mean NDVI Anomaly (National)",
        height=300,
        margin=dict(t=40, b=10),
        yaxis_title="NDVI units",
    )
    st.plotly_chart(fig_comp_ndvi, use_container_width=True)

# ── Lag correlation (national) ────────────────────────────────────────────────

st.subheader("Lag Correlation: Does SST Anomaly Lead NDVI Anomaly?")
st.caption("Positive lag = SST anomaly precedes NDVI anomaly by N months")

lag_df = lag_correlation(filtered, max_lag=12)

fig_lag = go.Figure(
    go.Bar(
        x=lag_df["lag_months"],
        y=lag_df["correlation"],
        marker_color=[
            "#d62728" if v > 0 else "#1f77b4" for v in lag_df["correlation"]
        ],
    )
)
fig_lag.update_layout(
    height=300,
    margin=dict(t=10, b=10),
    xaxis_title="Lag (months)",
    yaxis_title="Pearson r",
    xaxis=dict(tickmode="linear", dtick=1),
)
st.plotly_chart(fig_lag, use_container_width=True)

# ── Raw data table ────────────────────────────────────────────────────────────

with st.expander("Raw data"):
    st.dataframe(filtered.reset_index(drop=True), use_container_width=True)
