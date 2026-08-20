"""Rolls-Royce Engine Health Monitor - Streamlit dashboard.

Run with:
    streamlit run rr_demo/dashboard.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
import streamlit as st

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

# Streamlit runs this file as a script, so make the repository root importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rr_demo import plots  # noqa: E402
from rr_demo.branding import (  # noqa: E402
    LOGO_PATH,
    PRODUCT_NAME,
    PRODUCT_TAGLINE,
    RR_BLACK,
    RR_BLUE,
    RR_BORDER,
    RR_GREY,
    apply_matplotlib_theme,
)
from rr_demo.data import load_fleet  # noqa: E402
from rr_demo.health import fit_health_index  # noqa: E402
from rr_demo.prognostics import predict_engine  # noqa: E402

apply_matplotlib_theme()

st.set_page_config(
    page_title=PRODUCT_NAME,
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
    layout="wide",
)

st.markdown(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
      html, body, [class*="css"] {{ font-family: 'Inter', system-ui, sans-serif; }}
      .stApp {{ background-color: {RR_GREY}; color: {RR_BLACK}; }}
      .block-container {{ padding-top: 1.2rem; background-color: #FFFFFF; }}
      section[data-testid="stSidebar"] {{ background-color: #FFFFFF; border-right: 1px solid {RR_BORDER}; }}
      .rr-header {{
          background: #FFFFFF; padding: 0.2rem 0 0.6rem 0;
          display: flex; align-items: center; gap: 1rem;
      }}
      .rr-rule {{ border-bottom: 3px solid {RR_BLUE}; margin: 0 0 1.2rem 0; }}
      .rr-header h1 {{ color: {RR_BLUE}; font-size: 1.5rem; font-weight: 700; margin: 0; }}
      .rr-header p {{ color: {RR_BLACK}; font-size: 0.85rem; margin: 0.15rem 0 0 0; }}
      .rr-metric {{
          background: #FFFFFF; border: 1px solid {RR_BORDER}; border-left: 4px solid {RR_BLUE};
          border-radius: 4px; padding: 0.8rem 1rem;
      }}
      .rr-metric .label {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; color: #55555F; }}
      .rr-metric .value {{ font-size: 1.6rem; font-weight: 700; color: {RR_BLUE}; }}
      .rr-cta {{
          display: inline-block; border: 1.5px solid {RR_BLUE}; color: {RR_BLUE};
          border-radius: 999px; padding: 0.4rem 1.2rem; text-transform: uppercase;
          font-size: 0.75rem; letter-spacing: 0.08em; font-weight: 600; text-decoration: none;
      }}
      a, a:visited {{ color: {RR_BLUE}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

header_logo, header_text = st.columns([1, 14], vertical_alignment="center")
with header_logo:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=52)
with header_text:
    st.markdown(
        f"<div class='rr-header'><div><h1>{PRODUCT_NAME}</h1>"
        f"<p>{PRODUCT_TAGLINE}</p></div></div>",
        unsafe_allow_html=True,
    )
st.markdown("<div class='rr-rule'></div>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading C-MAPSS turbofan fleet data ...")
def _fleet(dataset: str, offline: bool):
    fleet = load_fleet(dataset, allow_download=not offline)
    return fleet, fit_health_index(fleet.frame)


@st.cache_data(show_spinner="Running ProgPy prognostics ...")
def _forecast(dataset: str, offline: bool, unit: int, fraction: float, samples: int):
    fleet, health_model = _fleet(dataset, offline)
    return predict_engine(
        fleet.engine(unit),
        health_model,
        inspection_fraction=fraction,
        n_samples=samples,
    )


with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=70)
    st.markdown("### Fleet controls")
    dataset = st.selectbox("C-MAPSS dataset", ["FD001", "FD002", "FD003", "FD004"])
    offline = st.checkbox("Offline mode (no download)", value=False)
    fleet, _ = _fleet(dataset, offline)
    unit = st.selectbox("Engine unit", fleet.units, index=0)
    fraction = st.slider("Life observed before inspection", 0.3, 0.95, 0.7, 0.05)
    samples = st.select_slider("Monte-Carlo samples", [30, 60, 100, 200], value=60)
    st.caption(f"Data source: {fleet.source}")

forecast = _forecast(dataset, offline, int(unit), float(fraction), int(samples))

columns = st.columns(4)
metrics = [
    ("Engine unit", f"{forecast.unit}"),
    ("Health index", f"{forecast.health_now:.2f}"),
    ("Predicted RUL", f"{forecast.rul_mean:.0f} cycles"),
    ("90% confidence", f"{forecast.rul_lower:.0f}-{forecast.rul_upper:.0f} cycles"),
]
for column, (label, value) in zip(columns, metrics):
    column.markdown(
        f"<div class='rr-metric'><div class='label'>{label}</div>"
        f"<div class='value'>{value}</div></div>",
        unsafe_allow_html=True,
    )

st.write("")
left, right = st.columns(2)
with left:
    st.pyplot(
        plots.degradation_figure(forecast, fleet.source), use_container_width=True
    )
with right:
    st.pyplot(plots.rul_distribution_figure(forecast), use_container_width=True)

st.markdown(
    f"Inspection performed at cycle **{forecast.inspection_cycle}**; the engine actually ran "
    f"for **{forecast.true_rul:.0f}** more cycles."
    if forecast.true_rul is not None
    else "Inspection performed at the latest available cycle."
)
st.markdown(
    "<a class='rr-cta' href='https://www.rolls-royce.com/products-and-services/civil-aerospace.aspx'>"
    "Civil aerospace services</a>",
    unsafe_allow_html=True,
)
st.caption(
    "Prognostics by NASA ProgPy (github.com/nasa/progpy), data: NASA PCoE C-MAPSS turbofan "
    "degradation simulation. Rolls-Royce branded demonstration."
)
