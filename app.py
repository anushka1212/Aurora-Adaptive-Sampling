"""Local Streamlit entry point for the five Aurora sampling views."""

from __future__ import annotations

import streamlit as st

from ui.core_views import (
    PROJECT_ROOT,
    load_grid,
    show_adaptive_explorer,
    show_overview,
    show_sampling_comparison,
)
from ui.analysis_views import show_error_analysis, show_experimental_results


st.set_page_config(page_title="Aurora Sampling", page_icon="🌌", layout="wide")
st.markdown("""<style>
@media (max-width: 900px) {
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 1rem; }
  [data-testid="stHorizontalBlock"] > [data-testid="column"] { min-width: min(100%, 520px); flex: 1 1 100%; }
}
</style>""", unsafe_allow_html=True)
st.sidebar.title("Aurora sampling")
st.sidebar.caption("Uniform vs handwritten Quadtree approximation")
show_development = st.sidebar.toggle(
    "Show development and validation data",
    value=False,
    key="show_development_data",
)
input_options = ("NOAA snapshot", "SYNTHETIC smoke fixture") if show_development else ("NOAA snapshot",)
if st.session_state.get("dataset_choice") not in input_options:
    st.session_state["dataset_choice"] = "NOAA snapshot"
dataset_name = st.sidebar.selectbox(
    "Input field",
    input_options,
    index=None,
    key="dataset_choice",
)
dataset_path = (
    PROJECT_ROOT / "data/synthetic/experiment_smoke_9x9.json"
    if dataset_name.startswith("SYNTHETIC")
    else PROJECT_ROOT / "data/raw/ovation_aurora_latest.json"
)
view = st.sidebar.radio(
    "View",
    (
        "Overview",
        "Sampling Comparison",
        "Adaptive Sampling Explorer",
        "Error Analysis",
        "Experimental Results",
    ),
)

try:
    grid = load_grid(str(dataset_path))
except Exception as error:
    st.error(f"Could not load the configured field: {error}")
    st.stop()

if view == "Overview":
    show_overview(grid)
elif view == "Sampling Comparison":
    show_sampling_comparison(grid)
elif view == "Adaptive Sampling Explorer":
    show_adaptive_explorer(grid)
elif view == "Error Analysis":
    show_error_analysis(include_development=show_development)
else:
    show_experimental_results(include_development=show_development)
