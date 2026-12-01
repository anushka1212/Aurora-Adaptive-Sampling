"""Phase 7a Streamlit views built on the project's tested numerical APIs."""

from __future__ import annotations

import html
import json
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

from src.data_loader import load_raw_field
from src.error_metrics import evaluate_common_reconstructions
from src.grid_processor import CanonicalGrid, process_grid
from src.interpolation import reconstruct_grid
from src.quadtree import (
    QuadtreeResult,
    build_tolerance_quadtree,
    reconstruct_quadtree_grid,
)
from src.representation_io import (
    compare_representation_sizes,
    save_canonical_grid,
    save_quadtree_result,
    save_uniform_selection,
)
from src.uniform_sampling import UniformSelection, select_uniform
from src.visualization import (
    NOAA_SOURCE,
    build_original_figure,
    build_quadtree_mesh_figure,
    build_quadtree_reconstruction_figure,
    build_uniform_reconstruction_figure,
    compose_comparison_maps,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOAA_PATH = PROJECT_ROOT / "data/raw/ovation_aurora_latest.json"
PLOTLY_CDN = "https://cdn.plot.ly/plotly-latest.min.js"


@st.cache_resource(show_spinner="Loading and validating the selected field…")
def load_grid(path: str = str(NOAA_PATH)) -> CanonicalGrid:
    """Load the immutable source field once per app process and input path."""
    source = Path(path)
    is_synthetic = "synthetic" in source.parts
    field = load_raw_field(source, source_url=None if is_synthetic else NOAA_SOURCE)
    return process_grid(field)


@st.cache_data(show_spinner=False, hash_funcs={CanonicalGrid: lambda grid: grid.source_sha256})
def build_uniform(grid: CanonicalGrid, stride_lat: int, stride_lon: int) -> UniformSelection:
    return select_uniform(grid, stride_lat=stride_lat, stride_lon=stride_lon)


@st.cache_data(show_spinner="Building and validating the adaptive representation…",
               hash_funcs={CanonicalGrid: lambda grid: grid.source_sha256})
def build_adaptive(grid: CanonicalGrid, tolerance: float, max_depth: int) -> QuadtreeResult:
    return build_tolerance_quadtree(grid, tolerance=tolerance, max_depth=max_depth)


@st.cache_data(show_spinner=False, hash_funcs={CanonicalGrid: lambda grid: grid.source_sha256})
def _uniform_strides_for_target(grid: CanonicalGrid, target_points: int) -> tuple[int, int]:
    """Choose the regular stride pair whose grid-slot count best matches a point target."""
    nlat, nlon = len(grid.latitudes), len(grid.longitudes)
    max_lat_stride = max(1, nlat - 1)  # Keep at least two latitude supports.
    max_lon_stride = max(1, nlon - 1)  # Keep at least two longitude supports, including periodic grids.

    def selected_count(length: int, stride: int, *, periodic: bool = False) -> int:
        if periodic:
            return (length + stride - 1) // stride
        return (length - 1 + stride - 1) // stride + 1

    best_key: tuple[int, bool, int, int] | None = None
    best_pair = (1, 1)
    for stride_lat in range(1, max_lat_stride + 1):
        lat_count = selected_count(nlat, stride_lat)
        for stride_lon in range(1, max_lon_stride + 1):
            slots = lat_count * selected_count(nlon, stride_lon, periodic=grid.longitude_periodic)
            key = (abs(slots - target_points), slots > target_points,
                   abs(stride_lat - stride_lon), stride_lat + stride_lon)
            if best_key is None or key < best_key:
                best_key, best_pair = key, (stride_lat, stride_lon)
    return best_pair


def _plotly_component(figure: dict[str, Any], *, key: str, height: int = 620) -> None:
    """Render the project's Plotly JSON figure without adding a Python Plotly dependency."""
    figure_json = json.dumps(figure, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    div_id = f"plot-{html.escape(key, quote=True)}"
    markup = f"""<!doctype html><html><head><meta charset="utf-8">
      <script src="{PLOTLY_CDN}"></script></head>
      <body style="margin:0"><div id="{div_id}" style="width:100%;height:100%;min-height:{height}px"></div>
      <script>const figure={figure_json};Plotly.newPlot('{div_id}',figure.data,figure.layout,
      {{responsive:true,displaylogo:false}});</script></body></html>"""
    st.iframe(markup, height=height + 8, tab_index=0, alt=f"Interactive chart: {key}")


def _source_label(grid: CanonicalGrid) -> str:
    if grid.data_origin.lower().startswith("synthetic"):
        return "SYNTHETIC development fixture"
    return grid.source_url or grid.source_path


def _title(grid: CanonicalGrid) -> str:
    return (f"{grid.variable_name}; forecast valid {grid.selected_timestamp}; "
            f"{_source_label(grid)}; {grid.units or 'units undocumented'}")


def _set_heatmap_scale(figure: dict[str, Any], low: float, high: float) -> dict[str, Any]:
    for trace in figure.get("data", []):
        if trace.get("type") == "heatmap":
            trace["zmin"] = low
            trace["zmax"] = high
    return figure


def _figure_height(grid: CanonicalGrid) -> int:
    # Avoid a square, needlessly tall full-world map while retaining every value.
    return 560 if len(grid.longitudes) > len(grid.latitudes) else 650


def show_overview(grid: CanonicalGrid) -> None:
    st.title("Aurora sampling: uniform and adaptive representations")
    st.markdown("**Research question:** Can adaptive spatial sampling preserve important auroral features more efficiently than uniform sampling while controlling reconstruction error and storage requirements?")
    st.write("This interface compares two representations of one supplied field. Uniform selection retains regular grid-index samples; the handwritten Quadtree refines regions where bilinear patches have large measured residuals.")
    if grid.data_origin.lower().startswith("synthetic"):
        st.warning("SYNTHETIC development data — this is not a NOAA observation or NOAA result.")
    else:
        st.info("Errors shown in this app are reconstruction differences from this supplied snapshot. They are not forecast accuracy against observed aurora.")

    st.subheader("Input and inspection")
    rows = len(grid.latitudes)
    columns = len(grid.longitudes)
    valid = sum(sum(row) for row in grid.valid_mask)
    metadata = {
        "Origin": grid.data_origin,
        "Source": grid.source_url or grid.source_path,
        "SHA-256": grid.source_sha256,
        "Forecast valid": grid.selected_timestamp,
        "Observation time": grid.observation_time,
        "Grid shape (latitude × longitude)": f"{rows} × {columns}",
        "Unique valid grid locations": f"{valid:,}",
        "Missing grid values": f"{rows * columns - valid:,}",
        "Longitude convention": grid.longitude_convention,
        "Periodic longitude": "Yes" if grid.longitude_periodic else "No",
        "Variable and units": f"{grid.variable_name}; {grid.units or 'units undocumented'}",
    }
    left, right = st.columns(2)
    for index, (label, value) in enumerate(metadata.items()):
        (left if index % 2 == 0 else right).markdown(f"**{label}:** {value}")
    if grid.units is None:
        st.caption("Source units are undocumented; values and error targets remain in the source's numeric scale.")
    st.caption("Unprojected longitude/latitude coordinates distort distance and area. Source pole-row conventions are preserved.")
    if -90.0 in grid.latitudes and 90.0 in grid.latitudes:
        south = grid.values[grid.latitudes.index(-90.0)]
        if len({value for value in south if value is not None}) > 1:
            st.caption("The source South Pole row retains longitude-indexed values that vary by longitude.")
    st.caption("Longitude is normalized to [−180°, 180°). All source grid values are shown without sampling or smoothing.")
    st.subheader("Original field")
    _plotly_component(build_original_figure(grid), key=f"overview-{grid.source_sha256}",
                      height=_figure_height(grid))


def _comparison_payload(grid: CanonicalGrid, stride_lat: int, stride_lon: int,
                        tolerance: float, max_depth: int) -> dict[str, Any]:
    uniform = build_uniform(grid, stride_lat, stride_lon)
    adaptive = build_adaptive(grid, tolerance, max_depth)
    uniform_reconstruction = reconstruct_grid(
        uniform, longitude_coordinates=grid.longitudes, latitude_coordinates=grid.latitudes
    )
    adaptive_reconstruction = reconstruct_quadtree_grid(
        adaptive, longitude_coordinates=grid.longitudes, latitude_coordinates=grid.latitudes
    )
    evaluation = evaluate_common_reconstructions(
        grid, uniform_reconstruction, adaptive_reconstruction,
        uniform_retained_sample_count=uniform.retained_sample_count,
        adaptive_tree=adaptive, target_error=tolerance,
    )
    with tempfile.TemporaryDirectory(prefix="aurora-ui-size-") as temporary:
        root = Path(temporary)
        canonical_path = save_canonical_grid(root / "canonical.aurora", grid)
        uniform_path = save_uniform_selection(root / "uniform.aurora", uniform)
        adaptive_path = save_quadtree_result(root / "adaptive.aurora", adaptive)
        uniform_size = compare_representation_sizes(canonical_path, uniform_path)
        adaptive_size = compare_representation_sizes(canonical_path, adaptive_path)
    original_figure = build_original_figure(grid)
    low = min(float(v) for row in grid.values for v in row if v is not None)
    high = max(float(v) for row in grid.values for v in row if v is not None)
    original_figure = _set_heatmap_scale(original_figure, low, high)
    uniform_figure = _set_heatmap_scale(
        build_uniform_reconstruction_figure(uniform, uniform_reconstruction), low, high
    )
    adaptive_figure = _set_heatmap_scale(
        build_quadtree_reconstruction_figure(adaptive, adaptive_reconstruction), low, high
    )
    return {
        "uniform": uniform, "adaptive": adaptive,
        "uniform_reconstruction": uniform_reconstruction,
        "adaptive_reconstruction": adaptive_reconstruction,
        "evaluation": evaluation, "uniform_size": uniform_size,
        "adaptive_size": adaptive_size,
        "figures": (original_figure, uniform_figure, adaptive_figure),
        "value_range": (low, high),
    }


@st.cache_data(show_spinner="Building reconstructions and evaluating the common grid…",
               hash_funcs={CanonicalGrid: lambda grid: grid.source_sha256})
def cached_comparison(grid: CanonicalGrid, stride_lat: int, stride_lon: int,
                      tolerance: float, max_depth: int) -> dict[str, Any]:
    return _comparison_payload(grid, stride_lat, stride_lon, tolerance, max_depth)


def _metric_panel(report: Any, representation_size: Any, *, title: str,
                  leaf_count: int | None = None) -> None:
    st.markdown(f"#### {title}")
    columns = st.columns(3)
    columns[0].metric("MAE", "—" if report.mae is None else f"{report.mae:.5g}")
    columns[1].metric("MaxError", "—" if report.max_error is None else f"{report.max_error:.5g}")
    columns[2].metric("RMSE", "—" if report.rmse is None else f"{report.rmse:.5g}")
    details = [
        f"Retained distinct samples: **{report.retained_sample_count:,}** / {report.original_unique_valid_count:,}",
        f"Sample reduction: **{report.sample_reduction_percent:.2f}%**" if report.sample_reduction_percent is not None else "Sample reduction: unavailable",
        f"Coverage: **{report.prediction_count:,}/{report.evaluation_count:,} ({100 * report.coverage:.2f}%)**",
        f"Complete representation: **{representation_size.file_bytes:,} bytes**; canonical: {representation_size.canonical_original_bytes:,} bytes; canonical/method ratio: {representation_size.compression_ratio:.4g}",
        f"Metric status: **{report.metric_status}**",
    ]
    if leaf_count is not None:
        details.append(f"Adaptive leaves: **{leaf_count:,}** (distinct samples are counted separately)")
    if report.achieved_target is not None:
        details.append(f"MaxError target {report.target_error:g} ({report.target_margin:g} numerical margin): **{'met' if report.achieved_target else 'not met'}**")
    st.markdown("\n\n".join(details))


def show_sampling_comparison(grid: CanonicalGrid) -> None:
    st.title("Sampling comparison")
    st.caption(_title(grid))
    controls = st.columns(4)
    stride_lat = controls[0].number_input("Uniform latitude stride", 1, len(grid.latitudes), 30, 1, key="compare_stride_lat")
    stride_lon = controls[1].number_input("Uniform longitude stride", 1, len(grid.longitudes), 30, 1, key="compare_stride_lon")
    tolerance = controls[2].number_input("Adaptive max-error tolerance", 0.0, 19.0, 5.0, 0.5, key="compare_tolerance")
    max_depth = controls[3].slider("Adaptive maximum depth", 0, 12, 8, key="compare_depth")
    payload = cached_comparison(grid, int(stride_lat), int(stride_lon), float(tolerance), int(max_depth))
    view = st.radio("Layout", ("Side by side", "Stacked panels", "Individual view"), horizontal=True, key="compare_layout")
    labels = ("Original", "Uniform", "Adaptive")
    figures = payload["figures"]
    if view == "Side by side":
        comparison = compose_comparison_maps(list(figures), list(labels), value_range=payload["value_range"],
                                             colorbar_title=grid.units or "Source values (units undocumented)")
        _plotly_component(comparison, key=f"comparison-shared-{grid.source_sha256}-{stride_lat}-{stride_lon}-{tolerance}-{max_depth}", height=520)
    elif view == "Stacked panels":
        for index, (label, figure) in enumerate(zip(labels, figures)):
            st.markdown(f"#### {label}")
            _plotly_component(figure, key=f"comparison-stack-{index}-{grid.source_sha256}-{stride_lat}-{stride_lon}-{tolerance}-{max_depth}", height=590)
    else:
        label = st.selectbox("Field", labels, key="comparison_individual")
        _plotly_component(figures[labels.index(label)], key=f"comparison-single-{label}-{grid.source_sha256}", height=640)
    st.caption(f"All panels use the same original-value scale, {payload['value_range'][0]:g} to {payload['value_range'][1]:g} ({grid.units or 'units undocumented'}), and the same geographic domain. Unsupported predictions appear blank.")
    st.caption("Longitude is normalized to [−180°, 180°). This unprojected longitude/latitude view distorts distance and area.")
    st.info("Reconstruction differences measure fidelity to this supplied field, not observed NOAA forecast accuracy. Quadtree construction examines the supplied field offline; retained samples do not represent fewer sensor measurements.")
    evaluation = payload["evaluation"]
    left, right = st.columns(2)
    with left:
        _metric_panel(evaluation.uniform, payload["uniform_size"], title="Uniform")
        st.caption(f"Index stride: ({stride_lat}, {stride_lon}); appended domain boundaries are retained when required.")
    with right:
        _metric_panel(evaluation.adaptive, payload["adaptive_size"], title="Adaptive Quadtree", leaf_count=payload["adaptive"].leaf_count)
        st.caption(f"Requested tolerance: {tolerance:g}; measured leaf maximum residual: {payload['adaptive'].final_error}; stop status: {'tolerance met' if payload['adaptive'].target_met else 'target unmet or support limited'}.")


def show_adaptive_explorer(grid: CanonicalGrid) -> None:
    st.title("Adaptive sampling explorer")
    st.caption(_title(grid))
    valid_locations = sum(sum(row) for row in grid.valid_mask)
    default_uniform = select_uniform(grid, stride_lat=30, stride_lon=30).retained_sample_count
    controls = st.columns(3)
    tolerance = controls[0].slider("Maximum measured residual target", 0.0, 19.0, 5.0, 0.5, key="explorer_tolerance")
    max_depth = controls[1].slider("Maximum subdivision depth", 0, 12, 8, key="explorer_depth")
    target_points = controls[2].number_input(
        "Uniform target sample points", min_value=min(4, valid_locations),
        max_value=valid_locations, value=min(default_uniform, valid_locations),
        step=max(1, valid_locations // 500), key="explorer_uniform_target_points",
    )
    stride_lat, stride_lon = _uniform_strides_for_target(grid, int(target_points))
    color_by = st.radio("Leaf color", ("Representative patch value", "Subdivision depth"), horizontal=True)
    payload = cached_comparison(
        grid, int(stride_lat), int(stride_lon), float(tolerance), int(max_depth)
    )
    tree = payload["adaptive"]
    reconstruction = payload["adaptive_reconstruction"]
    show_comparison = st.toggle("Show Uniform vs Adaptive reconstruction", value=True)
    mesh_figure = build_quadtree_mesh_figure(
        tree, color_by="depth" if color_by == "Subdivision depth" else "patch_value"
    )
    if tree.leaf_count > 20_000:
        st.warning(f"The requested mesh has {tree.leaf_count:,} leaves, which may be slow to render. Reduce maximum depth to explore a smaller mesh; the requested result is not downsampled.")
    _plotly_component(mesh_figure, key=f"explorer-mesh-{grid.source_sha256}-{tolerance}-{max_depth}-{color_by}", height=600)
    st.caption("Each flat leaf color summarizes its bilinear patch; the reconstruction comparison is shown separately. Longitude is normalized to [−180°, 180°). Unprojected coordinates distort distance and area.")
    if show_comparison:
        uniform, adaptive = payload["figures"][1:]
        comparison = compose_comparison_maps(
            [uniform, adaptive], ["Uniform", "Adaptive"],
            value_range=payload["value_range"],
            colorbar_title=grid.units or "Source values (units undocumented)",
        )
        _plotly_component(
            comparison,
            key=f"explorer-field-compare-{grid.source_sha256}-{stride_lat}-{stride_lon}-{tolerance}-{max_depth}",
            height=560,
        )
        st.caption(
            f"Uniform target: {int(target_points):,} points; nearest regular-grid strides are "
            f"({stride_lat}, {stride_lon}) and retain {payload['uniform'].retained_sample_count:,} points. "
            f"Adaptive uses tolerance {tolerance:g} "
            f"and maximum depth {max_depth}. Both panels share the same original-value scale and geographic domain."
        )
        left, right = st.columns(2)
        with left:
            _metric_panel(payload["evaluation"].uniform, payload["uniform_size"], title="Uniform")
        with right:
            _metric_panel(
                payload["evaluation"].adaptive, payload["adaptive_size"],
                title="Adaptive Quadtree", leaf_count=tree.leaf_count,
            )
        st.caption("Reconstruction differences measure fidelity to this supplied field, not forecast accuracy. Quadtree construction examines the field offline; retained locations do not represent fewer sensor measurements.")
    columns = st.columns(4)
    columns[0].metric("Distinct retained samples", f"{tree.retained_sample_count:,}")
    columns[1].metric("Leaves", f"{tree.leaf_count:,}")
    columns[2].metric("Maximum depth reached", str(tree.maximum_depth_reached))
    columns[3].metric("Maximum measured residual", "unsupported" if tree.final_error is None else f"{tree.final_error:.5g}")
    st.write(f"**Target status:** {'met' if tree.target_met else 'not met'} (requested {tolerance:g} {grid.units or 'source units undocumented'}).")
    if not tree.target_met:
        reasons = sorted({leaf.termination_reason for leaf in tree.leaves if not leaf.tolerance_met})
        st.warning(f"Some leaves remain above target or unsupported. Termination reasons: {', '.join(reasons) or 'unscored support'}.")
    unsupported = sum(not value for row in reconstruction.supported_mask for value in row)
    st.write(f"Reconstruction coverage: {sum(sum(row) for row in reconstruction.supported_mask):,}/{len(grid.latitudes) * len(grid.longitudes):,} grid locations supported; {unsupported:,} unsupported.")
    st.info("Adaptive construction checks original non-corner locations offline. The tree approximates this single known snapshot; it does not claim fewer acquired measurements or forecast skill. Each flat mesh color summarizes a bilinear patch; the optional shared-scale comparison shows the Uniform and Adaptive reconstructions. Coarse/fine leaf boundaries may be discontinuous.")


def show_pending_view(name: str) -> None:
    st.title(name)
    st.info("This view is reserved for Phase 7b and has not been implemented.")
