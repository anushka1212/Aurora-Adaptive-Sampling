"""Plotly.js original-field heatmap and HTML export command.

The figure is represented as the documented Plotly JSON schema and rendered by
Plotly.js from its official CDN; no data are sampled or smoothed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .data_loader import load_raw_field
from .grid_processor import CanonicalGrid, process_grid
from .interpolation import bilinear_interpolate_cell


PLOTLY_JS_CDN = "https://cdn.plot.ly/plotly-latest.min.js"
NOAA_SOURCE = "https://services.swpc.noaa.gov/json/ovation_aurora_latest.json"


def apply_map_layout(layout: dict[str, Any], *, x_range: list[float], y_range: list[float],
                     title: str = "", compact: bool = False) -> dict[str, Any]:
    """Apply consistent geographic axes while keeping metadata outside the plot."""
    layout.update({
        "title": {"text": title, "x": 0.5, "xanchor": "center", "font": {"size": 18}},
        "font": {"family": "system-ui, sans-serif", "size": 14},
        "xaxis": {**layout.get("xaxis", {}), "title": {"text": "Longitude (°)", "standoff": 10},
                  "range": x_range, "automargin": True, "constrain": "domain"},
        "yaxis": {**layout.get("yaxis", {}), "title": {"text": "Latitude (°)", "standoff": 10},
                  "range": y_range, "automargin": True, "scaleanchor": "x", "scaleratio": 1,
                  "constrain": "domain"},
        "margin": {"t": 48 if compact else 58, "r": 28, "b": 64, "l": 72},
        "autosize": True,
    })
    layout.pop("annotations", None)
    return layout


def compose_comparison_maps(figures: list[dict[str, Any]], labels: list[str], *,
                            value_range: tuple[float, float], colorbar_title: str) -> dict[str, Any]:
    """Compose aligned compact heatmaps with common coordinates and one scale."""
    if not figures or len(figures) != len(labels):
        raise ValueError("figures and labels must have the same nonzero length")
    count = len(figures)
    traces: list[dict[str, Any]] = []
    first_heatmap = next((item for item in figures[0]["data"] if item.get("type") == "heatmap"), {})
    layout: dict[str, Any] = {"font": {"family": "system-ui, sans-serif", "size": 13},
        "hovermode": "closest", "dragmode": "zoom", "autosize": True,
        "margin": {"t": 84, "r": 90, "b": 62, "l": 72},
        "annotations": [], "coloraxis": {"cmin": value_range[0], "cmax": value_range[1],
            "colorscale": first_heatmap.get("colorscale", "Viridis"),
            "colorbar": {"title": {"text": colorbar_title}, "x": 1.02}}}
    for index, (figure, label) in enumerate(zip(figures, labels), start=1):
        trace = next((dict(item) for item in figure["data"] if item.get("type") == "heatmap"), None)
        if trace is None:
            raise ValueError("comparison panels must contain heatmap traces")
        trace["coloraxis"] = "coloraxis"
        trace.pop("colorscale", None); trace.pop("colorbar", None)
        trace["zmin"], trace["zmax"] = value_range
        trace["xaxis"] = "x" if index == 1 else f"x{index}"
        trace["yaxis"] = "y" if index == 1 else f"y{index}"
        traces.append(trace)
        key_x, key_y = ("xaxis" if index == 1 else f"xaxis{index}"), ("yaxis" if index == 1 else f"yaxis{index}")
        base = figure["layout"]
        x_range, y_range = base["xaxis"]["range"], base["yaxis"]["range"]
        start, end = (index - 1) / count, index / count - 0.012
        layout[key_x] = {"domain": [start, end], "range": x_range, "title": {"text": "Longitude (°)"},
                         "automargin": True, "constrain": "domain"}
        layout[key_y] = {"domain": [0, 0.91], "range": y_range, "title": {"text": "Latitude (°)"},
                         "automargin": True, "scaleanchor": "x" if index == 1 else f"x{index}",
                         "scaleratio": 1, "constrain": "domain"}
        axis_x = "x" if index == 1 else f"x{index}"
        axis_y = "y" if index == 1 else f"y{index}"
        layout["annotations"].append({"text": label, "xref": f"{axis_x} domain",
            "yref": f"{axis_y} domain", "x": 0.5, "y": 1.05, "showarrow": False,
            "xanchor": "center", "yanchor": "bottom", "font": {"size": 15}})
    return {"data": traces, "layout": layout}


def build_original_figure(grid: CanonicalGrid) -> dict[str, Any]:
    """Return a Plotly figure spec containing every canonical original grid value."""
    z = [list(row) for row in grid.values]
    customdata = []
    for iy, lat in enumerate(grid.latitudes):
        custom_row = []
        for ix, lon in enumerate(grid.longitudes):
            src_lons = grid.original_longitudes[iy][ix]
            src_rows = grid.original_rows[iy][ix]
            custom_row.append([
                ", ".join(f"{v:g}" for v in src_lons) if src_lons else "(absent coordinate)",
                ", ".join(map(str, src_rows)) if src_rows else "(no source row)",
                grid.values[iy][ix],
            ])
        customdata.append(custom_row)
    pole_note = ""
    if -90.0 in grid.latitudes and 90.0 in grid.latitudes:
        south = grid.values[grid.latitudes.index(-90.0)]
        south_values = {v for v in south if v is not None}
        if len(south_values) > 1:
            pole_note = "Pole rows retain source longitude-indexed values; the South Pole values vary by longitude."
        else:
            pole_note = "Pole rows retain source longitude-indexed values; longitude is degenerate at each pole."
    units_label = grid.units if grid.units else "units undocumented"
    trace = {
        "type": "heatmap",
        "x": list(grid.longitudes),
        "y": list(grid.latitudes),
        "z": z,
        "customdata": customdata,
        "colorscale": "Viridis",
        "colorbar": {"title": {"text": f"{grid.variable_name}<br>({units_label})"}},
        "hovertemplate": (
            "Longitude: %{x:.1f}°<br>Latitude: %{y:.1f}°<br>"
            f"{grid.variable_name}: %{{z}}<br>Source longitude: %{{customdata[0]}}°<br>"
            "Original row: %{customdata[1]}<extra></extra>"
        ),
        "connectgaps": False,
        "zsmooth": False,
        "name": grid.variable_name,
    }
    layout = apply_map_layout({
        "xaxis": {}, "yaxis": {},
        "hovermode": "closest",
        "dragmode": "zoom",
        "uirevision": grid.source_sha256,
    }, x_range=[-180, 180], y_range=[-90, 90], title="Original field")
    return {"data": [trace], "layout": layout}


def build_uniform_reconstruction_figure(selection: Any, reconstruction: Any) -> dict[str, Any]:
    """Build an original-view-style Plotly figure for reconstructed values."""
    customdata = [
        [[status] for status in row]
        for row in reconstruction.statuses
    ]
    units_label = selection.units if selection.units else "units undocumented"
    trace = {
        "type": "heatmap",
        "x": list(reconstruction.longitudes),
        "y": list(reconstruction.latitudes),
        "z": [list(row) for row in reconstruction.values],
        "customdata": customdata,
        "colorscale": "Viridis",
        "colorbar": {"title": {"text": f"{selection.variable_name}<br>({units_label})"}},
        "hovertemplate": (
            "Longitude: %{x:.1f}°<br>Latitude: %{y:.1f}°<br>"
            f"{selection.variable_name}: %{{z}}<br>Support: %{{customdata[0]}}<extra></extra>"
        ),
        "connectgaps": False,
        "zsmooth": False,
        "name": "Uniform bilinear reconstruction",
    }
    x_range = [-180, 180] if selection.periodic_longitude else [
        reconstruction.longitudes[0], reconstruction.longitudes[-1]
    ]
    y_range = [reconstruction.latitudes[0], reconstruction.latitudes[-1]]
    layout = apply_map_layout({
        "xaxis": {}, "yaxis": {},
        "hovermode": "closest",
        "dragmode": "zoom",
        "uirevision": selection.source_sha256,
    }, x_range=x_range, y_range=y_range, title="Uniform reconstruction")
    return {"data": [trace], "layout": layout}


def build_quadtree_reconstruction_figure(tree: Any, reconstruction: Any) -> dict[str, Any]:
    """Plot the separate reconstructed field at requested grid locations."""
    x0, y0, x1, y1 = tree.root.geographic_bounds
    units_label = tree.units or "units undocumented"
    run_description = (
        f"sample budget {tree.requested_budget} · actual {tree.retained_sample_count} · "
        f"final measured max residual {tree.final_error} · termination {tree.budget_termination_reason}"
        if tree.requested_budget is not None else
        f"tolerance {tree.tolerance:g} target {'met' if tree.target_met else 'unmet'}"
    )
    customdata = []
    for iy, row in enumerate(reconstruction.values):
        customdata.append([
            [reconstruction.statuses[iy][ix], reconstruction.leaf_depths[iy][ix],
             reconstruction.leaf_max_residuals[iy][ix], reconstruction.leaf_tolerance_met[iy][ix]]
            for ix in range(len(row))
        ])
    trace = {
        "type": "heatmap",
        "x": list(reconstruction.longitudes),
        "y": list(reconstruction.latitudes),
        "z": [list(row) for row in reconstruction.values],
        "customdata": customdata,
        "colorscale": "Viridis",
        "colorbar": {"title": {"text": f"{tree.variable_name}<br>({units_label})"}},
        "hovertemplate": (
            "Longitude: %{x:.1f}°<br>Latitude: %{y:.1f}°<br>"
            f"{tree.variable_name}: %{{z}}<br>Leaf depth: %{{customdata[1]}}<br>"
            "Leaf max residual: %{customdata[2]}<br>Leaf target met: %{customdata[3]}<br>"
            "Status: %{customdata[0]}<extra></extra>"
        ),
        "connectgaps": False,
        "zsmooth": False,
        "name": "Adaptive bilinear reconstruction",
    }
    return {
        "data": [trace],
        "layout": apply_map_layout({
            "xaxis": {}, "yaxis": {},
            "hovermode": "closest",
            "dragmode": "zoom",
            "uirevision": tree.source_sha256,
        }, x_range=[-180, 180] if tree.longitude_periodic else [x0, x1],
            y_range=[y0, y1], title="Adaptive reconstruction"),
    }


_VIRIDIS_STOPS = (
    (0.00, (68, 1, 84)), (0.13, (72, 40, 120)), (0.25, (62, 73, 137)),
    (0.38, (49, 104, 142)), (0.50, (38, 130, 142)), (0.63, (31, 158, 137)),
    (0.75, (53, 183, 121)), (0.88, (110, 206, 88)), (1.00, (253, 231, 37)),
)


def _viridis_hex(value: float, low: float, high: float) -> str:
    fraction = 0.5 if high == low else min(1.0, max(0.0, (value - low) / (high - low)))
    for (p0, c0), (p1, c1) in zip(_VIRIDIS_STOPS, _VIRIDIS_STOPS[1:]):
        if fraction <= p1:
            t = 0.0 if p1 == p0 else (fraction - p0) / (p1 - p0)
            rgb = tuple(round(a + (b - a) * t) for a, b in zip(c0, c1))
            return "#" + "".join(f"{channel:02x}" for channel in rgb)
    return "#fde725"


def build_quadtree_mesh_figure(tree: Any, *, color_by: str = "patch_value") -> dict[str, Any]:
    """Plot rectangular leaves; each flat fill is a value summary, not the patch field."""
    if color_by not in {"patch_value", "depth"}:
        raise ValueError("color_by must be 'patch_value' or 'depth'")
    leaves = tree.leaves
    representative_values: list[float | None] = []
    for leaf in leaves:
        x0, y0, x1, y1 = leaf.geographic_bounds
        if color_by == "depth":
            representative_values.append(float(leaf.depth))
        else:
            center = bilinear_interpolate_cell(
                (x0 + x1) / 2, (y0 + y1) / 2,
                x0=x0, x1=x1, y0=y0, y1=y1, corner_values=leaf.corner_values,
            )
            representative_values.append(float(center.value) if center.supported and center.value is not None else None)
    finite_values = [value for value in representative_values if value is not None]
    if finite_values:
        low, high = min(finite_values), max(finite_values)
    else:
        low, high = 0.0, 1.0
    scale_low, scale_high = (low - 0.5, high + 0.5) if low == high else (low, high)
    colorbar_title = (f"{tree.variable_name}<br>({tree.units or 'units undocumented'})"
                      if color_by == "patch_value" else "Leaf depth")
    traces: list[dict[str, Any]] = [{
        "type": "heatmap",
        "x": [tree.root.geographic_bounds[0], tree.root.geographic_bounds[2]],
        "y": [tree.root.geographic_bounds[1], tree.root.geographic_bounds[3]],
        "z": [[scale_low, scale_high], [scale_low, scale_high]],
        "zmin": scale_low,
        "zmax": scale_high,
        "colorscale": "Viridis",
        "opacity": 0,
        "showscale": True,
        "hoverinfo": "skip",
        "colorbar": {"title": {"text": colorbar_title}},
        "name": "Color scale",
        "showlegend": False,
    }]
    for leaf, representative in zip(leaves, representative_values):
        x0, y0, x1, y1 = leaf.geographic_bounds
        fill = "#bdbdbd" if representative is None else _viridis_hex(representative, low, high)
        rep_text = "unsupported" if representative is None else f"{representative:.6g}"
        error_text = "unsupported" if leaf.max_residual is None else f"{leaf.max_residual:.6g}"
        traces.append({
            "type": "scatter",
            "mode": "lines",
            "x": [x0, x1, x1, x0, x0],
            "y": [y0, y0, y1, y1, y0],
            "fill": "toself",
            "fillcolor": fill,
            "line": {"color": "rgba(25,25,25,0.55)", "width": 0.5},
            "hoveron": "fills",
            "hovertemplate": (
                f"Longitude bounds: [{x0:g}, {x1:g}]°<br>Latitude bounds: [{y0:g}, {y1:g}]°<br>"
                f"Depth: {leaf.depth}<br>Maximum tested residual: {error_text}<br>"
                f"Tolerance met: {leaf.tolerance_met}<br>Termination: {leaf.termination_reason}<br>"
                f"{'Representative patch value' if color_by == 'patch_value' else 'Depth'}: {rep_text}"
                "<extra></extra>"
            ),
            "showlegend": False,
            "name": "Adaptive leaf",
        })
    x0, y0, x1, y1 = tree.root.geographic_bounds
    return {
        "data": traces,
        "layout": apply_map_layout({
            "xaxis": {}, "yaxis": {},
            "hovermode": "closest",
            "dragmode": "zoom",
            "uirevision": tree.source_sha256,
        }, x_range=[-180, 180] if tree.longitude_periodic else [x0, x1],
            y_range=[y0, y1], title="Adaptive mesh"),
    }


def write_interactive_html(figure: dict[str, Any], output_path: str | Path, *,
                          caption: str = "", page_title: str = "Aurora sampling figure",
                          height: str = "min(72vh, 820px)") -> Path:
    """Write a responsive standalone figure with provenance outside the plot area."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    spec = json.dumps(figure, ensure_ascii=False, separators=(",", ":"))
    safe_title = html_escape(page_title)
    safe_caption = html_escape(caption).replace("\n", "<br>")
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{safe_title}</title><script src="{PLOTLY_JS_CDN}"></script>
<style>body{{font-family:system-ui,sans-serif;margin:0 auto;padding:12px 20px;max-width:1800px;box-sizing:border-box}}#plot{{width:100%;height:{height};min-height:420px}}footer{{max-width:1200px;margin:8px auto 18px;line-height:1.5;font-size:15px;overflow-wrap:anywhere;color:#333}}@media(max-width:700px){{body{{padding:8px}}#plot{{height:68vh;min-height:390px}}}}</style></head>
<body><div id="plot" role="img" aria-label="Interactive Aurora sampling figure"></div>
<footer>{safe_caption}</footer>
<script>const figure={spec};Plotly.newPlot('plot',figure.data,figure.layout,{{responsive:true,scrollZoom:true,displaylogo:false}});</script>
</body></html>"""
    out.write_text(document, encoding="utf-8")
    return out


def html_escape(value: str) -> str:
    """Escape footer text for the standalone HTML wrapper."""
    import html
    return html.escape(value, quote=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the complete original Aurora grid as interactive Plotly HTML.")
    parser.add_argument("--input", required=True, help="Path to the inspected NOAA OVATION JSON file")
    parser.add_argument("--output", required=True, help="Output HTML path")
    parser.add_argument("--source-url", default=NOAA_SOURCE, help="Source URL recorded in title and provenance")
    args = parser.parse_args(argv)
    origin_is_synthetic = "synthetic" in Path(args.input).parts
    field = load_raw_field(args.input, source_url=None if origin_is_synthetic else args.source_url)
    grid = process_grid(field)
    figure = build_original_figure(grid)
    out = write_interactive_html(figure, args.output)
    count = sum(sum(mask_row) for mask_row in grid.valid_mask)
    print(f"Wrote {out} with {count} valid original grid observations; SHA-256 {grid.source_sha256}")
    if grid.longitude_periodic:
        print(f"Periodic longitude supported by inspected full axis; virtual seam endpoint {grid.virtual_seam_longitude:g}° is not plotted as a new observation.")
    print("To inspect the interactive chart, open the HTML in a browser with access to the Plotly.js CDN.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
