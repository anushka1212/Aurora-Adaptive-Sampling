"""Reusable interactive figures generated exclusively from completed run CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import time
from typing import Any

from .visualization import PLOTLY_JS_CDN, write_interactive_html


def _chart_layout(*, title: str, x_title: str, y_title: str,
                  margin: dict[str, int] | None = None) -> dict[str, Any]:
    return {"title": {"text": title, "x": 0.5, "y": 0.97, "font": {"size": 18}},
            "font": {"family": "system-ui, sans-serif", "size": 14},
            "xaxis": {"title": {"text": x_title, "standoff": 10}, "automargin": True},
            "yaxis": {"title": {"text": y_title, "standoff": 10}, "automargin": True},
            "margin": margin or {"t": 72, "b": 68, "l": 88, "r": 30},
            "autosize": True}


def _right_method_legend() -> dict[str, Any]:
    """Separate the two method names in a dedicated right-side legend."""
    return {"orientation": "v", "x": 1.03, "xanchor": "left", "y": 1.0,
            "yanchor": "top", "font": {"size": 14}}


def _group_key(row: dict[str, str]) -> str:
    if row["protocol"] == "budget":
        return f"budget:{int(row['sample_budget'])}"
    return f"fixed_error:{float(row['target_error']):g}"


def _group_label(key: str) -> str:
    protocol, value = key.split(":", 1)
    return f"Budget B={value}" if protocol == "budget" else f"Target {value}"


def _parameters_label(row: dict[str, str]) -> str:
    parameters = json.loads(row.get("parameters_json") or "{}")
    if row["method"] == "uniform":
        return f"stride {parameters.get('stride_lat', '?')}×{parameters.get('stride_lon', '?')}"
    if row["protocol"] == "budget":
        return f"max depth {parameters.get('max_depth', '?')}"
    return f"tol {parameters.get('tolerance', '?')}, depth {parameters.get('max_depth', '?')}"


def _candidate_label(row: dict[str, str], *, group: str | None = None) -> str:
    method = "Uniform" if row["method"] == "uniform" else "Adaptive"
    label = f"{method} — {_parameters_label(row)}"
    return f"{_group_label(_group_key(row))} · {label}" if group is None else label


def _formatted_seconds(value: float) -> str:
    if value == 0:
        return "0 s"
    if abs(value) >= 1:
        return f"{value:.3g} s"
    if abs(value) >= 1e-3:
        return f"{value * 1000:.3g} ms"
    return f"{value * 1e6:.3g} µs"


def timing_groups(candidates: list[dict[str, str]], *, protocol: str = "all",
                  target: str = "all") -> list[str]:
    """Return numeric-ordered protocol/target groups available for timing pages."""
    rows = [row for row in candidates if (protocol == "all" or row["protocol"] == protocol)
            and (target == "all" or row.get("target_error", "") == target)]
    keys = {_group_key(row) for row in rows}
    return sorted(keys, key=lambda key: (0, float(key.split(":")[1])) if key.startswith("budget:")
                  else (1, float(key.split(":")[1])))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _source_title(manifest: dict[str, Any]) -> str:
    source = manifest.get("source_url") or manifest.get("data_origin", "source unknown")
    origin = manifest.get("data_origin", "")
    return (f"{origin} · {manifest.get('selected_time', 'time unknown')} · "
            f"{manifest.get('variable_name', 'Aurora')} ({manifest.get('units') or 'units undocumented'}) · {source}")


def _symbol(row: dict[str, str]) -> str:
    if row.get("success_status") == "fail" or row.get("metric_status") == "incomplete_coverage":
        return "x"
    if row.get("protocol") == "budget" and row.get("budget_match_status") != "matched":
        return "triangle-down"
    return "circle"


def build_error_vs_samples_figure(candidates: list[dict[str, str]], manifest: dict[str, Any]) -> dict[str, Any]:
    data = []
    colors = {"uniform": "#2878b5", "adaptive": "#d1495b"}
    for method in ("uniform", "adaptive"):
        rows = [r for r in candidates if r["method"] == method]
        data.append({
            "type": "scatter", "mode": "markers", "name": method.title(),
            "x": [int(r["actual_samples"]) for r in rows],
            "y": [None if r["max_error"] == "" else float(r["max_error"]) for r in rows],
            "marker": {"color": colors[method], "size": 10, "symbol": [_symbol(r) for r in rows],
                       "line": {"width": 0.7, "color": "#222"}},
            "customdata": [[r["protocol"], r["candidate_id"], r["target_error"], r["sample_budget"],
                            r["budget_match_status"], r["success_status"], r["failure_reason"]] for r in rows],
            "hovertemplate": ("Method: " + method + "<br>Actual retained samples: %{x}<br>"
                              "MaxError: %{y}<br>Protocol: %{customdata[0]}<br>Candidate: %{customdata[1]}<br>"
                              "Target: %{customdata[2]}<br>Budget: %{customdata[3]}<br>"
                              "Match: %{customdata[4]}<br>Status: %{customdata[5]}<br>"
                              "Reason: %{customdata[6]}<extra></extra>"),
        })
    layout = _chart_layout(title="MaxError vs. retained samples", x_title="Distinct retained samples",
                           y_title="MaxError (source values)", margin={"t": 108, "b": 68, "l": 88, "r": 30})
    layout.update({"xaxis": {**layout["xaxis"], "rangemode": "tozero"},
                   "yaxis": {**layout["yaxis"], "rangemode": "tozero"},
                   "hovermode": "closest"})
    layout["legend"] = _right_method_legend()
    layout["margin"] = {"t": 72, "b": 68, "l": 88, "r": 190}
    return {"data": data, "layout": layout}


def build_storage_vs_error_figure(candidates: list[dict[str, str]], manifest: dict[str, Any]) -> dict[str, Any]:
    data = []
    colors = {"uniform": "#2878b5", "adaptive": "#d1495b"}
    for method in ("uniform", "adaptive"):
        rows = [r for r in candidates if r["method"] == method]
        data.append({
            "type": "scatter", "mode": "markers", "name": method.title(),
            "x": [int(r["file_bytes"]) for r in rows],
            "y": [None if r["max_error"] == "" else float(r["max_error"]) for r in rows],
            "marker": {"color": colors[method], "size": 10, "symbol": [_symbol(r) for r in rows]},
            "customdata": [[r["candidate_id"], r["actual_samples"], r["compression_ratio"],
                            r["protocol"], r["success_status"], r["budget_match_status"], r["file_bytes"]] for r in rows],
            "hovertemplate": ("Method: " + method + "<br>Exact representation bytes: %{customdata[6]}<br>MaxError: %{y}<br>"
                              "Candidate: %{customdata[0]}<br>Retained samples: %{customdata[1]}<br>"
                              "Canonical/method byte ratio: %{customdata[2]}<br>Protocol: %{customdata[3]}<br>"
                              "Status: %{customdata[4]}<br>Budget match: %{customdata[5]}<extra></extra>"),
        })
    byte_values = [int(row["file_bytes"]) for row in candidates if int(row["file_bytes"]) > 0]
    max_error = max((float(row["max_error"]) for row in candidates if row.get("max_error")), default=1.0)
    step = 10 ** math.floor(math.log10(max(max_error, 1e-12)))
    if max_error / step < 2:
        step /= 2
    y_ticks = [i * step for i in range(int(max_error / step) + 1)]
    layout = _chart_layout(title="Stored bytes vs. MaxError", x_title="Representation size (decimal bytes, log scale)",
                           y_title="MaxError (source values)", margin={"t": 132, "b": 76, "l": 88, "r": 40})
    layout.update({"xaxis": {**layout["xaxis"], "type": "log",
                   "range": [math.log10(min(byte_values)) - 0.18, math.log10(max(byte_values)) + 0.18],
                   "tickmode": "array", "tickvals": [2000, 10000, 100000, 1000000],
                   "ticktext": ["2 kB", "10 kB", "100 kB", "1 MB"]},
                   "yaxis": {**layout["yaxis"], "range": [-max(max_error * 0.045, 0.05), max_error * 1.08],
                   "tickmode": "array", "tickvals": y_ticks},
                   "hovermode": "closest"})
    layout["legend"] = _right_method_legend()
    layout["margin"] = {"t": 72, "b": 76, "l": 88, "r": 190}
    return {"data": data, "layout": layout}


def build_timing_figure(candidates: list[dict[str, str]], manifest: dict[str, Any], *,
                        measurement: str = "total_algorithm_seconds",
                        protocol: str = "all", target: str = "all",
                        group: str | None = None, view: str = "linear") -> dict[str, Any]:
    """Horizontal timing bars or a log dot plot for one numeric target group."""
    labels = {"build_seconds": "Build", "reconstruction_seconds": "Reconstruction",
              "total_algorithm_seconds": "Total algorithm"}
    if measurement not in labels:
        raise ValueError(f"measurement must be one of {tuple(labels)}")
    if view not in {"linear", "log"}:
        raise ValueError("view must be 'linear' or 'log'")
    rows = [r for r in candidates if (protocol == "all" or r["protocol"] == protocol)
            and (target == "all" or r.get("target_error", "") == target)
            and (group is None or _group_key(r) == group)]
    rows.sort(key=lambda r: (0 if r["protocol"] == "budget" else 1,
                             float(r["sample_budget"]) if r["protocol"] == "budget" else float(r["target_error"]),
                             0 if r["method"] == "uniform" else 1,
                             tuple(float(v) for v in re.findall(r"\d+(?:\.\d+)?", _parameters_label(r)))))
    data = []
    zero_rows = [row for row in rows if float(row[measurement]) == 0]
    for method, color in (("uniform", "#2878b5"), ("adaptive", "#d1495b")):
        selected = [(row, _candidate_label(row, group=group)) for row in rows if row["method"] == method]
        plotted = [(row, label) for row, label in selected
                   if view == "linear" or float(row[measurement]) > 0]
        trace = {"type": "bar" if view == "linear" else "scatter",
            **({"mode": "markers"} if view == "log" else {}),
            "name": method.title(),
            "x": [float(row[measurement]) for row, _ in plotted],
            "y": [label for _, label in plotted],
            "marker": ({"color": color} if view == "linear" else
                       {"color": color, "size": 11, "symbol": [_symbol(row) for row, _ in plotted],
                        "line": {"color": "#222", "width": 0.6}}),
            **({"orientation": "h"} if view == "linear" else {}),
            **({"width": 0.58, "textposition": "outside", "cliponaxis": False} if view == "linear" else
               {"mode": "markers+text", "textposition": "middle right"}),
            "text": [_formatted_seconds(float(row[measurement])) for row, _ in plotted],
            "textfont": {"size": 12},
            "showlegend": False,
            "customdata": [[r["candidate_id"], r["protocol"], r.get("target_error", ""), r.get("sample_budget", ""),
                            r["actual_samples"], r["success_status"], r["budget_match_status"],
                            r.get("failure_reason", ""), r.get("parameters_json", "{}"), r[measurement]]
                           for r, _ in plotted],
            "hovertemplate": ("%{fullData.name} · exact recorded time %{customdata[9]} s<br>Candidate: %{customdata[0]}<br>Parameters: %{customdata[8]}<br>Protocol: %{customdata[1]}<br>"
                "Target: %{customdata[2]}<br>Budget: %{customdata[3]}<br>Retained: %{customdata[4]}<br>"
                "Status: %{customdata[5]}<br>Budget match: %{customdata[6]}<br>Reason: %{customdata[7]}<extra></extra>")}
        data.append(trace)
    group_count = len({row["candidate_id"] for row in rows})
    title_suffix = _group_label(group) if group else "all candidates"
    category_rows = [row for row in rows if view == "linear" or float(row[measurement]) > 0]
    category_order = [_candidate_label(row, group=group) for row in category_rows]
    nonzero = [float(row[measurement]) for row in rows if float(row[measurement]) > 0]
    maximum = max(nonzero, default=0.0)
    layout = _chart_layout(title=f"{labels[measurement]} time · {title_suffix}",
                           x_title="Median seconds" if view == "linear" else "Median seconds (log scale)",
                           y_title="Candidate configuration", margin={"t": 72, "b": 62, "l": 280, "r": 70})
    if view == "linear":
        layout["xaxis"] = {**layout["xaxis"], "range": [0, maximum * 1.55 if maximum > 0 else 1],
                           "rangemode": "tozero"}
    elif nonzero:
        layout["xaxis"] = {**layout["xaxis"], "type": "log",
                           "range": [math.log10(min(nonzero)) - 0.25, math.log10(max(nonzero)) + 0.25]}
    else:
        layout["xaxis"] = {**layout["xaxis"], "type": "log", "range": [0, 1]}
    layout.update({"barmode": "group" if view == "linear" else "overlay",
                   "yaxis": {**layout["yaxis"], "autorange": "reversed",
                   "categoryorder": "array", "categoryarray": category_order},
                   "hovermode": "closest", "showlegend": False,
                   "height": min(750, max(350, 320 + group_count * 32)),
                   "meta": {"zero_count": len(zero_rows),
                            "zero_candidate_ids": [row["candidate_id"] for row in zero_rows],
                            "log_view_omits_zeros": view == "log"}})
    return {"data": data, "layout": layout}


def build_summary_table_figure(candidates: list[dict[str, str]], summaries: list[dict[str, str]],
                               manifest: dict[str, Any]) -> dict[str, Any]:
    by_id = {row["candidate_id"]: row for row in candidates}
    display_rows: list[list[str]] = []
    for row in summaries:
        if row["protocol"] == "budget":
            display_rows.append([
                "Budget", f"B={row['sample_budget']}", "Uniform vs adaptive",
                f"{row['uniform_actual_samples']} / {row['adaptive_actual_samples']}",
                f"{row['uniform_max_error']} / {row['adaptive_max_error']}",
                f"{row['uniform_bytes']} / {row['adaptive_bytes']}", row["budget_match_status"],
            ])
        else:
            candidate = by_id.get(row.get("selected_candidate_id", ""), {})
            display_rows.append([
                "Fixed error", f"target={row['target_error']}", row["method"],
                candidate.get("actual_samples", ""), candidate.get("max_error", ""),
                candidate.get("file_bytes", ""), row["selection_status"],
            ])
    columns = list(zip(*display_rows)) if display_rows else [()] * 7
    table = {
        "type": "table",
        "header": {"values": ["Protocol", "Target / budget", "Method", "Retained samples (U/A or selected)",
                               "MaxError (native units)", "Method bytes", "Match / selection status"],
                   "fill": {"color": "#d7e5f4"}, "align": "left"},
        "cells": {"values": [list(column) for column in columns], "align": "left",
                  "height": 25, "fill": {"color": [["#f4f7fa" if i % 2 == 0 else "white"
                                                        for i in range(len(display_rows))] for _ in range(7)]}},
    }
    return {"data": [table], "layout": {"title": {"text": "Budget and fixed-error results", "x": 0.5, "font": {"size": 18}},
        "font": {"family": "system-ui, sans-serif", "size": 13},
        "margin": {"t": 58, "b": 24, "l": 24, "r": 24}, "autosize": True}}


def build_result_figures(run_dir: str | Path) -> list[Path]:
    run = Path(run_dir)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    candidates = _read_csv(run / "candidates.csv")
    summaries = _read_csv(run / "experiment_results.csv")
    figures = run / "figures"
    figures.mkdir(exist_ok=False)
    disclosure = (_source_title(manifest) + ". Source units are undocumented; results describe reconstruction of one snapshot.")
    specs = [
        ("error_vs_samples.html", build_error_vs_samples_figure(candidates, manifest),
         "MaxError vs. retained samples", disclosure + " Crosses are failed targets; triangles are unmatched budgets."),
        ("storage_vs_error.html", build_storage_vs_error_figure(candidates, manifest),
         "Stored bytes vs. MaxError", disclosure + " Byte denominator is the canonical project archive, not raw source JSON. "
         "Marker shapes: crosses are failed/incomplete candidates, triangles are unmatched budgets, circles are other candidates."),
        ("summary_tables.html", build_summary_table_figure(candidates, summaries, manifest),
         "Budget and fixed-error results", disclosure + " Selections cover tested configurations; unmatched and failed cases remain labeled."),
    ]
    for group in timing_groups(candidates):
        group_name = group.replace(":", "_").replace(".", "p")
        for measurement, label in (("build_seconds", "build"), ("reconstruction_seconds", "reconstruction"),
                                   ("total_algorithm_seconds", "total_algorithm")):
            for view in ("linear", "log"):
                figure = build_timing_figure(candidates, manifest, measurement=measurement, group=group, view=view)
                zero_count = figure["layout"]["meta"]["zero_count"]
                specs.append((f"timing_{group_name}_{label}_{view}.html", figure,
                              f"{label.replace('_', ' ').title()} time · {_group_label(group)} · {view}",
                              disclosure + " Candidate IDs, exact saved times and status are available on hover. "
                              "Total is separate from components. "
                              f"Log view omits no positive values; {zero_count} recorded zero value(s) have no artificial position."))
    start = time.perf_counter()
    outputs = [write_interactive_html(spec, figures / name, caption=caption, page_title=title,
                                      height=f"{spec.get('layout', {}).get('height', 720)}px")
               for name, spec, title, caption in specs]
    elapsed = time.perf_counter() - start
    figure_manifest = {
        "source_candidates_csv": str(run / "candidates.csv"),
        "source_summaries_csv": str(run / "experiment_results.csv"),
        "figure_files": [path.name for path in outputs],
        "plotly_js_cdn": PLOTLY_JS_CDN,
        "plotting_seconds": elapsed,
        "source_sha256": manifest["input_sha256"],
        "selected_time": manifest["selected_time"],
    }
    (figures / "figure_manifest.json").write_text(json.dumps(figure_manifest, indent=2), encoding="utf-8")
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Plotly HTML figures from saved experiment CSVs.")
    parser.add_argument("--run", required=True, help="Completed run directory containing CSVs and manifest")
    args = parser.parse_args(argv)
    outputs = build_result_figures(args.run)
    print("Wrote figures:")
    for output in outputs:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
