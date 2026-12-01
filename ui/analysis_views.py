"""Phase 7b views over saved experiment rows and decoder-complete archives."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import streamlit as st

from src.error_metrics import evaluate_common_reconstructions
from src.interpolation import reconstruct_grid
from src.quadtree import reconstruct_quadtree_grid
from src.representation_io import (
    load_canonical_grid,
    load_quadtree_result,
    load_uniform_selection,
)
from src.results_figures import (
    build_error_vs_samples_figure,
    build_storage_vs_error_figure,
    build_timing_figure,
    timing_groups,
    _group_label,
    _parameters_label,
)

from src.visualization import (
    build_original_figure,
    build_quadtree_reconstruction_figure,
    build_uniform_reconstruction_figure,
    apply_map_layout,
    compose_comparison_maps,
)

from .core_views import PROJECT_ROOT, _plotly_component, _set_heatmap_scale


RUNS_ROOT = PROJECT_ROOT / "results/runs"
DEFAULT_RUN_ID = "noaa_ovation_20261119_phase6b_v2"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _run_ids(*, include_development: bool = False) -> list[str]:
    if not RUNS_ROOT.is_dir():
        return []
    run_ids = sorted(path.name for path in RUNS_ROOT.iterdir() if path.is_dir())
    if include_development:
        return run_ids
    return [run_id for run_id in run_ids if _run_kind(run_id)[0] == "COMPLETED NOAA RUN"]


def _run_kind(run_id: str) -> tuple[str, dict[str, Any]]:
    run = RUNS_ROOT / run_id
    partial_path = run / "run_status.json"
    if partial_path.exists():
        marker = _read_json(partial_path)
        status = str(marker.get("status", "")).lower()
        if status in {"partial", "partial_interrupted", "interrupted"}:
            return "PARTIAL · interrupted", marker
        return "INCOMPLETE · run status", marker
    manifest_path = run / "manifest.json"
    if not manifest_path.exists():
        return "INCOMPLETE · no manifest", {}
    manifest = _read_json(manifest_path)
    status = str(manifest.get("run_status", manifest.get("status", ""))).lower()
    if status in {"partial", "partial_interrupted", "interrupted"}:
        return "PARTIAL · interrupted", manifest
    is_synthetic = (manifest.get("source_kind") == "synthetic" or manifest.get("smoke_run") is True
                    or str(manifest.get("data_origin", "")).lower().startswith("synthetic"))
    has_result_files = all((run / name).is_file() for name in
                           ("config.json", "candidates.csv", "experiment_results.csv"))
    if is_synthetic:
        return ("SYNTHETIC SMOKE", manifest) if has_result_files else ("INCOMPLETE · synthetic run", manifest)
    if manifest.get("source_kind") == "noaa_snapshot":
        if has_result_files and (run / "representations/canonical_original.aurora").is_file():
            return "COMPLETED NOAA RUN", manifest
        return "INCOMPLETE · NOAA run", manifest
    return ("COMPLETED NON-NOAA RUN", manifest) if has_result_files else ("INCOMPLETE · missing result files", manifest)


def _format_run(run_id: str) -> str:
    kind, _ = _run_kind(run_id)
    return f"{run_id} — {kind}"


def _select_run(*, include_development: bool = False) -> tuple[str, str, dict[str, Any]]:
    run_ids = _run_ids(include_development=include_development)
    if not run_ids:
        if include_development:
            st.warning("No saved experiment run directories are available.")
        else:
            st.warning("No completed NOAA experiment run is available. Enable ‘Show development and validation data’ to inspect other saved runs.")
        st.session_state.pop("phase7b_selected_run", None)
        return "", "NO RUNS", {}
    preferred = DEFAULT_RUN_ID if DEFAULT_RUN_ID in run_ids else run_ids[0]
    if st.session_state.get("phase7b_selected_run") not in run_ids:
        st.session_state["phase7b_selected_run"] = preferred
    selected = st.selectbox("Saved experiment run", run_ids, index=None,
                            format_func=_format_run, key="phase7b_selected_run")
    kind, metadata = _run_kind(selected)
    return selected, kind, metadata


@st.cache_data(show_spinner=False)
def _load_run_tables(run_id: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    run = RUNS_ROOT / run_id
    return _read_csv(run / "candidates.csv"), _read_csv(run / "experiment_results.csv")


def _float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _matches(actual: float | int | None, expected: str | float | int | None) -> bool:
    if actual is None or expected is None or expected == "":
        return actual is None and (expected is None or expected == "")
    return math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-9)


def _candidate_index(candidates: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row["candidate_id"]: row for row in candidates}


def _candidate_path(run_id: str, candidate_id: str) -> Path:
    return RUNS_ROOT / run_id / "representations" / f"{candidate_id}.aurora"


@st.cache_data(show_spinner="Loading saved representations and checking their recorded metrics…",
               hash_funcs={})
def _load_error_analysis(run_id: str, uniform_id: str, adaptive_id: str,
                         target_error: float | None) -> dict[str, Any]:
    run = RUNS_ROOT / run_id
    grid = load_canonical_grid(run / "representations/canonical_original.aurora")
    uniform_selection = load_uniform_selection(_candidate_path(run_id, uniform_id))
    adaptive_tree = load_quadtree_result(_candidate_path(run_id, adaptive_id))
    if grid.source_sha256 != _read_json(run / "manifest.json")["input_sha256"]:
        raise ValueError("saved canonical representation checksum does not match run manifest")
    uniform_reconstruction = reconstruct_grid(
        uniform_selection, longitude_coordinates=grid.longitudes,
        latitude_coordinates=grid.latitudes,
    )
    adaptive_reconstruction = reconstruct_quadtree_grid(
        adaptive_tree, longitude_coordinates=grid.longitudes,
        latitude_coordinates=grid.latitudes,
    )
    metrics = evaluate_common_reconstructions(
        grid, uniform_reconstruction, adaptive_reconstruction,
        uniform_retained_sample_count=uniform_selection.retained_sample_count,
        adaptive_tree=adaptive_tree, target_error=target_error,
    )
    sizes = {
        "canonical": (run / "representations/canonical_original.aurora").stat().st_size,
        "uniform": _candidate_path(run_id, uniform_id).stat().st_size,
        "adaptive": _candidate_path(run_id, adaptive_id).stat().st_size,
    }
    return {
        "grid": grid, "uniform_selection": uniform_selection,
        "adaptive_tree": adaptive_tree, "uniform_reconstruction": uniform_reconstruction,
        "adaptive_reconstruction": adaptive_reconstruction, "metrics": metrics,
        "sizes": sizes,
    }


def _verification_rows(payload: dict[str, Any], uniform_row: dict[str, str],
                        adaptive_row: dict[str, str]) -> list[tuple[str, str, bool]]:
    metrics = payload["metrics"]
    sizes = payload["sizes"]
    reports = (("uniform", metrics.uniform), ("adaptive", metrics.adaptive))
    rows = []
    for method, report in reports:
        candidate = uniform_row if method == "uniform" else adaptive_row
        recorded = {
            "MAE": candidate["mae"], "MaxError": candidate["max_error"],
            "RMSE": candidate["rmse"], "coverage": candidate["coverage"],
            "prediction count": candidate["prediction_count"],
            "evaluation count": candidate["evaluation_count"],
            "retained samples": candidate["actual_samples"],
            "file bytes": candidate["file_bytes"],
            "canonical bytes": candidate["canonical_original_bytes"],
            "compression ratio": candidate["compression_ratio"],
        }
        calculated = {
            "MAE": report.mae, "MaxError": report.max_error, "RMSE": report.rmse,
            "coverage": report.coverage, "prediction count": report.prediction_count,
            "evaluation count": report.evaluation_count,
            "retained samples": report.retained_sample_count,
            "file bytes": sizes[method], "canonical bytes": sizes["canonical"],
            "compression ratio": sizes["canonical"] / sizes[method],
        }
        for name, actual in calculated.items():
            rows.append((f"{method.title()} {name}", str(actual), _matches(actual, recorded[name])))
        if report.achieved_target is not None:
            rows.append((f"{method.title()} target status", str(report.achieved_target),
                         str(report.achieved_target).lower() == candidate["achieved_target"].lower()))
    return rows


def _verify_run_identity(config: dict[str, Any], manifest: dict[str, Any],
                         candidates: list[dict[str, str]],
                         summaries: list[dict[str, str]]) -> list[str]:
    problems = []
    checksum = manifest.get("input_sha256")
    selected_time = manifest.get("selected_time")
    if config.get("input", {}).get("sha256") != checksum:
        problems.append("config versus manifest checksum")
    if config.get("selected_time") != selected_time:
        problems.append("config versus manifest forecast time")
    if any(row.get("input_sha256") != checksum for row in candidates):
        problems.append("candidate CSV checksum")
    if any(row.get("input_sha256") != checksum or row.get("selected_time") != selected_time
           for row in summaries):
        problems.append("summary CSV input identity")
    return problems


def _verify_summary_pair(choice: dict[str, Any]) -> list[str]:
    summary = choice["summary"]
    failures: list[str] = []
    if choice["kind"] == "budget":
        for method, prefix in (("uniform", "uniform"), ("adaptive", "adaptive")):
            candidate = choice[method]
            for suffix, candidate_field in (("actual_samples", "actual_samples"),
                                            ("mae", "mae"), ("max_error", "max_error"),
                                            ("rmse", "rmse"), ("coverage", "coverage"),
                                            ("bytes", "file_bytes")):
                if not _matches(summary[f"{prefix}_{suffix}"], candidate[candidate_field]):
                    failures.append(f"{method} {suffix} summary/candidate")
        calculated_mismatch = abs(int(choice["uniform"]["actual_samples"]) -
                                  int(choice["adaptive"]["actual_samples"]))
        if calculated_mismatch != int(summary["count_mismatch"]):
            failures.append("sample-count mismatch summary/candidates")
        if (summary["uniform_candidate_id"] != choice["uniform_id"] or
                summary["adaptive_candidate_id"] != choice["adaptive_id"]):
            failures.append("candidate identity summary/candidates")
    else:
        method = choice["summary"]["method"]
        candidate = choice[method]
        if summary["selected_candidate_id"] != choice[f"{method}_id"]:
            failures.append(f"{method} selected candidate identity")
        for summary_field, candidate_field in (("selected_samples", "actual_samples"),
                                               ("selected_bytes", "file_bytes")):
            if not _matches(summary[summary_field], candidate[candidate_field]):
                failures.append(f"{method} {summary_field} summary/candidate")
    return failures


def _heatmap(grid: Any, reconstruction: Any, *, absolute: bool,
             limit: float, method: str) -> dict[str, Any]:
    z: list[list[float | None]] = []
    unsupported = 0
    for iy, row in enumerate(grid.values):
        out_row: list[float | None] = []
        for ix, truth in enumerate(row):
            prediction = reconstruction.values[iy][ix]
            supported = reconstruction.supported_mask[iy][ix]
            if truth is None or prediction is None or not supported:
                out_row.append(None)
                if truth is not None:
                    unsupported += 1
            else:
                residual = float(prediction) - float(truth)
                out_row.append(abs(residual) if absolute else residual)
        z.append(out_row)
    if absolute:
        zmin, zmax, scale = 0.0, max(limit, 1e-12), "Viridis"
        label = "Absolute error"
    else:
        zmin, zmax, scale = -max(limit, 1e-12), max(limit, 1e-12), "RdBu"
        label = "Signed residual (reconstruction − original)"
    kind = "absolute error" if absolute else "signed residual"
    x_range = [-180, 180] if grid.longitude_periodic else [grid.longitudes[0], grid.longitudes[-1]]
    y_range = [grid.latitudes[0], grid.latitudes[-1]]
    return {
        "data": [{"type": "heatmap", "x": list(grid.longitudes), "y": list(grid.latitudes),
                  "z": z, "zmin": zmin, "zmax": zmax, "colorscale": scale,
                  "colorbar": {"title": {"text": f"{label}<br>({grid.units or 'units undocumented'})"},
                               "len": 0.85}, "connectgaps": False, "zsmooth": False,
                  "hovertemplate": "Lon %{x:.1f}°, lat %{y:.1f}°<br>" + label + ": %{z}<extra></extra>",
                  "name": method}],
        "layout": apply_map_layout({"xaxis": {}, "yaxis": {}, "margin": {"r": 30}},
                   x_range=x_range, y_range=y_range,
                   title=(f"{method.title()} {'absolute error' if absolute else 'signed residual'}")),
        "unsupported_count": unsupported,
    }


def _candidate_choices(run_id: str, kind: str, candidates: list[dict[str, str]],
                       summaries: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_id = _candidate_index(candidates)
    choices: list[dict[str, Any]] = []
    for row in summaries:
        if row.get("protocol") == "budget":
            uid, aid = row.get("uniform_candidate_id", ""), row.get("adaptive_candidate_id", "")
            if uid and aid and uid in by_id and aid in by_id:
                choices.append({"label": f"Budget B={row['sample_budget']} · {row['budget_match_status']}",
                                "uniform_id": uid, "adaptive_id": aid, "target": None,
                                "summary": row, "uniform": by_id[uid], "adaptive": by_id[aid],
                                "kind": "budget"})
        elif row.get("protocol") == "fixed_error" and row.get("selection_type") == "minimum_samples":
            candidate_id = row.get("selected_candidate_id", "")
            if candidate_id not in by_id:
                continue
            target = row.get("target_error", "")
            existing = next((item for item in choices if item["kind"] == "fixed_error"
                             and item["target"] == target and item.get(row["method"]) is None), None)
            if existing is None:
                existing = {"label": f"Fixed error target={target} · minimum samples",
                            "target": target, "summary": row, "kind": "fixed_error",
                            "uniform": None, "adaptive": None,
                            "uniform_id": "", "adaptive_id": ""}
                choices.append(existing)
            existing[row["method"]] = by_id[candidate_id]
            existing[f"{row['method']}_id"] = candidate_id
    return [item for item in choices if item.get("uniform") and item.get("adaptive")]


def show_error_analysis(*, include_development: bool = False) -> None:
    st.title("Error analysis")
    run_id, kind, metadata = _select_run(include_development=include_development)
    if not run_id:
        return
    if kind.startswith("PARTIAL"):
        st.error("This run is partial and interrupted. It is excluded from error analysis and completed-result comparisons.")
        st.write(metadata.get("reason", "No complete summary artifacts are available."))
        st.caption(metadata.get("note", "Partial runs are not complete experiment evidence."))
        return
    run = RUNS_ROOT / run_id
    needed = (run / "manifest.json", run / "candidates.csv", run / "experiment_results.csv",
              run / "representations/canonical_original.aurora")
    if not all(path.exists() for path in needed):
        st.warning("This saved run lacks the complete manifest, result CSVs or canonical representation needed for error analysis.")
        return
    candidates, summaries = _load_run_tables(run_id)
    choices = _candidate_choices(run_id, kind, candidates, summaries)
    if not choices:
        st.warning("This run has no complete uniform/adaptive candidate pair for error analysis.")
        return
    choice = st.selectbox("Saved candidate pair", choices, format_func=lambda item: item["label"],
                          key="phase7b_error_pair")
    target = None if choice["target"] is None else float(choice["target"])
    payload = _load_error_analysis(run_id, choice["uniform_id"], choice["adaptive_id"], target)
    grid = payload["grid"]
    manifest = _read_json(run / "manifest.json")
    st.caption(f"{kind} · {manifest.get('data_origin')} · {manifest.get('source_url') or manifest.get('input_path')} · forecast valid {grid.selected_timestamp} · {grid.units or 'units undocumented'} · SHA-256 {grid.source_sha256}")
    if manifest.get("units") is None:
        st.warning("The source field units are undocumented; errors and targets use the source numeric values without physical interpretation.")
    st.info("Residuals compare reconstructed values with this supplied snapshot. They are reconstruction differences, not observed NOAA forecast accuracy.")
    identity_problems = _verify_run_identity(_read_json(run / "config.json"), manifest,
                                             candidates, summaries)
    if identity_problems:
        st.error("Run identity mismatch: " + ", ".join(identity_problems))
    else:
        st.success("Selected run checksum and forecast-valid time agree across config, manifest, candidate CSV and summary CSV.")
    uniform_row, adaptive_row = choice["uniform"], choice["adaptive"]
    if choice["kind"] == "budget":
        st.write(f"Fixed budget protocol: B={choice['summary']['sample_budget']}; actual uniform/adaptive sample counts {choice['summary']['uniform_actual_samples']}/{choice['summary']['adaptive_actual_samples']}; count mismatch {choice['summary']['count_mismatch']} ({float(choice['summary']['relative_mismatch'])*100:.2f}%); status **{choice['summary']['budget_match_status']}**.")
    else:
        st.write(f"Fixed-error target: {target:g} source numeric units. Selected candidates are minimum-sample passing candidates among tested settings; target achieved uniform/adaptive: {uniform_row['achieved_target']}/{adaptive_row['achieved_target']}.")
    metrics = payload["metrics"]
    sizes = payload["sizes"]
    columns = st.columns(2)
    for column, method, row, report in ((columns[0], "Uniform", uniform_row, metrics.uniform),
                                        (columns[1], "Adaptive", adaptive_row, metrics.adaptive)):
        with column:
            st.subheader(method)
            metric_columns = st.columns(3)
            for widget, label, value in zip(metric_columns, ("MAE", "MaxError", "RMSE"),
                                            (report.mae, report.max_error, report.rmse)):
                widget.metric(label, "—" if value is None else f"{value:.6g}")
            st.write(f"Retained distinct original locations: **{report.retained_sample_count:,}/{report.original_unique_valid_count:,}**")
            st.write(f"Sample reduction: **{report.sample_reduction_percent:.3f}%**; coverage **{report.prediction_count:,}/{report.evaluation_count:,} ({report.coverage*100:.2f}%)**")
            st.write(f"Complete representation: **{sizes[method.lower()]:,} bytes**; canonical denominator: {sizes['canonical']:,} bytes; canonical/method ratio: **{sizes['canonical']/sizes[method.lower()]:.5g}**")
            st.write(f"Candidate status: **{row['success_status']}**; target status: **{row['achieved_target'] or 'not applicable'}**; termination: **{row['termination_reason'] or 'not applicable'}**")
            if method == "Adaptive":
                st.write(f"Leaves: {payload['adaptive_tree'].leaf_count:,}; depth reached: {payload['adaptive_tree'].maximum_depth_reached:,}.")

    if choice["target"] is not None:
        st.caption("The target is evaluated as maximum absolute error with the saved numeric comparison margin; source units are undocumented.")
    checks = _verification_rows(payload, uniform_row, adaptive_row)
    mismatches = [name for name, _, passed in checks if not passed]
    mismatches.extend(_verify_summary_pair(choice))
    if mismatches:
        st.error("Saved-candidate verification discrepancy: " + ", ".join(mismatches))
    else:
        st.success("Displayed MAE, MaxError, RMSE, coverage, sample counts, archive bytes, compression ratios and target state match the selected candidate CSV rows; input checksum matches the run manifest.")

    st.subheader("Original field and matching reconstructions")
    grid_low = min(float(value) for row in grid.values for value in row if value is not None)
    grid_high = max(float(value) for row in grid.values for value in row if value is not None)
    context_figures = (
        _set_heatmap_scale(build_original_figure(grid), grid_low, grid_high),
        _set_heatmap_scale(build_uniform_reconstruction_figure(
            payload["uniform_selection"], payload["uniform_reconstruction"]), grid_low, grid_high),
        _set_heatmap_scale(build_quadtree_reconstruction_figure(
            payload["adaptive_tree"], payload["adaptive_reconstruction"]), grid_low, grid_high),
    )
    map_layout = st.radio("Map layout", ("Side by side", "Stacked panels"), horizontal=True,
                          key="error_map_layout")
    context_labels = ["Original", "Uniform", "Adaptive"]
    if map_layout == "Side by side":
        context_comparison = compose_comparison_maps(list(context_figures), context_labels,
            value_range=(grid_low, grid_high), colorbar_title=grid.units or "Source values (units undocumented)")
        _plotly_component(context_comparison, key=f"error-context-{run_id}-{choice['uniform_id']}-{choice['adaptive_id']}", height=520)
    else:
        for figure, label in zip(context_figures, context_labels):
            st.markdown(f"#### {label}")
            _plotly_component(figure, key=f"error-context-{run_id}-{choice['uniform_id']}-{choice['adaptive_id']}-{label}", height=580)
    st.caption(f"These maps cover the same {len(grid.latitudes)} × {len(grid.longitudes)} original grid, with shared value scale {grid_low:g} to {grid_high:g} ({grid.units or 'units undocumented'}).")
    st.caption("Longitude is normalized to [−180°, 180°). The unprojected coordinate view distorts distance and area; source pole-row values remain longitude-indexed.")

    absolute = st.toggle("Show absolute error (off = signed residual)", value=True, key="phase7b_absolute_error")
    reconstructions = (payload["uniform_reconstruction"], payload["adaptive_reconstruction"])
    errors = [abs(float(rec.values[iy][ix]) - float(grid.values[iy][ix]))
              for rec in reconstructions for iy, row in enumerate(grid.values)
              for ix, truth in enumerate(row)
              if truth is not None and rec.values[iy][ix] is not None
              and rec.supported_mask[iy][ix]]
    shared_limit = max(errors, default=0.0)
    st.caption(f"Both error maps share the same {'0 to ' + format(shared_limit, '.6g') if absolute else format(-shared_limit, '.6g') + ' to ' + format(shared_limit, '.6g')} scale ({grid.units or 'units undocumented'}). Blank cells are missing truth or unsupported predictions.")
    figures = [
        _heatmap(grid, payload["uniform_reconstruction"], absolute=absolute,
                 limit=shared_limit, method="Uniform"),
        _heatmap(grid, payload["adaptive_reconstruction"], absolute=absolute,
                 limit=shared_limit, method="Adaptive"),
    ]
    if map_layout == "Side by side":
        scale_limit = max(shared_limit, 1e-12)
        signed_range = (-scale_limit, scale_limit) if not absolute else (0.0, scale_limit)
        error_comparison = compose_comparison_maps(figures, ["Uniform", "Adaptive"],
            value_range=signed_range, colorbar_title=f"{('Absolute error' if absolute else 'Signed residual')} ({grid.units or 'units undocumented'})")
        _plotly_component(error_comparison, key=f"errors-{run_id}-{choice['uniform_id']}-{choice['adaptive_id']}-{absolute}", height=560)
    else:
        for figure, method in zip(figures, ("uniform", "adaptive")):
            _plotly_component(figure, key=f"error-{run_id}-{choice['uniform_id']}-{choice['adaptive_id']}-{absolute}-{method}", height=580)


def _budget_table(summaries: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows = []
    for row in summaries:
        if row["protocol"] != "budget":
            continue
        rows.append({
            "Uniform stride": f"({row['uniform_stride_lat']}, {row['uniform_stride_lon']})",
            "Requested B": int(row["sample_budget"]),
            "Actual samples U/A": f"{row['uniform_actual_samples']} / {row['adaptive_actual_samples']}",
            "Mismatch": int(row["count_mismatch"]),
            "Mismatch %": 100 * float(row["relative_mismatch"]),
            "MAE U/A": f"{float(row['uniform_mae']):.4g} / {float(row['adaptive_mae']):.4g}",
            "MaxError U/A": f"{float(row['uniform_max_error']):.4g} / {float(row['adaptive_max_error']):.4g}",
            "RMSE U/A": f"{float(row['uniform_rmse']):.4g} / {float(row['adaptive_rmse']):.4g}",
            "Bytes U/A": f"{int(row['uniform_bytes']):,} / {int(row['adaptive_bytes']):,}",
            "Coverage U/A": f"{100*float(row['uniform_coverage']):.2f}% / {100*float(row['adaptive_coverage']):.2f}%",
            "Budget status": row["budget_match_status"],
        })
    return rows


def _fixed_error_table(summaries: list[dict[str, str]],
                       candidates_by_id: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    rows = []
    for row in summaries:
        if row["protocol"] != "fixed_error":
            continue
        candidate = candidates_by_id.get(row["selected_candidate_id"], {})
        rows.append({
            "Target (source units)": float(row["target_error"]),
            "Method": row["method"], "Selection": row["selection_type"],
            "Candidate": row["selected_candidate_id"],
            "Status": row["selection_status"],
            "Target achieved": candidate.get("achieved_target", "not tested"),
            "Actual samples": int(candidate["actual_samples"]) if candidate else None,
            "MaxError": _float(candidate.get("max_error")),
            "Complete bytes": int(candidate["file_bytes"]) if candidate else None,
            "Canonical/method ratio": _float(candidate.get("compression_ratio")),
            "Search seconds": _float(row["search_cost_seconds"]),
            "Selected build seconds": _float(row["selected_build_seconds"]),
            "Selected reconstruction seconds": _float(row["selected_reconstruction_seconds"]),
        })
    return rows


def _failed_and_unmatched(candidates: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows = []
    for row in candidates:
        failed = row.get("success_status") == "fail"
        unmatched = row.get("protocol") == "budget" and row.get("budget_match_status") != "matched"
        if not failed and not unmatched:
            continue
        rows.append({
            "Candidate": row["candidate_id"], "Protocol": row["protocol"],
            "Method": row["method"], "Target": row["target_error"],
            "Requested budget": row["sample_budget"],
            "Actual samples": row["actual_samples"], "MaxError": row["max_error"],
            "Target status": row["achieved_target"] or "not applicable",
            "Budget status": row["budget_match_status"] or "not applicable",
            "Reason": row["failure_reason"] or row["termination_reason"],
        })
    return rows


def _evidence_notes(manifest: dict[str, Any], config: dict[str, Any],
                    summaries: list[dict[str, str]]) -> list[str]:
    budget = [r for r in summaries if r["protocol"] == "budget"]
    fixed = [r for r in summaries if r["protocol"] == "fixed_error"
             and r["selection_type"] == "minimum_samples"]
    notes = []
    for row in budget:
        if row["budget_match_status"] != "matched":
            notes.append(f"Budget B={row['sample_budget']} was {row['budget_match_status']}: actual counts were {row['uniform_actual_samples']} uniform and {row['adaptive_actual_samples']} adaptive.")
    for target in sorted({r["target_error"] for r in fixed}, key=float):
        pair = {r["method"]: r for r in fixed if r["target_error"] == target}
        if set(pair) != {"uniform", "adaptive"}:
            continue
        u, a = pair["uniform"], pair["adaptive"]
        if u["selection_status"] != "best_passing_candidate_among_tested" or a["selection_status"] != "best_passing_candidate_among_tested":
            notes.append(f"At target {target}, at least one method had no passing tested candidate.")
        else:
            notes.append(f"At target {target}, selected minimum-sample candidates retained {u['selected_samples']} uniform versus {a['selected_samples']} adaptive locations; this comparison covers only tested settings.")
    note = config.get("budget_protocol", {}).get("candidate_note")
    if note:
        notes.append(note)
    if manifest.get("units") is None:
        notes.append("Error targets and residuals are in undocumented source numeric values, without physical units.")
    notes.append("All values describe reconstruction of one supplied snapshot, not forecast accuracy or general NOAA behavior.")
    return notes


def show_experimental_results(*, include_development: bool = False) -> None:
    st.title("Experimental results")
    run_id, kind, marker = _select_run(include_development=include_development)
    if not run_id:
        return
    run = RUNS_ROOT / run_id
    if kind.startswith("PARTIAL"):
        st.error("PARTIAL · interrupted run. This run is excluded from completed tables, figures and all completed-result observations.")
        st.write(marker.get("reason", "The run did not finish."))
        artifacts = marker.get("completed_candidate_artifacts", [])
        if artifacts:
            st.write("Artifacts saved before interruption:")
            st.dataframe(artifacts, hide_index=True, width="stretch")
        st.caption(marker.get("note", "No completed summary CSV is available for this partial run."))
        return
    if kind.startswith("INCOMPLETE"):
        st.warning(f"{kind}: this directory is not a completed results run and will not be treated as a leaderboard.")
        return
    required = (run / "manifest.json", run / "config.json", run / "candidates.csv", run / "experiment_results.csv")
    if not all(path.is_file() for path in required):
        st.warning("This run is missing one or more required saved files. No results are inferred.")
        return
    manifest, config = _read_json(run / "manifest.json"), _read_json(run / "config.json")
    candidates, summaries = _load_run_tables(run_id)
    if not candidates or not summaries:
        st.warning("This run has no candidate or summary rows. There is no leaderboard to display.")
        return
    if manifest.get("smoke_run") or manifest.get("source_kind") == "synthetic":
        st.warning("SYNTHETIC SMOKE RUN — these results validate the workflow only and are not NOAA findings.")
    else:
        st.success("COMPLETED NOAA RUN — saved candidate rows and summary tables loaded; no experiment computation was launched.")
    st.caption(f"Run `{run_id}` · {manifest.get('data_origin')} · {manifest.get('source_url') or manifest.get('input_path')} · forecast valid {manifest.get('selected_time')} · observation {manifest.get('observation_time')} · {manifest.get('variable_name', 'field')} · {manifest.get('units') or 'units undocumented'}")
    st.write(f"Input SHA-256: `{manifest.get('input_sha256')}`")
    with st.expander("Saved configuration and provenance"):
        st.json({"config": config, "manifest": manifest})
    if manifest.get("units") is None:
        st.warning("Source units are undocumented. Targets and errors are in native numeric values and are not physically calibrated.")
    st.info("These are reconstructions of one snapshot, not forecast accuracy.")

    st.subheader("Fixed-budget comparison")
    st.dataframe(_budget_table(summaries), hide_index=True, width="stretch")
    st.subheader("Fixed-error selections")
    st.caption("Rows show both minimum-sample and minimum-byte selections among tested candidates. A selected candidate is not implied where the status says no passing candidate.")
    by_id = _candidate_index(candidates)
    fixed_rows = _fixed_error_table(summaries, by_id)
    st.dataframe(fixed_rows, hide_index=True, width="stretch")
    problem_rows = _failed_and_unmatched(candidates)
    with st.expander(f"Failed targets and unmatched budgets ({len(problem_rows)})", expanded=True):
        st.dataframe(problem_rows, hide_index=True, width="stretch")

    st.subheader("Figures derived from saved CSVs")
    tabs = st.tabs(("MaxError vs samples", "Storage vs MaxError", "Processing time"))
    figure_builders = (build_error_vs_samples_figure, build_storage_vs_error_figure)
    titles = ("error-samples", "storage-error")
    for tab, builder, title in zip(tabs[:2], figure_builders, titles):
        with tab:
            _plotly_component(builder(candidates, manifest), key=f"results-{run_id}-{title}", height=620)
            st.caption("Marker shapes: crosses are failed/incomplete candidates; downward triangles are unmatched budgets; circles are other candidates.")
            if title == "storage-error":
                st.caption("Source errors remain on a linear scale, and representation bytes use decimal units on a logarithmic scale.")
    with tabs[2]:
        protocol = st.selectbox("Protocol", ["all", "budget", "fixed_error"], key="timing_protocol")
        targets = sorted({row.get("target_error", "") for row in candidates if row.get("protocol") == "fixed_error"}, key=float)
        target = st.selectbox("Fixed-error target", ["all", *targets], key="timing_target",
                              disabled=protocol == "budget")
        measurement = st.selectbox("Time measure", ["build_seconds", "reconstruction_seconds", "total_algorithm_seconds"],
            format_func=lambda value: {"build_seconds": "Build", "reconstruction_seconds": "Reconstruction", "total_algorithm_seconds": "Total algorithm (build + reconstruction)"}[value],
            key="timing_measure")
        timing_view = st.radio("Timing scale", ("Linear bars", "Log dot plot"), horizontal=True,
                               key="timing_scale")
        groups = timing_groups(candidates, protocol=protocol,
                               target="all" if protocol == "budget" else target)
        if not groups:
            st.info("No candidates match these timing filters.")
            return
        group = st.selectbox("Configuration page", groups, format_func=_group_label,
                             key="timing_group")
        timing_figure = build_timing_figure(candidates, manifest, measurement=measurement,
                                            protocol=protocol,
                                            target="all" if protocol == "budget" else target,
                                            group=group,
                                            view="log" if timing_view == "Log dot plot" else "linear")
        _plotly_component(timing_figure, key=f"results-{run_id}-timing-{protocol}-{target}-{measurement}-{timing_view}",
                          height=int(timing_figure["layout"].get("height", 620)))
        group_rows = [row for row in candidates if row["candidate_id"] in {
            item[0] for trace in timing_figure["data"] for item in trace["customdata"]}]
        timing_table = []
        for row in group_rows:
            def display_time(value: str) -> str:
                return "0 (recorded)" if float(value) == 0 else value
            timing_table.append({"Candidate ID": row["candidate_id"], "Method": row["method"].title(),
                "Parameters": row["parameters_json"],
                "Build seconds": display_time(row["build_seconds"]),
                "Reconstruction seconds": display_time(row["reconstruction_seconds"]),
                "Total algorithm seconds": display_time(row["total_algorithm_seconds"]),
                "Status": row["success_status"], "Budget match": row["budget_match_status"],
                "Failure reason": row["failure_reason"]})
        st.dataframe(timing_table, hide_index=True, width="stretch")
        zero_count = timing_figure["layout"]["meta"]["zero_count"]
        st.caption((f"Log view plots only positive times; {zero_count} recorded zero value(s) are not assigned artificial positions and remain listed exactly in the table. "
                    if timing_view == "Log dot plot" else "Bars use the recorded linear times; zero remains zero. ") +
                   "The table preserves the CSV timing values and complete parameters. Total algorithm time is build plus reconstruction; loading, serialization, round-trip verification and plotting are separate.")
    with st.expander(f"All candidate rows ({len(candidates)})"):
        st.dataframe(candidates, hide_index=True, width="stretch")
    st.caption("Figures are regenerated in memory from the selected run's saved candidates.csv and manifest; this does not rerun experiments or rewrite artifacts.")
    st.subheader("Evidence from these saved rows")
    for note in _evidence_notes(manifest, config, summaries):
        st.markdown(f"- {note}")
