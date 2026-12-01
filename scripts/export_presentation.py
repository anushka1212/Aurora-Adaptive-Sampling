"""Regenerate responsive standalone charts from one immutable saved run."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from src.error_metrics import evaluate_common_reconstructions
from src.interpolation import reconstruct_grid
from src.quadtree import reconstruct_quadtree_grid
from src.representation_io import load_canonical_grid, load_quadtree_result, load_uniform_selection
from src.results_figures import (build_error_vs_samples_figure, build_storage_vs_error_figure,
                                 build_summary_table_figure, build_timing_figure, timing_groups,
                                 _group_label)
from src.visualization import (build_original_figure, build_quadtree_mesh_figure,
                               build_quadtree_reconstruction_figure,
                               build_uniform_reconstruction_figure, compose_comparison_maps,
                               write_interactive_html)


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/runs/noaa_ovation_20261119_phase6b_v2"
OUT = ROOT / "results/presentation/phase8_visual_refresh"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
    candidates = read_csv(RUN / "candidates.csv")
    summaries = read_csv(RUN / "experiment_results.csv")
    grid = load_canonical_grid(RUN / "representations/canonical_original.aurora")
    uniform = load_uniform_selection(RUN / "representations/budget_s30_30_uniform.aurora")
    adaptive = load_quadtree_result(RUN / "representations/budget_s30_30_adaptive.aurora")
    ur = reconstruct_grid(uniform, longitude_coordinates=grid.longitudes, latitude_coordinates=grid.latitudes)
    ar = reconstruct_quadtree_grid(adaptive, longitude_coordinates=grid.longitudes, latitude_coordinates=grid.latitudes)
    evaluation = evaluate_common_reconstructions(grid, ur, ar,
        uniform_retained_sample_count=uniform.retained_sample_count, adaptive_tree=adaptive)
    for method, report in (("uniform", evaluation.uniform), ("adaptive", evaluation.adaptive)):
        recorded = next(row for row in candidates if row["candidate_id"] == f"budget_s30_30_{method}")
        checks = ((report.mae, recorded["mae"]), (report.max_error, recorded["max_error"]),
                  (report.rmse, recorded["rmse"]), (report.coverage, recorded["coverage"]))
        if any(actual is None or not math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-9)
               for actual, expected in checks):
            raise ValueError(f"Reconstructed {method} metrics disagree with candidate CSV")
        if report.retained_sample_count != int(recorded["actual_samples"]):
            raise ValueError(f"Reconstructed {method} sample count disagrees with candidate CSV")
    original = build_original_figure(grid)
    ufig = build_uniform_reconstruction_figure(uniform, ur)
    afig = build_quadtree_reconstruction_figure(adaptive, ar)
    low = min(float(v) for row in grid.values for v in row if v is not None)
    high = max(float(v) for row in grid.values for v in row if v is not None)
    for fig in (original, ufig, afig):
        for trace in fig["data"]:
            if trace.get("type") == "heatmap":
                trace["zmin"], trace["zmax"] = low, high
    comparison = compose_comparison_maps([original, ufig, afig],
        ["Original", "Uniform", "Adaptive"], value_range=(low, high),
        colorbar_title=grid.units or "Source values (units undocumented)")

    source = (f"NOAA SWPC OVATION snapshot · forecast valid {grid.selected_timestamp}; "
              f"observation {grid.observation_time}; SHA-256 {grid.source_sha256}. "
              "Source units are undocumented. Longitude normalized to [−180°, 180°); the unprojected view distorts distance and area.")
    map_disclosure = (source + " All original values are retained in this display. "
        "Reconstructions use only the saved representation; each compares one reconstruction of this snapshot. "
        "This does not measure forecast accuracy.")
    if -90.0 in grid.latitudes:
        south = grid.values[grid.latitudes.index(-90.0)]
        if len({value for value in south if value is not None}) > 1:
            map_disclosure += " The source South Pole row retains longitude-indexed values that vary by longitude."
    mesh_disclosure = (source + " Flat leaf colors summarize representative bilinear patch values; they are not the reconstructed field. "
        "Coarse/fine edges may be discontinuous. Depth has its own scale.")
    specs: list[tuple[str, dict, str, str]] = [
        ("original_field.html", original, "Original field", map_disclosure),
        ("uniform_reconstruction.html", ufig, "Uniform reconstruction", map_disclosure +
         f" Uniform strides ({uniform.stride_lat}, {uniform.stride_lon}); {uniform.retained_sample_count} distinct retained samples."),
        ("adaptive_reconstruction.html", afig, "Adaptive reconstruction", map_disclosure +
         f" Fixed-budget candidate B=84; {adaptive.retained_sample_count} retained samples, {adaptive.leaf_count} leaves; stored reconstruction from retained leaf corners."),
        ("adaptive_mesh_values.html", build_quadtree_mesh_figure(adaptive), "Adaptive mesh · patch value", mesh_disclosure),
        ("adaptive_mesh_depth.html", build_quadtree_mesh_figure(adaptive, color_by="depth"), "Adaptive mesh · depth", mesh_disclosure),
        ("field_comparison.html", comparison, "Original and reconstructions", map_disclosure + " Shared original-value scale across panels."),
        ("error_vs_samples.html", build_error_vs_samples_figure(candidates, manifest), "MaxError vs. retained samples",
         "Completed candidates from saved CSV; crosses indicate failed targets and triangles indicate unmatched budgets. Error values are in undocumented source units."),
        ("storage_vs_error.html", build_storage_vs_error_figure(candidates, manifest), "Stored bytes vs. MaxError",
         "Bytes are complete project representation sizes; denominator is canonical project archive bytes, not raw source JSON. Errors are in undocumented source units. Marker shapes: crosses are failed/incomplete candidates, triangles are unmatched budgets, circles are other candidates."),
        ("summary_tables.html", build_summary_table_figure(candidates, summaries, manifest), "Experiment summary table",
         "Selections are among tested configurations. Completed fixed-budget results cover tested coarser settings; the interrupted stride-10 B=684 attempt is partial and excluded."),
    ]
    for group in timing_groups(candidates):
        group_name = group.replace(":", "_").replace(".", "p")
        for measure, label in (("build_seconds", "build"), ("reconstruction_seconds", "reconstruction"),
                               ("total_algorithm_seconds", "total_algorithm")):
            for view in ("linear", "log"):
                figure = build_timing_figure(candidates, manifest, measurement=measure, group=group, view=view)
                zero_count = figure["layout"]["meta"]["zero_count"]
                specs.append((f"timing_{group_name}_{label}_{view}.html", figure,
                    f"{label.replace('_', ' ').title()} time · {_group_label(group)} · {view}",
                    "Candidates in this numeric target/budget group are shown. Candidate IDs, full parameters, exact recorded time "
                    "and status are available on hover. Total algorithm time is separate from components. "
                    f"Log view includes positive times; {zero_count} recorded zero value(s) are not assigned artificial positions."))

    expected_timing_names = {name for name, _, _, _ in specs if name.startswith("timing_")}
    for stale in OUT.glob("timing_*.html"):
        if stale.name not in expected_timing_names:
            stale.unlink()

    outputs = []
    for name, figure, title, caption in specs:
        height = f"{max(500, int(figure.get('layout', {}).get('height', 720)))}px"
        outputs.append(write_interactive_html(figure, OUT / name, caption=caption, page_title=title, height=height))
    generated = {
        "source_run": str(RUN.relative_to(ROOT)), "input_sha256": manifest["input_sha256"],
        "source_csv_sha256": {name: sha256(RUN / name) for name in
                              ("candidates.csv", "experiment_results.csv", "timing_repeats.csv", "manifest.json")},
        "selected_candidate_ids": ["budget_s30_30_uniform", "budget_s30_30_adaptive"],
        "displayed_pair_recomputed_metrics": {
            method: {"mae": report.mae, "max_error": report.max_error, "rmse": report.rmse,
                     "coverage": report.coverage, "retained_sample_count": report.retained_sample_count}
            for method, report in (("uniform", evaluation.uniform), ("adaptive", evaluation.adaptive))},
        "files": {path.name: sha256(path) for path in outputs},
        "note": "Presentation-only exports. The historical run and its figures, CSVs, manifest, representations and configurations are unchanged.",
    }
    (OUT / "presentation_manifest.json").write_text(json.dumps(generated, indent=2), encoding="utf-8")
    print(f"Wrote {len(outputs)} responsive HTML figures under {OUT}")
    print(f"Metrics recomputed from retained representations: {json.dumps(generated['displayed_pair_recomputed_metrics'], sort_keys=True)}")


if __name__ == "__main__":
    main()
