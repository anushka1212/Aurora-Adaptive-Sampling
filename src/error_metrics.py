"""Shared, fixed-mask evaluation for reduced field reconstructions."""

from __future__ import annotations

from dataclasses import dataclass
import argparse
from dataclasses import asdict
import math
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence, TypeVar

from .grid_processor import CanonicalGrid


T = TypeVar("T")


@dataclass(frozen=True)
class MetricReport:
    metric_status: str
    mae: float | None
    max_error: float | None
    rmse: float | None
    evaluation_count: int
    prediction_count: int
    coverage: float
    retained_sample_count: int
    original_unique_valid_count: int
    sample_reduction_percent: float | None
    target_error: float | None
    target_margin: float | None
    achieved_target: bool | None
    leaf_count: int | None = None
    maximum_depth: int | None = None
    adaptive_termination_reason: str | None = None
    build_seconds: float | None = None
    reconstruction_seconds: float | None = None
    weighting: str = "unique_valid_grid_locations; duplicate input rows share one location weight"


@dataclass(frozen=True)
class CommonEvaluation:
    evaluation_mask: tuple[tuple[bool, ...], ...]
    uniform: MetricReport
    adaptive: MetricReport


def timed_call(function: Callable[..., T], /, *args: Any, **kwargs: Any) -> tuple[T, float]:
    """Time one call with perf_counter; callers time build/reconstruct separately."""
    start = time.perf_counter()
    value = function(*args, **kwargs)
    return value, time.perf_counter() - start


def build_evaluation_mask(grid: CanonicalGrid) -> tuple[tuple[bool, ...], ...]:
    """Derive the common truth mask once, solely from finite valid source values."""
    ny, nx = len(grid.latitudes), len(grid.longitudes)
    if ny == 0 or nx == 0 or len(grid.values) != ny or len(grid.valid_mask) != ny:
        raise ValueError("canonical grid has empty or inconsistent truth dimensions")
    result = []
    for iy in range(ny):
        if len(grid.values[iy]) != nx or len(grid.valid_mask[iy]) != nx:
            raise ValueError(f"truth row {iy} does not match coordinate dimensions")
        result.append(tuple(
            bool(grid.valid_mask[iy][ix]) and grid.values[iy][ix] is not None
            and not isinstance(grid.values[iy][ix], bool)
            and isinstance(grid.values[iy][ix], (int, float))
            and math.isfinite(float(grid.values[iy][ix]))
            for ix in range(nx)
        ))
    return tuple(result)


def _validate_matrix(matrix: Sequence[Sequence[Any]], ny: int, nx: int, name: str) -> None:
    if len(matrix) != ny or any(len(row) != nx for row in matrix):
        raise ValueError(f"{name} shape does not match canonical truth grid {(ny, nx)}")


def _report(
    truth: Sequence[Sequence[float | None]],
    predictions: Sequence[Sequence[float | None]],
    prediction_mask: Sequence[Sequence[bool]],
    evaluation_mask: tuple[tuple[bool, ...], ...],
    *,
    retained_sample_count: int,
    target_error: float | None,
    leaf_count: int | None,
    maximum_depth: int | None,
    termination_reason: str | None,
    build_seconds: float | None,
    reconstruction_seconds: float | None,
    numerical_margin: float,
) -> MetricReport:
    if target_error is not None and (isinstance(target_error, bool) or not isinstance(target_error, (int, float))
                                     or not math.isfinite(float(target_error)) or target_error < 0):
        raise ValueError("target_error must be finite and nonnegative")
    if isinstance(numerical_margin, bool) or not isinstance(numerical_margin, (int, float)) or not math.isfinite(float(numerical_margin)) or numerical_margin < 0:
        raise ValueError("numerical_margin must be finite and nonnegative")
    ny, nx = len(evaluation_mask), len(evaluation_mask[0]) if evaluation_mask else 0
    _validate_matrix(truth, ny, nx, "truth")
    _validate_matrix(predictions, ny, nx, "predictions")
    _validate_matrix(prediction_mask, ny, nx, "prediction support mask")
    if isinstance(retained_sample_count, bool) or not isinstance(retained_sample_count, int) or retained_sample_count < 0:
        raise ValueError("retained_sample_count must be a nonnegative integer")
    valid_count = sum(sum(row) for row in evaluation_mask)
    if not valid_count:
        return MetricReport("no_valid_truth", None, None, None, 0, 0, 0.0,
                            retained_sample_count, 0, None, target_error, None, None,
                            leaf_count, maximum_depth, termination_reason, build_seconds, reconstruction_seconds)
    errors: list[float] = []
    predicted_count = 0
    for iy in range(ny):
        for ix in range(nx):
            if not evaluation_mask[iy][ix]:
                continue
            true_value = truth[iy][ix]
            if true_value is None or isinstance(true_value, bool) or not isinstance(true_value, (int, float)) or not math.isfinite(float(true_value)):
                raise ValueError(f"valid truth value at ({iy}, {ix}) must be finite numeric")
            prediction = predictions[iy][ix]
            supported = bool(prediction_mask[iy][ix]) and prediction is not None
            if supported and (isinstance(prediction, bool) or not isinstance(prediction, (int, float))
                              or not math.isfinite(float(prediction))):
                supported = False
            if not supported:
                continue
            predicted_count += 1
            errors.append(float(prediction) - float(true_value))
    coverage = predicted_count / valid_count
    reduction = 100.0 * (1.0 - retained_sample_count / valid_count)
    if predicted_count != valid_count:
        return MetricReport("incomplete_coverage", None, None, None, valid_count, predicted_count,
                            coverage, retained_sample_count, valid_count, reduction,
                            target_error, None, False if target_error is not None else None,
                            leaf_count, maximum_depth, termination_reason, build_seconds, reconstruction_seconds)
    absolute = [abs(error) for error in errors]
    mae = sum(absolute) / valid_count
    maximum = max(absolute)
    rmse = math.sqrt(sum(error * error for error in errors) / valid_count)
    if target_error is None:
        target_margin = None
        achieved = None
    else:
        target_margin = max(float(numerical_margin), 1e-12 * max(1.0, max(abs(float(truth[iy][ix]))
                            for iy in range(ny) for ix in range(nx) if evaluation_mask[iy][ix])))
        achieved = maximum <= float(target_error) + target_margin
    return MetricReport("complete", mae, maximum, rmse, valid_count, predicted_count, coverage,
                        retained_sample_count, valid_count, reduction, target_error, target_margin,
                        achieved, leaf_count, maximum_depth, termination_reason, build_seconds,
                        reconstruction_seconds)


def calculate_error_metrics(
    truth: Sequence[float | None],
    predictions: Sequence[float | None],
    *,
    valid_mask: Sequence[bool],
    prediction_mask: Sequence[bool],
    retained_sample_count: int = 0,
    target_error: float | None = None,
    numerical_margin: float = 0.0,
) -> MetricReport:
    """Evaluate aligned one-dimensional values; incomplete primary scores are None."""
    if not (len(truth) == len(predictions) == len(valid_mask) == len(prediction_mask)):
        raise ValueError("truth, prediction and mask lengths must match")
    return _report(
        (tuple(truth),), (tuple(predictions),), (tuple(bool(x) for x in prediction_mask),),
        (tuple(bool(x) for x in valid_mask),), retained_sample_count=retained_sample_count,
        target_error=target_error, leaf_count=None, maximum_depth=None,
        termination_reason=None, build_seconds=None, reconstruction_seconds=None,
        numerical_margin=numerical_margin,
    )


def main(argv: list[str] | None = None) -> int:
    """Run one matched-budget metric/storage smoke example (not a parameter sweep)."""
    parser = argparse.ArgumentParser(description="Evaluate one uniform/adaptive matched-budget example.")
    parser.add_argument("--input", required=True, help="Inspected original field JSON path")
    parser.add_argument("--output-dir", required=True, help="Fresh directory for decoder archives and metric JSON")
    parser.add_argument("--stride-lat", type=int, default=60)
    parser.add_argument("--stride-lon", type=int, default=60)
    parser.add_argument("--sample-budget", type=int, help="Defaults to the uniform retained sample count")
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--target-error", type=float)
    args = parser.parse_args(argv)

    from .data_loader import load_raw_field
    from .grid_processor import process_grid
    from .interpolation import reconstruct_grid
    from .quadtree import build_budget_quadtree, reconstruct_quadtree_grid
    from .representation_io import (
        compare_representation_sizes, save_canonical_grid, save_quadtree_result,
        save_uniform_selection,
    )
    from .uniform_sampling import select_uniform

    synthetic = "synthetic" in Path(args.input).parts
    field = load_raw_field(args.input, source_url=None if synthetic else
                           "https://services.swpc.noaa.gov/json/ovation_aurora_latest.json")
    grid = process_grid(field)
    uniform, uniform_build = timed_call(select_uniform, grid,
                                        stride_lat=args.stride_lat, stride_lon=args.stride_lon)
    uniform_reconstruction, uniform_reconstruction_time = timed_call(
        reconstruct_grid, uniform, longitude_coordinates=grid.longitudes,
        latitude_coordinates=grid.latitudes,
    )
    budget = uniform.retained_sample_count if args.sample_budget is None else args.sample_budget
    adaptive, adaptive_build = timed_call(build_budget_quadtree, grid,
                                          sample_budget=budget, max_depth=args.max_depth)
    adaptive_reconstruction, adaptive_reconstruction_time = timed_call(
        reconstruct_quadtree_grid, adaptive, longitude_coordinates=grid.longitudes,
        latitude_coordinates=grid.latitudes,
    )
    evaluation = evaluate_common_reconstructions(
        grid, uniform_reconstruction, adaptive_reconstruction,
        uniform_retained_sample_count=uniform.retained_sample_count, adaptive_tree=adaptive,
        target_error=args.target_error, uniform_build_seconds=uniform_build,
        uniform_reconstruction_seconds=uniform_reconstruction_time,
        adaptive_build_seconds=adaptive_build,
        adaptive_reconstruction_seconds=adaptive_reconstruction_time,
    )
    output = Path(args.output_dir)
    original_path = save_canonical_grid(output / "canonical_original.aurora", grid)
    uniform_path = save_uniform_selection(output / "uniform_retained.aurora", uniform)
    adaptive_path = save_quadtree_result(output / "adaptive_retained.aurora", adaptive)
    original_bytes = original_path.stat().st_size
    payload = {
        "data_origin": grid.data_origin,
        "source_sha256": grid.source_sha256,
        "selected_timestamp": grid.selected_timestamp,
        "observation_time": grid.observation_time,
        "variable_name": grid.variable_name,
        "units": grid.units,
        "raw_json_bytes_provenance_only": grid.source_size_bytes,
        "sample_budget": budget,
        "uniform_stride": [args.stride_lat, args.stride_lon],
        "uniform": asdict(evaluation.uniform),
        "adaptive": asdict(evaluation.adaptive),
        "representation_sizes": {
            "canonical_original": {"path": str(original_path), "file_bytes": original_bytes},
            "uniform": asdict(compare_representation_sizes(original_path, uniform_path)),
            "adaptive": asdict(compare_representation_sizes(original_path, adaptive_path)),
        },
        "interpretation": "Reconstruction fidelity on this one NOAA snapshot; not forecast accuracy.",
    }
    metrics_path = output / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"Saved one-run metrics and three decoder-complete archives under {output}")
    return 0


def evaluate_common_reconstructions(
    grid: CanonicalGrid,
    uniform: Any,
    adaptive: Any,
    *,
    uniform_retained_sample_count: int,
    adaptive_tree: Any,
    target_error: float | None = None,
    numerical_margin: float = 0.0,
    uniform_build_seconds: float | None = None,
    uniform_reconstruction_seconds: float | None = None,
    adaptive_build_seconds: float | None = None,
    adaptive_reconstruction_seconds: float | None = None,
) -> CommonEvaluation:
    """Evaluate both reconstructions against one mask derived from original data."""
    evaluation_mask = build_evaluation_mask(grid)
    ny, nx = len(grid.latitudes), len(grid.longitudes)
    for name, reconstruction in (("uniform", uniform), ("adaptive", adaptive)):
        if tuple(reconstruction.latitudes) != tuple(grid.latitudes) or tuple(reconstruction.longitudes) != tuple(grid.longitudes):
            raise ValueError(f"{name} reconstruction coordinates do not align with original locations")
        _validate_matrix(reconstruction.values, ny, nx, f"{name} predictions")
        _validate_matrix(reconstruction.supported_mask, ny, nx, f"{name} support mask")
    truth = grid.values
    uniform_report = _report(
        truth, uniform.values, uniform.supported_mask, evaluation_mask,
        retained_sample_count=uniform_retained_sample_count, target_error=target_error,
        leaf_count=None, maximum_depth=None, termination_reason=None,
        build_seconds=uniform_build_seconds, reconstruction_seconds=uniform_reconstruction_seconds,
        numerical_margin=numerical_margin,
    )
    adaptive_report = _report(
        truth, adaptive.values, adaptive.supported_mask, evaluation_mask,
        retained_sample_count=adaptive_tree.retained_sample_count, target_error=target_error,
        leaf_count=adaptive_tree.leaf_count, maximum_depth=adaptive_tree.maximum_depth_reached,
        termination_reason=(adaptive_tree.budget_termination_reason or
                            ("target_met" if adaptive_tree.target_met else "target_unmet")),
        build_seconds=adaptive_build_seconds, reconstruction_seconds=adaptive_reconstruction_seconds,
        numerical_margin=numerical_margin,
    )
    return CommonEvaluation(evaluation_mask, uniform_report, adaptive_report)


if __name__ == "__main__":
    raise SystemExit(main())
