"""Reproducible uniform/adaptive experiment protocols and per-run artifacts."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Iterable

from .data_loader import load_raw_field
from .error_metrics import MetricReport, build_evaluation_mask, calculate_error_metrics, timed_call
from .grid_processor import process_grid
from .interpolation import reconstruct_grid
from .quadtree import (
    QuadtreeResult, build_budget_quadtree, build_tolerance_quadtree,
    reconstruct_quadtree_grid,
)
from .representation_io import (
    compare_representation_sizes, load_quadtree_result, load_uniform_selection,
    save_canonical_grid, save_quadtree_result, save_uniform_selection,
)
from .uniform_sampling import select_uniform


CANDIDATE_FIELDS = (
    "candidate_id", "source_kind", "data_origin", "variable_name", "units", "input_path", "input_sha256", "source_url", "selected_time",
    "protocol", "method", "parameters_json", "uniform_stride_lat", "uniform_stride_lon",
    "tolerance", "max_depth", "target_error", "sample_budget", "actual_samples",
    "uniform_actual_samples", "adaptive_actual_samples", "count_mismatch", "relative_mismatch",
    "matching_threshold", "budget_match_status", "leaf_count", "maximum_depth", "mae", "max_error",
    "rmse", "coverage", "prediction_count", "evaluation_count", "sample_reduction_percent",
    "metric_status", "achieved_target", "success_status", "failure_reason", "file_bytes",
    "termination_reason", "canonical_original_bytes", "compression_ratio", "build_seconds", "reconstruction_seconds",
    "total_algorithm_seconds", "input_loading_seconds", "serialization_seconds", "plotting_seconds",
    "feature_region_name", "feature_evaluation_count", "feature_coverage", "feature_mae",
    "feature_max_error", "feature_rmse", "roundtrip_verified", "search_cost_seconds",
)
TIMING_FIELDS = ("candidate_id", "protocol", "method", "repetition", "is_warmup",
                 "build_seconds", "reconstruction_seconds", "total_algorithm_seconds")
SUMMARY_FIELDS = (
    "source_kind", "data_origin", "variable_name", "units", "input_path", "input_sha256", "selected_time",
    "protocol", "target_error", "sample_budget", "uniform_stride_lat", "uniform_stride_lon",
    "uniform_candidate_id", "adaptive_candidate_id", "uniform_actual_samples", "adaptive_actual_samples",
    "count_mismatch", "relative_mismatch", "matching_threshold", "budget_match_status",
    "uniform_mae", "uniform_max_error", "uniform_rmse", "uniform_coverage", "uniform_bytes",
    "adaptive_mae", "adaptive_max_error", "adaptive_rmse", "adaptive_coverage", "adaptive_bytes",
    "uniform_build_seconds", "uniform_reconstruction_seconds", "adaptive_build_seconds",
    "adaptive_reconstruction_seconds", "selection_type", "method", "selected_candidate_id",
    "selected_samples", "selected_bytes", "selection_status", "search_cost_seconds",
    "selected_build_seconds", "selected_reconstruction_seconds",
)


def budget_match_label(uniform_count: int, adaptive_count: int, budget: int,
                       threshold: float, *, full_coverage: bool = True) -> tuple[int, float, str]:
    mismatch = abs(uniform_count - adaptive_count)
    relative = mismatch / budget if budget > 0 else (0.0 if mismatch == 0 else math.inf)
    status = "matched" if full_coverage and relative <= threshold else (
        "unmatched_incomplete_coverage" if not full_coverage else "unmatched_count_mismatch"
    )
    return mismatch, relative, status


def select_fixed_error_candidates(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any] | None]:
    """Select tested passing candidates by samples and bytes, with stable ID ties."""
    passing = [row for row in rows if row.get("success_status") == "pass"]
    minimum_samples = min(passing, key=lambda r: (int(r["actual_samples"]), int(r["file_bytes"]), r["candidate_id"])) if passing else None
    minimum_bytes = min(passing, key=lambda r: (int(r["file_bytes"]), int(r["actual_samples"]), r["candidate_id"])) if passing else None
    return {"minimum_samples": minimum_samples, "minimum_bytes": minimum_bytes}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(__file__).resolve().parents[1] / path


def _validate_config(config: dict[str, Any]) -> None:
    required = ("input", "selected_time", "domain", "budget_protocol", "fixed_error_protocol",
                "budget_matching_threshold", "repetitions", "warmups", "output_policy")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"experiment config missing fields: {missing}")
    inp = config["input"]
    for key in ("path", "sha256", "source_kind"):
        if key not in inp:
            raise ValueError(f"experiment input config missing {key}")
    if config["output_policy"] != "refuse_existing":
        raise ValueError("output_policy must be 'refuse_existing'")
    reps, warmups = config["repetitions"], config["warmups"]
    if isinstance(reps, bool) or not isinstance(reps, int) or reps < 1:
        raise ValueError("repetitions must be a positive integer")
    if isinstance(warmups, bool) or not isinstance(warmups, int) or warmups < 0:
        raise ValueError("warmups must be a nonnegative integer")
    threshold = config["budget_matching_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("budget_matching_threshold must be in [0, 1]")
    if not config["budget_protocol"].get("uniform_strides"):
        raise ValueError("budget_protocol.uniform_strides must not be empty")
    fixed = config["fixed_error_protocol"]
    if not fixed.get("uniform_strides") or not fixed.get("targets") or not fixed.get("adaptive_candidates"):
        raise ValueError("fixed_error_protocol requires strides, targets and adaptive_candidates")


def _metric(grid: Any, mask: tuple[tuple[bool, ...], ...], reconstruction: Any,
            retained: int, *, target: float | None, tree: QuadtreeResult | None = None,
            build_seconds: float | None = None, reconstruction_seconds: float | None = None) -> MetricReport:
    if tuple(reconstruction.latitudes) != tuple(grid.latitudes) or tuple(reconstruction.longitudes) != tuple(grid.longitudes):
        raise ValueError("candidate reconstruction coordinates do not align with fixed original grid")
    flat = lambda matrix: tuple(value for row in matrix for value in row)
    report = calculate_error_metrics(
        flat(grid.values), flat(reconstruction.values), valid_mask=flat(mask),
        prediction_mask=flat(reconstruction.supported_mask), retained_sample_count=retained,
        target_error=target,
    )
    if tree is None:
        termination_reason = None
    elif tree.requested_budget is not None:
        termination_reason = tree.budget_termination_reason
    elif tree.target_met:
        termination_reason = "tolerance_met"
    else:
        termination_reason = ";".join(sorted({leaf.termination_reason for leaf in tree.leaves}))
    return replace(report, leaf_count=tree.leaf_count if tree else None,
                   maximum_depth=tree.maximum_depth_reached if tree else None,
                   adaptive_termination_reason=termination_reason,
                   build_seconds=build_seconds, reconstruction_seconds=reconstruction_seconds)


def _same_reconstruction(left: Any, right: Any, *, tolerance: float = 1e-12) -> bool:
    if (tuple(left.latitudes) != tuple(right.latitudes) or tuple(left.longitudes) != tuple(right.longitudes)
            or left.supported_mask != right.supported_mask):
        return False
    for row_a, row_b in zip(left.values, right.values):
        for a, b in zip(row_a, row_b):
            if a is None or b is None:
                if a is not b:
                    return False
            elif abs(float(a) - float(b)) > tolerance * max(1.0, abs(float(a)), abs(float(b))):
                return False
    return True


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


class ExperimentRunner:
    def __init__(self, config: dict[str, Any], output_dir: Path, *, input_path: Path,
                 source_hash: str, grid: Any, load_seconds: float):
        self.config = config
        self.output_dir = output_dir
        self.input_path = input_path
        self.source_hash = source_hash
        self.grid = grid
        self.load_seconds = load_seconds
        self.mask = build_evaluation_mask(grid)
        self.feature_region = config.get("feature_region")
        self.feature_mask: tuple[tuple[bool, ...], ...] | None = None
        if self.feature_region is not None:
            minimum = float(self.feature_region["latitude_abs_min"])
            maximum = float(self.feature_region["latitude_abs_max"])
            if minimum < 0 or maximum < minimum or maximum > 90:
                raise ValueError("feature region must satisfy 0 <= latitude_abs_min <= latitude_abs_max <= 90")
            self.feature_mask = tuple(tuple(
                bool(self.mask[iy][ix] and minimum <= abs(latitude) <= maximum)
                for ix in range(len(grid.longitudes))
            ) for iy, latitude in enumerate(grid.latitudes))
        self.candidates: list[dict[str, Any]] = []
        self.timings: list[dict[str, Any]] = []
        self.summaries: list[dict[str, Any]] = []
        self.search_cost = {"budget": 0.0, "fixed_error": 0.0}
        self.canonical_path: Path | None = None
        self.canonical_bytes = 0
        self.serialization_load_seconds = 0.0
        self.representations_dir = output_dir / "representations"

    def _candidate(self, *, candidate_id: str, protocol: str, method: str, parameters: dict[str, Any],
                   build_function: Any, reconstruct_function: Any, retained_count: int,
                   target: float | None, budget: int | None = None, stride: tuple[int, int] | None = None) -> dict[str, Any]:
        repetitions = int(self.config["repetitions"])
        warmups = int(self.config["warmups"])
        records: list[tuple[Any, Any, MetricReport, float, float]] = []
        all_algorithm_times: list[float] = []
        for repetition in range(warmups + repetitions):
            built, build_seconds = timed_call(build_function)
            reconstruction, reconstruction_seconds = timed_call(reconstruct_function, built)
            all_algorithm_times.append(build_seconds + reconstruction_seconds)
            tree = built if isinstance(built, QuadtreeResult) else None
            actual_count = tree.retained_sample_count if tree else built.retained_sample_count
            report = _metric(self.grid, self.mask, reconstruction, actual_count,
                             target=target, tree=tree, build_seconds=build_seconds,
                             reconstruction_seconds=reconstruction_seconds)
            warmup = repetition < warmups
            if not warmup:
                records.append((built, reconstruction, report, build_seconds, reconstruction_seconds))
            self.timings.append({
                "candidate_id": candidate_id, "protocol": protocol, "method": method,
                "repetition": repetition + 1, "is_warmup": warmup,
                "build_seconds": build_seconds, "reconstruction_seconds": reconstruction_seconds,
                "total_algorithm_seconds": build_seconds + reconstruction_seconds,
            })
        builds = [entry[3] for entry in records]
        reconstructions = [entry[4] for entry in records]
        totals = [a + b for a, b in zip(builds, reconstructions)]
        built, reconstruction, report, _, _ = records[-1]
        if builds:
            report = replace(report, build_seconds=statistics.median(builds),
                             reconstruction_seconds=statistics.median(reconstructions))
        parameter_text = json.dumps(parameters, sort_keys=True, separators=(",", ":"))
        artifact = self.representations_dir / f"{candidate_id}.aurora"
        if method == "uniform":
            _, serialization_seconds = timed_call(save_uniform_selection, artifact, built)
            loaded, load_seconds = timed_call(load_uniform_selection, artifact)
            verified = reconstruct_grid(loaded, longitude_coordinates=self.grid.longitudes,
                                        latitude_coordinates=self.grid.latitudes)
        else:
            _, serialization_seconds = timed_call(save_quadtree_result, artifact, built)
            loaded, load_seconds = timed_call(load_quadtree_result, artifact)
            verified = reconstruct_quadtree_grid(loaded, longitude_coordinates=self.grid.longitudes,
                                                 latitude_coordinates=self.grid.latitudes)
        self.serialization_load_seconds += serialization_seconds + load_seconds
        roundtrip = _same_reconstruction(reconstruction, verified)
        if not roundtrip:
            raise RuntimeError(f"saved reconstruction verification failed for {candidate_id}")
        size = compare_representation_sizes(self.canonical_path, artifact)
        feature_report = None
        if self.feature_mask is not None:
            flatten = lambda matrix: tuple(value for line in matrix for value in line)
            feature_report = calculate_error_metrics(
                flatten(self.grid.values), flatten(reconstruction.values),
                valid_mask=flatten(self.feature_mask),
                prediction_mask=flatten(reconstruction.supported_mask),
                retained_sample_count=report.retained_sample_count,
            )
        success = "pass" if target is not None and report.achieved_target is True else (
            "fail" if target is not None else ("complete" if report.metric_status == "complete" else "incomplete"))
        failure_reason = "" if success in {"pass", "complete"} else (
            report.metric_status if report.metric_status != "complete" else "target_not_met")
        if success == "fail" and report.adaptive_termination_reason:
            failure_reason = f"{failure_reason}:{report.adaptive_termination_reason}"
        row = {
            "candidate_id": candidate_id, "source_kind": self.config["input"]["source_kind"],
            "data_origin": self.grid.data_origin, "input_path": str(self.input_path),
            "variable_name": self.grid.variable_name, "units": self.grid.units or "",
            "input_sha256": self.source_hash, "source_url": self.config["input"].get("source_url"),
            "selected_time": self.grid.selected_timestamp,
            "protocol": protocol, "method": method, "parameters_json": parameter_text,
            "uniform_stride_lat": stride[0] if stride else "", "uniform_stride_lon": stride[1] if stride else "",
            "tolerance": parameters.get("tolerance", ""), "max_depth": parameters.get("max_depth", ""),
            "target_error": target if target is not None else "", "sample_budget": budget if budget is not None else "",
            "actual_samples": report.retained_sample_count, "uniform_actual_samples": "",
            "adaptive_actual_samples": "", "count_mismatch": "", "relative_mismatch": "",
            "matching_threshold": self.config["budget_matching_threshold"] if protocol == "budget" else "",
            "budget_match_status": "", "leaf_count": report.leaf_count if tree else "",
            "maximum_depth": report.maximum_depth if tree else "", "mae": report.mae,
            "max_error": report.max_error, "rmse": report.rmse, "coverage": report.coverage,
            "prediction_count": report.prediction_count, "evaluation_count": report.evaluation_count,
            "sample_reduction_percent": report.sample_reduction_percent,
            "metric_status": report.metric_status, "achieved_target": report.achieved_target,
            "success_status": success, "failure_reason": failure_reason,
            "termination_reason": report.adaptive_termination_reason or "",
            "file_bytes": size.file_bytes, "canonical_original_bytes": size.canonical_original_bytes,
            "compression_ratio": size.compression_ratio,
            "build_seconds": statistics.median(builds),
            "reconstruction_seconds": statistics.median(reconstructions),
            "total_algorithm_seconds": statistics.median(totals),
            "input_loading_seconds": self.load_seconds, "serialization_seconds": serialization_seconds,
            "plotting_seconds": 0.0, "roundtrip_verified": roundtrip,
            "feature_region_name": self.feature_region.get("name", "") if self.feature_region else "",
            "feature_evaluation_count": feature_report.evaluation_count if feature_report else "",
            "feature_coverage": feature_report.coverage if feature_report else "",
            "feature_mae": feature_report.mae if feature_report else "",
            "feature_max_error": feature_report.max_error if feature_report else "",
            "feature_rmse": feature_report.rmse if feature_report else "",
            "search_cost_seconds": "",
        }
        self.candidates.append(row)
        protocol_search_cost = sum(all_algorithm_times)
        self.search_cost[protocol] += protocol_search_cost
        return {"row": row, "object": built, "reconstruction": reconstruction,
                "report": report, "artifact": artifact}

    def _stride(self, pair: dict[str, Any] | list[Any]) -> tuple[int, int]:
        if isinstance(pair, dict):
            return int(pair["lat"]), int(pair["lon"])
        return int(pair[0]), int(pair[1])

    def run_budget_protocol(self) -> None:
        threshold = float(self.config["budget_matching_threshold"])
        for stride_spec in self.config["budget_protocol"]["uniform_strides"]:
            stride = self._stride(stride_spec)
            uniform_id = f"budget_s{stride[0]}_{stride[1]}_uniform"
            uniform = self._candidate(
                candidate_id=uniform_id, protocol="budget", method="uniform",
                parameters={"stride_lat": stride[0], "stride_lon": stride[1]},
                build_function=lambda s=stride: select_uniform(self.grid, stride_lat=s[0], stride_lon=s[1]),
                reconstruct_function=lambda selection: reconstruct_grid(
                    selection, longitude_coordinates=self.grid.longitudes, latitude_coordinates=self.grid.latitudes),
                retained_count=0, target=None, stride=stride,
            )
            budget = uniform["object"].retained_sample_count
            adaptive_id = f"budget_s{stride[0]}_{stride[1]}_adaptive"
            adaptive = self._candidate(
                candidate_id=adaptive_id, protocol="budget", method="adaptive",
                parameters={"sample_budget": budget, "max_depth": int(self.config["budget_protocol"]["max_depth"])},
                build_function=lambda b=budget: build_budget_quadtree(
                    self.grid, sample_budget=b, max_depth=int(self.config["budget_protocol"]["max_depth"])),
                reconstruct_function=lambda tree: reconstruct_quadtree_grid(
                    tree, longitude_coordinates=self.grid.longitudes, latitude_coordinates=self.grid.latitudes),
                retained_count=0, target=None, budget=budget,
            )
            mismatch, relative, status = budget_match_label(
                uniform["row"]["actual_samples"], adaptive["row"]["actual_samples"], budget, threshold,
                full_coverage=(uniform["row"]["coverage"] == 1 and adaptive["row"]["coverage"] == 1),
            )
            uniform["row"].update({"sample_budget": budget, "uniform_actual_samples": uniform["row"]["actual_samples"],
                                   "adaptive_actual_samples": adaptive["row"]["actual_samples"],
                                   "count_mismatch": mismatch, "relative_mismatch": relative,
                                   "budget_match_status": status})
            adaptive["row"].update({"uniform_actual_samples": uniform["row"]["actual_samples"],
                                    "adaptive_actual_samples": adaptive["row"]["actual_samples"],
                                    "count_mismatch": mismatch, "relative_mismatch": relative,
                                    "budget_match_status": status})
            self.summaries.append({
                "protocol": "budget", "sample_budget": budget,
                "uniform_stride_lat": stride[0], "uniform_stride_lon": stride[1],
                "uniform_candidate_id": uniform_id, "adaptive_candidate_id": adaptive_id,
                "uniform_actual_samples": uniform["row"]["actual_samples"],
                "adaptive_actual_samples": adaptive["row"]["actual_samples"],
                "count_mismatch": mismatch, "relative_mismatch": relative,
                "matching_threshold": threshold, "budget_match_status": status,
                "uniform_mae": uniform["row"]["mae"], "uniform_max_error": uniform["row"]["max_error"],
                "uniform_rmse": uniform["row"]["rmse"], "uniform_coverage": uniform["row"]["coverage"],
                "uniform_bytes": uniform["row"]["file_bytes"],
                "adaptive_mae": adaptive["row"]["mae"], "adaptive_max_error": adaptive["row"]["max_error"],
                "adaptive_rmse": adaptive["row"]["rmse"], "adaptive_coverage": adaptive["row"]["coverage"],
                "adaptive_bytes": adaptive["row"]["file_bytes"],
                "uniform_build_seconds": uniform["row"]["build_seconds"],
                "uniform_reconstruction_seconds": uniform["row"]["reconstruction_seconds"],
                "adaptive_build_seconds": adaptive["row"]["build_seconds"],
                "adaptive_reconstruction_seconds": adaptive["row"]["reconstruction_seconds"],
                "selection_type": "", "method": "", "selected_candidate_id": "",
                "selected_samples": "", "selected_bytes": "", "selection_status": "pair_summary",
                "search_cost_seconds": "", "selected_build_seconds": "",
                "selected_reconstruction_seconds": "",
            })

    def run_fixed_error_protocol(self) -> None:
        spec = self.config["fixed_error_protocol"]
        uniform_strides = [self._stride(pair) for pair in spec["uniform_strides"]]
        adaptive_configs = spec["adaptive_candidates"]
        for target_index, target in enumerate(spec["targets"]):
            candidate_rows: list[dict[str, Any]] = []
            for stride in uniform_strides:
                candidate_id = f"error_t{target_index}_u{stride[0]}_{stride[1]}"
                result = self._candidate(
                    candidate_id=candidate_id, protocol="fixed_error", method="uniform",
                    parameters={"stride_lat": stride[0], "stride_lon": stride[1]},
                    build_function=lambda s=stride: select_uniform(self.grid, stride_lat=s[0], stride_lon=s[1]),
                    reconstruct_function=lambda selection: reconstruct_grid(
                        selection, longitude_coordinates=self.grid.longitudes, latitude_coordinates=self.grid.latitudes),
                    retained_count=0, target=float(target), stride=stride,
                )
                candidate_rows.append(result["row"])
            for adaptive_index, candidate in enumerate(adaptive_configs):
                tolerance, depth = float(candidate["tolerance"]), int(candidate["max_depth"])
                candidate_id = f"error_t{target_index}_a{adaptive_index}_tol{tolerance:g}_d{depth}"
                result = self._candidate(
                    candidate_id=candidate_id, protocol="fixed_error", method="adaptive",
                    parameters={"tolerance": tolerance, "max_depth": depth},
                    build_function=lambda t=tolerance, d=depth: build_tolerance_quadtree(
                        self.grid, tolerance=t, max_depth=d),
                    reconstruct_function=lambda tree: reconstruct_quadtree_grid(
                        tree, longitude_coordinates=self.grid.longitudes, latitude_coordinates=self.grid.latitudes),
                    retained_count=0, target=float(target),
                )
                candidate_rows.append(result["row"])
            for method in ("uniform", "adaptive"):
                selected = select_fixed_error_candidates(row for row in candidate_rows if row["method"] == method)
                for selection_type, row in selected.items():
                    if row is None:
                        self.summaries.append({
                            "protocol": "fixed_error", "target_error": target, "method": method,
                            "selection_type": selection_type, "selection_status": "no_passing_candidate",
                            "search_cost_seconds": self.search_cost["fixed_error"],
                        })
                    else:
                        self.summaries.append({
                            "protocol": "fixed_error", "target_error": target, "method": method,
                            "selection_type": selection_type, "selected_candidate_id": row["candidate_id"],
                            "selected_samples": row["actual_samples"], "selected_bytes": row["file_bytes"],
                            "selection_status": "best_passing_candidate_among_tested",
                            "search_cost_seconds": self.search_cost["fixed_error"],
                            "selected_build_seconds": row["build_seconds"],
                            "selected_reconstruction_seconds": row["reconstruction_seconds"],
                        })
        for row in self.summaries:
            if row.get("protocol") == "fixed_error":
                row["search_cost_seconds"] = self.search_cost["fixed_error"]

    def run(self) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.representations_dir.mkdir()
        config_copy = json.loads(json.dumps(self.config))
        (self.output_dir / "config.json").write_text(json.dumps(config_copy, indent=2, sort_keys=True), encoding="utf-8")
        self.canonical_path, canonical_serialize = timed_call(
            save_canonical_grid, self.output_dir / "representations" / "canonical_original.aurora", self.grid
        )
        self.canonical_bytes = self.canonical_path.stat().st_size
        self.run_budget_protocol()
        self.run_fixed_error_protocol()
        for row in self.candidates:
            row["search_cost_seconds"] = self.search_cost[row["protocol"]]
        for row in self.summaries:
            row["search_cost_seconds"] = self.search_cost[row["protocol"]]
            row.update({"source_kind": self.config["input"]["source_kind"],
                        "data_origin": self.grid.data_origin, "variable_name": self.grid.variable_name,
                        "units": self.grid.units or "", "input_path": str(self.input_path),
                        "input_sha256": self.source_hash, "selected_time": self.grid.selected_timestamp})
        manifest = {
            "run_id": self.output_dir.name, "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_kind": self.config["input"]["source_kind"], "data_origin": self.grid.data_origin,
            "variable_name": self.grid.variable_name, "units": self.grid.units,
            "input_path": str(self.input_path), "input_sha256": self.source_hash,
            "configured_input_sha256": self.config["input"]["sha256"],
            "source_url": self.config["input"].get("source_url"),
            "selected_time": self.grid.selected_timestamp, "observation_time": self.grid.observation_time,
            "domain": {"latitude": [self.grid.latitudes[0], self.grid.latitudes[-1]],
                       "longitude": [self.grid.longitudes[0], self.grid.longitudes[-1]],
                       "periodic_longitude": self.grid.longitude_periodic,
                       "longitude_convention": self.grid.longitude_convention},
            "python_version": sys.version, "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": __import__("os").cpu_count(), "seed": self.config.get("seed"),
            "load_seconds": self.load_seconds, "canonical_serialization_seconds": canonical_serialize,
            "plotting_seconds": 0.0, "plotting_performed": False,
            "canonical_representation_bytes": self.canonical_bytes,
            "serialization_and_roundtrip_load_seconds": self.serialization_load_seconds,
            "feature_region": self.feature_region,
            "repetitions": self.config["repetitions"], "warmups": self.config["warmups"],
            "smoke_run": bool(self.config.get("smoke_run", False)),
        }
        (self.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        _write_csv(self.output_dir / "candidates.csv", CANDIDATE_FIELDS, self.candidates)
        _write_csv(self.output_dir / "timing_repeats.csv", TIMING_FIELDS, self.timings)
        _write_csv(self.output_dir / "experiment_results.csv", SUMMARY_FIELDS, self.summaries)
        return manifest


def run_experiments(config_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    config_file = Path(config_path).resolve()
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read experiment config {config_file}: {exc}") from exc
    _validate_config(config)
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing run directory: {output}")
    input_path = _project_path(config["input"]["path"])
    if not input_path.is_file():
        raise FileNotFoundError(f"experiment input does not exist: {input_path}")
    start = time.perf_counter()
    actual_hash = _sha256(input_path)
    if actual_hash.lower() != str(config["input"]["sha256"]).lower():
        raise ValueError(f"input SHA-256 mismatch: expected {config['input']['sha256']}, got {actual_hash}")
    raw = load_raw_field(input_path, source_url=config["input"].get("source_url"))
    grid = process_grid(raw)
    load_seconds = time.perf_counter() - start
    if grid.selected_timestamp != config["selected_time"]:
        raise ValueError(f"selected timestamp mismatch: expected {config['selected_time']}, got {grid.selected_timestamp}")
    domain = config["domain"]
    if (not math.isclose(grid.latitudes[0], float(domain["latitude"][0]))
            or not math.isclose(grid.latitudes[-1], float(domain["latitude"][1]))
            or not math.isclose(grid.longitudes[0], float(domain["longitude"][0]))
            or not math.isclose(grid.longitudes[-1], float(domain["longitude"][1]))
            or grid.longitude_periodic != bool(domain["periodic_longitude"])):
        raise ValueError("processed input domain does not match experiment configuration")
    if config["input"]["source_kind"] == "synthetic" and not grid.data_origin.lower().startswith("synthetic"):
        raise ValueError("synthetic experiment input must be labeled synthetic by its path")
    runner = ExperimentRunner(config, output, input_path=input_path, source_hash=actual_hash,
                              grid=grid, load_seconds=load_seconds)
    return runner.run()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run configured Aurora uniform/adaptive experiment protocols.")
    parser.add_argument("--config", required=True, help="JSON experiment configuration")
    parser.add_argument("--out", required=True, help="Fresh results/runs/RUN_ID directory; never overwritten")
    args = parser.parse_args(argv)
    manifest = run_experiments(args.config, args.out)
    print(f"Completed {'synthetic smoke' if manifest['smoke_run'] else 'configured'} run: {args.out}")
    print("Artifacts: config.json, manifest.json, candidates.csv, timing_repeats.csv, "
          "experiment_results.csv, and representations/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
