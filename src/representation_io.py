"""Versioned, uncompressed ZIP containers for decoder-complete representations.

The archive stores UTF-8 JSON entries with ZIP_STORED (no compression), using
only the standard library. JSON numbers round-trip through Python's float64
binary floats and null marks missing values; no pickle or NumPy is required.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
from zipfile import ZIP_STORED, ZipFile

from .grid_processor import CanonicalGrid
from .quadtree import CornerReference, OriginalSample, QuadNode, QuadtreeResult
from .uniform_sampling import UniformSelection


FORMAT_VERSION = 1
ENTRY_NAME = "representation.json"


@dataclass(frozen=True)
class RepresentationSize:
    path: str
    file_bytes: int
    canonical_original_bytes: int
    compression_ratio: float


def _write(path: str | Path, representation_type: str, payload: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    document = {"format_version": FORMAT_VERSION, "representation_type": representation_type, **payload}
    encoded = json.dumps(document, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":"), sort_keys=True).encode("utf-8")
    with ZipFile(out, mode="w", compression=ZIP_STORED) as archive:
        archive.writestr(ENTRY_NAME, encoded, compress_type=ZIP_STORED)
    return out


def _read(path: str | Path, representation_type: str) -> dict[str, Any]:
    try:
        with ZipFile(path, mode="r") as archive:
            if archive.namelist() != [ENTRY_NAME]:
                raise ValueError("representation archive must contain exactly one JSON payload")
            value = json.loads(archive.read(ENTRY_NAME).decode("utf-8"))
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid representation archive {path}: {exc}") from exc
    if value.get("format_version") != FORMAT_VERSION or value.get("representation_type") != representation_type:
        raise ValueError(f"unsupported {representation_type} representation format")
    return value


def save_canonical_grid(path: str | Path, grid: CanonicalGrid) -> Path:
    return _write(path, "canonical", {
        "latitudes": grid.latitudes, "longitudes": grid.longitudes, "values": grid.values,
        "valid_mask": grid.valid_mask, "original_rows": grid.original_rows,
        "original_longitudes": grid.original_longitudes,
        "selected_timestamp": grid.selected_timestamp, "observation_time": grid.observation_time,
        "variable_name": grid.variable_name, "units": grid.units, "source_path": grid.source_path,
        "source_url": grid.source_url, "source_sha256": grid.source_sha256,
        "source_size_bytes": grid.source_size_bytes, "data_origin": grid.data_origin,
        "longitude_convention": grid.longitude_convention,
        "longitude_periodic": grid.longitude_periodic,
        "virtual_seam_longitude": grid.virtual_seam_longitude,
    })


def load_canonical_grid(path: str | Path) -> CanonicalGrid:
    value = _read(path, "canonical")
    return CanonicalGrid(
        latitudes=tuple(float(x) for x in value["latitudes"]),
        longitudes=tuple(float(x) for x in value["longitudes"]),
        values=tuple(tuple(None if x is None else float(x) for x in row) for row in value["values"]),
        valid_mask=tuple(tuple(bool(x) for x in row) for row in value["valid_mask"]),
        original_rows=tuple(tuple(tuple(int(x) for x in cell) for cell in row) for row in value["original_rows"]),
        original_longitudes=tuple(tuple(tuple(float(x) for x in cell) for cell in row)
                                  for row in value["original_longitudes"]),
        selected_timestamp=value["selected_timestamp"], observation_time=value["observation_time"],
        variable_name=value["variable_name"], units=value["units"], source_path=value["source_path"],
        source_url=value["source_url"], source_sha256=value["source_sha256"],
        source_size_bytes=int(value["source_size_bytes"]), data_origin=value["data_origin"],
        longitude_convention=value["longitude_convention"], longitude_periodic=bool(value["longitude_periodic"]),
        virtual_seam_longitude=value["virtual_seam_longitude"],
    )


def save_uniform_selection(path: str | Path, selection: UniformSelection) -> Path:
    return _write(path, "uniform", {
        "stride_lat": selection.stride_lat, "stride_lon": selection.stride_lon,
        "latitude_indices": selection.latitude_indices, "longitude_indices": selection.longitude_indices,
        "latitudes": selection.latitudes, "longitudes": selection.longitudes, "values": selection.values,
        "valid_mask": selection.valid_mask, "sample_ids": selection.sample_ids,
        "original_rows": selection.original_rows, "source_longitudes": selection.source_longitudes,
        "selected_slots": selection.selected_slots, "invalid_selected_slots": selection.invalid_selected_slots,
        "retained_sample_count": selection.retained_sample_count,
        "appended_latitude_boundary": selection.appended_latitude_boundary,
        "appended_longitude_boundary": selection.appended_longitude_boundary,
        "latitude_intervals": selection.latitude_intervals, "longitude_intervals": selection.longitude_intervals,
        "periodic_longitude": selection.periodic_longitude,
        "virtual_seam_longitude": selection.virtual_seam_longitude,
        "virtual_seam_values": selection.virtual_seam_values,
        "virtual_seam_valid_mask": selection.virtual_seam_valid_mask,
        "virtual_seam_sample_ids": selection.virtual_seam_sample_ids,
        "coordinate_convention": selection.coordinate_convention,
        "selected_timestamp": selection.selected_timestamp, "variable_name": selection.variable_name,
        "units": selection.units, "source_path": selection.source_path, "source_url": selection.source_url,
        "source_sha256": selection.source_sha256, "data_origin": selection.data_origin,
    })


def load_uniform_selection(path: str | Path) -> UniformSelection:
    value = _read(path, "uniform")
    return UniformSelection(
        stride_lat=int(value["stride_lat"]), stride_lon=int(value["stride_lon"]),
        latitude_indices=tuple(int(x) for x in value["latitude_indices"]),
        longitude_indices=tuple(int(x) for x in value["longitude_indices"]),
        latitudes=tuple(float(x) for x in value["latitudes"]),
        longitudes=tuple(float(x) for x in value["longitudes"]),
        values=tuple(tuple(None if x is None else float(x) for x in row) for row in value["values"]),
        valid_mask=tuple(tuple(bool(x) for x in row) for row in value["valid_mask"]),
        sample_ids=tuple(tuple(None if x is None else int(x) for x in row) for row in value["sample_ids"]),
        original_rows=tuple(tuple(tuple(int(x) for x in cell) for cell in row) for row in value["original_rows"]),
        source_longitudes=tuple(tuple(tuple(float(x) for x in cell) for cell in row)
                                for row in value["source_longitudes"]),
        selected_slots=int(value["selected_slots"]), invalid_selected_slots=int(value["invalid_selected_slots"]),
        retained_sample_count=int(value["retained_sample_count"]),
        appended_latitude_boundary=bool(value["appended_latitude_boundary"]),
        appended_longitude_boundary=bool(value["appended_longitude_boundary"]),
        latitude_intervals=tuple(float(x) for x in value["latitude_intervals"]),
        longitude_intervals=tuple(float(x) for x in value["longitude_intervals"]),
        periodic_longitude=bool(value["periodic_longitude"]),
        virtual_seam_longitude=value["virtual_seam_longitude"],
        virtual_seam_values=tuple(None if x is None else float(x) for x in value["virtual_seam_values"]),
        virtual_seam_valid_mask=tuple(bool(x) for x in value["virtual_seam_valid_mask"]),
        virtual_seam_sample_ids=tuple(None if x is None else int(x) for x in value["virtual_seam_sample_ids"]),
        coordinate_convention=value["coordinate_convention"], selected_timestamp=value["selected_timestamp"],
        variable_name=value["variable_name"], units=value["units"], source_path=value["source_path"],
        source_url=value["source_url"], source_sha256=value["source_sha256"], data_origin=value["data_origin"],
    )


def _node_payload(node: QuadNode) -> dict[str, Any]:
    return {
        "index_bounds": node.index_bounds, "geographic_bounds": node.geographic_bounds,
        "depth": node.depth,
        "corner_references": [{
            "sample_id": ref.sample_id, "grid_index": ref.grid_index, "longitude": ref.longitude,
            "latitude": ref.latitude, "value": ref.value, "valid": ref.valid,
        } for ref in node.corner_references],
        "corner_values": node.corner_values, "max_residual": node.max_residual,
        "valid_noncorner_count": node.valid_noncorner_count,
        "missing_noncorner_count": node.missing_noncorner_count,
        "unscored_noncorner_count": node.unscored_noncorner_count,
        "support_complete": node.support_complete, "was_subdivided": node.was_subdivided,
        "termination_reason": node.termination_reason, "tolerance_met": node.tolerance_met,
        "children": [_node_payload(child) for child in node.children],
    }


def save_quadtree_result(path: str | Path, tree: QuadtreeResult) -> Path:
    registry = [{
        "sample_id": item.sample_id, "original_row_ids": item.original_row_ids,
        "grid_index": item.grid_index, "longitude": item.longitude, "latitude": item.latitude,
        "value": item.value, "valid": item.valid,
    } for item in tree.sample_registry]
    return _write(path, "adaptive", {
        "root": _node_payload(tree.root), "tolerance": tree.tolerance, "max_depth": tree.max_depth,
        "sample_registry": registry, "retained_sample_ids": tree.retained_sample_ids,
        "retained_sample_count": tree.retained_sample_count,
        "unique_original_locations_examined": tree.unique_original_locations_examined,
        "unique_input_observations_examined": tree.unique_input_observations_examined,
        "unique_validation_locations_examined": tree.unique_validation_locations_examined,
        "data_origin": tree.data_origin, "selected_timestamp": tree.selected_timestamp,
        "source_sha256": tree.source_sha256, "variable_name": tree.variable_name, "units": tree.units,
        "source_path": tree.source_path, "source_url": tree.source_url,
        "longitude_periodic": tree.longitude_periodic, "requested_budget": tree.requested_budget,
        "budget_termination_reason": tree.budget_termination_reason, "unused_budget": tree.unused_budget,
    })


def _node_from_payload(value: dict[str, Any]) -> QuadNode:
    refs = tuple(CornerReference(
        sample_id=ref["sample_id"], grid_index=tuple(int(x) for x in ref["grid_index"]),
        longitude=float(ref["longitude"]), latitude=float(ref["latitude"]), value=ref["value"],
        valid=bool(ref["valid"]),
    ) for ref in value["corner_references"])
    return QuadNode(
        index_bounds=tuple(int(x) for x in value["index_bounds"]),
        geographic_bounds=tuple(float(x) for x in value["geographic_bounds"]),
        depth=int(value["depth"]), corner_references=refs,
        corner_values=tuple(None if x is None else float(x) for x in value["corner_values"]),
        max_residual=None if value["max_residual"] is None else float(value["max_residual"]),
        valid_noncorner_count=int(value["valid_noncorner_count"]),
        missing_noncorner_count=int(value["missing_noncorner_count"]),
        unscored_noncorner_count=int(value["unscored_noncorner_count"]),
        support_complete=bool(value["support_complete"]), was_subdivided=bool(value["was_subdivided"]),
        termination_reason=value["termination_reason"], tolerance_met=bool(value["tolerance_met"]),
        children=tuple(_node_from_payload(child) for child in value["children"]),
    )


def load_quadtree_result(path: str | Path) -> QuadtreeResult:
    value = _read(path, "adaptive")
    registry = tuple(OriginalSample(
        sample_id=int(item["sample_id"]), original_row_ids=tuple(int(x) for x in item["original_row_ids"]),
        grid_index=tuple(int(x) for x in item["grid_index"]), longitude=float(item["longitude"]),
        latitude=float(item["latitude"]), value=item["value"], valid=bool(item["valid"]),
    ) for item in value["sample_registry"])
    return QuadtreeResult(
        root=_node_from_payload(value["root"]), tolerance=float(value["tolerance"]),
        max_depth=int(value["max_depth"]), sample_registry=registry,
        retained_sample_ids=tuple(int(x) for x in value["retained_sample_ids"]),
        retained_sample_count=int(value["retained_sample_count"]),
        unique_original_locations_examined=int(value["unique_original_locations_examined"]),
        unique_input_observations_examined=int(value["unique_input_observations_examined"]),
        unique_validation_locations_examined=int(value["unique_validation_locations_examined"]),
        data_origin=value["data_origin"], selected_timestamp=value["selected_timestamp"],
        source_sha256=value["source_sha256"], variable_name=value["variable_name"], units=value["units"],
        source_path=value["source_path"], source_url=value["source_url"],
        longitude_periodic=bool(value["longitude_periodic"]),
        requested_budget=value["requested_budget"],
        budget_termination_reason=value["budget_termination_reason"], unused_budget=value["unused_budget"],
    )


def representation_size(path: str | Path) -> int:
    return Path(path).stat().st_size


def compare_representation_sizes(original_path: str | Path, method_path: str | Path) -> RepresentationSize:
    """Compare actual uncompressed canonical-container bytes to method-container bytes."""
    original_bytes = representation_size(original_path)
    method_bytes = representation_size(method_path)
    return RepresentationSize(str(method_path), method_bytes, original_bytes,
                              original_bytes / method_bytes if method_bytes else float("inf"))
