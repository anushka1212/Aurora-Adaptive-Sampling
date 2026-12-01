"""Tolerance and sample-budget Quadtree representations for a known field.

Construction reads the complete original field to check each candidate bilinear
patch at every valid non-corner grid location. It is offline representation
building, not a claim that fewer sensor measurements were acquired.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import math
from numbers import Real
from pathlib import Path
from typing import Sequence

from .grid_processor import CanonicalGrid, process_grid
from .interpolation import bilinear_interpolate_cell


IndexBounds = tuple[int, int, int, int]  # (latitude_min, latitude_max, longitude_min, longitude_max)
GeographicBounds = tuple[float, float, float, float]  # (longitude_min, latitude_min, longitude_max, latitude_max)


@dataclass(frozen=True)
class OriginalSample:
    sample_id: int
    original_row_ids: tuple[int, ...]
    grid_index: tuple[int, int]
    longitude: float
    latitude: float
    value: int | float | None
    valid: bool


@dataclass(frozen=True)
class CornerReference:
    sample_id: int | None
    grid_index: tuple[int, int]
    longitude: float
    latitude: float
    value: int | float | None
    valid: bool


@dataclass(frozen=True)
class QuadNode:
    index_bounds: IndexBounds
    geographic_bounds: GeographicBounds
    depth: int
    corner_references: tuple[CornerReference, CornerReference, CornerReference, CornerReference]
    corner_values: tuple[int | float | None, int | float | None, int | float | None, int | float | None]
    max_residual: float | None
    valid_noncorner_count: int
    missing_noncorner_count: int
    unscored_noncorner_count: int
    support_complete: bool
    was_subdivided: bool
    termination_reason: str
    tolerance_met: bool
    children: tuple[QuadNode, ...] = ()


@dataclass(frozen=True)
class QuadtreePrediction:
    value: float | None
    supported: bool
    status: str
    leaf_bounds: GeographicBounds | None
    leaf_depth: int | None
    leaf_max_residual: float | None
    leaf_tolerance_met: bool
    termination_reason: str


@dataclass(frozen=True)
class QuadtreeGridReconstruction:
    latitudes: tuple[float, ...]
    longitudes: tuple[float, ...]
    values: tuple[tuple[float | None, ...], ...]
    supported_mask: tuple[tuple[bool, ...], ...]
    statuses: tuple[tuple[str, ...], ...]
    leaf_depths: tuple[tuple[int | None, ...], ...]
    leaf_max_residuals: tuple[tuple[float | None, ...], ...]
    leaf_tolerance_met: tuple[tuple[bool, ...], ...]
    leaf_termination_reasons: tuple[tuple[str, ...], ...]
    tree_target_met: bool
    requested_tolerance: float
    retained_sample_count: int
    leaf_count: int
    maximum_depth: int


@dataclass(frozen=True)
class QuadtreeResult:
    root: QuadNode
    tolerance: float
    max_depth: int
    sample_registry: tuple[OriginalSample, ...]
    retained_sample_ids: tuple[int, ...]
    retained_sample_count: int
    unique_original_locations_examined: int
    unique_input_observations_examined: int
    unique_validation_locations_examined: int
    data_origin: str
    selected_timestamp: str
    source_sha256: str
    variable_name: str
    units: str | None
    source_path: str
    source_url: str | None
    longitude_periodic: bool
    requested_budget: int | None = None
    budget_termination_reason: str | None = None
    unused_budget: int | None = None

    @property
    def node_count(self) -> int:
        return sum(1 for _ in _walk(self.root))

    @property
    def leaves(self) -> tuple[QuadNode, ...]:
        return tuple(node for node in _walk(self.root) if not node.was_subdivided)

    @property
    def leaf_count(self) -> int:
        return len(self.leaves)

    @property
    def target_met(self) -> bool:
        return all(leaf.tolerance_met for leaf in self.leaves)

    @property
    def maximum_depth_reached(self) -> int:
        return max(node.depth for node in _walk(self.root))

    @property
    def final_error(self) -> float | None:
        """Maximum measured leaf residual, or None when any leaf is unscored."""
        residuals = [leaf.max_residual for leaf in self.leaves]
        if any(value is None for value in residuals):
            return None
        return max((float(value) for value in residuals), default=0.0)


def _walk(node: QuadNode):
    yield node
    for child in node.children:
        yield from _walk(child)


def _finite_coordinate(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _normalize_query(tree: QuadtreeResult, longitude: Real, latitude: Real) -> tuple[float | None, float | None, str | None]:
    x = _finite_coordinate(longitude, "longitude")
    y = _finite_coordinate(latitude, "latitude")
    x0, y0, x1, y1 = tree.root.geographic_bounds
    if y < y0 or y > y1:
        return None, None, "outside_latitude_domain"
    if tree.longitude_periodic:
        x = (x - x0) % 360.0 + x0
    elif x < x0 or x > x1:
        return None, None, "outside_longitude_domain"
    return x, y, None


def _axis_owned(
    value: float,
    lower: float,
    upper: float,
    domain_lower: float,
    domain_upper: float,
    *,
    periodic: bool = False,
) -> bool:
    if lower == upper:
        return value == lower
    if value < lower:
        return False
    if value < upper:
        return True
    # Split boundaries belong to the higher-index child. Include the outer
    # maximum for nonperiodic axes; periodic queries are normalized below it.
    return value == upper == domain_upper and not periodic


def _leaf_contains(tree: QuadtreeResult, leaf: QuadNode, x: float, y: float) -> bool:
    x0, y0, x1, y1 = tree.root.geographic_bounds
    lx0, ly0, lx1, ly1 = leaf.geographic_bounds
    return (
        _axis_owned(x, lx0, lx1, x0, x1, periodic=tree.longitude_periodic)
        and _axis_owned(y, ly0, ly1, y0, y1)
    )


def _find_owned_leaf(tree: QuadtreeResult, node: QuadNode, x: float, y: float) -> QuadNode | None:
    if not node.was_subdivided:
        return node if _leaf_contains(tree, node, x, y) else None
    matches = [child for child in node.children if _leaf_contains(tree, child, x, y)]
    if len(matches) > 1:
        raise ValueError("Quadtree leaves overlap under the configured boundary ownership rule")
    if not matches:
        return None
    return _find_owned_leaf(tree, matches[0], x, y)


def locate_leaf(tree: QuadtreeResult, longitude: Real, latitude: Real) -> QuadNode | None:
    """Find the unique owning leaf; internal split lines belong east/north.

    The nonperiodic outer maximum is included. Periodic longitude normalizes
    modulo 360, so the virtual seam is owned by the first longitude side.
    """
    x, y, status = _normalize_query(tree, longitude, latitude)
    if status is not None or x is None or y is None:
        return None
    return _find_owned_leaf(tree, tree.root, x, y)


def reconstruct_quadtree_point(
    tree: QuadtreeResult,
    longitude: Real,
    latitude: Real,
) -> QuadtreePrediction:
    """Reconstruct a point from the owning leaf's four stored supports only."""
    x, y, outside_status = _normalize_query(tree, longitude, latitude)
    if outside_status is not None or x is None or y is None:
        return QuadtreePrediction(None, False, outside_status or "outside_domain",
                                  None, None, None, False, "outside_domain")
    leaf = _find_owned_leaf(tree, tree.root, x, y)
    if leaf is None:
        return QuadtreePrediction(None, False, "no_leaf_owns_point", None, None, None,
                                  False, "tree_partition_gap")
    x0, y0, x1, y1 = leaf.geographic_bounds
    result = bilinear_interpolate_cell(
        x, y, x0=x0, x1=x1, y0=y0, y1=y1, corner_values=leaf.corner_values
    )
    if not result.supported:
        return QuadtreePrediction(None, False, result.status, leaf.geographic_bounds,
                                  leaf.depth, leaf.max_residual, leaf.tolerance_met,
                                  leaf.termination_reason)
    status = "reconstructed" if leaf.tolerance_met else "tolerance_unmet"
    return QuadtreePrediction(result.value, True, status, leaf.geographic_bounds,
                              leaf.depth, leaf.max_residual, leaf.tolerance_met,
                              leaf.termination_reason)


def reconstruct_quadtree_grid(
    tree: QuadtreeResult,
    *,
    longitude_coordinates: Sequence[Real],
    latitude_coordinates: Sequence[Real],
) -> QuadtreeGridReconstruction:
    """Reconstruct a Cartesian target grid without receiving original values."""
    longitudes = tuple(_finite_coordinate(x, "longitude") for x in longitude_coordinates)
    latitudes = tuple(_finite_coordinate(y, "latitude") for y in latitude_coordinates)
    predictions_by_row: list[tuple[QuadtreePrediction, ...]] = []
    for latitude in latitudes:
        predictions_by_row.append(tuple(
            reconstruct_quadtree_point(tree, longitude, latitude) for longitude in longitudes
        ))
    return QuadtreeGridReconstruction(
        latitudes=latitudes,
        longitudes=longitudes,
        values=tuple(tuple(p.value for p in row) for row in predictions_by_row),
        supported_mask=tuple(tuple(p.supported for p in row) for row in predictions_by_row),
        statuses=tuple(tuple(p.status for p in row) for row in predictions_by_row),
        leaf_depths=tuple(tuple(p.leaf_depth for p in row) for row in predictions_by_row),
        leaf_max_residuals=tuple(tuple(p.leaf_max_residual for p in row) for row in predictions_by_row),
        leaf_tolerance_met=tuple(tuple(p.leaf_tolerance_met for p in row) for row in predictions_by_row),
        leaf_termination_reasons=tuple(tuple(p.termination_reason for p in row) for row in predictions_by_row),
        tree_target_met=tree.target_met,
        requested_tolerance=tree.tolerance,
        retained_sample_count=tree.retained_sample_count,
        leaf_count=tree.leaf_count,
        maximum_depth=tree.maximum_depth_reached,
    )


def _validate_grid(grid: CanonicalGrid) -> None:
    ny, nx = len(grid.latitudes), len(grid.longitudes)
    if ny == 0 or nx == 0:
        raise ValueError("Quadtree input must have nonempty latitude and longitude axes")
    for name, axis in (("latitude", grid.latitudes), ("longitude", grid.longitudes)):
        if any(not math.isfinite(float(value)) for value in axis):
            raise ValueError(f"{name} coordinates must be finite")
        if any(b <= a for a, b in zip(axis, axis[1:])):
            raise ValueError(f"{name} coordinates must be strictly increasing")
    if len(grid.values) != ny or len(grid.valid_mask) != ny or len(grid.original_rows) != ny:
        raise ValueError("Quadtree grid row count does not match its latitude axis")
    for iy in range(ny):
        if len(grid.values[iy]) != nx or len(grid.valid_mask[iy]) != nx or len(grid.original_rows[iy]) != nx:
            raise ValueError(f"Quadtree grid row {iy} does not match its longitude axis")
        for ix in range(nx):
            value = grid.values[iy][ix]
            if grid.valid_mask[iy][ix]:
                if value is None or isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
                    raise ValueError(f"valid grid cell ({iy}, {ix}) must contain a finite numeric value")
    if grid.longitude_periodic:
        seam = grid.virtual_seam_longitude
        if (seam is None or not math.isfinite(seam) or len(grid.longitudes) < 2
                or seam <= grid.longitudes[-1]):
            raise ValueError("periodic grid must have a finite virtual seam beyond its final longitude")
        step = grid.longitudes[1] - grid.longitudes[0]
        if (not math.isclose(seam, grid.longitudes[-1] + step)
                or not math.isclose(seam - grid.longitudes[0], 360.0)):
            raise ValueError("periodic longitude bounds must close one regular 360-degree cycle")


def _validate_bounds(bounds: IndexBounds, *, ny: int, nx: int, periodic: bool) -> None:
    iy0, iy1, ix0, ix1 = bounds
    max_x = nx if periodic else nx - 1
    if not (0 <= iy0 <= iy1 < ny and 0 <= ix0 <= ix1 <= max_x):
        raise ValueError(f"invalid Quadtree index bounds {bounds!r} for grid shape {(ny, nx)}")


def _build_quadtree(
    grid: CanonicalGrid,
    *,
    tolerance: Real,
    max_depth: int,
    selected_splits: set[IndexBounds] | None = None,
) -> QuadtreeResult:
    """Build a deterministic tolerance tree using all valid non-corner nodes.

    Nodes split at midpoint grid indices. Two children are used on a terminal
    one-axis extension, where a strict four-child split is impossible; every
    child strictly reduces at least one index extent. Periodic longitude uses
    an endpoint at the virtual seam, aliased to longitude index zero.
    """
    if isinstance(tolerance, bool) or not isinstance(tolerance, Real) or not math.isfinite(float(tolerance)) or tolerance < 0:
        raise ValueError("tolerance must be a finite nonnegative real number")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError("max_depth must be a nonnegative integer")
    _validate_grid(grid)
    tolerance = float(tolerance)
    ny, nx = len(grid.latitudes), len(grid.longitudes)
    root_bounds = (0, ny - 1, 0, nx if grid.longitude_periodic else nx - 1)
    registry: dict[int, OriginalSample] = {}
    examined_locations: set[tuple[int, int]] = set()
    examined_rows: set[int] = set()
    validation_locations: set[tuple[int, int]] = set()

    def physical_x(ix: int) -> int:
        return 0 if grid.longitude_periodic and ix == nx else ix

    def longitude_at(ix: int) -> float:
        if grid.longitude_periodic and ix == nx:
            assert grid.virtual_seam_longitude is not None
            return grid.virtual_seam_longitude
        return grid.longitudes[ix]

    def corner_ref(iy: int, ix: int) -> CornerReference:
        _validate_bounds((iy, iy, ix, ix), ny=ny, nx=nx, periodic=grid.longitude_periodic)
        px = physical_x(ix)
        value = grid.values[iy][px]
        valid = bool(grid.valid_mask[iy][px]) and value is not None
        row_ids = grid.original_rows[iy][px]
        sample_id = row_ids[0] if row_ids else None
        examined_locations.add((iy, px))
        examined_rows.update(row_ids)
        if sample_id is not None:
            sample = OriginalSample(
                sample_id=sample_id,
                original_row_ids=tuple(row_ids),
                grid_index=(iy, px),
                longitude=grid.longitudes[px],
                latitude=grid.latitudes[iy],
                value=value,
                valid=valid,
            )
            previous = registry.get(sample_id)
            if previous is not None and previous.grid_index != sample.grid_index:
                raise ValueError(f"original sample ID {sample_id} maps to more than one grid location")
            registry[sample_id] = sample
        return CornerReference(
            sample_id=sample_id,
            grid_index=(iy, ix),
            longitude=longitude_at(ix),
            latitude=grid.latitudes[iy],
            value=value,
            valid=valid,
        )

    def build(bounds: IndexBounds, depth: int) -> QuadNode:
        _validate_bounds(bounds, ny=ny, nx=nx, periodic=grid.longitude_periodic)
        iy0, iy1, ix0, ix1 = bounds
        refs = (
            corner_ref(iy0, ix0),  # southwest
            corner_ref(iy0, ix1),  # southeast
            corner_ref(iy1, ix0),  # northwest
            corner_ref(iy1, ix1),  # northeast
        )
        values = tuple(ref.value if ref.valid else None for ref in refs)
        support_complete = all(ref.valid for ref in refs)
        has_valid_corner = any(ref.valid for ref in refs)
        geographic_bounds = (
            longitude_at(ix0), grid.latitudes[iy0], longitude_at(ix1), grid.latitudes[iy1]
        )

        corner_locations = {(iy0, ix0), (iy0, ix1), (iy1, ix0), (iy1, ix1)}
        valid_noncorner = missing_noncorner = unscored_noncorner = 0
        maximum = 0.0
        if support_complete:
            for iy in range(iy0, iy1 + 1):
                for ix in range(ix0, ix1 + 1):
                    if grid.longitude_periodic and ix == nx:
                        continue  # virtual seam is support, not a second observation
                    if (iy, ix) in corner_locations:
                        continue
                    validation_locations.add((iy, ix))
                    examined_locations.add((iy, ix))
                    row_ids = grid.original_rows[iy][ix]
                    examined_rows.update(row_ids)
                    value = grid.values[iy][ix]
                    if not grid.valid_mask[iy][ix] or value is None:
                        missing_noncorner += 1
                        continue
                    valid_noncorner += 1
                    prediction = bilinear_interpolate_cell(
                        longitude_at(ix),
                        grid.latitudes[iy],
                        x0=geographic_bounds[0], x1=geographic_bounds[2],
                        y0=geographic_bounds[1], y1=geographic_bounds[3],
                        corner_values=values,
                    )
                    if not prediction.supported or prediction.value is None:
                        unscored_noncorner += 1
                        continue
                    maximum = max(maximum, abs(float(prediction.value) - float(value)))
        else:
            # Inspect the region's original locations, but never report a zero
            # residual when the bilinear supports are incomplete.
            for iy in range(iy0, iy1 + 1):
                for ix in range(ix0, ix1 + 1):
                    if grid.longitude_periodic and ix == nx:
                        continue
                    if (iy, ix) in corner_locations:
                        continue
                    validation_locations.add((iy, ix))
                    examined_locations.add((iy, ix))
                    row_ids = grid.original_rows[iy][ix]
                    examined_rows.update(row_ids)
                    if grid.valid_mask[iy][ix] and grid.values[iy][ix] is not None:
                        valid_noncorner += 1
                        unscored_noncorner += 1
                    else:
                        missing_noncorner += 1
            maximum_residual: float | None = None
        if support_complete:
            maximum_residual = maximum
            if unscored_noncorner:
                maximum_residual = None
        tolerance_met = support_complete and maximum_residual is not None and maximum_residual <= tolerance
        if tolerance_met:
            return QuadNode(bounds, geographic_bounds, depth, refs, values, maximum_residual,
                            valid_noncorner, missing_noncorner, unscored_noncorner,
                            support_complete, False, "tolerance_met", True)

        if not support_complete and not has_valid_corner and valid_noncorner == 0:
            return QuadNode(bounds, geographic_bounds, depth, refs, values, None,
                            valid_noncorner, missing_noncorner, unscored_noncorner,
                            support_complete, False, "unsupported_support", False)
        my = (iy0 + iy1) // 2 if iy1 - iy0 >= 2 else None
        mx = (ix0 + ix1) // 2 if ix1 - ix0 >= 2 else None
        can_split_y = my is not None and iy0 < my < iy1
        can_split_x = mx is not None and ix0 < mx < ix1
        if depth >= max_depth:
            reason = "max_depth_unsupported" if not support_complete else "max_depth"
            return QuadNode(bounds, geographic_bounds, depth, refs, values, maximum_residual,
                            valid_noncorner, missing_noncorner, unscored_noncorner,
                            support_complete, False, reason, False)
        if not can_split_x and not can_split_y:
            reason = "unsupported_support" if not support_complete else "atomic_cell"
            return QuadNode(bounds, geographic_bounds, depth, refs, values, maximum_residual,
                            valid_noncorner, missing_noncorner, unscored_noncorner,
                            support_complete, False, reason, False)

        if selected_splits is not None and bounds not in selected_splits:
            return QuadNode(bounds, geographic_bounds, depth, refs, values, maximum_residual,
                            valid_noncorner, missing_noncorner, unscored_noncorner,
                            support_complete, False, "budget_limit", False)

        if can_split_x and can_split_y:
            child_bounds = (
                (iy0, my, ix0, mx),
                (iy0, my, mx, ix1),
                (my, iy1, ix0, mx),
                (my, iy1, mx, ix1),
            )
        elif can_split_x:
            child_bounds = ((iy0, iy1, ix0, mx), (iy0, iy1, mx, ix1))
        else:
            child_bounds = ((iy0, my, ix0, ix1), (my, iy1, ix0, ix1))
        children = tuple(build(child, depth + 1) for child in child_bounds)
        reason = "subdivided" if support_complete else "subdivided_to_resolve_support"
        return QuadNode(bounds, geographic_bounds, depth, refs, values, maximum_residual,
                        valid_noncorner, missing_noncorner, unscored_noncorner,
                        support_complete, True, reason, False, children)

    root = build(root_bounds, 0)
    retained_ids = tuple(sorted(sample_id for sample_id, sample in registry.items() if sample.valid))
    return QuadtreeResult(
        root=root,
        tolerance=tolerance,
        max_depth=max_depth,
        sample_registry=tuple(registry[key] for key in sorted(registry)),
        retained_sample_ids=retained_ids,
        retained_sample_count=len(retained_ids),
        unique_original_locations_examined=len(examined_locations),
        unique_input_observations_examined=len(examined_rows),
        unique_validation_locations_examined=len(validation_locations),
        data_origin=grid.data_origin,
        selected_timestamp=grid.selected_timestamp,
        source_sha256=grid.source_sha256,
        variable_name=grid.variable_name,
        units=grid.units,
        source_path=grid.source_path,
        source_url=grid.source_url,
        longitude_periodic=grid.longitude_periodic,
    )


def build_tolerance_quadtree(
    grid: CanonicalGrid, *, tolerance: Real, max_depth: int,
) -> QuadtreeResult:
    """Build the recursive tolerance-driven representation."""
    return _build_quadtree(grid, tolerance=tolerance, max_depth=max_depth)


def _child_bounds(bounds: IndexBounds) -> tuple[IndexBounds, ...]:
    iy0, iy1, ix0, ix1 = bounds
    my = (iy0 + iy1) // 2 if iy1 - iy0 >= 2 else None
    mx = (ix0 + ix1) // 2 if ix1 - ix0 >= 2 else None
    can_split_y = my is not None and iy0 < my < iy1
    can_split_x = mx is not None and ix0 < mx < ix1
    if can_split_x and can_split_y:
        return ((iy0, my, ix0, mx), (iy0, my, mx, ix1),
                (my, iy1, ix0, mx), (my, iy1, mx, ix1))
    if can_split_x:
        return ((iy0, iy1, ix0, mx), (iy0, iy1, mx, ix1))
    if can_split_y:
        return ((iy0, my, ix0, ix1), (my, iy1, ix0, ix1))
    return ()


def _node_corner_ids(grid: CanonicalGrid, bounds: IndexBounds) -> set[int]:
    iy0, iy1, ix0, ix1 = bounds
    nx = len(grid.longitudes)
    ids: set[int] = set()
    for iy, ix in ((iy0, ix0), (iy0, ix1), (iy1, ix0), (iy1, ix1)):
        px = 0 if grid.longitude_periodic and ix == nx else ix
        if grid.valid_mask[iy][px] and grid.values[iy][px] is not None:
            row_ids = grid.original_rows[iy][px]
            if row_ids:
                ids.add(row_ids[0])
    return ids


def build_budget_quadtree(
    grid: CanonicalGrid, *, sample_budget: int, max_depth: int,
) -> QuadtreeResult:
    """Best-first adaptive refinement bounded by distinct retained samples.

    Residual ties are ordered lexicographically by index bounds. A split is
    accepted only when the union of all current leaf supports after replacing
    that leaf by its immediate children fits the requested budget.
    """
    if isinstance(sample_budget, bool) or not isinstance(sample_budget, int) or sample_budget < 0:
        raise ValueError("sample_budget must be a nonnegative integer")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError("max_depth must be a nonnegative integer")
    _validate_grid(grid)
    selected_splits: set[IndexBounds] = set()
    tree = _build_quadtree(grid, tolerance=0.0, max_depth=max_depth,
                           selected_splits=selected_splits)
    root_cost = len(_node_corner_ids(grid, tree.root.index_bounds))
    if root_cost > sample_budget:
        return replace_quadtree_budget(tree, sample_budget, "root_budget_infeasible")

    while True:
        leaves = tree.leaves
        candidates = sorted(
            (leaf for leaf in leaves if leaf.max_residual is not None and leaf.max_residual > 0
             and leaf.depth < max_depth and _child_bounds(leaf.index_bounds)),
            key=lambda leaf: (-float(leaf.max_residual), leaf.index_bounds),
        )
        current_ids = set(tree.retained_sample_ids)
        accepted: QuadNode | None = None
        for candidate in candidates:
            children = _child_bounds(candidate.index_bounds)
            proposed_ids = current_ids - _node_corner_ids(grid, candidate.index_bounds)
            for bounds in children:
                proposed_ids.update(_node_corner_ids(grid, bounds))
            if len(proposed_ids) <= sample_budget:
                accepted = candidate
                selected_splits.add(candidate.index_bounds)
                break
        if accepted is None:
            if not candidates:
                if any(not leaf.support_complete for leaf in leaves):
                    reason = "support_limited"
                elif all(leaf.max_residual == 0 for leaf in leaves):
                    reason = "zero_error"
                elif any(leaf.termination_reason == "max_depth" for leaf in leaves):
                    reason = "depth_limited"
                else:
                    reason = "no_refinable_leaves"
            else:
                reason = "budget_exhausted"
            break
        tree = _build_quadtree(grid, tolerance=0.0, max_depth=max_depth,
                               selected_splits=selected_splits)

    return replace_quadtree_budget(tree, sample_budget, reason)


def replace_quadtree_budget(tree: QuadtreeResult, budget: int, reason: str) -> QuadtreeResult:
    """Return a budget-annotated immutable result."""
    from dataclasses import replace
    return replace(tree, requested_budget=budget, budget_termination_reason=reason,
                   unused_budget=max(0, budget - tree.retained_sample_count))


def main(argv: list[str] | None = None) -> int:
    """Build a tolerance or sample-budget tree and export its figures."""
    parser = argparse.ArgumentParser(description="Export Quadtree mesh and reconstruction examples.")
    parser.add_argument("--input", required=True, help="Inspected NOAA OVATION JSON path")
    parser.add_argument("--output-dir", required=True, help="Directory for the two interactive HTML examples")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tolerance", type=float, help="Maximum tested residual target in source units")
    mode.add_argument("--sample-budget", type=int, help="Maximum distinct retained valid original sample locations")
    parser.add_argument("--max-depth", type=int, required=True, help="Maximum recursive subdivision depth")
    parser.add_argument("--color-by", choices=("patch_value", "depth"), default="patch_value")
    parser.add_argument("--source-url", default="https://services.swpc.noaa.gov/json/ovation_aurora_latest.json")
    args = parser.parse_args(argv)

    from .data_loader import load_raw_field
    from .visualization import (
        build_quadtree_mesh_figure, build_quadtree_reconstruction_figure,
        write_interactive_html,
    )

    origin_is_synthetic = "synthetic" in Path(args.input).parts
    field = load_raw_field(args.input, source_url=None if origin_is_synthetic else args.source_url)
    grid = process_grid(field)
    if args.sample_budget is None:
        tree = build_tolerance_quadtree(grid, tolerance=args.tolerance, max_depth=args.max_depth)
    else:
        tree = build_budget_quadtree(grid, sample_budget=args.sample_budget, max_depth=args.max_depth)
    reconstruction = reconstruct_quadtree_grid(
        tree, longitude_coordinates=grid.longitudes, latitude_coordinates=grid.latitudes
    )
    output_dir = Path(args.output_dir)
    mesh_path = write_interactive_html(
        build_quadtree_mesh_figure(tree, color_by=args.color_by), output_dir / "quadtree_mesh.html"
    )
    field_path = write_interactive_html(
        build_quadtree_reconstruction_figure(tree, reconstruction),
        output_dir / "quadtree_reconstruction.html",
    )
    print(f"Wrote {mesh_path}")
    print(f"Wrote {field_path}")
    print(f"Leaves: {tree.leaf_count}; distinct retained samples: {tree.retained_sample_count}; "
          f"maximum depth: {tree.maximum_depth_reached}")
    if tree.requested_budget is not None:
        print(f"Requested sample budget: {tree.requested_budget}; unused: {tree.unused_budget}; "
              f"termination: {tree.budget_termination_reason}; final measured max residual: {tree.final_error}")
    else:
        print(f"Tolerance target met: {tree.target_met}")
    print(f"Original locations examined during offline adaptation: {tree.unique_original_locations_examined}; "
          f"reconstruction coverage: {sum(sum(row) for row in reconstruction.supported_mask)}/"
          f"{len(grid.latitudes) * len(grid.longitudes)}")
    print("Open both HTML files in a browser with access to the Plotly.js CDN.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
