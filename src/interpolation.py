"""Handwritten bilinear interpolation from a retained uniform representation."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
import math
from numbers import Real
from pathlib import Path
from typing import Sequence

from .data_loader import load_raw_field
from .grid_processor import process_grid
from .uniform_sampling import UniformSelection, select_uniform

@dataclass(frozen=True)
class Prediction:
    value: float | None
    supported: bool
    status: str


@dataclass(frozen=True)
class GridReconstruction:
    latitudes: tuple[float, ...]
    longitudes: tuple[float, ...]
    values: tuple[tuple[float | None, ...], ...]
    supported_mask: tuple[tuple[bool, ...], ...]
    statuses: tuple[tuple[str, ...], ...]


def bilinear_from_fractions(
    tx: Real,
    ty: Real,
    corner_values: Sequence[int | float | None],
) -> Prediction:
    """Handwritten four-corner bilinear formula for fractions in [0,1].

    Corner order is ``f00, f10, f01, f11``: x changes first, then y. Missing
    corners with exactly zero weight do not make the result unsupported.
    """
    fx = _coordinate(tx, "tx")
    fy = _coordinate(ty, "ty")
    if not (0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0):
        return Prediction(None, False, "outside_cell")
    if len(corner_values) != 4:
        raise ValueError("bilinear interpolation requires four corner values")
    weights = (
        (1.0 - fx) * (1.0 - fy),
        fx * (1.0 - fy),
        (1.0 - fx) * fy,
        fx * fy,
    )
    terms = []
    for weight, value in zip(weights, corner_values):
        if weight == 0.0:
            continue
        if value is None or isinstance(value, bool) or not isinstance(value, Real):
            return Prediction(None, False, "missing_interpolation_support")
        numeric = float(value)
        if not math.isfinite(numeric):
            return Prediction(None, False, "missing_interpolation_support")
        terms.append(weight * numeric)
    if not terms:
        return Prediction(None, False, "missing_interpolation_support")
    return Prediction(sum(terms), True, "interpolated")


def bilinear_interpolate_cell(
    longitude: Real,
    latitude: Real,
    *,
    x0: Real,
    x1: Real,
    y0: Real,
    y1: Real,
    corner_values: Sequence[int | float | None],
) -> Prediction:
    """Evaluate the bilinear primitive using actual cell coordinates."""
    x = _coordinate(longitude, "longitude")
    y = _coordinate(latitude, "latitude")
    left, right = _coordinate(x0, "x0"), _coordinate(x1, "x1")
    bottom, top = _coordinate(y0, "y0"), _coordinate(y1, "y1")
    if left > right or bottom > top:
        raise ValueError("cell bounds must be ordered (x0 <= x1 and y0 <= y1)")
    if x < left or x > right or y < bottom or y > top:
        return Prediction(None, False, "outside_cell")
    if left == right:
        if x != left:
            return Prediction(None, False, "outside_cell")
        tx = 0.0
    else:
        tx = (x - left) / (right - left)
    if bottom == top:
        if y != bottom:
            return Prediction(None, False, "outside_cell")
        ty = 0.0
    else:
        ty = (y - bottom) / (top - bottom)
    return bilinear_from_fractions(tx, ty, corner_values)


def _coordinate(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _normalize_periodic_longitude(longitude: float, first: float) -> float:
    return (longitude - first) % 360.0 + first


def _bracket(axis: tuple[float, ...], x: float) -> tuple[int, int | None, float] | None:
    """Return bounding indices and physical-coordinate fraction, or None outside."""
    if len(axis) == 1:
        return (0, 0, 0.0) if x == axis[0] else None
    if x < axis[0] or x > axis[-1]:
        return None
    if x == axis[-1]:
        return len(axis) - 2, len(axis) - 1, 1.0
    left = bisect_right(axis, x) - 1
    right = left + 1
    return left, right, (x - axis[left]) / (axis[right] - axis[left])


def interpolate_point(
    selection: UniformSelection,
    longitude: Real,
    latitude: Real,
) -> Prediction:
    """Interpolate one point; missing support and outside-domain queries are explicit.

    Longitudes wrap modulo 360 only when selection metadata marks a full periodic
    axis. A one-point nonperiodic axis is supported only at that coordinate; a
    one-point periodic longitude axis has a constant periodic extension. Exact
    retained nodes are returned before any neighboring support is inspected.
    """
    x = _coordinate(longitude, "longitude")
    y = _coordinate(latitude, "latitude")
    lons, lats = selection.longitudes, selection.latitudes
    if not lons or not lats:
        raise ValueError("cannot interpolate from an empty retained representation")
    if selection.periodic_longitude:
        x = _normalize_periodic_longitude(x, lons[0])

    lat_exact = {coordinate: index for index, coordinate in enumerate(lats)}
    lon_exact = {coordinate: index for index, coordinate in enumerate(lons)}
    if y in lat_exact and x in lon_exact:
        iy, ix = lat_exact[y], lon_exact[x]
        value = selection.values[iy][ix]
        if selection.valid_mask[iy][ix] and value is not None:
            return Prediction(value, True, "exact_retained_sample")
        return Prediction(None, False, "missing_exact_sample")

    y_bracket = _bracket(lats, y)
    if y_bracket is None:
        return Prediction(None, False, "outside_latitude_domain")
    iy0, iy1, ty = y_bracket

    virtual_right = False
    if selection.periodic_longitude and len(lons) > 1 and x > lons[-1]:
        ix0, ix1, virtual_right = len(lons) - 1, None, True
        seam = selection.virtual_seam_longitude
        if seam is None or seam <= lons[-1]:
            raise ValueError("periodic selection is missing a valid virtual seam coordinate")
        tx = (x - lons[-1]) / (seam - lons[-1])
    elif selection.periodic_longitude and len(lons) == 1:
        ix0, ix1, virtual_right, tx = 0, None, True, (x - lons[0]) / 360.0
    else:
        x_bracket = _bracket(lons, x)
        if x_bracket is None:
            return Prediction(None, False, "outside_longitude_domain")
        ix0, ix1, tx = x_bracket

    def corner(iy: int, ix: int | None, *, is_virtual: bool = False) -> tuple[float | None, bool]:
        if is_virtual:
            valid = selection.virtual_seam_valid_mask[iy]
            return (selection.virtual_seam_values[iy] if valid else None), valid
        assert ix is not None
        valid = selection.valid_mask[iy][ix]
        return (selection.values[iy][ix] if valid else None), valid

    # Standard bilinear weights. Zero-weight corners are deliberately skipped so
    # an irrelevant missing value cannot poison an exact edge/node prediction.
    corners = (
        corner(iy0, ix0)[0],
        corner(iy0, ix1, is_virtual=virtual_right)[0],
        corner(iy1, ix0)[0],
        corner(iy1, ix1, is_virtual=virtual_right)[0],
    )
    return bilinear_from_fractions(tx, ty, corners)


def interpolate(
    selection: UniformSelection,
    longitude: Real | Sequence[Real],
    latitude: Real | Sequence[Real],
) -> Prediction | tuple[Prediction, ...]:
    """Query a scalar pair or paired one-dimensional arrays.

    If one coordinate is scalar it broadcasts over the other coordinate's
    one-dimensional sequence. Two sequences must have equal length. Array queries
    return a flat tuple with the same length/order as their input arrays.
    """
    if isinstance(longitude, bool) or isinstance(latitude, bool):
        raise ValueError("longitude and latitude must be numeric coordinates, not booleans")
    lon_scalar = isinstance(longitude, Real)
    lat_scalar = isinstance(latitude, Real)
    if lon_scalar and lat_scalar:
        return interpolate_point(selection, longitude, latitude)
    if isinstance(longitude, (str, bytes)) or isinstance(latitude, (str, bytes)):
        raise ValueError("coordinate arrays must be one-dimensional numeric sequences")
    try:
        lon_values = (longitude,) if lon_scalar else tuple(longitude)
        lat_values = (latitude,) if lat_scalar else tuple(latitude)
    except TypeError as exc:
        raise ValueError("coordinates must be real scalars or one-dimensional sequences") from exc
    if any(isinstance(v, (list, tuple)) for v in (*lon_values, *lat_values)):
        raise ValueError("coordinate arrays must be one-dimensional")
    length = max(len(lon_values), len(lat_values))
    if len(lon_values) not in (1, length) or len(lat_values) not in (1, length):
        raise ValueError("longitude and latitude arrays must have equal lengths or be scalar")
    if length == 0:
        return ()
    if len(lon_values) == 1 and length > 1:
        lon_values *= length
    if len(lat_values) == 1 and length > 1:
        lat_values *= length
    return tuple(interpolate_point(selection, x, y) for x, y in zip(lon_values, lat_values))


def reconstruct_grid(
    selection: UniformSelection,
    *,
    longitude_coordinates: Sequence[Real],
    latitude_coordinates: Sequence[Real],
) -> GridReconstruction:
    """Reconstruct a Cartesian target grid using only retained values and axes."""
    longitudes = tuple(_coordinate(x, "longitude") for x in longitude_coordinates)
    latitudes = tuple(_coordinate(y, "latitude") for y in latitude_coordinates)
    rows: list[tuple[float | None, ...]] = []
    masks: list[tuple[bool, ...]] = []
    statuses: list[tuple[str, ...]] = []
    for latitude in latitudes:
        predictions = tuple(interpolate_point(selection, longitude, latitude) for longitude in longitudes)
        rows.append(tuple(p.value for p in predictions))
        masks.append(tuple(p.supported for p in predictions))
        statuses.append(tuple(p.status for p in predictions))
    return GridReconstruction(latitudes, longitudes, tuple(rows), tuple(masks), tuple(statuses))


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and export a uniform bilinear reconstruction.")
    parser.add_argument("--input", required=True, help="Original OVATION JSON input")
    parser.add_argument("--output", required=True, help="Output interactive HTML path")
    parser.add_argument("--stride-lat", type=int, default=10)
    parser.add_argument("--stride-lon", type=int, default=10)
    args = parser.parse_args(argv)

    from .visualization import build_uniform_reconstruction_figure, write_interactive_html

    field = load_raw_field(args.input, source_url="https://services.swpc.noaa.gov/json/ovation_aurora_latest.json")
    grid = process_grid(field)
    selection = select_uniform(grid, stride_lat=args.stride_lat, stride_lon=args.stride_lon)
    reconstruction = reconstruct_grid(
        selection, longitude_coordinates=grid.longitudes, latitude_coordinates=grid.latitudes
    )
    figure = build_uniform_reconstruction_figure(selection, reconstruction)
    output = write_interactive_html(figure, args.output)
    total = len(reconstruction.latitudes) * len(reconstruction.longitudes)
    supported = sum(sum(row) for row in reconstruction.supported_mask)
    print(f"Wrote {output}; supported predictions {supported}/{total}; retained samples {selection.retained_sample_count}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
