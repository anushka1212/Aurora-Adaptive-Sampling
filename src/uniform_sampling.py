"""Deterministic uniform grid-index selection; reconstruction is intentionally absent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

from .grid_processor import CanonicalGrid

SampleId: TypeAlias = int


@dataclass(frozen=True)
class UniformSelection:
    """Retained grid slots and metadata needed by a later interpolator.

    ``sample_ids`` use a representative original row ID for each unique canonical
    location; ``original_rows`` preserves all input rows when identical duplicate
    records share a location. Periodic seam support aliases the first retained
    longitude's sample IDs and is never included in retained sample counts.
    """

    stride_lat: int
    stride_lon: int
    latitude_indices: tuple[int, ...]
    longitude_indices: tuple[int, ...]
    latitudes: tuple[float, ...]
    longitudes: tuple[float, ...]
    values: tuple[tuple[float | None, ...], ...]
    valid_mask: tuple[tuple[bool, ...], ...]
    sample_ids: tuple[tuple[SampleId | None, ...], ...]
    original_rows: tuple[tuple[tuple[int, ...], ...], ...]
    source_longitudes: tuple[tuple[tuple[float, ...], ...], ...]
    selected_slots: int
    invalid_selected_slots: int
    retained_sample_count: int
    appended_latitude_boundary: bool
    appended_longitude_boundary: bool
    latitude_intervals: tuple[float, ...]
    longitude_intervals: tuple[float, ...]
    periodic_longitude: bool
    virtual_seam_longitude: float | None
    virtual_seam_values: tuple[float | None, ...]
    virtual_seam_valid_mask: tuple[bool, ...]
    virtual_seam_sample_ids: tuple[SampleId | None, ...]
    coordinate_convention: str
    selected_timestamp: str
    variable_name: str
    units: str | None
    source_path: str
    source_url: str | None
    source_sha256: str
    data_origin: str


def _validate_stride(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer (booleans are not accepted)")


def _axis_indices(length: int, stride: int, *, include_last: bool) -> tuple[int, ...]:
    indices = list(range(0, length, stride))
    if include_last and indices[-1] != length - 1:
        indices.append(length - 1)
    return tuple(indices)


def select_uniform(
    grid: CanonicalGrid,
    *,
    stride_lat: int,
    stride_lon: int,
) -> UniformSelection:
    """Retain regular index strides and required nonperiodic physical endpoints.

    For nonperiodic axes the final grid index is included even when it makes the
    last interval shorter. A full periodic longitude axis has no final physical
    boundary; its closing virtual seam coordinate aliases the first retained
    column, so no extra source sample or slot is counted.
    """
    _validate_stride(stride_lat, "stride_lat")
    _validate_stride(stride_lon, "stride_lon")
    nlat, nlon = len(grid.latitudes), len(grid.longitudes)
    if not nlat or not nlon:
        raise ValueError("cannot sample a grid with an empty coordinate axis")

    iy = _axis_indices(nlat, stride_lat, include_last=True)
    ix = _axis_indices(nlon, stride_lon, include_last=not grid.longitude_periodic)
    latitudes = tuple(grid.latitudes[i] for i in iy)
    longitudes = tuple(grid.longitudes[i] for i in ix)
    values = tuple(tuple(grid.values[y][x] for x in ix) for y in iy)
    valid = tuple(tuple(grid.valid_mask[y][x] for x in ix) for y in iy)
    rows = tuple(tuple(grid.original_rows[y][x] for x in ix) for y in iy)
    source_lons = tuple(tuple(grid.original_longitudes[y][x] for x in ix) for y in iy)
    ids = tuple(tuple(cell_rows[0] if cell_rows else None for cell_rows in row) for row in rows)

    selected_slots = len(iy) * len(ix)
    invalid_slots = sum(not is_valid for row in valid for is_valid in row)
    retained_ids = {
        ids[row][col]
        for row in range(len(iy))
        for col in range(len(ix))
        if valid[row][col] and ids[row][col] is not None
    }

    if grid.longitude_periodic:
        # Longitude index zero is always selected, and the seam copy aliases its ID.
        seam_lon = grid.virtual_seam_longitude
        seam_values = tuple(row[0] for row in values)
        seam_valid = tuple(row[0] for row in valid)
        seam_ids = tuple(row[0] for row in ids)
    else:
        seam_lon = None
        seam_values = ()
        seam_valid = ()
        seam_ids = ()

    lat_intervals = tuple(b - a for a, b in zip(latitudes, latitudes[1:]))
    lon_intervals = tuple(b - a for a, b in zip(longitudes, longitudes[1:]))
    if grid.longitude_periodic and longitudes and seam_lon is not None:
        lon_intervals += (seam_lon - longitudes[-1],)

    return UniformSelection(
        stride_lat=stride_lat,
        stride_lon=stride_lon,
        latitude_indices=iy,
        longitude_indices=ix,
        latitudes=latitudes,
        longitudes=longitudes,
        values=values,
        valid_mask=valid,
        sample_ids=ids,
        original_rows=rows,
        source_longitudes=source_lons,
        selected_slots=selected_slots,
        invalid_selected_slots=invalid_slots,
        retained_sample_count=len(retained_ids),
        appended_latitude_boundary=iy[-1] == nlat - 1 and iy[-1] not in range(0, nlat, stride_lat),
        appended_longitude_boundary=(
            not grid.longitude_periodic
            and ix[-1] == nlon - 1
            and ix[-1] not in range(0, nlon, stride_lon)
        ),
        latitude_intervals=lat_intervals,
        longitude_intervals=lon_intervals,
        periodic_longitude=grid.longitude_periodic,
        virtual_seam_longitude=seam_lon,
        virtual_seam_values=seam_values,
        virtual_seam_valid_mask=seam_valid,
        virtual_seam_sample_ids=seam_ids,
        coordinate_convention=grid.longitude_convention,
        selected_timestamp=grid.selected_timestamp,
        variable_name=grid.variable_name,
        units=grid.units,
        source_path=grid.source_path,
        source_url=grid.source_url,
        source_sha256=grid.source_sha256,
        data_origin=grid.data_origin,
    )
