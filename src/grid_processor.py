"""Canonical latitude-by-longitude view with reversible input-row mapping."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .data_loader import RawField


@dataclass(frozen=True)
class CanonicalGrid:
    latitudes: tuple[float, ...]
    longitudes: tuple[float, ...]
    values: tuple[tuple[float | None, ...], ...]
    valid_mask: tuple[tuple[bool, ...], ...]
    original_rows: tuple[tuple[tuple[int, ...], ...], ...]
    original_longitudes: tuple[tuple[float, ...], ...]
    selected_timestamp: str
    observation_time: str
    variable_name: str
    units: str | None
    source_path: str
    source_url: str | None
    source_sha256: str
    source_size_bytes: int
    data_origin: str
    longitude_convention: str
    longitude_periodic: bool
    virtual_seam_longitude: float | None

    def original_values_in_input_order(self) -> tuple[float | None, ...]:
        """Recover one original value per input row (duplicate rows are repeated)."""
        recovered: list[float | None] = [None] * sum(len(ids) for row in self.original_rows for ids in row)
        for iy, row in enumerate(self.original_rows):
            for ix, row_ids in enumerate(row):
                for original_id in row_ids:
                    recovered[original_id] = self.values[iy][ix]
        return tuple(recovered)


def _normalize_longitude(longitude: float) -> float:
    normalized = (longitude + 180.0) % 360.0 - 180.0
    return 0.0 if normalized == 0 else normalized


def process_grid(field: RawField, *, longitude_convention: str = "signed") -> CanonicalGrid:
    """Sort/reindex observations; represent missing cells explicitly and never impute."""
    if longitude_convention not in {"signed", "source"}:
        raise ValueError("longitude_convention must be 'signed' or 'source'")
    lats = tuple(sorted({o.latitude for o in field.observations}))
    if longitude_convention == "signed":
        lon_for = _normalize_longitude
        convention = "[-180, 180) display/computational longitudes; source longitude preserved by row map"
    else:
        lon_for = lambda x: x
        convention = "source longitude convention"
    lons = tuple(sorted({lon_for(o.longitude) for o in field.observations}))
    for axis_name, axis in (("latitude", lats), ("longitude", lons)):
        spacings = [b - a for a, b in zip(axis, axis[1:])]
        if spacings and any(not math.isclose(step, spacings[0]) for step in spacings[1:]):
            raise ValueError(
                f"Unsupported irregular structure: {axis_name} spacing is not regular; "
                "only regular rectilinear axes are supported"
            )
    lat_index = {v: i for i, v in enumerate(lats)}
    lon_index = {v: i for i, v in enumerate(lons)}
    value_slots: list[list[float | None]] = [[None] * len(lons) for _ in lats]
    rows: list[list[list[int]]] = [[[] for _ in lons] for _ in lats]
    source_lons: list[list[list[float]]] = [[[] for _ in lons] for _ in lats]
    seen: dict[tuple[int, int], float | None] = {}
    for obs in field.observations:
        iy, ix = lat_index[obs.latitude], lon_index[lon_for(obs.longitude)]
        key = (iy, ix)
        if key in seen and seen[key] != obs.value:
            raise ValueError(
                "Conflicting duplicate coordinate values at "
                f"latitude {obs.latitude}, canonical longitude {lons[ix]}: "
                f"{seen[key]!r} versus {obs.value!r}"
            )
        if key not in seen:
            seen[key] = obs.value
            value_slots[iy][ix] = obs.value
        rows[iy][ix].append(obs.original_row)
        source_lons[iy][ix].append(obs.longitude)

    # A full regular 360-degree axis supports periodic longitude, based on the audit.
    periodic = (
        len(lons) > 1
        and len(lons) == 360
        and math.isclose(lons[-1] - lons[0] + (lons[1] - lons[0]), 360.0)
        and all(math.isclose(b - a, lons[1] - lons[0]) for a, b in zip(lons, lons[1:]))
    )
    seam = lons[-1] + (lons[1] - lons[0]) if periodic else None
    values = tuple(tuple(row) for row in value_slots)
    return CanonicalGrid(
        latitudes=lats,
        longitudes=lons,
        values=values,
        valid_mask=tuple(tuple(v is not None for v in row) for row in values),
        original_rows=tuple(tuple(tuple(ids) for ids in row) for row in rows),
        original_longitudes=tuple(tuple(tuple(xs) for xs in row) for row in source_lons),
        selected_timestamp=field.selected_timestamp,
        observation_time=field.observation_time,
        variable_name=field.variable_name,
        units=field.units,
        source_path=field.source_path,
        source_url=field.source_url,
        source_sha256=field.source_sha256,
        source_size_bytes=field.source_size_bytes,
        data_origin=field.data_origin,
        longitude_convention=convention,
        longitude_periodic=periodic,
        virtual_seam_longitude=seam,
    )
