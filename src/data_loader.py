"""Load the inspected NOAA OVATION JSON snapshot without changing its values."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RawObservation:
    longitude: float
    latitude: float
    value: float | None
    original_row: int


@dataclass(frozen=True)
class RawField:
    observations: tuple[RawObservation, ...]
    observation_time: str
    forecast_time: str
    variable_name: str
    units: str | None
    source_path: str
    source_url: str | None
    source_sha256: str
    source_size_bytes: int
    data_origin: str

    @property
    def selected_timestamp(self) -> str:
        """The field's forecast-valid time; observation time remains provenance."""
        return self.forecast_time


def _timestamp(value: Any, key: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Unsupported schema: {key!r} must be an ISO timestamp string")
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Unsupported schema: {key!r} is not a valid ISO timestamp: {value!r}") from exc
    return value


def load_raw_field(path: str | Path, *, source_url: str | None = None) -> RawField:
    """Read JSON `[longitude, latitude, Aurora]` records and retain source identity."""
    source = Path(path)
    payload = source.read_bytes()
    try:
        document = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unsupported schema: {source} is not valid UTF-8 JSON") from exc
    expected_keys = {"Observation Time", "Forecast Time", "Data Format", "coordinates", "type"}
    if not isinstance(document, dict) or not expected_keys.issubset(document):
        keys = sorted(document) if isinstance(document, dict) else type(document).__name__
        raise ValueError(f"Unsupported schema: expected OVATION JSON object keys; found {keys}")
    if document["type"] != "MultiPoint" or document["Data Format"] != "[Longitude, Latitude, Aurora]":
        raise ValueError(
            "Unsupported schema: expected type 'MultiPoint' and "
            "Data Format '[Longitude, Latitude, Aurora]'"
        )
    if not isinstance(document["coordinates"], list) or not document["coordinates"]:
        raise ValueError("Unsupported schema: 'coordinates' must be a nonempty list")

    observations: list[RawObservation] = []
    for row_index, row in enumerate(document["coordinates"]):
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError(f"Unsupported schema: coordinates[{row_index}] must be a 3-element list")
        lon, lat, value = row
        if (isinstance(lon, bool) or isinstance(lat, bool)
                or not isinstance(lon, (int, float)) or not isinstance(lat, (int, float))
                or not math.isfinite(float(lon)) or not math.isfinite(float(lat))):
            raise ValueError(f"Invalid coordinates at source row {row_index}: {row!r}")
        if value is None:
            parsed_value = None
        elif (isinstance(value, bool) or not isinstance(value, (int, float))
              or not math.isfinite(float(value))):
            raise ValueError(f"Invalid value at source row {row_index}: {value!r}")
        else:
            parsed_value = value
        observations.append(RawObservation(float(lon), float(lat), parsed_value, row_index))

    return RawField(
        observations=tuple(observations),
        observation_time=_timestamp(document["Observation Time"], "Observation Time"),
        forecast_time=_timestamp(document["Forecast Time"], "Forecast Time"),
        variable_name="Aurora",
        units=None,
        source_path=str(source),
        source_url=source_url,
        source_sha256=hashlib.sha256(payload).hexdigest(),
        source_size_bytes=len(payload),
        data_origin=("synthetic development fixture" if "synthetic" in source.parts
                     else "NOAA SWPC supplied snapshot; local acquisition provenance incomplete"),
    )
