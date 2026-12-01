"""Regression test for recording geographic pole-value degeneracy."""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_audit_polar_summaries_match_unchanged_raw_observations():
    raw = json.loads((ROOT / "data/raw/ovation_aurora_latest.json").read_text())
    audit = json.loads((ROOT / "data/processed/dataset_audit.json").read_text())

    for latitude, key in ((-90, "latitude_minus_90"), (90, "latitude_plus_90")):
        counts = collections.Counter(
            value for longitude, lat, value in raw["coordinates"] if lat == latitude
        )
        summary = audit["axes"]["polar_rows"][key]
        assert summary["latitude"] == latitude
        assert summary["record_count"] == sum(counts.values()) == 360
        assert summary["distinct_value_count"] == len(counts)
        assert summary["value_min"] == min(counts)
        assert summary["value_max"] == max(counts)
        assert summary["value_counts"] == {str(value): count for value, count in sorted(counts.items())}

    south = audit["axes"]["polar_rows"]["latitude_minus_90"]
    north = audit["axes"]["polar_rows"]["latitude_plus_90"]
    assert south["value_counts"] == {"0": 40, "1": 126, "2": 194}
    assert north["value_counts"] == {"0": 360}
    assert "do not interpret them as distinct physical locations" in audit["geographic_decisions"]["polar_duplicate_geographic_locations"]["note"]
