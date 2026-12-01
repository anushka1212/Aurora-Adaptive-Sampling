import json
from pathlib import Path
import tempfile
import unittest

from src.data_loader import load_raw_field


class DataLoaderTests(unittest.TestCase):
    def write_data(self, document):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "sample.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def valid_doc(self):
        return {
            "Observation Time": "2026-11-19T07:08:00Z",
            "Forecast Time": "2026-11-19T08:06:00Z",
            "Data Format": "[Longitude, Latitude, Aurora]",
            "coordinates": [[10, 1, 5], [0, 0, 2]],
            "type": "MultiPoint",
        }

    def test_shuffled_records_preserve_values_and_provenance(self):
        path = self.write_data(self.valid_doc())
        field = load_raw_field(path, source_url="https://example.test/source")
        self.assertEqual([o.original_row for o in field.observations], [0, 1])
        self.assertEqual([(o.longitude, o.latitude, o.value) for o in field.observations],
                         [(10.0, 1.0, 5), (0.0, 0.0, 2)])
        self.assertEqual(field.selected_timestamp, "2026-11-19T08:06:00Z")
        self.assertEqual(field.observation_time, "2026-11-19T07:08:00Z")
        self.assertEqual(field.source_url, "https://example.test/source")
        self.assertEqual(field.source_size_bytes, path.stat().st_size)
        self.assertEqual(len(field.source_sha256), 64)
        self.assertIsNone(field.units)

    def test_unsupported_schema_has_descriptive_error(self):
        doc = self.valid_doc()
        doc["Data Format"] = "[Latitude, Longitude, Aurora]"
        with self.assertRaisesRegex(ValueError, "Unsupported schema.*Data Format"):
            load_raw_field(self.write_data(doc))

    def test_bad_timestamp_is_rejected(self):
        doc = self.valid_doc()
        doc["Forecast Time"] = "not-a-time"
        with self.assertRaisesRegex(ValueError, "Forecast Time.*valid ISO timestamp"):
            load_raw_field(self.write_data(doc))


if __name__ == "__main__":
    unittest.main()
