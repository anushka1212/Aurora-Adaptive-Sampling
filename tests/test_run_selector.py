import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ui import analysis_views


class RunSelectorTests(unittest.TestCase):
    def _completed_run(self, root: Path, name: str, *, source_kind: str,
                       smoke_run: bool = False) -> None:
        run = root / name
        (run / "representations").mkdir(parents=True)
        manifest = {"run_id": name, "source_kind": source_kind, "smoke_run": smoke_run,
                    "data_origin": "synthetic development fixture" if source_kind == "synthetic" else "NOAA SWPC snapshot"}
        (run / "manifest.json").write_text(json.dumps(manifest))
        for filename in ("config.json", "candidates.csv", "experiment_results.csv"):
            (run / filename).write_text("{}")
        (run / "representations/canonical_original.aurora").write_bytes(b"representation")

    def test_normal_list_uses_metadata_and_only_includes_completed_noaa(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._completed_run(root, "arbitrary-folder-name", source_kind="noaa_snapshot")
            self._completed_run(root, "not-named-synthetic", source_kind="synthetic", smoke_run=True)
            partial = root / "interrupted"
            partial.mkdir()
            (partial / "run_status.json").write_text(json.dumps({"status": "partial_interrupted"}))
            with patch.object(analysis_views, "RUNS_ROOT", root):
                self.assertEqual(analysis_views._run_kind("arbitrary-folder-name")[0], "COMPLETED NOAA RUN")
                self.assertEqual(analysis_views._run_kind("not-named-synthetic")[0], "SYNTHETIC SMOKE")
                self.assertEqual(analysis_views._run_kind("interrupted")[0], "PARTIAL · interrupted")
                self.assertEqual(analysis_views._run_ids(), ["arbitrary-folder-name"])
                self.assertEqual(analysis_views._run_ids(include_development=True),
                                 ["arbitrary-folder-name", "interrupted", "not-named-synthetic"])

    def test_no_completed_noaa_is_not_replaced_by_validation_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._completed_run(root, "validation", source_kind="synthetic", smoke_run=True)
            with patch.object(analysis_views, "RUNS_ROOT", root):
                self.assertEqual(analysis_views._run_ids(), [])
                self.assertEqual(analysis_views._run_ids(include_development=True), ["validation"])


if __name__ == "__main__":
    unittest.main()
