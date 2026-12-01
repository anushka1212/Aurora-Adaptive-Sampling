import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.experiments import _validate_config, budget_match_label, run_experiments, select_fixed_error_candidates
from src.interpolation import reconstruct_grid
from src.quadtree import reconstruct_quadtree_grid
from src.representation_io import load_quadtree_result, load_uniform_selection
from src.data_loader import load_raw_field
from src.error_metrics import build_evaluation_mask, calculate_error_metrics
from src.grid_processor import process_grid


ROOT = Path(__file__).resolve().parents[1]


class ExperimentTests(unittest.TestCase):
    def test_noaa_main_config_is_explicit_and_checksum_matches_without_running_matrix(self):
        config = json.loads((ROOT / "configs/experiments.json").read_text())
        _validate_config(config)
        path = ROOT / config["input"]["path"]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), config["input"]["sha256"])
        self.assertEqual(config["repetitions"], 3)
        self.assertEqual(config["warmups"], 1)
        self.assertIn([1, 1], config["fixed_error_protocol"]["uniform_strides"])
        self.assertGreaterEqual(len(config["fixed_error_protocol"]["targets"]), 3)

    def test_budget_bound_match_labels_and_coverage(self):
        self.assertEqual(budget_match_label(100, 96, 100, 0.05), (4, 0.04, "matched"))
        self.assertEqual(budget_match_label(100, 90, 100, 0.05)[2], "unmatched_count_mismatch")
        self.assertEqual(budget_match_label(100, 100, 100, 0.05, full_coverage=False)[2],
                         "unmatched_incomplete_coverage")

    def test_fixed_error_selection_prefers_sample_then_byte_order(self):
        rows = [
            {"candidate_id": "a", "success_status": "pass", "actual_samples": 10, "file_bytes": 80},
            {"candidate_id": "b", "success_status": "pass", "actual_samples": 8, "file_bytes": 100},
            {"candidate_id": "c", "success_status": "pass", "actual_samples": 8, "file_bytes": 70},
            {"candidate_id": "failed", "success_status": "fail", "actual_samples": 1, "file_bytes": 1},
        ]
        selected = select_fixed_error_candidates(rows)
        self.assertEqual(selected["minimum_samples"]["candidate_id"], "c")
        self.assertEqual(selected["minimum_bytes"]["candidate_id"], "c")
        split = select_fixed_error_candidates([
            {"candidate_id": "few", "success_status": "pass", "actual_samples": 2, "file_bytes": 100},
            {"candidate_id": "small", "success_status": "pass", "actual_samples": 3, "file_bytes": 50},
        ])
        self.assertEqual(split["minimum_samples"]["candidate_id"], "few")
        self.assertEqual(split["minimum_bytes"]["candidate_id"], "small")
        self.assertIsNone(select_fixed_error_candidates([rows[-1]])["minimum_bytes"])

    def test_synthetic_smoke_runs_both_protocols_and_round_trips(self):
        config = json.loads((ROOT / "configs/smoke_synthetic.json").read_text())
        config["feature_region"] = {"name": "synthetic_fixture_region", "latitude_abs_min": 1.0,
                                    "latitude_abs_max": 4.0}
        config["budget_protocol"]["uniform_strides"] = [[4, 4]]
        config["fixed_error_protocol"]["uniform_strides"] = [[1, 1], [4, 4]]
        config["fixed_error_protocol"]["adaptive_candidates"] = [
            {"tolerance": 0.0, "max_depth": 0},
            {"tolerance": 0.0, "max_depth": 3},
        ]
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            config_path.write_text(json.dumps(config))
            output = Path(directory) / "run"
            manifest = run_experiments(config_path, output)
            self.assertTrue(manifest["smoke_run"])
            with (output / "candidates.csv").open() as stream:
                candidates = list(csv.DictReader(stream))
            with (output / "experiment_results.csv").open() as stream:
                summaries = list(csv.DictReader(stream))
            self.assertTrue(all(row["source_kind"] == "synthetic" for row in candidates))
            self.assertTrue(all(row["evaluation_count"] == "81" for row in candidates))
            self.assertTrue(all(row["roundtrip_verified"] == "True" for row in candidates))
            self.assertTrue(all(row["feature_region_name"] == "synthetic_fixture_region" for row in candidates))
            self.assertTrue(all(row["feature_evaluation_count"] == "72" for row in candidates))
            self.assertTrue(any(row["success_status"] == "pass" and row["uniform_stride_lat"] == "1"
                                for row in candidates))
            self.assertTrue(any(row["success_status"] == "fail" and row["method"] == "adaptive"
                                and row["max_depth"] == "0" and "max_depth" in row["termination_reason"]
                                for row in candidates))
            budget_row = next(row for row in summaries if row["protocol"] == "budget")
            adaptive_id = budget_row["adaptive_candidate_id"]
            candidate = next(row for row in candidates if row["candidate_id"] == adaptive_id)
            self.assertEqual(budget_row["adaptive_actual_samples"], candidate["actual_samples"])
            self.assertEqual(budget_row["adaptive_max_error"], candidate["max_error"])
            self.assertEqual(budget_row["budget_match_status"], candidate["budget_match_status"])
            grid = process_grid(load_raw_field(config["input"]["path"]))
            for row in candidates:
                path = output / "representations" / f"{row['candidate_id']}.aurora"
                if row["method"] == "uniform":
                    representation = load_uniform_selection(path)
                    reconstruction = reconstruct_grid(
                        representation, longitude_coordinates=grid.longitudes,
                        latitude_coordinates=grid.latitudes,
                    )
                else:
                    representation = load_quadtree_result(path)
                    reconstruction = reconstruct_quadtree_grid(
                        representation, longitude_coordinates=grid.longitudes,
                        latitude_coordinates=grid.latitudes,
                    )
                self.assertEqual(len(reconstruction.values), 9)
                self.assertEqual(row["file_bytes"], str(path.stat().st_size))
                flatten = lambda matrix: tuple(value for line in matrix for value in line)
                report = calculate_error_metrics(
                    flatten(grid.values), flatten(reconstruction.values),
                    valid_mask=flatten(build_evaluation_mask(grid)),
                    prediction_mask=flatten(reconstruction.supported_mask),
                    retained_sample_count=int(row["actual_samples"]),
                    target_error=None if not row["target_error"] else float(row["target_error"]),
                )
                self.assertAlmostEqual(float(row["mae"]), report.mae)
                self.assertAlmostEqual(float(row["max_error"]), report.max_error)
                self.assertAlmostEqual(float(row["rmse"]), report.rmse)
            for row in summaries:
                if row["protocol"] == "budget":
                    self.assertLessEqual(int(row["adaptive_actual_samples"]), int(row["sample_budget"]))
                elif row["selection_status"] == "best_passing_candidate_among_tested":
                    selected = next(candidate for candidate in candidates
                                    if candidate["candidate_id"] == row["selected_candidate_id"])
                    self.assertEqual(row["selected_samples"], selected["actual_samples"])
                    self.assertEqual(row["selected_bytes"], selected["file_bytes"])
            with self.assertRaises(FileExistsError):
                run_experiments(config_path, output)


if __name__ == "__main__":
    unittest.main()
