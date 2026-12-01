import math
import unittest
from dataclasses import replace

from src.error_metrics import (
    build_evaluation_mask, calculate_error_metrics, evaluate_common_reconstructions,
)
from src.interpolation import GridReconstruction
from src.quadtree import build_tolerance_quadtree, reconstruct_quadtree_grid
from tests.test_quadtree import make_grid


class ErrorMetricsTests(unittest.TestCase):
    def test_mae_max_and_rmse_reference_values(self):
        report = calculate_error_metrics(
            [0, 2, 4], [0, 1, 6], valid_mask=[True] * 3, prediction_mask=[True] * 3,
        )
        self.assertEqual(report.mae, 1)
        self.assertEqual(report.max_error, 2)
        self.assertAlmostEqual(report.rmse, math.sqrt(5 / 3))
        self.assertEqual(report.metric_status, "complete")

    def test_masking_duplicates_count_unique_locations_and_target_margin(self):
        grid = make_grid(3, 3, lambda x, y: x + y)
        rows = [list(row) for row in grid.original_rows]
        rows[0][0] = (0, 9)  # identical source rows remain one canonical location
        grid = replace(grid, original_rows=tuple(tuple(row) for row in rows))
        mask = build_evaluation_mask(grid)
        self.assertEqual(sum(sum(row) for row in mask), 9)
        values = grid.values
        uniform = GridReconstruction(grid.latitudes, grid.longitudes, values, mask,
                                     tuple(tuple("exact" for _ in row) for row in values))
        tree = build_tolerance_quadtree(grid, tolerance=0, max_depth=2)
        adaptive = reconstruct_quadtree_grid(tree, longitude_coordinates=grid.longitudes,
                                             latitude_coordinates=grid.latitudes)
        result = evaluate_common_reconstructions(
            grid, uniform, adaptive, uniform_retained_sample_count=4, adaptive_tree=tree,
            target_error=0,
        )
        self.assertEqual(result.uniform.original_unique_valid_count, 9)
        self.assertIn("duplicate input rows share one location weight", result.uniform.weighting)
        self.assertEqual(result.uniform.sample_reduction_percent, 100 * (1 - 4 / 9))
        self.assertTrue(result.uniform.achieved_target)
        self.assertTrue(result.adaptive.achieved_target)

    def test_incomplete_coverage_invalidates_primary_metrics(self):
        report = calculate_error_metrics(
            [0, 2, 4], [0, None, 6], valid_mask=[True] * 3,
            prediction_mask=[True, False, True], target_error=3,
        )
        self.assertEqual(report.metric_status, "incomplete_coverage")
        self.assertEqual(report.prediction_count, 2)
        self.assertEqual(report.coverage, 2 / 3)
        self.assertIsNone(report.mae)
        self.assertIsNone(report.max_error)
        self.assertFalse(report.achieved_target)

    def test_truth_mask_excludes_invalid_slots_without_dropping_valid_failures(self):
        masked = calculate_error_metrics(
            [0, None, 4], [0, None, 4], valid_mask=[True, False, True],
            prediction_mask=[True, False, True],
        )
        self.assertEqual(masked.evaluation_count, 2)
        self.assertEqual(masked.prediction_count, 2)
        self.assertEqual(masked.mae, 0)
        failed = calculate_error_metrics(
            [0, 2, 4], [0, None, 4], valid_mask=[True] * 3,
            prediction_mask=[True, False, True],
        )
        self.assertEqual(failed.metric_status, "incomplete_coverage")
        self.assertIsNone(failed.max_error)

    def test_all_invalid_and_malformed_inputs(self):
        report = calculate_error_metrics([None, None], [None, None],
                                         valid_mask=[False, False], prediction_mask=[False, False])
        self.assertEqual(report.metric_status, "no_valid_truth")
        self.assertIsNone(report.sample_reduction_percent)
        with self.assertRaisesRegex(ValueError, "lengths must match"):
            calculate_error_metrics([1, 2], [1], valid_mask=[True, True], prediction_mask=[True, True])
        with self.assertRaisesRegex(ValueError, "finite numeric"):
            calculate_error_metrics([math.nan], [0], valid_mask=[True], prediction_mask=[True])

    def test_coordinate_alignment_and_shape_mismatch_are_rejected(self):
        grid = make_grid(3, 3, lambda x, y: x + y)
        tree = build_tolerance_quadtree(grid, tolerance=1, max_depth=1)
        adaptive = reconstruct_quadtree_grid(tree, longitude_coordinates=grid.longitudes,
                                             latitude_coordinates=grid.latitudes)
        bad_uniform = GridReconstruction((0., 1., 2.), (1., 0., 2.), grid.values,
                                         grid.valid_mask, tuple(tuple("x" for _ in row) for row in grid.values))
        with self.assertRaisesRegex(ValueError, "coordinates do not align"):
            evaluate_common_reconstructions(grid, bad_uniform, adaptive,
                uniform_retained_sample_count=4, adaptive_tree=tree)
