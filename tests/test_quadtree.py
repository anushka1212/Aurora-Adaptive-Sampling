from dataclasses import replace
import math
import unittest

from src.grid_processor import CanonicalGrid
from src.quadtree import (
    build_budget_quadtree, build_tolerance_quadtree, locate_leaf, reconstruct_quadtree_grid,
    reconstruct_quadtree_point,
)
from src.interpolation import bilinear_interpolate_cell
from src.visualization import (
    build_quadtree_mesh_figure, build_quadtree_reconstruction_figure,
)
from src.uniform_sampling import select_uniform


def make_grid(ny, nx, function, *, missing=(), periodic=False):
    values, masks, original_rows, original_lons = [], [], [], []
    row_id = 0
    lats = tuple(float(y) for y in range(ny))
    lons = tuple(float(x) for x in range(nx))
    for iy, y in enumerate(lats):
        vr, mr, rr, lr = [], [], [], []
        for ix, x in enumerate(lons):
            valid = (iy, ix) not in missing
            vr.append(function(x, y) if valid else None)
            mr.append(valid)
            rr.append((row_id,))
            lr.append((x,))
            row_id += 1
        values.append(tuple(vr))
        masks.append(tuple(mr))
        original_rows.append(tuple(rr))
        original_lons.append(tuple(lr))
    return CanonicalGrid(
        latitudes=lats,
        longitudes=lons,
        values=tuple(values),
        valid_mask=tuple(masks),
        original_rows=tuple(original_rows),
        original_longitudes=tuple(original_lons),
        selected_timestamp="2026-11-19T08:06:00Z",
        observation_time="2026-11-19T07:08:00Z",
        variable_name="Aurora",
        units=None,
        source_path="synthetic-test-fixture.json",
        source_url=None,
        source_sha256="fixture-checksum",
        source_size_bytes=0,
        data_origin="SYNTHETIC test fixture",
        longitude_convention="fixture degrees",
        longitude_periodic=periodic,
        virtual_seam_longitude=(float(nx) if periodic else None),
    )


def nodes(node):
    yield node
    for child in node.children:
        yield from nodes(child)


class QuadtreeTests(unittest.TestCase):
    def test_constant_and_bilinear_fields_pass_at_root(self):
        constant = build_tolerance_quadtree(make_grid(5, 7, lambda x, y: 4.25),
                                            tolerance=0.0, max_depth=4)
        self.assertEqual(constant.node_count, 1)
        self.assertEqual(constant.root.max_residual, 0.0)
        self.assertTrue(constant.root.tolerance_met)
        self.assertEqual(constant.root.termination_reason, "tolerance_met")

        bilinear = build_tolerance_quadtree(
            make_grid(5, 7, lambda x, y: 1 + 2*x - 3*y + 0.5*x*y),
            tolerance=1e-10, max_depth=4,
        )
        self.assertEqual(bilinear.node_count, 1)
        self.assertLessEqual(bilinear.root.max_residual, 1e-10)
        self.assertTrue(bilinear.target_met)

    def test_localized_feature_away_from_corners_and_center_is_audited(self):
        values = [[0.0] * 9 for _ in range(9)]
        values[1][6] = 12.0  # not a root corner or center
        grid = make_grid(9, 9, lambda x, y: values[int(y)][int(x)])
        tree = build_tolerance_quadtree(grid, tolerance=1.0, max_depth=2)
        self.assertEqual(tree.root.valid_noncorner_count, 77)
        self.assertEqual(tree.root.max_residual, 12.0)
        self.assertTrue(tree.root.was_subdivided)
        self.assertGreater(tree.node_count, 1)

    def test_feature_on_noncorner_shared_edge_is_detected(self):
        values = [[0.0] * 9 for _ in range(9)]
        values[4][1] = 9.0  # lies on the first horizontal split edge, not a corner
        grid = make_grid(9, 9, lambda x, y: values[int(y)][int(x)])
        tree = build_tolerance_quadtree(grid, tolerance=0.1, max_depth=1)
        self.assertEqual(tree.root.max_residual, 9.0)
        self.assertTrue(tree.root.was_subdivided)
        self.assertTrue(any(node.max_residual and node.max_residual > 0 for node in tree.leaves))

    def test_max_depth_zero_reports_unmet_target(self):
        grid = make_grid(5, 5, lambda x, y: 10.0 if (int(x), int(y)) == (1, 3) else 0.0)
        tree = build_tolerance_quadtree(grid, tolerance=0.5, max_depth=0)
        self.assertFalse(tree.root.was_subdivided)
        self.assertEqual(tree.root.depth, 0)
        self.assertEqual(tree.root.termination_reason, "max_depth")
        self.assertEqual(tree.root.max_residual, 10.0)
        self.assertFalse(tree.root.tolerance_met)
        self.assertFalse(tree.target_met)

    def test_odd_dimensions_and_two_child_narrow_strip_terminate(self):
        grid = make_grid(5, 7, lambda x, y: (x * y) + (20 if (int(x), int(y)) == (1, 3) else 0))
        tree = build_tolerance_quadtree(grid, tolerance=0.25, max_depth=4)
        self.assertGreater(tree.node_count, 1)
        self.assertLessEqual(tree.maximum_depth_reached, 4)
        for node in nodes(tree.root):
            for child in node.children:
                iy0, iy1, ix0, ix1 = node.index_bounds
                cy0, cy1, cx0, cx1 = child.index_bounds
                self.assertTrue(iy0 <= cy0 <= cy1 <= iy1)
                self.assertTrue(ix0 <= cx0 <= cx1 <= ix1)
                self.assertTrue((cy1-cy0) < (iy1-iy0) or (cx1-cx0) < (ix1-ix0))

        strip = make_grid(1, 9, lambda x, y: 8.0 if int(x) == 3 else 0.0)
        narrow = build_tolerance_quadtree(strip, tolerance=0.0, max_depth=5)
        self.assertGreater(narrow.node_count, 1)
        self.assertTrue(any(len(node.children) == 2 for node in nodes(narrow.root)))
        self.assertTrue(all(node.depth <= 5 for node in nodes(narrow.root)))

    def test_shared_corner_registry_deduplicates_sibling_supports(self):
        tree = build_tolerance_quadtree(
            make_grid(5, 5, lambda x, y: x + y + (10 if (int(x), int(y)) == (1, 1) else 0)),
            tolerance=0.0, max_depth=1,
        )
        self.assertEqual(len(tree.root.children), 4)
        child_corner_refs = sum(len(child.corner_references) for child in tree.root.children)
        self.assertEqual(child_corner_refs, 16)
        self.assertEqual(tree.retained_sample_count, 9)
        self.assertEqual(len(set(tree.retained_sample_ids)), 9)
        self.assertGreater(tree.unique_input_observations_examined, tree.retained_sample_count)
        self.assertEqual(tree.unique_input_observations_examined, 25)

    def test_periodic_seam_corners_share_original_sample_identity(self):
        grid = make_grid(3, 360, lambda x, y: 0.0, periodic=True)
        tree = build_tolerance_quadtree(grid, tolerance=0.0, max_depth=1)
        self.assertEqual(tree.root.index_bounds, (0, 2, 0, 360))
        ids = tuple(ref.sample_id for ref in tree.root.corner_references)
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(ids[2], ids[3])
        self.assertEqual(tree.retained_sample_count, 2)

    def test_missing_corner_support_is_not_reported_as_zero_error_success(self):
        grid = make_grid(3, 3, lambda x, y: x + y, missing={(0, 0)})
        tree = build_tolerance_quadtree(grid, tolerance=100.0, max_depth=3)
        self.assertFalse(tree.root.support_complete)
        self.assertIsNone(tree.root.max_residual)
        self.assertFalse(tree.root.tolerance_met)
        self.assertTrue(tree.root.was_subdivided)
        unsupported_leaves = [leaf for leaf in tree.leaves if not leaf.support_complete]
        self.assertTrue(unsupported_leaves)
        self.assertTrue(all(leaf.max_residual is None and not leaf.tolerance_met
                            for leaf in unsupported_leaves))
        self.assertTrue(all(leaf.termination_reason in {
            "unsupported_support", "max_depth_unsupported"
        } for leaf in unsupported_leaves))

        all_missing = make_grid(5, 5, lambda x, y: 0.0,
                                missing={(iy, ix) for iy in range(5) for ix in range(5)})
        empty_support = build_tolerance_quadtree(all_missing, tolerance=0, max_depth=5)
        self.assertEqual(empty_support.node_count, 1)
        self.assertEqual(empty_support.root.termination_reason, "unsupported_support")
        self.assertIsNone(empty_support.root.max_residual)
        self.assertFalse(empty_support.target_met)

    def test_atomic_grid_is_exact_and_empty_or_malformed_bounds_fail(self):
        atomic = build_tolerance_quadtree(make_grid(1, 1, lambda x, y: 3),
                                          tolerance=0, max_depth=0)
        self.assertEqual(atomic.node_count, 1)
        self.assertEqual(atomic.root.max_residual, 0.0)
        self.assertTrue(atomic.target_met)
        base = make_grid(2, 2, lambda x, y: x + y)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            build_tolerance_quadtree(replace(base, latitudes=(1.0, 0.0)),
                                     tolerance=1, max_depth=1)
        with self.assertRaisesRegex(ValueError, "row 0 does not match"):
            build_tolerance_quadtree(replace(base, values=((1.0,), (2.0,))),
                                     tolerance=1, max_depth=1)

    def test_invalid_tolerance_depth_and_repeated_builds(self):
        grid = make_grid(5, 7, lambda x, y: (x + 1) * (y + 2))
        for tolerance in (-1, math.inf, math.nan, True):
            with self.subTest(tolerance=tolerance):
                with self.assertRaisesRegex(ValueError, "tolerance must be"):
                    build_tolerance_quadtree(grid, tolerance=tolerance, max_depth=2)
        for depth in (-1, True, 2.0):
            with self.subTest(depth=depth):
                with self.assertRaisesRegex(ValueError, "max_depth must be"):
                    build_tolerance_quadtree(grid, tolerance=1, max_depth=depth)
        first = build_tolerance_quadtree(grid, tolerance=1, max_depth=3)
        second = build_tolerance_quadtree(grid, tolerance=1, max_depth=3)
        self.assertEqual(first, second)

    def test_arbitrary_bilinear_points_and_original_grid_reconstruction(self):
        grid = make_grid(5, 7, lambda x, y: 1 + 2*x - 3*y + 0.5*x*y)
        tree = build_tolerance_quadtree(grid, tolerance=1e-10, max_depth=3)
        for x, y in ((0.25, 1.75), (3.2, 2.4), (5.9, 0.01)):
            predicted = reconstruct_quadtree_point(tree, x, y)
            expected = 1 + 2*x - 3*y + 0.5*x*y
            self.assertTrue(predicted.supported)
            self.assertAlmostEqual(predicted.value, expected)
        reconstruction = reconstruct_quadtree_grid(
            tree, longitude_coordinates=grid.longitudes, latitude_coordinates=grid.latitudes
        )
        for iy, row in enumerate(reconstruction.values):
            for ix, value in enumerate(row):
                leaf = locate_leaf(tree, grid.longitudes[ix], grid.latitudes[iy])
                x0, y0, x1, y1 = leaf.geographic_bounds
                expected = bilinear_interpolate_cell(
                    grid.longitudes[ix], grid.latitudes[iy], x0=x0, x1=x1,
                    y0=y0, y1=y1, corner_values=leaf.corner_values,
                )
                self.assertEqual(reconstruction.supported_mask[iy][ix], expected.supported)
                if expected.supported:
                    self.assertAlmostEqual(value, expected.value)

    def test_boundary_ownership_partition_and_outer_edges(self):
        grid = make_grid(9, 9, lambda x, y: 30.0 if (int(x), int(y)) == (1, 7) else x*y)
        tree = build_tolerance_quadtree(grid, tolerance=0.1, max_depth=3)
        # Every original grid point and a dense set of arbitrary points has one owner.
        for y in [i / 4 for i in range(33)]:
            for x in [i / 4 for i in range(33)]:
                self.assertIsNotNone(locate_leaf(tree, x, y), (x, y))
        self.assertEqual(locate_leaf(tree, 4, 2).geographic_bounds[0], 4)
        self.assertEqual(locate_leaf(tree, 2, 4).geographic_bounds[1], 4)
        self.assertIsNotNone(locate_leaf(tree, 8, 8))
        self.assertIsNone(locate_leaf(tree, 8.01, 8))

    def test_periodic_seam_missing_support_and_outside_statuses(self):
        periodic = build_tolerance_quadtree(
            make_grid(3, 360, lambda x, y: 5 + y, periodic=True), tolerance=0, max_depth=1
        )
        west = reconstruct_quadtree_point(periodic, 0, 1)
        self.assertEqual(west.value, reconstruct_quadtree_point(periodic, 360, 1).value)
        self.assertEqual(west.value, reconstruct_quadtree_point(periodic, -360, 1).value)
        missing = build_tolerance_quadtree(
            make_grid(3, 3, lambda x, y: x + y, missing={(0, 0)}), tolerance=0, max_depth=1
        )
        prediction = reconstruct_quadtree_point(missing, 0.25, 0.25)
        self.assertFalse(prediction.supported)
        self.assertIn("missing", prediction.status)
        self.assertEqual(reconstruct_quadtree_point(missing, 2.1, 0).status,
                         "outside_longitude_domain")
        self.assertEqual(reconstruct_quadtree_point(missing, 1, 2.1).status,
                         "outside_latitude_domain")

    def test_reconstruction_uses_owned_tree_values_and_reports_unmet_depth(self):
        grid = make_grid(5, 5, lambda x, y: 25 if (int(x), int(y)) == (1, 3) else 0)
        tree = build_tolerance_quadtree(grid, tolerance=0.5, max_depth=0)
        before = reconstruct_quadtree_point(tree, 1.25, 2.75)
        changed_grid = replace(grid, values=tuple(tuple(999.0 for _ in row) for row in grid.values))
        del changed_grid, grid
        after = reconstruct_quadtree_point(tree, 1.25, 2.75)
        self.assertEqual(before, after)
        self.assertEqual(after.status, "tolerance_unmet")
        self.assertFalse(after.leaf_tolerance_met)
        self.assertEqual(after.termination_reason, "max_depth")
        self.assertGreater(after.leaf_max_residual, tree.tolerance)

    def test_quadtree_figures_label_patch_summary_and_reconstruction(self):
        grid = make_grid(5, 5, lambda x, y: x*y + (20 if (int(x), int(y)) == (1, 3) else 0))
        tree = build_tolerance_quadtree(grid, tolerance=1, max_depth=2)
        reconstruction = reconstruct_quadtree_grid(
            tree, longitude_coordinates=grid.longitudes, latitude_coordinates=grid.latitudes
        )
        mesh = build_quadtree_mesh_figure(tree)
        field = build_quadtree_reconstruction_figure(tree, reconstruction)
        self.assertEqual(mesh["layout"]["title"]["text"], "Adaptive mesh")
        self.assertNotIn("annotations", mesh["layout"])
        self.assertEqual(mesh["layout"]["yaxis"]["scaleanchor"], "x")
        self.assertTrue(any(trace.get("fill") == "toself" for trace in mesh["data"]))
        self.assertEqual(field["layout"]["title"]["text"], "Adaptive reconstruction")
        self.assertNotIn("annotations", field["layout"])
        self.assertEqual(field["data"][0]["type"], "heatmap")

    def test_budget_root_infeasibility_zero_error_and_exact_near_budgets(self):
        grid = make_grid(5, 5, lambda x, y: x + y)
        infeasible = build_budget_quadtree(grid, sample_budget=3, max_depth=4)
        self.assertEqual(infeasible.budget_termination_reason, "root_budget_infeasible")
        self.assertEqual(infeasible.retained_sample_count, 4)
        self.assertEqual(infeasible.unused_budget, 0)
        exact = build_budget_quadtree(make_grid(5, 5, lambda x, y: 3.0),
                                      sample_budget=4, max_depth=4)
        self.assertEqual(exact.retained_sample_count, 4)
        self.assertEqual(exact.budget_termination_reason, "zero_error")
        self.assertEqual(exact.unused_budget, 0)
        spike_grid = make_grid(5, 5, lambda x, y: 20.0 if (int(x), int(y)) == (1, 3) else 0.0)
        near = build_budget_quadtree(spike_grid, sample_budget=8, max_depth=3)
        self.assertEqual(near.retained_sample_count, 4)
        self.assertEqual(near.unused_budget, 4)
        self.assertEqual(near.budget_termination_reason, "budget_exhausted")
        exact_split = build_budget_quadtree(spike_grid, sample_budget=9, max_depth=3)
        self.assertEqual(exact_split.retained_sample_count, 9)
        self.assertTrue(exact_split.root.was_subdivided)
        self.assertLessEqual(exact_split.retained_sample_count, exact_split.requested_budget)

    def test_budget_marginal_support_union_and_stable_ties(self):
        grid = make_grid(5, 5, lambda x, y: 20.0 if (int(x), int(y)) == (1, 3) else 0.0)
        child_bounds = ((0, 2, 0, 2), (0, 2, 2, 4), (2, 4, 0, 2), (2, 4, 2, 4))
        enumerated = {
            grid.original_rows[iy][ix][0]
            for iy0, iy1, ix0, ix1 in child_bounds
            for iy, ix in ((iy0, ix0), (iy0, ix1), (iy1, ix0), (iy1, ix1))
        }
        self.assertEqual(len(enumerated), 9)
        self.assertEqual(build_budget_quadtree(grid, sample_budget=9, max_depth=2).retained_sample_count,
                         len(enumerated))

        tie_grid = make_grid(9, 9, lambda x, y: 10.0 if (int(y) == 1 and int(x) in (1, 7)) else 0.0)
        first = build_budget_quadtree(tie_grid, sample_budget=14, max_depth=3)
        second = build_budget_quadtree(tie_grid, sample_budget=14, max_depth=3)
        self.assertEqual(first, second)
        subdivided = [child.index_bounds for child in first.root.children if child.was_subdivided]
        self.assertEqual(subdivided, [(0, 4, 0, 4)])

    def test_budget_depth_odd_narrow_and_count_invariant(self):
        grid = make_grid(5, 7, lambda x, y: (x*y) + (12 if (int(x), int(y)) == (1, 3) else 0))
        depth_limited = build_budget_quadtree(grid, sample_budget=100, max_depth=0)
        self.assertEqual(depth_limited.budget_termination_reason, "depth_limited")
        self.assertFalse(depth_limited.target_met)
        narrow = make_grid(1, 9, lambda x, y: 10.0 if int(x) == 3 else 0.0)
        for budget in range(2, 24):
            tree = build_budget_quadtree(narrow, sample_budget=budget, max_depth=5)
            self.assertLessEqual(tree.retained_sample_count, budget)
            self.assertGreaterEqual(tree.unused_budget, 0)
        for budget in range(4, 32):
            tree = build_budget_quadtree(grid, sample_budget=budget, max_depth=3)
            self.assertLessEqual(tree.retained_sample_count, budget)

    def test_uniform_selection_count_can_drive_budget_api(self):
        grid = make_grid(9, 9, lambda x, y: x*y + (15 if (int(x), int(y)) == (1, 7) else 0))
        uniform = select_uniform(grid, stride_lat=4, stride_lon=4)
        adaptive = build_budget_quadtree(grid, sample_budget=uniform.retained_sample_count, max_depth=3)
        self.assertEqual(adaptive.requested_budget, uniform.retained_sample_count)
        self.assertLessEqual(adaptive.retained_sample_count, uniform.retained_sample_count)

    def test_budget_parameter_validation(self):
        grid = make_grid(3, 3, lambda x, y: x + y)
        for budget in (-1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "sample_budget must"):
                build_budget_quadtree(grid, sample_budget=budget, max_depth=2)


if __name__ == "__main__":
    unittest.main()
