import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from src.grid_processor import CanonicalGrid
from src.interpolation import interpolate_point, reconstruct_grid
from src.quadtree import build_budget_quadtree, build_tolerance_quadtree, reconstruct_quadtree_point
from src.representation_io import (
    FORMAT_VERSION, compare_representation_sizes, load_canonical_grid,
    load_quadtree_result, load_uniform_selection, representation_size,
    save_canonical_grid, save_quadtree_result, save_uniform_selection,
)
from src.uniform_sampling import select_uniform
from tests.test_quadtree import make_grid


class RepresentationIOTests(unittest.TestCase):
    def setUp(self):
        self.grid = make_grid(5, 5, lambda x, y: x + y + (12 if (int(x), int(y)) == (1, 3) else 0),
                              missing={(0, 4)})
        self.uniform = select_uniform(self.grid, stride_lat=2, stride_lon=2)
        self.adaptive = build_budget_quadtree(self.grid, sample_budget=12, max_depth=2)

    def test_canonical_uniform_and_adaptive_round_trip_without_source_grid(self):
        expected_uniform = tuple(tuple(interpolate_point(self.uniform, x, y)
                                       for x in self.grid.longitudes) for y in self.grid.latitudes)
        expected_adaptive = tuple(tuple(reconstruct_quadtree_point(self.adaptive, x, y)
                                        for x in self.grid.longitudes) for y in self.grid.latitudes)
        with TemporaryDirectory() as directory:
            original_path = Path(directory) / "canonical.aurora"
            uniform_path = Path(directory) / "uniform.aurora"
            adaptive_path = Path(directory) / "adaptive.aurora"
            save_canonical_grid(original_path, self.grid)
            save_uniform_selection(uniform_path, self.uniform)
            save_quadtree_result(adaptive_path, self.adaptive)
            loaded_grid = load_canonical_grid(original_path)
            loaded_uniform = load_uniform_selection(uniform_path)
            loaded_adaptive = load_quadtree_result(adaptive_path)
            self.assertEqual(loaded_grid.values, self.grid.values)
            self.assertEqual(loaded_grid.original_rows, self.grid.original_rows)
            self.assertEqual(loaded_uniform.virtual_seam_longitude, self.uniform.virtual_seam_longitude)
            self.assertEqual(loaded_uniform.retained_sample_count, self.uniform.retained_sample_count)
            self.assertEqual(loaded_adaptive.retained_sample_ids, self.adaptive.retained_sample_ids)
            latitudes, longitudes = loaded_grid.latitudes, loaded_grid.longitudes
            del loaded_grid
            del self.grid, self.uniform, self.adaptive
            for iy, y in enumerate(latitudes):
                for ix, x in enumerate(longitudes):
                    self.assertEqual(interpolate_point(loaded_uniform, x, y), expected_uniform[iy][ix])
                    self.assertEqual(reconstruct_quadtree_point(loaded_adaptive, x, y), expected_adaptive[iy][ix])
            self.assertEqual(representation_size(original_path), original_path.stat().st_size)
            comparison = compare_representation_sizes(original_path, adaptive_path)
            self.assertEqual(comparison.file_bytes, adaptive_path.stat().st_size)
            self.assertAlmostEqual(comparison.compression_ratio,
                                   original_path.stat().st_size / adaptive_path.stat().st_size)

    def test_uncompressed_versioned_container_and_ratio_below_one(self):
        with TemporaryDirectory() as directory:
            original = Path(directory) / "o.bin"
            method = Path(directory) / "m.bin"
            save_canonical_grid(original, self.grid)
            save_quadtree_result(method, self.adaptive)
            with ZipFile(original) as archive:
                info = archive.getinfo("representation.json")
                self.assertEqual(info.compress_type, ZIP_STORED)
                self.assertIn(f'"format_version":{FORMAT_VERSION}', archive.read(info).decode())
            # A small fixture can have more adaptive metadata than its canonical container.
            ratio = compare_representation_sizes(original, method)
            self.assertGreater(ratio.file_bytes, 0)
            self.assertGreater(ratio.canonical_original_bytes, 0)
            self.assertGreater(ratio.compression_ratio, 0)
            self.assertLess(ratio.compression_ratio, 1.0)

    def test_periodic_seam_round_trip(self):
        periodic = make_grid(3, 360, lambda x, y: 1 + y, periodic=True)
        selection = select_uniform(periodic, stride_lat=1, stride_lon=60)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "periodic.aurora"
            save_uniform_selection(path, selection)
            restored = load_uniform_selection(path)
            self.assertTrue(restored.periodic_longitude)
            self.assertEqual(restored.virtual_seam_longitude, 360.0)
            self.assertEqual(interpolate_point(restored, 360, 1), interpolate_point(selection, 0, 1))
