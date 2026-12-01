import json
from pathlib import Path
import tempfile
import unittest

from src.data_loader import load_raw_field
from src.grid_processor import process_grid
from src.uniform_sampling import select_uniform


class UniformSamplingTests(unittest.TestCase):
    def make_grid(self, nlat, nlon, *, absent=(), missing=(), periodic=False):
        latitudes = list(range(nlat))
        longitudes = list(range(nlon))
        if periodic:
            if nlon != 360:
                raise ValueError("test periodic grid must have 360 longitude positions")
            longitudes = list(range(360))
        coordinates = []
        for iy, lat in enumerate(latitudes):
            for ix, lon in enumerate(longitudes):
                if (iy, ix) in absent:
                    continue
                value = None if (iy, ix) in missing else iy * 100 + ix
                coordinates.append([lon, lat, value])
        doc = {
            "Observation Time": "2026-11-19T07:08:00Z",
            "Forecast Time": "2026-11-19T08:06:00Z",
            "Data Format": "[Longitude, Latitude, Aurora]",
            "coordinates": coordinates,
            "type": "MultiPoint",
        }
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "grid.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        return process_grid(load_raw_field(path))

    def test_five_by_seven_stride_two_retains_twelve_slots(self):
        selected = select_uniform(self.make_grid(5, 7), stride_lat=2, stride_lon=2)
        self.assertEqual(selected.latitude_indices, (0, 2, 4))
        self.assertEqual(selected.longitude_indices, (0, 2, 4, 6))
        self.assertEqual(selected.selected_slots, 12)
        self.assertEqual(selected.retained_sample_count, 12)
        self.assertEqual(selected.values, ((0, 2, 4, 6), (200, 202, 204, 206), (400, 402, 404, 406)))

    def test_length_six_stride_two_appends_final_boundary_and_short_interval(self):
        selected = select_uniform(self.make_grid(6, 1), stride_lat=2, stride_lon=2)
        self.assertEqual(selected.latitude_indices, (0, 2, 4, 5))
        self.assertEqual(selected.latitude_intervals, (2, 2, 1))
        self.assertTrue(selected.appended_latitude_boundary)

    def test_stride_one_reproduces_every_grid_value(self):
        grid = self.make_grid(3, 4)
        selected = select_uniform(grid, stride_lat=1, stride_lon=1)
        self.assertEqual(selected.latitude_indices, (0, 1, 2))
        self.assertEqual(selected.longitude_indices, (0, 1, 2, 3))
        self.assertEqual(selected.values, grid.values)
        self.assertEqual(selected.valid_mask, grid.valid_mask)
        self.assertEqual(selected.retained_sample_count, 12)

    def test_strides_larger_than_nonperiodic_axes_keep_endpoints(self):
        selected = select_uniform(self.make_grid(5, 7), stride_lat=20, stride_lon=20)
        self.assertEqual(selected.latitude_indices, (0, 4))
        self.assertEqual(selected.longitude_indices, (0, 6))
        self.assertEqual(selected.selected_slots, 4)
        self.assertTrue(selected.appended_latitude_boundary)
        self.assertTrue(selected.appended_longitude_boundary)

    def test_separate_strides_and_non_square_grid(self):
        selected = select_uniform(self.make_grid(5, 7), stride_lat=2, stride_lon=3)
        self.assertEqual(selected.latitude_indices, (0, 2, 4))
        self.assertEqual(selected.longitude_indices, (0, 3, 6))
        self.assertEqual(selected.selected_slots, 9)

    def test_invalid_stride_types_and_values_are_rejected(self):
        grid = self.make_grid(2, 3)
        for invalid in (0, -1, True, False, 1.5, "2"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    select_uniform(grid, stride_lat=invalid, stride_lon=1)
        with self.assertRaisesRegex(ValueError, "stride_lon must be a positive integer"):
            select_uniform(grid, stride_lat=1, stride_lon=True)

    def test_missing_and_absent_selected_locations_are_counted_separately(self):
        grid = self.make_grid(3, 3, absent={(1, 1)}, missing={(2, 2)})
        selected = select_uniform(grid, stride_lat=1, stride_lon=1)
        self.assertEqual(selected.selected_slots, 9)
        self.assertEqual(selected.invalid_selected_slots, 2)
        self.assertEqual(selected.retained_sample_count, 7)
        self.assertFalse(selected.valid_mask[1][1])
        self.assertFalse(selected.valid_mask[2][2])

    def test_one_point_axes_are_supported(self):
        selected = select_uniform(self.make_grid(1, 1), stride_lat=5, stride_lon=9)
        self.assertEqual(selected.latitude_indices, (0,))
        self.assertEqual(selected.longitude_indices, (0,))
        self.assertEqual(selected.values, ((0,),))
        self.assertEqual(selected.retained_sample_count, 1)

    def test_periodic_virtual_seam_alias_does_not_increase_sample_count(self):
        selected = select_uniform(self.make_grid(1, 360, periodic=True), stride_lat=1, stride_lon=7)
        self.assertTrue(selected.periodic_longitude)
        self.assertEqual(selected.longitude_indices, tuple(range(0, 360, 7)))
        self.assertEqual(selected.virtual_seam_longitude, 180.0)
        self.assertEqual(selected.longitude_intervals[-1], 3.0)
        self.assertEqual(selected.virtual_seam_sample_ids[0], selected.sample_ids[0][0])
        self.assertEqual(selected.selected_slots, selected.retained_sample_count)
        self.assertEqual(selected.selected_slots, len(selected.longitude_indices))
        self.assertEqual(len(set(selected.virtual_seam_sample_ids)), 1)


if __name__ == "__main__":
    unittest.main()
