import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from html.parser import HTMLParser

from src.data_loader import load_raw_field
from src.grid_processor import CanonicalGrid, process_grid
from src.interpolation import Prediction, interpolate, interpolate_point, reconstruct_grid
from src.uniform_sampling import select_uniform
from src.visualization import build_uniform_reconstruction_figure, write_interactive_html


class _ExportCheck(HTMLParser):
    def __init__(self):
        super().__init__()
        self.has_plot = False
        self.has_cdn = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.has_plot |= tag == "div" and attrs.get("id") == "plot"
        self.has_cdn |= tag == "script" and "cdn.plot.ly" in attrs.get("src", "")


def make_selection(latitudes, longitudes, function, *, missing=(), periodic=False,
                   stride_lat=1, stride_lon=1):
    values = []
    masks = []
    rows = []
    source_lons = []
    source_row = 0
    missing = set(missing)
    for iy, latitude in enumerate(latitudes):
        vrow, mrow, rrow, lrow = [], [], [], []
        for ix, longitude in enumerate(longitudes):
            if (iy, ix) in missing:
                vrow.append(None)
                mrow.append(False)
            else:
                vrow.append(function(longitude, latitude))
                mrow.append(True)
            rrow.append((source_row,))
            lrow.append((longitude,))
            source_row += 1
        values.append(tuple(vrow))
        masks.append(tuple(mrow))
        rows.append(tuple(rrow))
        source_lons.append(tuple(lrow))
    seam = longitudes[-1] + 360.0 / len(longitudes) if periodic else None
    grid = CanonicalGrid(
        latitudes=tuple(latitudes),
        longitudes=tuple(longitudes),
        values=tuple(values),
        valid_mask=tuple(masks),
        original_rows=tuple(rows),
        original_longitudes=tuple(source_lons),
        selected_timestamp="2026-11-19T08:06:00Z",
        observation_time="2026-11-19T07:08:00Z",
        variable_name="Aurora",
        units=None,
        source_path="test-field.json",
        source_url=None,
        source_sha256="test-sha256",
        source_size_bytes=0,
        data_origin="test fixture",
        longitude_convention="test coordinates",
        longitude_periodic=periodic,
        virtual_seam_longitude=seam,
    )
    return grid, select_uniform(grid, stride_lat=stride_lat, stride_lon=stride_lon)


def bilinear_surface(x, y):
    return 1 + 2 * x - 3 * y + 0.5 * x * y


class InterpolationTests(unittest.TestCase):
    def test_exact_nodes_corners_edges_and_arbitrary_interior_on_nonuniform_axes(self):
        xs, ys = (2.0, 6.0, 15.0), (-4.0, 1.0, 8.0)
        _, selection = make_selection(ys, xs, bilinear_surface)
        corners = ((2.0, -4.0), (15.0, -4.0), (2.0, 8.0), (15.0, 8.0))
        for x, y in corners:
            prediction = interpolate_point(selection, x, y)
            self.assertTrue(prediction.supported)
            self.assertEqual(prediction.value, bilinear_surface(x, y))
        # Edge point with x=6 and y=4 uses the actual coordinate fractions.
        edge = interpolate_point(selection, 6.0, 4.0)
        self.assertAlmostEqual(edge.value, bilinear_surface(6.0, 4.0))
        outer_edge = interpolate_point(selection, 15.0, 4.5)
        self.assertTrue(outer_edge.supported)
        self.assertAlmostEqual(outer_edge.value, bilinear_surface(15.0, 4.5))
        # This query lies inside the nonuniform cell [6,15] x [1,8].
        interior = interpolate_point(selection, 10.0, 4.5)
        self.assertTrue(interior.supported)
        self.assertAlmostEqual(interior.value, bilinear_surface(10.0, 4.5))

    def test_constant_field_and_scalar_array_broadcast_shapes(self):
        _, selection = make_selection((0.0, 2.0), (-3.0, 1.0, 10.0), lambda x, y: 7.25)
        scalar = interpolate(selection, 4.0, 1.0)
        self.assertIsInstance(scalar, Prediction)
        self.assertEqual(scalar.value, 7.25)
        array = interpolate(selection, (-3.0, 0.0, 10.0), 1.0)
        self.assertEqual(len(array), 3)
        self.assertEqual(tuple(p.value for p in array), (7.25, 7.25, 7.25))
        self.assertTrue(all(p.supported for p in array))
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            interpolate(selection, (0.0, 1.0), (0.0, 1.0, 2.0))
        with self.assertRaisesRegex(ValueError, "not booleans"):
            interpolate(selection, True, 0.0)

    def test_stride_one_reconstructs_original_valid_field(self):
        raw_path = Path(__file__).resolve().parents[1] / "data/raw/ovation_aurora_latest.json"
        grid = process_grid(load_raw_field(raw_path))
        selection = select_uniform(grid, stride_lat=1, stride_lon=1)
        result = reconstruct_grid(
            selection, longitude_coordinates=grid.longitudes, latitude_coordinates=grid.latitudes
        )
        self.assertEqual(result.values, grid.values)
        self.assertEqual(result.supported_mask, grid.valid_mask)
        self.assertTrue(all(all(row) for row in result.supported_mask))

    def test_shuffled_input_order_reconstructs_equivalently(self):
        coordinates = [[x, y, bilinear_surface(x, y)] for y in (-1, 1, 3) for x in (-2, 0, 2)]
        shuffled = list(coordinates)
        random.Random(73).shuffle(shuffled)
        docs = []
        for rows in (coordinates, shuffled):
            docs.append({
                "Observation Time": "2026-11-19T07:08:00Z",
                "Forecast Time": "2026-11-19T08:06:00Z",
                "Data Format": "[Longitude, Latitude, Aurora]",
                "coordinates": rows,
                "type": "MultiPoint",
            })
        grids = []
        with tempfile.TemporaryDirectory() as tmp:
            for index, doc in enumerate(docs):
                path = Path(tmp) / f"{index}.json"
                path.write_text(json.dumps(doc), encoding="utf-8")
                grids.append(process_grid(load_raw_field(path)))
        predictions = []
        for grid in grids:
            selected = select_uniform(grid, stride_lat=1, stride_lon=1)
            predictions.append(interpolate_point(selected, 1.0, 1.25))
        self.assertEqual(predictions[0], predictions[1])
        self.assertAlmostEqual(predictions[0].value, bilinear_surface(1.0, 1.25))

    def test_missing_support_status_exact_node_and_zero_weight_missing_corner(self):
        _, selection = make_selection((0.0, 1.0), (0.0, 1.0),
                                      lambda x, y: 1 + x + 2 * y,
                                      missing={(0, 1)})
        exact = interpolate_point(selection, 0.0, 0.0)
        self.assertTrue(exact.supported)
        self.assertEqual(exact.value, 1)
        # At x=0 the missing x=1 corners have exactly zero weights.
        edge = interpolate_point(selection, 0.0, 0.5)
        self.assertTrue(edge.supported)
        self.assertEqual(edge.value, 2.0)
        center = interpolate_point(selection, 0.5, 0.5)
        self.assertFalse(center.supported)
        self.assertIsNone(center.value)
        self.assertEqual(center.status, "missing_interpolation_support")
        missing_exact, one_node = make_selection((0.0, 1.0), (0.0, 1.0), lambda x, y: x + y,
                                                 missing={(0, 1)})
        missing_prediction = interpolate_point(one_node, 1.0, 0.0)
        self.assertEqual(missing_prediction.status, "missing_exact_sample")

    def test_outside_domain_invalid_coordinates_and_degenerate_axis(self):
        _, selection = make_selection((0.0, 2.0), (-1.0, 3.0), lambda x, y: x + y)
        self.assertEqual(interpolate_point(selection, -1.1, 1.0).status, "outside_longitude_domain")
        self.assertEqual(interpolate_point(selection, 0.0, 2.1).status, "outside_latitude_domain")
        with self.assertRaisesRegex(ValueError, "finite real number"):
            interpolate_point(selection, float("nan"), 0.0)
        _, one_lat = make_selection((5.0,), (-2.0, 4.0), lambda x, y: 2 * x + y)
        self.assertAlmostEqual(interpolate_point(one_lat, 1.0, 5.0).value, 7.0)
        self.assertEqual(interpolate_point(one_lat, 1.0, 5.1).status, "outside_latitude_domain")

    def test_periodic_seam_wraps_queries_without_adding_a_sample(self):
        lons = tuple(float(x) for x in range(-180, 180))
        _, selection = make_selection((-1.0, 1.0), lons,
                                      lambda x, y: math.cos(math.radians(x)) + y,
                                      periodic=True, stride_lon=90)
        self.assertEqual(selection.retained_sample_count, 2 * len(selection.longitude_indices))
        self.assertEqual(selection.virtual_seam_sample_ids[0], selection.sample_ids[0][0])
        left = interpolate_point(selection, 179.5, 0.0)
        wrapped = interpolate_point(selection, -180.5, 0.0)
        self.assertTrue(left.supported and wrapped.supported)
        self.assertAlmostEqual(left.value, wrapped.value)
        seam = interpolate_point(selection, 180.0, 0.0)
        exact = interpolate_point(selection, -180.0, 0.0)
        self.assertEqual(seam, exact)

    def test_single_retained_periodic_longitude_has_documented_constant_extension(self):
        lons = tuple(float(x) for x in range(-180, 180))
        _, selection = make_selection((-1.0, 1.0), lons, lambda x, y: 5 + 2 * y,
                                      periodic=True, stride_lon=400)
        self.assertEqual(len(selection.longitudes), 1)
        prediction = interpolate_point(selection, 123.0, 0.0)
        self.assertTrue(prediction.supported)
        self.assertEqual(prediction.value, 5.0)

    def test_reconstruction_uses_only_retained_samples_and_leaves_source_unchanged(self):
        grid, selection = make_selection((0.0, 1.0, 2.0), (0.0, 1.0, 2.0),
                                         lambda x, y: 1 + 2 * x + 3 * y)
        # Change only a discarded interior truth value after building the retained
        # representation. Reconstruction's API accepts no original value array.
        original_values = grid.values
        changed_values = tuple(
            tuple(9999.0 if (iy, ix) == (1, 1) else value for ix, value in enumerate(row))
            for iy, row in enumerate(grid.values)
        )
        changed_grid = CanonicalGrid(**{**grid.__dict__, "values": changed_values})
        result = reconstruct_grid(
            selection, longitude_coordinates=changed_grid.longitudes,
            latitude_coordinates=changed_grid.latitudes
        )
        self.assertEqual(grid.values, original_values)
        self.assertEqual(result.values[1][1], 6.0)
        self.assertNotEqual(result.values[1][1], changed_grid.values[1][1])

    def test_uniform_reconstruction_figure_and_html_export(self):
        _, selection = make_selection((0.0, 1.0), (0.0, 1.0), lambda x, y: x + y)
        reconstruction = reconstruct_grid(selection, longitude_coordinates=(0.0, 0.5, 1.0),
                                          latitude_coordinates=(0.0, 0.5, 1.0))
        figure = build_uniform_reconstruction_figure(selection, reconstruction)
        self.assertEqual(figure["data"][0]["z"], [list(row) for row in reconstruction.values])
        self.assertEqual(figure["data"][0]["colorscale"], "Viridis")
        self.assertIn("Longitude", figure["layout"]["xaxis"]["title"]["text"])
        self.assertEqual(figure["layout"]["title"]["text"], "Uniform reconstruction")
        self.assertEqual(figure["layout"]["yaxis"]["scaleanchor"], "x")
        with tempfile.TemporaryDirectory() as tmp:
            path = write_interactive_html(figure, Path(tmp) / "reconstruction.html")
            content = path.read_text(encoding="utf-8")
            parser = _ExportCheck()
            parser.feed(content)
            self.assertTrue(parser.has_plot and parser.has_cdn)
            self.assertIn("Plotly.newPlot", content)


if __name__ == "__main__":
    unittest.main()
