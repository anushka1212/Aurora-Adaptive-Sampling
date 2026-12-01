import json
from pathlib import Path
import tempfile
import unittest
from html.parser import HTMLParser

from src.data_loader import load_raw_field
from src.grid_processor import process_grid
from src.visualization import build_original_figure, write_interactive_html


class _HTMLCheck(HTMLParser):
    def __init__(self):
        super().__init__()
        self.plot_div = False
        self.script_loaded = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "div" and attrs.get("id") == "plot":
            self.plot_div = True
        if tag == "script" and "cdn.plot.ly" in attrs.get("src", ""):
            self.script_loaded = True


class GridProcessorTests(unittest.TestCase):
    def load_doc(self, coordinates):
        doc = {
            "Observation Time": "2026-11-19T07:08:00Z",
            "Forecast Time": "2026-11-19T08:06:00Z",
            "Data Format": "[Longitude, Latitude, Aurora]",
            "coordinates": coordinates,
            "type": "MultiPoint",
        }
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "field.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        return process_grid(load_raw_field(path))

    def test_shuffled_order_grid_orientation_and_mapping(self):
        grid = self.load_doc([[1, 1, 11], [0, 0, 0], [0, 1, 10], [1, 0, 1]])
        self.assertEqual(grid.latitudes, (0.0, 1.0))
        self.assertEqual(grid.longitudes, (0.0, 1.0))
        self.assertEqual(grid.values, ((0, 1), (10, 11)))
        self.assertEqual(grid.original_values_in_input_order(), (11, 0, 10, 1))
        self.assertEqual(grid.original_rows[1][1], (0,))
        self.assertEqual(grid.selected_timestamp, "2026-11-19T08:06:00Z")

    def test_missing_marker_and_absent_coordinate_are_explicit(self):
        grid = self.load_doc([[0, 0, 3], [1, 0, None], [0, 1, 4]])
        self.assertEqual(grid.values, ((3, None), (4, None)))
        self.assertEqual(grid.valid_mask, ((True, False), (True, False)))
        self.assertEqual(grid.original_rows[1][1], ())

    def test_identical_duplicates_share_cell_and_preserve_row_mapping(self):
        grid = self.load_doc([[0, 0, 2], [0, 0, 2]])
        self.assertEqual(grid.values, ((2,),))
        self.assertEqual(grid.original_rows[0][0], (0, 1))
        self.assertEqual(grid.original_values_in_input_order(), (2, 2))

    def test_conflicting_duplicate_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate coordinate values"):
            self.load_doc([[0, 0, 2], [0, 0, 3]])

    def test_irregular_axis_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported irregular structure.*latitude spacing"):
            self.load_doc([[0, 0, 1], [1, 1, 2], [2, 3, 3]])

    def test_global_longitude_seam_is_virtual_and_reversible(self):
        grid = self.load_doc([[lon, 0, lon] for lon in range(360)])
        self.assertTrue(grid.longitude_periodic)
        self.assertEqual((grid.longitudes[0], grid.longitudes[-1]), (-180.0, 179.0))
        self.assertEqual(grid.virtual_seam_longitude, 180.0)
        self.assertEqual(len(grid.original_rows[0]), 360)
        self.assertEqual(grid.original_values_in_input_order(), tuple(range(360)))

    def test_plot_spec_contains_every_original_value_and_export_is_openable_html(self):
        grid = self.load_doc([[0, 0, 1], [1, 0, 2], [0, 1, 3], [1, 1, 4]])
        figure = build_original_figure(grid)
        self.assertEqual(figure["data"][0]["z"], [list(row) for row in grid.values])
        self.assertEqual(len(figure["data"][0]["x"]), 2)
        self.assertEqual(len(figure["data"][0]["y"]), 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_interactive_html(figure, Path(tmp) / "figure.html")
            content = path.read_text(encoding="utf-8")
            parser = _HTMLCheck()
            parser.feed(content)
            self.assertTrue(parser.plot_div)
            self.assertTrue(parser.script_loaded)
            self.assertIn("Plotly.newPlot", content)
            self.assertIn("\"z\":[[1,2],[3,4]]", content)

    def test_noaa_plot_contains_every_original_row_value(self):
        raw_path = Path(__file__).resolve().parents[1] / "data/raw/ovation_aurora_latest.json"
        field = load_raw_field(raw_path)
        grid = process_grid(field)
        figure = build_original_figure(grid)
        original_by_row = [None] * len(field.observations)
        for obs in field.observations:
            original_by_row[obs.original_row] = obs.value
        self.assertEqual(grid.original_values_in_input_order(), tuple(original_by_row))
        plotted = [value for row in figure["data"][0]["z"] for value in row]
        self.assertEqual(len(plotted), 65160)
        self.assertEqual(sorted(plotted), sorted(original_by_row))
        self.assertEqual(sum(grid.valid_mask[iy][ix] for iy in range(len(grid.latitudes))
                             for ix in range(len(grid.longitudes))), 65160)


if __name__ == "__main__":
    unittest.main()
