import tempfile
import unittest
from pathlib import Path

from src.visualization import apply_map_layout, compose_comparison_maps, write_interactive_html


class VisualLayoutTests(unittest.TestCase):
    def _map(self, title, scale="Viridis"):
        return {"data": [{"type": "heatmap", "x": [-180, 0, 180], "y": [-90, 0, 90],
                          "z": [[0, 1, 2], [2, 1, 0], [0, 1, 2]],
                          "colorscale": scale, "colorbar": {"title": "values"}}],
                "layout": apply_map_layout({"xaxis": {}, "yaxis": {}},
                    x_range=[-180, 180], y_range=[-90, 90], title=title)}

    def test_comparison_maps_align_shared_color_scale_and_axis_ratio(self):
        figures = [self._map("Original"), self._map("Uniform"), self._map("Adaptive")]
        combined = compose_comparison_maps(figures, ["Original", "Uniform", "Adaptive"],
                                           value_range=(0, 19), colorbar_title="Aurora")
        self.assertEqual(len(combined["data"]), 3)
        self.assertEqual(combined["layout"]["coloraxis"]["cmin"], 0)
        self.assertEqual(combined["layout"]["coloraxis"]["cmax"], 19)
        self.assertTrue(all(trace["coloraxis"] == "coloraxis" for trace in combined["data"]))
        self.assertEqual(combined["layout"]["yaxis"]["scaleanchor"], "x")
        self.assertEqual(combined["layout"]["yaxis3"]["scaleanchor"], "x3")
        self.assertNotIn("colorbar", combined["data"][0])
        self.assertEqual([item["text"] for item in combined["layout"]["annotations"]],
                         ["Original", "Uniform", "Adaptive"])
        self.assertEqual([(item["xref"], item["yref"]) for item in combined["layout"]["annotations"]],
                         [("x domain", "y domain"), ("x2 domain", "y2 domain"),
                          ("x3 domain", "y3 domain")])
        for title in combined["layout"]["annotations"]:
            self.assertEqual((title["x"], title["y"], title["xanchor"], title["yanchor"]),
                             (0.5, 1.05, "center", "bottom"))
            self.assertEqual(title["font"]["size"], 15)

    def test_two_panel_error_comparison_uses_its_own_subplot_domains(self):
        figures = [self._map("Uniform error", "RdBu"), self._map("Adaptive error", "RdBu")]
        combined = compose_comparison_maps(figures, ["Uniform", "Adaptive"],
                                           value_range=(-4, 4), colorbar_title="Residual")
        self.assertEqual([item["text"] for item in combined["layout"]["annotations"]],
                         ["Uniform", "Adaptive"])
        self.assertEqual([(item["xref"], item["yref"]) for item in combined["layout"]["annotations"]],
                         [("x domain", "y domain"), ("x2 domain", "y2 domain")])
        self.assertEqual(combined["layout"]["coloraxis"]["colorscale"], "RdBu")

    def test_standalone_html_keeps_wrapped_caption_outside_plot(self):
        figure = self._map("Original field")
        with tempfile.TemporaryDirectory() as temporary:
            path = write_interactive_html(figure, Path(temporary) / "map.html",
                caption="Source URL https://example.test/path\nLongitude normalization [−180°, 180°).",
                page_title="Original field")
            html = path.read_text(encoding="utf-8")
        self.assertIn("overflow-wrap:anywhere", html)
        self.assertIn("<footer>Source URL https://example.test/path<br>", html)
        self.assertIn("Longitude normalization", html)
        self.assertIn("responsive:true", html)
        self.assertEqual(figure["layout"]["title"]["text"], "Original field")


if __name__ == "__main__":
    unittest.main()
