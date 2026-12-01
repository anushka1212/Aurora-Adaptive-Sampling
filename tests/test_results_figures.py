import csv
import json
import unittest
from pathlib import Path

from src.results_figures import (
    build_error_vs_samples_figure, build_storage_vs_error_figure,
    build_summary_table_figure, build_timing_figure, timing_groups,
)


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/runs/synthetic_smoke_phase6a_final3"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ResultsFigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candidates = read_csv(RUN / "candidates.csv")
        cls.summaries = read_csv(RUN / "experiment_results.csv")
        cls.manifest = json.loads((RUN / "manifest.json").read_text())

    def test_error_and_storage_plots_keep_zero_errors_and_failed_statuses(self):
        error = build_error_vs_samples_figure(self.candidates, self.manifest)
        storage = build_storage_vs_error_figure(self.candidates, self.manifest)
        self.assertIn(0.0, error["data"][0]["y"])
        self.assertEqual(error["layout"]["yaxis"]["rangemode"], "tozero")
        for figure in (error,):
            legend = figure["layout"]["legend"]
            self.assertEqual(legend["orientation"], "v")
            self.assertEqual(legend["x"], 1.03)
            self.assertEqual(legend["font"]["size"], 14)
            self.assertGreaterEqual(figure["layout"]["margin"]["r"], 180)
            self.assertNotIn("entrywidth", legend)
        self.assertEqual(storage["layout"]["xaxis"]["type"], "log")
        self.assertEqual(storage["layout"]["xaxis"]["ticktext"], ["2 kB", "10 kB", "100 kB", "1 MB"])
        self.assertEqual(storage["layout"]["legend"]["orientation"], "v")
        self.assertEqual(storage["layout"]["legend"]["x"], 1.03)
        self.assertEqual(storage["layout"]["legend"]["font"]["size"], 14)
        self.assertGreaterEqual(storage["layout"]["margin"]["r"], 180)
        self.assertNotIn("entrywidth", storage["layout"]["legend"])
        self.assertNotIn("title", storage["layout"]["legend"])
        self.assertEqual([trace["name"] for trace in storage["data"]], ["Uniform", "Adaptive"])
        self.assertEqual(len(storage["data"]), 2)
        self.assertEqual(len(error["data"]), 2)
        self.assertLess(storage["layout"]["yaxis"]["range"][0], 0)
        self.assertGreater(storage["layout"]["yaxis"]["range"][1],
                           max(float(row["max_error"]) for row in self.candidates if row["max_error"]))
        expected_storage = {int(row["file_bytes"]) for row in self.candidates}
        actual_storage = {value for trace in storage["data"] for value in trace["x"]}
        self.assertEqual(actual_storage, expected_storage)
        byte_hover = {item[6] for trace in storage["data"] for item in trace["customdata"]}
        self.assertEqual(byte_hover, {row["file_bytes"] for row in self.candidates})
        self.assertTrue(any(symbol == "x" for trace in error["data"]
                            for symbol in trace["marker"]["symbol"]))
        self.assertEqual(error["layout"]["title"]["text"], "MaxError vs. retained samples")
        self.assertTrue(all("<br>" not in fig["layout"]["title"]["text"]
                            for fig in (error, storage)))
        self.assertNotIn("annotations", error["layout"])

    def test_timing_and_budget_fixed_error_table_cover_saved_rows(self):
        timing = build_timing_figure(self.candidates, self.manifest)
        table = build_summary_table_figure(self.candidates, self.summaries, self.manifest)
        self.assertEqual(len(timing["data"]), 2)
        self.assertTrue(all(len(trace["x"]) for trace in timing["data"]))
        self.assertEqual(timing["data"][0]["orientation"], "h")
        self.assertFalse(timing["layout"]["showlegend"])
        self.assertNotIn("legend", timing["layout"])
        self.assertTrue(all("Uniform —" in label or "Adaptive —" in label
                            for trace in timing["data"] for label in trace["y"]))
        self.assertTrue(all(trace["textposition"] == "outside" for trace in timing["data"]))
        self.assertIn("all candidates", timing["layout"]["title"]["text"])
        ids = {item[0] for trace in timing["data"] for item in trace["customdata"]}
        self.assertEqual(ids, {row["candidate_id"] for row in self.candidates})
        build = build_timing_figure(self.candidates, self.manifest, measurement="build_seconds")
        self.assertIn("Build time", build["layout"]["title"]["text"])
        groups = timing_groups(self.candidates)
        budgets = [float(group.split(":")[1]) for group in groups if group.startswith("budget:")]
        targets = [float(group.split(":")[1]) for group in groups if group.startswith("fixed_error:")]
        self.assertEqual(budgets, sorted(budgets))
        self.assertEqual(targets, sorted(targets))
        fixed_group = next(group for group in groups if group.startswith("fixed_error:"))
        fixed_target = fixed_group.split(":")[1]
        page = build_timing_figure(self.candidates, self.manifest, measurement="build_seconds", group=fixed_group)
        expected_counts = [sum(row["method"] == method and row["protocol"] == "fixed_error"
                               and float(row["target_error"]) == float(fixed_target)
                               for row in self.candidates) for method in ("uniform", "adaptive")]
        self.assertEqual([len(trace["x"]) for trace in page["data"]], expected_counts)
        self.assertGreaterEqual(page["layout"]["height"], 350)
        self.assertLessEqual(page["layout"]["height"], 750)
        self.assertFalse(page["layout"]["showlegend"])
        self.assertEqual({item[9] for trace in page["data"] for item in trace["customdata"]},
                         {row["build_seconds"] for row in self.candidates
                          if row["protocol"] == "fixed_error" and float(row["target_error"]) == float(fixed_target)})
        self.assertTrue(all("stride" in label or "tol" in label for trace in page["data"] for label in trace["y"]))
        for method_index, method in enumerate(("uniform", "adaptive")):
            expected = [float(row["build_seconds"]) for row in self.candidates
                        if row["method"] == method and row["protocol"] == "fixed_error"
                        and float(row["target_error"]) == float(fixed_target)]
            self.assertEqual(sorted(page["data"][method_index]["x"]), sorted(expected))
        zero_rows = [dict(row) for row in self.candidates if row["protocol"] == "fixed_error"
                     and float(row["target_error"]) == float(fixed_target)]
        zero_candidate = zero_rows[0]["candidate_id"]
        zero_rows[0]["build_seconds"] = "0"
        logarithmic = build_timing_figure(zero_rows, self.manifest, measurement="build_seconds",
                                          group=fixed_group, view="log")
        linear = build_timing_figure(zero_rows, self.manifest, measurement="build_seconds",
                                     group=fixed_group, view="linear")
        self.assertEqual(logarithmic["layout"]["xaxis"]["type"], "log")
        self.assertEqual(logarithmic["layout"]["meta"]["zero_candidate_ids"], [zero_candidate])
        self.assertNotIn(zero_candidate, {item[0] for trace in logarithmic["data"] for item in trace["customdata"]})
        self.assertIn(zero_candidate, {item[0] for trace in linear["data"] for item in trace["customdata"]})
        budget_group = next(group for group in groups if group.startswith("budget:"))
        budget_page = build_timing_figure(self.candidates, self.manifest, measurement="build_seconds",
                                          group=budget_group)
        if sum(1 for row in self.candidates if row["protocol"] == "budget"
               and f"budget:{int(row['sample_budget'])}" == budget_group) == 2:
            self.assertGreaterEqual(budget_page["layout"]["height"], 350)
            self.assertLessEqual(budget_page["layout"]["height"], 400)
        self.assertFalse(budget_page["layout"]["showlegend"])
        self.assertTrue(all(label.startswith(("Uniform —", "Adaptive —"))
                            for trace in budget_page["data"] for label in trace["y"]))
        self.assertTrue(all(trace["textposition"] == "outside" for trace in budget_page["data"]))
        expected_labels = set()
        for row in self.candidates:
            if row["protocol"] == "budget" and f"budget:{int(row['sample_budget'])}" == budget_group:
                params = json.loads(row["parameters_json"])
                if row["method"] == "uniform":
                    expected_labels.add(f"Uniform — stride {params['stride_lat']}×{params['stride_lon']}")
                else:
                    expected_labels.add(f"Adaptive — max depth {params['max_depth']}")
        self.assertEqual({label for trace in budget_page["data"] for label in trace["y"]}, expected_labels)
        self.assertEqual(table["data"][0]["type"], "table")
        self.assertEqual(len(table["data"][0]["cells"]["values"][0]), len(self.summaries))
        self.assertIn("unmatched", " ".join(table["data"][0]["cells"]["values"][-1]).lower())
