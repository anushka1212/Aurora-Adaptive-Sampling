"""Build a static report SVG from the saved fixed-budget experiment CSVs."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[1]
RUN_IDS = (
    "noaa_ovation_20261119_phase6b_v2",
    "noaa_ovation_20261129_budget168_supplement",
    "noaa_ovation_20261129_budget312_supplement",
    "noaa_ovation_20261129_budget468_supplement",
)
EXPECTED_BUDGETS = [12, 24, 84, 168, 312, 468]
COLORS = {"uniform": "#2878b5", "adaptive": "#d1495b"}


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _collect_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    input_hash: str | None = None
    for run_id in RUN_IDS:
        run = ROOT / "results" / "runs" / run_id
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if input_hash is None:
            input_hash = manifest["input_sha256"]
        if manifest["input_sha256"] != input_hash:
            raise ValueError(f"input checksum differs in {run_id}")
        if manifest["selected_time"] != "2026-11-19T08:06:00Z":
            raise ValueError(f"selected time differs in {run_id}")
        if config.get("warmups") != 1 or config.get("repetitions") != 3:
            raise ValueError(f"timing protocol differs in {run_id}")

        candidates = {row["candidate_id"]: row for row in _csv_rows(run / "candidates.csv")}
        budget_rows = [row for row in _csv_rows(run / "experiment_results.csv")
                       if row.get("protocol") == "budget"]
        if not budget_rows:
            raise ValueError(f"no saved budget pair in {run_id}")
        for original_summary in budget_rows:
            summary = dict(original_summary)
            budget = int(summary["sample_budget"])
            for method in ("uniform", "adaptive"):
                candidate_id = summary[f"{method}_candidate_id"]
                candidate = candidates[candidate_id]
                summary_fields = {
                    "actual_samples": f"{method}_actual_samples",
                    "mae": f"{method}_mae",
                    "max_error": f"{method}_max_error",
                    "rmse": f"{method}_rmse",
                    "coverage": f"{method}_coverage",
                    "file_bytes": f"{method}_bytes",
                }
                for metric, summary_field in summary_fields.items():
                    if not math.isclose(float(summary[summary_field]), float(candidate[metric]),
                                        rel_tol=1e-10, abs_tol=1e-10):
                        raise ValueError(f"{method} {metric} differs between summary and candidate for B={budget}")
                if float(candidate["coverage"]) != 1.0 or candidate["roundtrip_verified"].lower() != "true":
                    raise ValueError(f"coverage or round-trip validation failed for {candidate_id}")
                summary[f"{method}_build_seconds"] = candidate["build_seconds"]
                summary[f"{method}_reconstruction_seconds"] = candidate["reconstruction_seconds"]
            summary["run_id"] = run_id
            rows.append(summary)

    rows.sort(key=lambda row: int(row["sample_budget"]))
    budgets = [int(row["sample_budget"]) for row in rows]
    if budgets != EXPECTED_BUDGETS:
        raise ValueError(f"expected budgets {EXPECTED_BUDGETS}, found {budgets}")
    return rows


def _text(x: float, y: float, value: str, *, size: int = 14, anchor: str = "start",
          weight: str = "normal", rotate: float | None = None) -> str:
    transform = f' transform="rotate({rotate:g} {x:g} {y:g})"' if rotate is not None else ""
    return (f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" '
            f'font-family="Arial,Helvetica,sans-serif" font-size="{size}px" '
            f'font-weight="{weight}" fill="#202124"{transform}>{escape(value)}</text>')


def build_svg(rows: list[dict[str, object]]) -> str:
    width, height = 1180, 900
    left, right = 150.0, 1095.0
    plot_top_offset, plot_height = 42.0, 150.0
    panel_tops = (128.0, 365.0, 602.0)
    metrics = (
        ("mae", "MAE", 1.6, (0.0, 0.4, 0.8, 1.2, 1.6)),
        ("max_error", "MaxError", 20.0, (0.0, 5.0, 10.0, 15.0, 20.0)),
        ("rmse", "RMSE", 3.0, (0.0, 0.75, 1.5, 2.25, 3.0)),
    )
    budgets = [int(row["sample_budget"]) for row in rows]
    x_min, x_max = math.log10(min(budgets)), math.log10(max(budgets))

    def x_at(budget: int) -> float:
        return left + (math.log10(budget) - x_min) / (x_max - x_min) * (right - left)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        '<title id="title">Reconstruction error versus Uniform-derived sample budget</title>',
        '<desc id="description">Three line panels show MAE, MaxError and RMSE for Uniform and Adaptive reconstructions at six saved budgets from 12 to 468 retained sample locations. B=12 is unmatched; all values are source numeric units.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        _text(width / 2, 34, "Reconstruction error versus sample budget", size=22, anchor="middle", weight="bold"),
        _text(width / 2, 60, "Saved NOAA snapshot runs · error values use the source numeric scale (units undocumented)", size=14, anchor="middle"),
    ]

    legend_y = 91
    for index, method in enumerate(("uniform", "adaptive")):
        lx = 395 + index * 160
        parts.append(f'<line x1="{lx}" y1="{legend_y}" x2="{lx + 34}" y2="{legend_y}" stroke="{COLORS[method]}" stroke-width="3"/>')
        parts.append(f'<circle cx="{lx + 17}" cy="{legend_y}" r="5" fill="{COLORS[method]}"/>')
        parts.append(_text(lx + 44, legend_y + 5, method.title(), size=15))
    parts.append('<circle cx="760" cy="91" r="5" fill="white" stroke="#333" stroke-width="1.5"/>')
    parts.append(_text(773, 96, "open markers: unmatched B=12 pair", size=13))

    for panel_index, (metric, label, y_max, ticks) in enumerate(metrics):
        panel_top = panel_tops[panel_index]
        plot_top = panel_top + plot_top_offset
        plot_bottom = plot_top + plot_height
        parts.append(_text(left, panel_top + 24, label, size=17, weight="bold"))
        for tick in ticks:
            y = plot_bottom - tick / y_max * plot_height
            parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="#d9dee5" stroke-width="1"/>')
            parts.append(_text(left - 12, y + 5, f"{tick:g}", size=12, anchor="end"))
        parts.append(f'<line x1="{left}" y1="{plot_top}" x2="{left}" y2="{plot_bottom}" stroke="#4b5563" stroke-width="1.2"/>')
        parts.append(f'<line x1="{left}" y1="{plot_bottom}" x2="{right}" y2="{plot_bottom}" stroke="#4b5563" stroke-width="1.2"/>')

        for method in ("uniform", "adaptive"):
            coords = [(x_at(int(row["sample_budget"])),
                       plot_bottom - float(row[f"{method}_{metric}"]) / y_max * plot_height)
                      for row in rows]
            path = " ".join(("M" if idx == 0 else "L") + f" {x:.2f} {y:.2f}"
                             for idx, (x, y) in enumerate(coords))
            parts.append(f'<path d="{path}" fill="none" stroke="{COLORS[method]}" stroke-width="2.7" stroke-linejoin="round" stroke-linecap="round"/>')
            for row, (x, y) in zip(rows, coords):
                unmatched = row["budget_match_status"] != "matched"
                fill = "white" if unmatched else COLORS[method]
                parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.4" fill="{fill}" stroke="{COLORS[method]}" stroke-width="2"/>')

        if panel_index == len(metrics) - 1:
            for budget in budgets:
                x = x_at(budget)
                parts.append(f'<line x1="{x:.2f}" y1="{plot_bottom}" x2="{x:.2f}" y2="{plot_bottom + 5}" stroke="#4b5563" stroke-width="1"/>')
                parts.append(_text(x, plot_bottom + 23, str(budget), size=12, anchor="middle"))

    parts.append(_text(40, 482, "Error (source numeric values)", size=14, anchor="middle", rotate=-90))
    parts.append(_text((left + right) / 2, 862, "Uniform-derived sample budget B (logarithmic axis)", size=14, anchor="middle"))
    parts.append(_text(width / 2, 889, "Points show measured settings; connecting lines are visual guides. B=12 is unmatched (12 Uniform / 11 Adaptive).", size=12, anchor="middle"))
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> int:
    rows = _collect_rows()
    output = ROOT / "report" / "figures" / "fixed_budget_error_curves.svg"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_svg(rows), encoding="utf-8")
    print(f"Wrote {output.relative_to(ROOT)} from {len(rows)} saved budget summaries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
