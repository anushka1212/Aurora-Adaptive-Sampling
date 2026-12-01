"""Create a labeled GIF illustrating recursive Quadtree refinement."""

from __future__ import annotations

from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_raw_field
from src.grid_processor import CanonicalGrid, process_grid
from src.quadtree import QuadNode, build_tolerance_quadtree


INPUT = ROOT / "data/synthetic/experiment_smoke_9x9.json"
OUTPUT = ROOT / "Sample_screenshots/quadtree_division_synthetic.gif"
WIDTH, HEIGHT = 1040, 720
PLOT = (72, 122, 582, 632)
INK = (31, 40, 58)
MUTED = (91, 105, 124)
ACCENT = (0, 196, 188)
HIGHLIGHT = (255, 181, 71)


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", bold),
        ("/System/Library/Fonts/Supplemental/Arial.ttf", True),
    )
    for path, allowed in candidates:
        if allowed and Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _color(value: float, low: float, high: float) -> tuple[int, int, int]:
    stops = ((40, 58, 120), (40, 145, 180), (68, 195, 155), (245, 199, 82), (215, 77, 63))
    t = 0.5 if high == low else max(0.0, min(1.0, (value - low) / (high - low)))
    position = t * (len(stops) - 1)
    left = min(int(position), len(stops) - 2)
    mix = position - left
    return tuple(round(stops[left][i] * (1 - mix) + stops[left + 1][i] * mix) for i in range(3))


def _xy(grid: CanonicalGrid, iy: int, ix: int) -> tuple[int, int]:
    x0, y0, x1, y1 = PLOT
    x = x0 + round(ix * (x1 - x0) / max(1, len(grid.longitudes) - 1))
    y = y1 - round(iy * (y1 - y0) / max(1, len(grid.latitudes) - 1))
    return x, y


def _node_box(grid: CanonicalGrid, node: QuadNode) -> tuple[int, int, int, int]:
    iy0, iy1, ix0, ix1 = node.index_bounds
    left, bottom = _xy(grid, iy0, ix0)
    right, top = _xy(grid, iy1, ix1)
    return left, top, right, bottom


def _walk(node: QuadNode):
    yield node
    for child in node.children:
        yield from _walk(child)


def _visible_leaves(root: QuadNode, visible: set[QuadNode]) -> list[QuadNode]:
    if root not in visible:
        return [root]
    leaves: list[QuadNode] = []
    for child in root.children:
        leaves.extend(_visible_leaves(child, visible))
    return leaves


def _support_locations(leaves: list[QuadNode]) -> set[tuple[int, int]]:
    points = set()
    for leaf in leaves:
        iy0, iy1, ix0, ix1 = leaf.index_bounds
        points.update(((iy0, ix0), (iy0, ix1), (iy1, ix0), (iy1, ix1)))
    return points


def _frame(
    grid: CanonicalGrid,
    root: QuadNode,
    visible: set[QuadNode],
    highlighted: QuadNode | None,
    step: int,
    total_splits: int,
    retained: int,
) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), (248, 250, 253))
    draw = ImageDraw.Draw(image)
    draw.text((62, 31), "How Quadtree refinement divides a field", fill=INK, font=_font(31, bold=True))
    draw.text((64, 71), "Synthetic demonstration · recursive tolerance-based subdivision", fill=MUTED, font=_font(18))

    all_values = [float(value) for row in grid.values for value in row if value is not None]
    low, high = min(all_values), max(all_values)
    radius = 22
    for iy, row in enumerate(grid.values):
        for ix, value in enumerate(row):
            if value is None:
                continue
            x, y = _xy(grid, iy, ix)
            draw.rounded_rectangle((x - radius, y - radius, x + radius, y + radius), radius=5,
                                   fill=_color(float(value), low, high), outline=(238, 243, 248), width=2)

    leaves = _visible_leaves(root, visible)
    for depth in sorted({leaf.depth for leaf in leaves}):
        for leaf in leaves:
            if leaf.depth != depth:
                continue
            draw.rectangle(_node_box(grid, leaf), outline=(38, 57, 78), width=3 if depth == 0 else 2)

    if highlighted is not None:
        box = _node_box(grid, highlighted)
        draw.rectangle(box, outline=ACCENT, width=7)
        for child in highlighted.children:
            child_box = _node_box(grid, child)
            draw.rectangle(child_box, outline=HIGHLIGHT, width=4)

    supports = _support_locations(leaves)
    for iy, ix in supports:
        x, y = _xy(grid, iy, ix)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(255, 255, 255), outline=(23, 35, 55), width=2)

    panel_x = 620
    draw.rounded_rectangle((panel_x, 112, 990, 630), radius=18, fill=(255, 255, 255), outline=(220, 227, 235), width=2)
    draw.text((panel_x + 24, 138), f"Subdivision {step} / {total_splits}", fill=INK, font=_font(23, bold=True))
    draw.line((panel_x + 24, 177, 966, 177), fill=(224, 231, 239), width=2)

    if step == 0:
        heading = "Start with one region"
        detail = "The 9 × 9 field starts as\none region."
    else:
        heading = "Split where needed"
        detail = "An internal cell is divided at grid-index midpoints."
    draw.text((panel_x + 24, 202), heading, fill=INK, font=_font(18, bold=True))
    if step > 0:
        detail = "An internal region is split at\ngrid-index midpoints."
    draw.multiline_text((panel_x + 24, 232), detail, fill=MUTED, font=_font(15), spacing=6)

    y = 314
    draw.text((panel_x + 24, y), f"Visible leaf regions   {len(leaves)}", fill=INK, font=_font(17))
    draw.text((panel_x + 24, y + 39), f"Distinct corner supports   {retained}", fill=INK, font=_font(17))
    draw.text((panel_x + 24, y + 78), f"Tolerance   {0.5:g} source values", fill=INK, font=_font(16))

    draw.line((panel_x + 24, 462, 966, 462), fill=(224, 231, 239), width=2)
    draw.rounded_rectangle((panel_x + 25, 485, panel_x + 55, 505), radius=5,
                           fill=None, outline=ACCENT, width=5)
    draw.text((panel_x + 68, 482), "Cell being refined", fill=MUTED, font=_font(14))
    draw.rounded_rectangle((panel_x + 25, 522, panel_x + 55, 542), radius=5,
                           fill=None, outline=HIGHLIGHT, width=4)
    draw.text((panel_x + 68, 519), "New child regions", fill=MUTED, font=_font(14))

    draw.text((64, 664), "Synthetic fixture only · the builder checks the known original field during refinement.",
              fill=MUTED, font=_font(15))
    draw.text((64, 686), "This illustrates offline approximation, not fewer sensor measurements or NOAA findings.",
              fill=MUTED, font=_font(15))
    return image


def main() -> None:
    field = load_raw_field(INPUT)
    grid = process_grid(field)
    result = build_tolerance_quadtree(grid, tolerance=0.5, max_depth=4)
    split_nodes = [node for node in _walk(result.root) if node.was_subdivided]
    visible: set[QuadNode] = set()
    frames = [_frame(grid, result.root, visible, None, 0, len(split_nodes), 4)]
    for number, node in enumerate(split_nodes, start=1):
        visible.add(node)
        leaves = _visible_leaves(result.root, visible)
        frames.append(_frame(grid, result.root, visible, node, number, len(split_nodes),
                             len(_support_locations(leaves))))
    frames[-1] = _frame(grid, result.root, visible, None, len(split_nodes), len(split_nodes),
                        len(_support_locations(_visible_leaves(result.root, visible))))
    frames[-1].save(OUTPUT, save_all=True, append_images=frames[1:], duration=[1100] + [1000] * (len(frames) - 2) + [2200], loop=0, optimize=True)
    print(f"Wrote {OUTPUT.relative_to(ROOT)} ({len(frames)} frames; {result.leaf_count} final leaves).")


if __name__ == "__main__":
    main()
