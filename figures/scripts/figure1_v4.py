#!/usr/bin/env python3
"""Render Version 4 Figure 1 around the frozen cross-species ruler claim.

The tail -> limb -> mouse-digit chain shows how an experimentally anchored
group contrast becomes a frozen UCE ruler and then localizes an aligned target
compartment. A dashed mouse skin/hair-follicle branch remains a secondary
breadth test. Every visible element is vector geometry or embedded vector text.
"""

from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import (
    Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
)
from matplotlib.path import Path as MplPath
import numpy as np

FIGURE_ROOT = Path(__file__).resolve().parents[1]
FIGURES = FIGURE_ROOT / "main"
FIGURES.mkdir(parents=True, exist_ok=True)
SOURCE_DATA = FIGURE_ROOT / "source_data" / "figure1_design" / "native_asset_coverage.json"

# Register Arimo font
FONT_DIR = Path("/usr/share/fonts/truetype/croscore")
if FONT_DIR.exists():
    for font_path in sorted(FONT_DIR.glob("Arimo-*.ttf")):
        font_manager.fontManager.addfont(str(font_path))

INK = "#173042"
TEXT = "#2C414E"
MUTED = "#5A6B75"
ARROW_GRAY = "#5A6B75"
LINE = "#BFCDD4"
PALE = "#F4F7F8"
VIOLET = "#6F61A1"
VIOLET_PALE = "#EFF0F7"
BLUE = "#2D729C"
BLUE_PALE = "#E8F2F7"
TEAL = "#12827A"
TEAL_PALE = "#E5F4F2"
GOLD = "#C9942B"
GOLD_PALE = "#FBF5E8"
CORAL = "#C75A51"
CORAL_PALE = "#F9EAE8"

plt.rcParams.update({
    "font.family": "Arimo",
    "font.size": 8.2,
    "axes.linewidth": 0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "path",
})


def rounded(ax, x, y, w, h, *, face="white", edge="none", lw=0.0, radius=0.10, linestyle="-", z=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.010,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=lw, linestyle=linestyle, zorder=z
    )
    ax.add_patch(patch)
    return patch


def flow_arrow(ax, x1, x2, y, *, color=ARROW_GRAY, lw=1.5, label=None, label_y=None, linestyle="-", z=8):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y), (x2, y),
            arrowstyle="-|>", mutation_scale=13,
            linewidth=lw, color=color, linestyle=linestyle,
            shrinkA=0, shrinkB=0, zorder=z
        )
    )
    if label:
        ax.text(
            (x1 + x2) / 2, y + (0.24 if label_y is None else label_y),
            label, color=color, fontsize=7.2, weight="normal", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=LINE, linewidth=0.6),
            zorder=z + 3
        )


def curve_arrow(ax, p1, p2, *, color=ARROW_GRAY, lw=1.5, rad=0.2, label=None, label_x=None, label_y=None, linestyle="-", z=8):
    ax.add_patch(
        FancyArrowPatch(
            p1, p2,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>", mutation_scale=12,
            linewidth=lw, color=color, linestyle=linestyle,
            shrinkA=0, shrinkB=0, zorder=z
        )
    )
    if label:
        lx = (p1[0] + p2[0]) / 2 if label_x is None else label_x
        ly = (p1[1] + p2[1]) / 2 + 0.18 if label_y is None else label_y
        ax.text(
            lx, ly, label, color=color, fontsize=7.1, weight="normal", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=LINE, linewidth=0.6),
            zorder=z + 3
        )


def panel_title(ax, letter, title, y):
    ax.text(
        0.35, y, f"{letter}  {title}",
        color=INK, fontsize=10.2, weight="bold", ha="left", va="center", zorder=10
    )


def draw_species_neutral_matrix_card(ax, cx, cy):
    """Draw a clean, species-neutral expression matrix: cells -> gene x cell matrix (Card 1)."""
    # 3 Simple Cell Icons on the left
    cell_x = cx - 0.65
    cell_ys = [cy + 0.35, cy, cy - 0.35]
    for c_y in cell_ys:
        ax.add_patch(Circle((cell_x, c_y), 0.12, facecolor=BLUE_PALE, edgecolor=BLUE, lw=1.2, zorder=6))
        ax.add_patch(Circle((cell_x + 0.02, c_y + 0.02), 0.04, facecolor=BLUE, edgecolor="none", zorder=7))
    ax.text(cell_x, cy - 0.58, "cells", color=MUTED, fontsize=6.7, weight="normal", ha="center", va="center", zorder=8)

    # Arrow from cells to matrix
    flow_arrow(ax, cell_x + 0.18, cx - 0.22, cy, color=ARROW_GRAY, lw=1.2, z=8)

    # Heatmap matrix on the right (7x6 continuous light-to-dark Purples palette)
    x0, y0 = cx - 0.16, cy - 0.52
    rounded(ax, x0 - 0.04, y0 - 0.04, 1.10, 1.15, face="white", edge=LINE, lw=0.6, radius=0.05, z=4)

    values = np.array([
        [0.05, 0.75, 0.22, 0.02, 0.47, 0.30, 0.62],
        [0.52, 0.02, 0.91, 0.18, 0.04, 0.64, 0.12],
        [0.13, 0.61, 0.01, 0.40, 0.78, 0.12, 0.85],
        [0.72, 0.18, 0.55, 0.03, 0.30, 0.85, 0.20],
        [0.01, 0.42, 0.11, 0.82, 0.57, 0.05, 0.40],
        [0.45, 0.10, 0.68, 0.25, 0.02, 0.50, 0.72],
        [0.28, 0.54, 0.05, 0.62, 0.15, 0.38, 0.09]
    ])
    for r in range(7):
        for c in range(7):
            val = values[r, c]
            color = "#EEF2F4" if val < 0.06 else plt.get_cmap("Purples")(0.25 + 0.62 * val)
            ax.add_patch(Rectangle((x0 + c * 0.142, y0 + (6 - r) * 0.150), 0.122, 0.128, facecolor=color, edgecolor="none", zorder=6))

    # Axis labels for matrix
    ax.text(x0 - 0.10, y0 + 0.52, "genes", color=MUTED, fontsize=6.6, weight="normal", ha="center", va="center", rotation=90, zorder=8)
    ax.text(x0 + 0.48, y0 - 0.14, "cells", color=MUTED, fontsize=6.6, weight="normal", ha="center", va="center", zorder=8)


def draw_protein_token_card(ax, box_x, box_y, box_w, box_h):
    """Vector-native protein, ESM2 token and genomic-locus schematic."""
    cx = box_x + box_w / 2
    bead_y = box_y + box_h * 0.77
    bead_xs = np.linspace(box_x + 0.38, box_x + box_w - 0.38, 10)
    bead_colors = [CORAL, "#E68458", "#EAB45A", "#DED274", "#AFCB8F", "#7EBAA2", "#76A9C5", "#6788BB", VIOLET, "#C58DB3"]
    ax.plot([bead_xs[0] - 0.09, bead_xs[-1] + 0.09], [bead_y, bead_y], color=TEXT, lw=0.8, zorder=5)
    for x, color in zip(bead_xs, bead_colors):
        ax.add_patch(Circle((x, bead_y), 0.072, facecolor=color, edgecolor="#5D5552", linewidth=0.55, zorder=6))

    token_x, token_y = box_x + 0.38, box_y + 0.86
    token_w, token_h = box_w - 0.76, 0.48
    rounded(ax, token_x, token_y, token_w, token_h, face="#F7F7F4", edge=TEXT, lw=0.75, radius=0.09, z=5)
    gap = 0.055
    side_w = 0.30
    rounded(ax, token_x + gap, token_y + 0.07, side_w, token_h - 0.14, face="#F2C9A8", edge="#70665F", lw=0.55, radius=0.05, z=6)
    rounded(ax, token_x + token_w - side_w - gap, token_y + 0.07, side_w, token_h - 0.14, face="#BFD7E4", edge="#70665F", lw=0.55, radius=0.05, z=6)
    center_x = token_x + side_w + 2 * gap
    center_w = token_w - 2 * side_w - 4 * gap
    rounded(ax, center_x, token_y + 0.07, center_w, token_h - 0.14, face="#BFD9B7", edge="#596B56", lw=0.6, radius=0.05, z=6)
    ax.text(center_x + center_w / 2, token_y + token_h / 2, "ESM2", color=INK, fontsize=7.2, weight="bold", ha="center", va="center", zorder=8)

    ax.add_patch(FancyArrowPatch((cx, bead_y - 0.11), (cx, token_y + token_h + 0.05), arrowstyle="-|>", mutation_scale=8, color=TEXT, lw=0.8, zorder=8))
    ax.add_patch(FancyArrowPatch((token_x + token_w + 0.04, token_y + token_h / 2), (box_x + box_w - 0.18, token_y + token_h / 2), arrowstyle="-|>", mutation_scale=8, color=TEXT, lw=0.8, zorder=8))

    helix_y = box_y + 0.40
    helix_x = np.linspace(box_x + 0.34, box_x + box_w - 0.34, 90)
    phase = np.linspace(0, 4.5 * np.pi, helix_x.size)
    upper = helix_y + 0.085 * np.sin(phase)
    lower = helix_y - 0.085 * np.sin(phase)
    ax.plot(helix_x, upper, color=VIOLET, lw=1.15, zorder=6)
    ax.plot(helix_x, lower, color=CORAL, lw=1.15, zorder=6)
    for i in range(0, helix_x.size, 9):
        ax.plot([helix_x[i], helix_x[i]], [upper[i], lower[i]], color="#7A827F", lw=0.55, zorder=5)
    ax.add_patch(FancyArrowPatch((cx, helix_y + 0.12), (cx, token_y - 0.04), arrowstyle="-|>", mutation_scale=8, color=TEXT, lw=0.8, zorder=8))
    ax.text(box_x + 0.27, helix_y, "locus", color=MUTED, fontsize=6.5, ha="right", va="center", zorder=8)


def draw_uce_encoder_card(ax, box_x, box_y, box_w, box_h):
    """Vector-native frozen transformer block with readable internal labels."""
    outer_x, outer_y = box_x + 0.45, box_y + 0.22
    outer_w, outer_h = box_w - 0.90, box_h - 0.42
    rounded(ax, outer_x, outer_y, outer_w, outer_h, face="#F7F8F7", edge=TEXT, lw=0.85, radius=0.10, z=5)
    layer_w = outer_w - 0.34
    layer_x = outer_x + 0.17
    levels = [
        (outer_y + 0.16, "Layer", "#D8C8DF"),
        (outer_y + 0.57, "Attention", "#F3D38D"),
        (outer_y + 1.23, "Layer", "#BFD9B7"),
        (outer_y + 1.56, "Layer", "#BFD7E4"),
    ]
    for y, label, color in levels:
        rounded(ax, layer_x, y, layer_w, 0.25, face=color, edge="#596268", lw=0.65, radius=0.07, z=6)
        ax.text(outer_x + outer_w / 2, y + 0.125, label, color=INK, fontsize=6.0, weight="bold" if label == "Attention" else "normal", ha="center", va="center", zorder=8)
    plus_y = outer_y + 1.02
    ax.add_patch(Circle((outer_x + outer_w / 2, plus_y), 0.11, facecolor="white", edgecolor=TEXT, linewidth=0.75, zorder=7))
    ax.text(outer_x + outer_w / 2, plus_y, "+", color=INK, fontsize=8.0, ha="center", va="center", zorder=8)
    for y1, y2 in ((outer_y + 0.41, outer_y + 0.56), (outer_y + 0.83, plus_y - 0.11), (plus_y + 0.11, outer_y + 1.22), (outer_y + 1.49, outer_y + 1.55)):
        ax.add_patch(FancyArrowPatch((outer_x + outer_w / 2, y1), (outer_x + outer_w / 2, y2), arrowstyle="-|>", mutation_scale=7, color=TEXT, lw=0.75, zorder=8))
    # Residual route.
    ax.add_patch(FancyArrowPatch((outer_x + outer_w - 0.10, outer_y + 0.31), (outer_x + outer_w - 0.10, plus_y), connectionstyle="angle3,angleA=90,angleB=180", arrowstyle="-|>", mutation_scale=7, color=TEXT, lw=0.7, zorder=8))
    ax.add_patch(FancyArrowPatch((outer_x + outer_w / 2, outer_y + outer_h + 0.04), (outer_x + outer_w / 2, outer_y + outer_h + 0.22), arrowstyle="-|>", mutation_scale=8, color=TEXT, lw=0.8, zorder=8))


def draw_query_projection_card(ax, box_x, box_y, box_w, box_h):
    """Vector-native source groups, unit centroids and their difference."""
    left, right = box_x + 0.28, box_x + box_w - 0.18
    bottom, top = box_y + 0.25, box_y + box_h - 0.22
    ax.plot([left, left, right], [top, bottom, bottom], color=TEXT, lw=0.85, zorder=5)
    rng = np.random.default_rng(20260721)
    clusters = [
        (left + 0.45, bottom + 0.55, BLUE, 0.16, 0.16, 75),
        (left + 0.92, bottom + 1.20, BLUE, 0.15, 0.22, 85),
        (left + 0.80, bottom + 0.25, CORAL, 0.18, 0.10, 60),
        (left + 1.38, bottom + 0.88, CORAL, 0.18, 0.20, 95),
    ]
    for cx, cy, color, sx, sy, n in clusters:
        xs = rng.normal(cx, sx, n)
        ys = rng.normal(cy, sy, n)
        ax.scatter(xs, ys, s=3.4, color=color, alpha=0.90, edgecolors="none", zorder=6)
    epidermis_centroid = (left + 0.69, bottom + 0.53)
    roc_centroid = (left + 1.30, bottom + 0.88)
    ax.add_patch(
        FancyArrowPatch(
            epidermis_centroid,
            roc_centroid,
            arrowstyle="-|>",
            mutation_scale=10,
            color="#111111",
            lw=1.2,
            zorder=9,
        )
    )
    ax.scatter(
        *epidermis_centroid,
        s=48,
        marker="s",
        facecolor="#D8E2E7",
        edgecolor=BLUE,
        linewidth=0.8,
        zorder=10,
    )
    ax.scatter(
        *roc_centroid,
        s=52,
        marker="o",
        facecolor=CORAL,
        edgecolor="white",
        linewidth=0.8,
        zorder=10,
    )


def draw_xenopus_group_icon(ax, cx, cy):
    """Recognizable lateral Xenopus tadpole with a finned tail and hindlimb bud."""
    tail_vertices = [
        (cx + 0.09, cy + 0.075),
        (cx + 0.25, cy + 0.13), (cx + 0.43, cy + 0.09), (cx + 0.61, cy + 0.015),
        (cx + 0.43, cy - 0.015), (cx + 0.25, cy - 0.10), (cx + 0.09, cy - 0.065),
        (0.0, 0.0),
    ]
    tail_codes = [MplPath.MOVETO] + [MplPath.CURVE4] * 6 + [MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(tail_vertices, tail_codes), facecolor=INK, edgecolor="none", zorder=9))
    ax.add_patch(Ellipse((cx, cy), 0.34, 0.23, angle=3, facecolor=INK, edgecolor="none", zorder=10))
    ax.add_patch(Circle((cx - 0.095, cy + 0.045), 0.025, facecolor="white", edgecolor="none", zorder=11))
    # A small paired hindlimb bud distinguishes this developmental-stage tadpole from a fish.
    ax.plot([cx + 0.07, cx + 0.13], [cy - 0.075, cy - 0.145], color=INK, lw=2.1, solid_capstyle="round", zorder=10)
    ax.plot([cx + 0.13, cx + 0.18], [cy - 0.145, cy - 0.14], color=INK, lw=1.5, solid_capstyle="round", zorder=10)


def draw_mouse_group_icon(ax, cx, cy):
    """Recognizable side-view mouse with snout, ears, feet, whiskers and curved tail."""
    # Long curved tail, drawn first so that it joins naturally behind the body.
    tail = FancyArrowPatch(
        (cx - 0.17, cy + 0.015), (cx - 0.52, cy + 0.12),
        connectionstyle="arc3,rad=0.34", arrowstyle="-",
        linewidth=1.45, color=INK, shrinkA=0, shrinkB=0, zorder=8
    )
    ax.add_patch(tail)
    ax.add_patch(Ellipse((cx, cy), 0.38, 0.22, angle=-7, facecolor=INK, edgecolor="none", zorder=9))
    ax.add_patch(Ellipse((cx + 0.19, cy + 0.025), 0.19, 0.15, angle=-8, facecolor=INK, edgecolor="none", zorder=10))
    snout_vertices = [
        (cx + 0.23, cy + 0.065), (cx + 0.37, cy + 0.015),
        (cx + 0.23, cy - 0.035), (0.0, 0.0),
    ]
    snout_codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(snout_vertices, snout_codes), facecolor=INK, edgecolor="none", zorder=10))
    ax.add_patch(Circle((cx + 0.13, cy + 0.105), 0.062, facecolor=INK, edgecolor="none", zorder=11))
    ax.add_patch(Circle((cx + 0.215, cy + 0.045), 0.014, facecolor="white", edgecolor="none", zorder=12))
    ax.add_patch(Circle((cx + 0.375, cy + 0.015), 0.012, facecolor=INK, edgecolor="none", zorder=12))
    # Feet and whiskers make the silhouette read as a mouse even at print size.
    for dx in (-0.08, 0.08):
        ax.plot([cx + dx, cx + dx + 0.015], [cy - 0.08, cy - 0.145], color=INK, lw=1.5, solid_capstyle="round", zorder=8)
        ax.plot([cx + dx + 0.015, cx + dx + 0.075], [cy - 0.145, cy - 0.145], color=INK, lw=1.2, solid_capstyle="round", zorder=8)
    ax.plot([cx + 0.30, cx + 0.42], [cy + 0.035, cy + 0.075], color=INK, lw=0.65, zorder=8)
    ax.plot([cx + 0.30, cx + 0.43], [cy + 0.015, cy - 0.005], color=INK, lw=0.65, zorder=8)


def draw_tail_anatomy(ax, box_x, box_y, box_w, box_h):
    """Lateral tail-stump schematic that makes the wound epidermis and ROCs explicit."""
    rounded(
        ax, box_x + 0.08, box_y + 0.10, box_w - 0.16, box_h - 0.20,
        face="white", edge="none", radius=0.035, z=4
    )
    # Keep distinct top and bottom annotation bands around a slightly more
    # compact tissue drawing so labels remain clear at final print size.
    x0 = box_x + 0.30
    xcut = box_x + box_w - 0.42
    ymid = box_y + 1.07

    outer_vertices = [
        (x0, ymid + 0.28),
        (x0 + 0.32, ymid + 0.42), (xcut - 0.34, ymid + 0.35), (xcut, ymid + 0.22),
        (xcut, ymid - 0.22),
        (xcut - 0.34, ymid - 0.35), (x0 + 0.32, ymid - 0.42), (x0, ymid - 0.28),
        (x0 - 0.07, ymid - 0.15), (x0 - 0.07, ymid + 0.15), (x0, ymid + 0.28),
        (0.0, 0.0),
    ]
    outer_codes = (
        [MplPath.MOVETO] + [MplPath.CURVE4] * 3 + [MplPath.LINETO]
        + [MplPath.CURVE4] * 6 + [MplPath.CLOSEPOLY]
    )
    ax.add_patch(
        PathPatch(
            MplPath(outer_vertices, outer_codes), facecolor="#F7EBDD",
            edgecolor=GOLD, linewidth=1.15, zorder=5
        )
    )

    # Muscle mass, notochord and spinal cord provide a compact anatomical frame.
    muscle_vertices = [
        (x0 + 0.08, ymid + 0.22), (xcut - 0.12, ymid + 0.18),
        (xcut - 0.12, ymid - 0.18), (x0 + 0.08, ymid - 0.22), (0.0, 0.0),
    ]
    muscle_codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(muscle_vertices, muscle_codes), facecolor="#E9C3AA", edgecolor="none", zorder=6))
    ax.plot([x0 + 0.10, xcut - 0.10], [ymid + 0.16, ymid + 0.13], color=BLUE, lw=2.2, solid_capstyle="round", zorder=7)
    ax.plot([x0 + 0.10, xcut - 0.10], [ymid - 0.01, ymid - 0.01], color="#E0A94B", lw=4.0, solid_capstyle="round", zorder=7)
    for seg_x in np.linspace(x0 + 0.30, xcut - 0.30, 4):
        ax.plot([seg_x - 0.07, seg_x + 0.04], [ymid + 0.20, ymid + 0.04], color="#A97866", lw=0.55, zorder=7)
        ax.plot([seg_x - 0.07, seg_x + 0.04], [ymid - 0.20, ymid - 0.04], color="#A97866", lw=0.55, zorder=7)

    # Wound plane and ROC cluster at the distal epidermis.
    ax.plot([xcut + 0.02, xcut + 0.02], [ymid - 0.36, ymid + 0.36], color=CORAL, lw=1.05, linestyle="--", zorder=8)
    roc_y = np.linspace(ymid - 0.20, ymid + 0.20, 5)
    for i, ry in enumerate(roc_y):
        ax.add_patch(Circle((xcut - 0.015 - 0.015 * (i % 2), ry), 0.042, facecolor=CORAL, edgecolor="white", linewidth=0.4, zorder=9))

    top_label_y = box_y + box_h - 0.17
    arrow_start_y = box_y + box_h - 0.33
    ax.text(box_x + 0.14, top_label_y, "epidermis", color=TEXT, fontsize=6.1, ha="left", va="center", zorder=10)
    ax.add_patch(FancyArrowPatch((box_x + 0.51, arrow_start_y), (x0 + 0.27, ymid + 0.35), arrowstyle="-|>", mutation_scale=6, color=MUTED, lw=0.65, zorder=10))
    ax.text(box_x + box_w - 0.14, top_label_y, "ROCs", color=CORAL, fontsize=6.3, weight="bold", ha="right", va="center", zorder=10)
    ax.add_patch(FancyArrowPatch((xcut - 0.10, arrow_start_y), (xcut - 0.04, ymid + 0.20), arrowstyle="-|>", mutation_scale=6, color=CORAL, lw=0.65, zorder=10))
    ax.text(xcut + 0.09, ymid, "cut", color=CORAL, fontsize=7.4, ha="center", va="center", rotation=90, zorder=10)
    direction_y = box_y + 0.37
    bottom_label_y = box_y + 0.16
    ax.add_patch(FancyArrowPatch((box_x + 0.58, direction_y), (box_x + box_w - 0.58, direction_y), arrowstyle="-|>", mutation_scale=6, color=MUTED, lw=0.65, zorder=10))
    ax.text(box_x + 0.14, bottom_label_y, "proximal", color=MUTED, fontsize=6.6, ha="left", va="center", zorder=10)
    ax.text(box_x + box_w - 0.14, bottom_label_y, "distal", color=MUTED, fontsize=6.6, ha="right", va="center", zorder=10)


def draw_limb_anatomy(ax, box_x, box_y, box_w, box_h):
    """Vector-native stage-52/56/58 limb schematic with crisp stage labels."""
    rounded(ax, box_x + 0.08, box_y + 0.10, box_w - 0.16, box_h - 0.20, face="white", edge="none", radius=0.035, z=4)
    cxs = [box_x + 0.39, box_x + 1.08, box_x + 1.78]
    cy = box_y + 1.08

    # Stage 52: compact early limb bud.
    ax.add_patch(Ellipse((cxs[0], cy), 0.31, 0.78, angle=-8, facecolor="#E8DABD", edgecolor="#7E7565", linewidth=0.75, zorder=6))
    ax.add_patch(Arc((cxs[0] - 0.10, cy), 0.18, 0.62, angle=-8, theta1=88, theta2=272, color=BLUE, lw=2.0, zorder=7))

    # Stage 56: a bent paddle with a distal organizer rim.
    mid_vertices = [
        (cxs[1] - 0.18, cy + 0.36),
        (cxs[1] + 0.01, cy + 0.30),
        (cxs[1] + 0.04, cy + 0.08),
        (cxs[1] + 0.27, cy + 0.02),
        (cxs[1] + 0.24, cy - 0.24),
        (cxs[1] - 0.02, cy - 0.30),
        (cxs[1] - 0.18, cy - 0.09),
        (0.0, 0.0),
    ]
    mid_codes = [MplPath.MOVETO] + [MplPath.LINETO] * 6 + [MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(mid_vertices, mid_codes), facecolor="#E8DABD", edgecolor="#7E7565", linewidth=0.75, zorder=6))
    ax.plot([cxs[1] - 0.15, cxs[1] - 0.09, cxs[1] - 0.02], [cy + 0.25, cy + 0.04, cy - 0.17], color=BLUE, lw=2.0, solid_capstyle="round", zorder=7)

    # Stage 58: elongated limb and a small hand with four digits.
    late_vertices = [
        (cxs[2] - 0.18, cy + 0.37),
        (cxs[2] + 0.02, cy + 0.31),
        (cxs[2] + 0.05, cy + 0.03),
        (cxs[2] + 0.19, cy - 0.15),
        (cxs[2] + 0.05, cy - 0.31),
        (cxs[2] - 0.14, cy - 0.10),
        (0.0, 0.0),
    ]
    late_codes = [MplPath.MOVETO] + [MplPath.LINETO] * 5 + [MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(late_vertices, late_codes), facecolor="#E8DABD", edgecolor="#7E7565", linewidth=0.75, zorder=6))
    palm_x, palm_y = cxs[2] + 0.20, cy - 0.22
    ax.add_patch(Ellipse((palm_x, palm_y), 0.30, 0.22, angle=-22, facecolor="#E8DABD", edgecolor="#7E7565", linewidth=0.65, zorder=7))
    for dx, dy, angle in ((0.08, -0.08, -58), (0.14, -0.04, -38), (0.16, 0.01, -17), (0.13, 0.06, 7)):
        ax.add_patch(Ellipse((palm_x + dx, palm_y + dy), 0.20, 0.045, angle=angle, facecolor="#E8DABD", edgecolor="#7E7565", linewidth=0.45, zorder=7))

    for x1, x2 in ((cxs[0] + 0.20, cxs[1] - 0.23), (cxs[1] + 0.31, cxs[2] - 0.24)):
        ax.add_patch(FancyArrowPatch((x1, cy), (x2, cy), arrowstyle="-|>", mutation_scale=8, color=TEXT, lw=0.8, zorder=8))

    ax.text(box_x + 0.98, box_y + box_h - 0.22, "AER", color=BLUE, fontsize=7.4, weight="bold", ha="center", va="center", zorder=9)
    ax.add_patch(FancyArrowPatch((box_x + 1.03, box_y + box_h - 0.29), (cxs[1] - 0.10, cy + 0.18), arrowstyle="-|>", mutation_scale=7, color=BLUE, lw=0.75, zorder=9))
    for cx, label in zip(cxs, ("52", "56", "58")):
        ax.text(cx, box_y + 0.22, label, color=TEXT, fontsize=8.0, weight="bold", ha="center", va="center", zorder=9)


def draw_skin_anatomy(ax, box_x, box_y, box_w, box_h):
    """Vector-native skin cross-section and hair follicle schematic."""
    rounded(ax, box_x + 0.08, box_y + 0.10, box_w - 0.16, box_h - 0.20, face="white", edge="none", radius=0.035, z=4)
    x0, x1 = box_x + 0.24, box_x + box_w - 0.24
    dermis_y = box_y + 0.34
    surface_y = box_y + 1.38
    ax.add_patch(Rectangle((x0, dermis_y), x1 - x0, surface_y - dermis_y, facecolor="#F6D6D4", edgecolor="none", zorder=5))
    ax.add_patch(Rectangle((x0, surface_y), x1 - x0, 0.16, facecolor="#E9A78F", edgecolor="#9B665E", linewidth=0.55, zorder=6))
    wave_x = np.linspace(x0, x1, 100)
    wave_y = surface_y - 0.08 + 0.035 * np.sin(np.linspace(0, 5 * np.pi, 100))
    ax.plot(wave_x, wave_y, color="#8C5A67", lw=0.9, zorder=7)

    cx = box_x + box_w * 0.52
    follicle_vertices = [
        (cx - 0.17, surface_y - 0.02),
        (cx - 0.15, box_y + 0.95), (cx - 0.13, box_y + 0.55), (cx - 0.02, box_y + 0.39),
        (cx + 0.10, box_y + 0.50), (cx + 0.14, box_y + 0.92), (cx + 0.15, surface_y - 0.02),
        (cx + 0.08, surface_y + 0.02), (cx - 0.08, surface_y + 0.02), (cx - 0.17, surface_y - 0.02),
        (0.0, 0.0),
    ]
    follicle_codes = [MplPath.MOVETO] + [MplPath.CURVE4] * 9 + [MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(follicle_vertices, follicle_codes), facecolor="#D89A9F", edgecolor="#6E4A4B", linewidth=0.85, zorder=7))
    ax.add_patch(Ellipse((cx + 0.01, box_y + 0.47), 0.24, 0.20, facecolor="#6A4A3B", edgecolor="#493026", linewidth=0.65, zorder=8))

    hair_vertices = [
        (cx + 0.01, box_y + 0.50),
        (cx + 0.02, box_y + 1.02), (cx + 0.02, box_y + 1.52), (cx + 0.23, box_y + 1.98),
    ]
    hair_codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
    ax.add_patch(PathPatch(MplPath(hair_vertices, hair_codes), facecolor="none", edgecolor="#3E302A", linewidth=2.2, capstyle="round", zorder=9))
    for offset, lean, height in ((-0.55, 0.12, 1.75), (-0.28, 0.16, 1.82), (0.52, 0.10, 1.68)):
        hx = cx + offset
        verts = [(hx, surface_y + 0.01), (hx + 0.02, surface_y + 0.25), (hx + lean * 0.55, box_y + height - 0.18), (hx + lean, box_y + height)]
        ax.add_patch(PathPatch(MplPath(verts, hair_codes), facecolor="none", edgecolor="#3E302A", linewidth=1.25, capstyle="round", zorder=8))

    ax.add_patch(Ellipse((cx - 0.21, box_y + 1.03), 0.28, 0.16, angle=25, facecolor="#F0C96E", edgecolor="#8A6B36", linewidth=0.55, zorder=8))
    ax.add_patch(Ellipse((cx - 0.10, box_y + 0.95), 0.22, 0.13, angle=-18, facecolor="#F0C96E", edgecolor="#8A6B36", linewidth=0.55, zorder=8))


def draw_digit_anatomy(ax, box_x, box_y, box_w, box_h):
    """Paired side-view mouse digits contrasting distal P3 and proximal P2 cuts."""
    rounded(
        ax, box_x + 0.08, box_y + 0.10, box_w - 0.16, box_h - 0.20,
        face="white", edge="none", radius=0.035, z=4
    )

    def one_digit(cx, cut_part, cut_color, top_label, outcome):
        y0 = box_y + 0.36
        top = box_y + 1.72
        outline_vertices = [
            (cx - 0.23, y0),
            (cx - 0.25, y0 + 0.48), (cx - 0.24, top - 0.28), (cx - 0.13, top - 0.10),
            (cx - 0.07, top + 0.02), (cx + 0.07, top + 0.02), (cx + 0.13, top - 0.10),
            (cx + 0.24, top - 0.28), (cx + 0.25, y0 + 0.48), (cx + 0.23, y0),
            (0.0, 0.0),
        ]
        outline_codes = [MplPath.MOVETO] + [MplPath.CURVE4] * 9 + [MplPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MplPath(outline_vertices, outline_codes), facecolor="#F5DCD8", edgecolor="#7D5A55", linewidth=0.8, zorder=5))

        # Two phalanges and the joint space.
        rounded(ax, cx - 0.105, y0 + 0.10, 0.21, 0.55, face="#E7D6AE", edge="#8C795D", lw=0.65, radius=0.07, z=6)
        rounded(ax, cx - 0.095, y0 + 0.72, 0.19, 0.43, face="#E7D6AE", edge="#8C795D", lw=0.65, radius=0.07, z=6)
        ax.text(cx, y0 + 0.38, "P2", color=TEXT, fontsize=7.0, ha="center", va="center", zorder=8)
        ax.text(cx, y0 + 0.93, "P3", color=TEXT, fontsize=7.0, ha="center", va="center", zorder=8)
        # Nail plate marks the distal/dorsal tip.
        ax.add_patch(Arc((cx, top - 0.13), 0.30, 0.34, theta1=22, theta2=158, color="#8F6C69", lw=1.0, zorder=7))

        cut_y = y0 + (0.93 if cut_part == "P3" else 0.38)
        ax.plot([cx - 0.29, cx + 0.29], [cut_y, cut_y], color=cut_color, lw=1.8, linestyle="--", zorder=9)
        ax.text(cx, box_y + box_h - 0.22, top_label, color=cut_color, fontsize=6.4, weight="bold", ha="center", va="center", zorder=10)
        ax.text(cx, box_y + 0.18, outcome, color=cut_color, fontsize=6.2, weight="bold", ha="center", va="center", zorder=10)

    one_digit(box_x + box_w * 0.29, "P3", TEAL, "distal", "")
    one_digit(box_x + box_w * 0.71, "P2", CORAL, "proximal", "")


def main() -> None:
    native_asset = json.loads(SOURCE_DATA.read_text(encoding="utf-8"))
    # A little more vertical room keeps the species headers, column headings,
    # cards and readouts visually distinct at final manuscript width.
    fig, ax = plt.subplots(figsize=(7.1, 5.12))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 8.80)
    ax.axis("off")
    top_shift = 0.0

    # --- PANEL A: A GROUP CONTRAST BECOMES A FROZEN RULER ---
    panel_title(ax, "a", "From species-native counts to a frozen cross-species ruler", 8.45 + top_shift)
    rounded(ax, 0.35, 4.85 + top_shift, 13.30, 3.35, face=PALE, radius=0.14, z=1)
    centers_a = [1.95, 5.25, 8.55, 11.85]

    # Card 1: Species-native expression matrix (Species-neutral cells -> matrix)
    ax.text(centers_a[0], 7.82 + top_shift, "Species-native\nexpression", color=INK, fontsize=7.9, weight="bold", ha="center", va="center", linespacing=1.0, zorder=10)
    rounded(ax, centers_a[0] - 1.08, 5.25 + top_shift, 2.16, 2.25, face="white", edge=LINE, lw=0.7, radius=0.10, z=3)
    draw_species_neutral_matrix_card(ax, centers_a[0], 6.35 + top_shift)
    ax.text(
        centers_a[0],
        5.04 + top_shift,
        f"{native_asset['native_represented_features']:,} / "
        f"{native_asset['assayed_features']:,}\nfeatures "
        f"({native_asset['native_coverage_percent']:.1f}%)",
        color=TEXT,
        fontsize=6.7,
        weight="bold",
        ha="center",
        va="center",
        linespacing=1.0,
        zorder=10,
    )

    # Card 2: Protein-informed tokens
    ax.text(centers_a[1], 7.82 + top_shift, "Protein-informed\ntokens", color=INK, fontsize=7.9, weight="bold", ha="center", va="center", linespacing=1.0, zorder=10)
    rounded(ax, centers_a[1] - 1.08, 5.25 + top_shift, 2.16, 2.25, face="white", edge=LINE, lw=0.7, radius=0.10, z=3)
    draw_protein_token_card(ax, centers_a[1] - 1.08, 5.25 + top_shift, 2.16, 2.25)
    ax.text(
        centers_a[1],
        5.04 + top_shift,
        "L/S homeologs\nretained separately",
        color=TEXT,
        fontsize=6.7,
        weight="bold",
        ha="center",
        va="center",
        linespacing=1.0,
        zorder=10,
    )

    # Card 3: Frozen UCE encoder
    ax.text(centers_a[2], 7.82 + top_shift, "Frozen UCE\nencoder", color=INK, fontsize=7.9, weight="bold", ha="center", va="center", linespacing=1.0, zorder=10)
    rounded(ax, centers_a[2] - 1.08, 5.25 + top_shift, 2.16, 2.25, face="white", edge=LINE, lw=0.7, radius=0.10, z=3)
    draw_uce_encoder_card(ax, centers_a[2] - 1.08, 5.25 + top_shift, 2.16, 2.25)

    # Lock icon on Card 3
    rounded(ax, centers_a[2] + 0.48, 6.95 + top_shift, 0.32, 0.28, face=INK, edge="none", radius=0.05, z=10)
    ax.add_patch(Arc((centers_a[2] + 0.64, 7.21 + top_shift), 0.15, 0.17, theta1=0, theta2=180, color=INK, lw=1.5, zorder=11))
    ax.add_patch(Circle((centers_a[2] + 0.64, 7.08 + top_shift), 0.03, facecolor="white", edgecolor="none", zorder=12))

    # Card 4: frozen group-contrast ruler
    ax.text(centers_a[3], 7.82 + top_shift, "Frozen\nruler", color=INK, fontsize=7.9, weight="bold", ha="center", va="center", linespacing=1.0, zorder=10)
    rounded(ax, centers_a[3] - 1.08, 5.25 + top_shift, 2.16, 2.25, face="white", edge=LINE, lw=0.7, radius=0.10, z=3)
    draw_query_projection_card(ax, centers_a[3] - 1.08, 5.25 + top_shift, 2.16, 2.25)

    # Flow arrows between cards
    for left, right in zip(centers_a[:-1], centers_a[1:]):
        flow_arrow(ax, left + 1.15, right - 1.15, 6.40 + top_shift, color=ARROW_GRAY, lw=1.5, z=8)

    # --- PANEL B: RULER, TRANSFER AND TARGET-COMPARTMENT LOCALIZATION ---
    panel_title(ax, "b", "Ruler → functional transfer → target-compartment localization", 4.54)

    col_x = [1.95, 5.25, 8.55, 11.85]
    card_w = 2.16
    card_y = 1.27
    card_h = 2.15

    # SPECIES GROUP HEADERS ABOVE COLUMNS
    # Group 1: Xenopus laevis (Cols 1 & 2)
    group1_x = (col_x[0] + col_x[1]) / 2
    draw_xenopus_group_icon(ax, group1_x - 1.02, 4.08)
    ax.text(group1_x - 0.35, 4.08, r"$\it{Xenopus\ laevis}$", color=INK, fontsize=8.2, weight="bold", ha="left", va="center", zorder=10)
    ax.plot([col_x[0] - 0.85, col_x[1] + 0.85], [3.86, 3.86], color=LINE, lw=0.8, zorder=2)

    # Group 2: Mouse (digit validation plus dashed skin/hair breadth test)
    group2_x = (col_x[2] + col_x[3]) / 2
    draw_mouse_group_icon(ax, group2_x - 0.55, 4.08)
    ax.text(group2_x - 0.12, 4.08, "Mouse", color=INK, fontsize=8.2, weight="bold", ha="left", va="center", zorder=10)
    ax.plot([col_x[2] - 0.85, col_x[3] + 0.85], [3.86, 3.86], color=LINE, lw=0.8, zorder=2)

    # SHORTENED COLUMN HEADINGS BELOW GROUP HEADERS
    # COLUMN 1: (1) Source ruler
    tail_x = col_x[0] - card_w / 2
    ax.text(col_x[0], 3.64, "1  Source ruler", color=INK, fontsize=8.2, weight="bold", ha="center", va="center", zorder=10)
    rounded(ax, tail_x, card_y, card_w, card_h, face=GOLD_PALE, edge=GOLD, lw=1.6, radius=0.12, z=3)
    draw_tail_anatomy(ax, tail_x, card_y, card_w, card_h)
    # Result Statement
    ax.text(col_x[0], 0.90, r"$r_{\mathrm{tail}}$ = $c_{\mathrm{ROC}}$ − $c_{\mathrm{epi}}$", color=TEXT, fontsize=7.2, weight="normal", ha="center", va="center", zorder=10)

    # COLUMN 2: (2) Functional transfer
    limb_x = col_x[1] - card_w / 2
    ax.text(col_x[1], 3.64, "2  Functional transfer", color=INK, fontsize=8.2, weight="bold", ha="center", va="center", zorder=10)
    rounded(ax, limb_x, card_y, card_w, card_h, face=TEAL_PALE, edge=TEAL, lw=1.3, radius=0.12, z=3)
    draw_limb_anatomy(ax, limb_x, card_y, card_w, card_h)
    # Result Statement
    ax.text(col_x[1], 0.94, "AER enriched\nstage 52 > 58", color=TEXT, fontsize=6.5, weight="normal", ha="center", va="center", linespacing=1.0, zorder=10)

    # Gold arrow: frozen tail ruler.
    flow_arrow(ax, tail_x + card_w, limb_x, card_y + 1.05, color=GOLD, lw=1.8, label=r"$r_{\mathrm{tail}}$", label_y=0.22, z=8)

    # SHORTENED PURPLE PILL (At bottom of Column 2)
    pill_x1, pill_y0, pill_w, pill_h = limb_x, 0.18, card_w, 0.50
    rounded(ax, pill_x1, pill_y0, pill_w, pill_h, face=VIOLET_PALE, edge=VIOLET, lw=1.4, radius=0.08, z=5)
    ax.text(col_x[1], pill_y0 + pill_h / 2, r"$r_{\mathrm{limb}}$ = $c_{52}$ − $c_{58}$", color=INK, fontsize=6.9, weight="bold", ha="center", va="center", zorder=9)

    # COLUMN 3: primary mouse digit screen followed by compartment localization
    digit_x = col_x[2] - card_w / 2
    ax.text(col_x[2], 3.64, "3a  Target localization", color=INK, fontsize=8.0, weight="bold", ha="center", va="center", zorder=10)
    rounded(ax, digit_x, card_y, card_w, card_h, face=TEAL_PALE, edge=TEAL, lw=1.8, linestyle="-", radius=0.12, z=3)
    draw_digit_anatomy(ax, digit_x, card_y, card_w, card_h)
    ax.text(
        col_x[2],
        1.02,
        "Macrophage-state localization",
        color=TEXT,
        fontsize=6.4,
        weight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none"),
        zorder=12,
    )
    ax.text(
        col_x[2],
        0.80,
        "P3 > P2 · 5 matched times",
        color=MUTED,
        fontsize=6.2,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none"),
        zorder=12,
    )

    # COLUMN 4: secondary, prospectively specified skin/hair-follicle breadth test
    skin_x = col_x[3] - card_w / 2
    ax.text(col_x[3], 3.64, "3b  Ruler breadth", color=INK, fontsize=8.2, weight="bold", ha="center", va="center", zorder=10)
    rounded(ax, skin_x, card_y, card_w, card_h, face=VIOLET_PALE, edge=VIOLET, lw=1.4, linestyle="--", radius=0.12, z=3)
    draw_skin_anatomy(ax, skin_x, card_y, card_w, card_h)
    ax.text(col_x[3], 0.93, "PND2 > PND21", color=TEXT, fontsize=7.2, weight="normal", ha="center", va="center", zorder=10)
    ax.text(col_x[3], 0.70, "before + after wounding", color=MUTED, fontsize=6.8, ha="center", va="center", zorder=10)

    # Both mouse tests receive the same already-frozen limb direction. Solid
    # styling marks the primary digit validation; dashed styling marks breadth.
    branch_x = pill_x1 + pill_w
    branch_y = pill_y0 + pill_h / 2
    curve_arrow(ax, (branch_x, branch_y + 0.05), (digit_x, card_y + 0.55), color=VIOLET, lw=1.7, rad=-0.16, label=None, z=8)
    ax.add_patch(
        FancyArrowPatch(
            (branch_x, branch_y - 0.05), (skin_x, card_y + 0.55),
            connectionstyle="angle3,angleA=0,angleB=90",
            arrowstyle="-|>", mutation_scale=12,
            linewidth=1.5, color=VIOLET, linestyle="--",
            shrinkA=0, shrinkB=0, zorder=8
        )
    )

    stem = "figure1_design_v4"
    svg_out = FIGURES / f"{stem}.svg"
    pdf_out = FIGURES / f"{stem}.pdf"
    png_out = FIGURES / f"{stem}.png"
    fig.savefig(svg_out, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(png_out, dpi=350, bbox_inches="tight", pad_inches=0.04, facecolor="white")

    plt.close(fig)

    print(svg_out)
    print(png_out)
    print(pdf_out)


if __name__ == "__main__":
    main()
