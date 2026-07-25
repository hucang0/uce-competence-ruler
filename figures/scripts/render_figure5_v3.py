#!/usr/bin/env python3
"""Render Figure 5 as a group-level tissue screen and locked scope audit.

The active figure contains no continuous individual-cell query display.
Categorical lineage context is followed directly by P3-minus-P2 group
contrasts and the controlled hand-off to Figure 6.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

from render_figures_2_to_5_supp1_2 import (
    BLUE,
    BLUE_PALE,
    CORAL,
    GRID,
    INK,
    LINE,
    MAIN_FIGURES,
    MUTED,
    ROOT,
    TEAL,
    TEXT,
    VIOLET,
    VIOLET_PALE,
    clean_axis,
    digit_schematic,
    journal_style,
    lineage_palette,
    mouse_umap,
    panel_title,
    save,
    umap_axis,
)


PACKAGE = Path(__file__).resolve().parents[2]
AUDIT = PACKAGE / "analysis" / "locked_reanalysis" / "results" / "locked_audit_results.json"


def figure5_panel_title(ax, letter: str, title: str) -> None:
    """Panel titles sized for the final 6.5-inch manuscript width."""
    ax.set_title(
        f"{letter}  {title}",
        loc="left",
        color=INK,
        pad=6,
        fontsize=9.6,
        weight="bold",
    )


def audit_card(ax, x: float, y: float, w: float, h: float, title: str, lines: list[str], color: str, pale: str) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.045",
        transform=ax.transAxes,
        facecolor=pale,
        edgecolor=color,
        linewidth=1.05,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.05 * w,
        y + 0.74 * h,
        title,
        transform=ax.transAxes,
        color=INK,
        fontsize=8.2,
        weight="bold",
        va="center",
    )
    for index, line in enumerate(lines):
        ax.text(
            x + 0.05 * w,
            y + (0.43 - 0.23 * index) * h,
            line,
            transform=ax.transAxes,
            color=TEXT,
            fontsize=7.6,
            va="center",
        )


def main() -> None:
    journal_style()
    scores = pd.read_csv(ROOT / "results" / "mouse_digit_cell_scores.csv.gz")
    original = json.loads((ROOT / "results" / "confirmation_results.json").read_text())
    audit = json.loads(AUDIT.read_text())
    xy = mouse_umap()

    # Figure 5 is rendered close to its 6.5-inch manuscript display width.
    # This avoids the ~50% downscaling that made the previous four-panel
    # landscape version difficult to read.
    fig = plt.figure(figsize=(7.0, 5.75))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[0.92, 2.08],
        height_ratios=[0.94, 1.06],
        wspace=0.34,
        hspace=0.38,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    digit_schematic(ax_a)
    for label in ax_a.texts:
        label.set_fontsize(7.6)
    figure5_panel_title(ax_a, "a", "Position determines healing outcome")

    lineages = scores["broad_lineage"].astype(str)
    labels = sorted(lineages.unique())
    colors = lineage_palette(labels)
    for lineage in labels:
        mask = lineages.eq(lineage).to_numpy()
        ax_d.scatter(
            xy[mask, 0], xy[mask, 1], s=4.0, color=colors[lineage], alpha=0.67,
            edgecolors="none", rasterized=True, label=lineage,
        )
    xspan = float(np.ptp(xy[:, 0]))
    yspan = float(np.ptp(xy[:, 1]))
    limits = (
        (
            float(xy[:, 0].min() - 0.04 * xspan),
            float(xy[:, 0].max() + 0.42 * xspan),
        ),
        (
            float(xy[:, 1].min() - 0.05 * yspan),
            float(xy[:, 1].max() + 0.05 * yspan),
        ),
    )
    umap_axis(ax_d, xy, limits=limits)
    ax_d.xaxis.label.set_size(8.2)
    ax_d.yaxis.label.set_size(8.2)
    figure5_panel_title(ax_d, "d", "Outcome-blind lineages")
    legend = ax_d.legend(
        frameon=True, framealpha=0.96, facecolor="white", edgecolor=LINE,
        fontsize=7.4, markerscale=2.1, ncol=1, loc="center right",
        borderaxespad=0.25, labelspacing=0.32, handletextpad=0.35,
    )
    legend.get_frame().set_linewidth(0.7)

    ax_c.set_axis_off()
    figure5_panel_title(ax_c, "c", "Locked audit sequence")
    audit_card(
        ax_c,
        0.03,
        0.68,
        0.94,
        0.20,
        "FROG RULER",
        ["AER excluded", "six epidermal/cycle strata balanced"],
        TEAL,
        "#E7F4F2",
    )
    audit_card(
        ax_c,
        0.03,
        0.39,
        0.94,
        0.20,
        "MOUSE DATA",
        ["500 UMIs per retained cell", "unchanged UCE rerun"],
        BLUE,
        "#EAF3F7",
    )
    audit_card(
        ax_c,
        0.03,
        0.10,
        0.94,
        0.20,
        "LOCALIZE",
        ["fixed macrophage states", "equal-state summaries → Fig. 6"],
        VIOLET,
        "#F0EDF7",
    )
    for y1, y2 in ((0.68, 0.59), (0.39, 0.30)):
        ax_c.add_patch(
            FancyArrowPatch(
                (0.50, y1),
                (0.50, y2),
                transform=ax_c.transAxes,
                arrowstyle="-|>",
                mutation_scale=10,
                lw=1.0,
                color=MUTED,
            )
        )

    xvals = np.arange(5)
    xlabels = ["P d10", "P d14", "S d12", "S d17", "S d28"]
    original_values = np.mean(
        [[row["P3_minus_P2"] for row in original["seeds"][seed]["all_five_matched_contrasts"]] for seed in ("42", "43")],
        axis=0,
    )
    ax_b.axvspan(-0.35, 1.35, color=BLUE_PALE, alpha=0.66, zorder=0)
    ax_b.axvspan(1.65, 4.35, color=VIOLET_PALE, alpha=0.56, zorder=0)
    ax_b.axvline(1.5, color=LINE, lw=1.0, zorder=1)
    ax_b.plot(
        xvals,
        original_values,
        "o--",
        color="#9AA8B0",
        lw=1.35,
        ms=4.5,
        label="Initial tissue",
        zorder=2,
    )
    for seed, color, offset in (("42", BLUE, -0.035), ("43", "#D97706", 0.035)):
        values = [row["P3_minus_P2"] for row in audit["seeds"][seed]["full_AER_free_composition_standardized_reader"]["matched_contrasts"]]
        ax_b.plot(
            xvals + offset,
            values,
            "o-",
            color=color,
            lw=1.65,
            ms=4.8,
            label=f"Depth-matched · {seed}",
            zorder=3,
        )
    ax_b.axhline(0, color=INK, lw=0.9, zorder=1)
    ax_b.set_xticks(xvals, xlabels)
    ax_b.tick_params(axis="both", labelsize=7.7)
    ax_b.set_ylabel("Tissue P3 − P2 contrast", fontsize=8.2, labelpad=4)
    figure5_panel_title(ax_b, "b", "Depth matching defines the tissue boundary")
    audit_legend = ax_b.legend(
        frameon=True, framealpha=0.94, facecolor="white", edgecolor=LINE,
        fontsize=7.2, loc="upper right", handlelength=1.7, borderpad=0.30,
        labelspacing=0.30, handletextpad=0.45,
    )
    audit_legend.get_frame().set_linewidth(0.7)
    clean_axis(ax_b, ygrid=True)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.075, top=0.95)
    save(fig, "figure5_mouse_transfer")
    print(MAIN_FIGURES / "figure5_mouse_transfer.svg")


if __name__ == "__main__":
    main()
