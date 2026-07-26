#!/usr/bin/env python3
"""Render Version 5 Figure 5 as a tissue and controlled-lineage screen.

The active figure contains no continuous individual-cell query display.
The final panel displays the outcome-informed, depth-matched lineage evidence
that motivated the state-balanced macrophage analysis in Figure 6.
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

from core import (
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
    save,
)


PACKAGE = Path(__file__).resolve().parents[1]
AUDIT = PACKAGE / "analysis" / "locked_reanalysis" / "results" / "locked_audit_results.json"
LINEAGE = PACKAGE / "analysis" / "v5_controls" / "results" / "depth_matched_lineage_screen.csv"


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
    original = json.loads((ROOT / "confirmation_results.json").read_text())
    audit = json.loads(AUDIT.read_text())
    lineage = pd.read_csv(LINEAGE)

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

    complete = (
        lineage.loc[lineage["eligible_matched_contrasts"].eq(5), "lineage"]
        .drop_duplicates()
        .astype(str)
        .tolist()
    )
    lineage_order = ["immune", "endothelial", "mural"]
    if set(complete) != set(lineage_order):
        raise RuntimeError(f"Unexpected complete lineage set: {complete}")
    time_order = [
        ("primary", 10),
        ("primary", 14),
        ("second", 12),
        ("second", 17),
        ("second", 28),
    ]
    lineage_colors = {
        "immune": TEAL,
        "endothelial": BLUE,
        "mural": "#9A7B4F",
    }
    for lineage_name in lineage_order:
        matrix = []
        for seed in (42, 43):
            subset = lineage.loc[
                lineage["seed"].eq(seed) & lineage["lineage"].eq(lineage_name)
            ]
            lookup = {
                (str(row.cohort), int(row.day)): float(row.P3_minus_P2)
                for row in subset.itertuples(index=False)
                if bool(row.eligible)
            }
            matrix.append([lookup[key] for key in time_order])
        matrix = np.asarray(matrix)
        mean = matrix.mean(axis=0)
        color = lineage_colors[lineage_name]
        ax_d.fill_between(
            np.arange(5),
            matrix.min(axis=0),
            matrix.max(axis=0),
            color=color,
            alpha=0.14,
            linewidth=0,
            zorder=1,
        )
        ax_d.plot(
            np.arange(5),
            mean,
            "o-",
            color=color,
            lw=2.0 if lineage_name == "immune" else 1.55,
            ms=5.4 if lineage_name == "immune" else 4.7,
            label=lineage_name.capitalize(),
            zorder=3,
        )
        positive = int((matrix.mean(axis=0) > 0).sum())
        ax_d.text(
            4.12,
            mean[-1],
            f"{positive}/5",
            color=color,
            fontsize=7.1,
            weight="bold" if lineage_name == "immune" else "normal",
            va="center",
            ha="left",
        )
    ax_d.axhline(0, color=INK, lw=0.9, zorder=2)
    ax_d.axvspan(-0.35, 1.35, color=BLUE_PALE, alpha=0.58, zorder=0)
    ax_d.axvspan(1.65, 4.35, color=VIOLET_PALE, alpha=0.48, zorder=0)
    ax_d.axvline(1.5, color=LINE, lw=1.0, zorder=1)
    ax_d.set_xlim(-0.35, 4.55)
    ax_d.set_xticks(np.arange(5), ["P d10", "P d14", "S d12", "S d17", "S d28"])
    ax_d.set_ylabel("Lineage P3 − P2 contrast", fontsize=8.2, labelpad=4)
    figure5_panel_title(ax_d, "d", "Immune alignment persists across all times")
    ax_d.legend(
        frameon=False,
        fontsize=7.1,
        ncol=3,
        loc="upper right",
        handlelength=1.4,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    ax_d.text(
        0.01,
        0.02,
        "Lines: seed mean · bands: seed range · labels: positive times",
        transform=ax_d.transAxes,
        color=MUTED,
        fontsize=6.7,
        va="bottom",
    )
    clean_axis(ax_d, ygrid=True)

    ax_c.set_axis_off()
    figure5_panel_title(ax_c, "c", "Locked audit sequence")
    audit_card(
        ax_c,
        0.03,
        0.68,
        0.94,
        0.20,
        "FROG RULER",
        ["AER excluded", "six source strata balanced"],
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
        "RESOLVE",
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
    print((MAIN_FIGURES / "figure5_mouse_transfer.svg").relative_to(PACKAGE))


if __name__ == "__main__":
    main()
