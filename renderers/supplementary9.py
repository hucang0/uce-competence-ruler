#!/usr/bin/env python3
"""Render Supplementary Figure 9: selection-aware and source-geometry controls."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core import (
    BLUE,
    GRID,
    INK,
    LINE,
    MUTED,
    TEAL,
    TEXT,
    clean_axis,
    journal_style,
    panel_title,
    save,
)


PACKAGE = Path(__file__).resolve().parents[1]
SOURCE = PACKAGE / "analysis" / "v5_controls" / "results"
ORANGE = "#D97706"
UNIFORM = "#357DA3"
COVARIANCE = "#7567A7"


def styled_violin(
    ax: plt.Axes,
    values: list[np.ndarray],
    positions: list[float],
    colors: list[str],
) -> None:
    parts = ax.violinplot(
        values,
        positions=positions,
        widths=0.72,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        points=200,
        bw_method=0.22,
    )
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.20)
        body.set_linewidth(0.8)
    for position, value, color in zip(positions, values, colors):
        q25, median, q75 = np.quantile(value, [0.25, 0.50, 0.75])
        ax.plot([position, position], [q25, q75], color=color, lw=3.2, solid_capstyle="round")
        ax.scatter(position, median, s=21, color="white", edgecolor=color, linewidth=1.0, zorder=4)


def main() -> None:
    journal_style()
    summary = json.loads((SOURCE / "v5_control_summary.json").read_text())
    random = pd.read_csv(SOURCE / "v5_random_direction_controls.csv.gz")
    summaries = {
        (str(row["null_family"]), int(row["seed"])): row
        for row in summary["null_summaries"]
    }

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.85))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.23, top=0.86, wspace=0.43)

    ax = axes[0]
    for row, color, marker in zip(summary["source_pca"], (BLUE, ORANGE), ("o", "s")):
        fraction = np.asarray(row["explained_variance_fraction"], dtype=float)
        cumulative = np.cumsum(fraction)
        components = np.arange(1, len(cumulative) + 1)
        ax.plot(components, cumulative, color=color, lw=1.8, label=f"UCE seed {row['seed']}")
        retained = int(row["retained_components"])
        ax.scatter(
            retained,
            cumulative[retained - 1],
            s=38,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=0.7,
            zorder=4,
        )
    ax.axhline(0.90, color=MUTED, lw=0.9, ls="--")
    ax.axvline(5, color=LINE, lw=0.9)
    ax.set_xlim(1, 16)
    ax.set_ylim(0.48, 1.01)
    ax.set_xticks([1, 5, 10, 15])
    ax.set_xlabel("Source principal components")
    ax.set_ylabel("Cumulative variance")
    panel_title(ax, "a", "Source-supported geometry")
    ax.text(
        5.35,
        0.885,
        "5 PCs",
        ha="left",
        va="center",
        fontsize=6.5,
        color=MUTED,
    )
    ax.legend(frameon=False, fontsize=6.8, loc="lower right")
    clean_axis(ax, ygrid=True)

    order = [
        ("uniform_full_space", 42),
        ("uniform_full_space", 43),
        ("source_covariance_matched", 42),
        ("source_covariance_matched", 43),
    ]
    positions = list(range(4))
    colors = [UNIFORM, UNIFORM, COVARIANCE, COVARIANCE]

    ax = axes[1]
    values = []
    observed = []
    pvalues = []
    for family, seed in order:
        subset = random.loc[
            random["null_family"].eq(family)
            & random["seed"].eq(seed)
            & random["selected_positive_contrasts"].eq(5)
        ]
        values.append(subset["selected_mean_contrast"].to_numpy(float))
        observed.append(float(summaries[(family, seed)]["observed_immune_mean_contrast"]))
        pvalues.append(float(summaries[(family, seed)]["selection_adjusted_empirical_p"]))
    styled_violin(ax, values, positions, colors)
    for position, value, color, pvalue in zip(positions, observed, colors, pvalues):
        ax.scatter(position, value, s=74, marker="*", color=color, edgecolor=INK, linewidth=0.5, zorder=5)
        ax.text(position, value + 0.006, f"P={pvalue:.3g}", ha="center", va="bottom", fontsize=6.2, color=TEXT)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(positions, ["Uniform\n42", "Uniform\n43", "Source\n42", "Source\n43"])
    ax.set_ylabel("Best-lineage five-time mean")
    panel_title(ax, "b", "Lineage-selection adjustment")
    ax.text(
        0.02,
        0.02,
        "Violin: random directions with 5/5 positive\nStar: observed immune lineage",
        transform=ax.transAxes,
        fontsize=6.2,
        color=MUTED,
        va="bottom",
    )
    clean_axis(ax, ygrid=True)

    ax = axes[2]
    values = []
    observed = []
    pvalues = []
    for family, seed in order:
        subset = random.loc[
            random["null_family"].eq(family) & random["seed"].eq(seed)
        ]
        values.append(subset["macrophage_mean_contrast"].to_numpy(float))
        observed.append(float(summaries[(family, seed)]["observed_macrophage_mean_contrast"]))
        pvalues.append(float(summaries[(family, seed)]["macrophage_mean_empirical_p"]))
    styled_violin(ax, values, positions, colors)
    for position, value, color, pvalue in zip(positions, observed, colors, pvalues):
        ax.scatter(position, value, s=74, marker="*", color=color, edgecolor=INK, linewidth=0.5, zorder=5)
        ax.text(position, value + 0.004, f"P={pvalue:.3g}", ha="center", va="bottom", fontsize=6.2, color=TEXT)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(positions, ["Uniform\n42", "Uniform\n43", "Source\n42", "Source\n43"])
    ax.set_ylabel("State-balanced five-time mean")
    panel_title(ax, "c", "Macrophage-summary sensitivity")
    ax.text(
        0.02,
        0.02,
        "Violin: 10,000 random directions\nStar: competence ruler",
        transform=ax.transAxes,
        fontsize=6.2,
        color=MUTED,
        va="bottom",
    )
    clean_axis(ax, ygrid=True)

    save(fig, "supplementary_figure9_v5_controls")
    print("figures/supplementary/supplementary_figure9_v5_controls.svg")


if __name__ == "__main__":
    main()
