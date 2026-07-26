#!/usr/bin/env python3
"""Render Version 5 Figure 6: balanced macrophage transfer and fixed controls."""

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
    MAIN_FIGURES,
    MUTED,
    TEXT,
    clean_axis,
    journal_style,
    panel_title,
    save,
)


PACKAGE = Path(__file__).resolve().parents[1]
SOURCE = (
    PACKAGE
    / "analysis"
    / "locked_reanalysis"
    / "extensions"
    / "state_balanced_controls_20260721"
    / "results"
)
ORANGE = "#D97706"


def main() -> None:
    journal_style()
    result = json.loads((SOURCE / "state_balanced_control_results.json").read_text())
    random = pd.read_csv(SOURCE / "state_balanced_random_direction_null.csv.gz")

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.95))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.105, top=0.945, wspace=0.42, hspace=0.46)

    ax = axes[0, 0]
    labels = ["Primary\nd10", "Primary\nd14", "Second\nd12", "Second\nd17", "Second\nd28"]
    for offset, seed, color in [(-0.055, "42", BLUE), (0.055, "43", ORANGE)]:
        rows = result["seeds"][seed]["full_reader_reproduction"]["matched_contrasts"]
        ax.plot(
            np.arange(5) + offset,
            [row["P3_minus_P2"] for row in rows],
            "o-", color=color, lw=1.9, ms=6.0, label=f"UCE seed {seed}", zorder=3,
        )
    ax.axhline(0, color=INK, lw=0.9)
    ax.axvspan(-0.35, 1.35, color="#EAF3F7", alpha=0.70, zorder=0)
    ax.axvspan(1.65, 4.35, color="#F0EDF7", alpha=0.60, zorder=0)
    ax.axvline(1.5, color=LINE, lw=1.0)
    ax.set_xticks(np.arange(5), labels)
    ax.set_ylabel("State-balanced P3 − P2")
    panel_title(ax, "a", "Macrophage states retain the transfer")
    ax.legend(frameon=False, loc="upper right", fontsize=7.1)
    clean_axis(ax, ygrid=True)

    ax = axes[0, 1]
    libraries = [row["heldout_library"] for row in result["seeds"]["42"]["leave_one_source_library_out"]]
    y = np.arange(len(libraries))
    for offset, seed, color in [(-0.09, "42", BLUE), (0.09, "43", ORANGE)]:
        rows = result["seeds"][seed]["leave_one_source_library_out"]
        means = [row["target"]["mean_matched_contrast"] for row in rows]
        complete = [row["target"]["all_five_positive"] for row in rows]
        for yi, value, passed in zip(y + offset, means, complete):
            ax.scatter(
                value, yi, s=54, facecolor=color if passed else "white",
                edgecolor=color, linewidth=1.35, zorder=3,
            )
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(y, [value.replace("SLX-", "") for value in libraries])
    ax.invert_yaxis()
    ax.set_xlabel("Mean P3 − P2 across five times")
    panel_title(ax, "b", "All frog-library omissions remain positive")
    ax.text(0.99, 0.03, "Filled: all five positive", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0, color=MUTED)
    clean_axis(ax, xgrid=True)

    ax = axes[1, 0]
    for seed, color, marker in [("42", BLUE, "o"), ("43", ORANGE, "s")]:
        rows = result["seeds"][seed]["source_stage_allocations"]["allocations"]
        null = [row for row in rows if not row["is_observed"]]
        observed = next(row for row in rows if row["is_observed"])
        ax.scatter(
            [row["target"]["mean_matched_contrast"] for row in null],
            [row["target"]["positive_matched_contrasts"] for row in null],
            facecolor="white", edgecolor=color, linewidth=1.0, alpha=0.58, s=42, marker=marker,
        )
        ax.scatter(
            observed["target"]["mean_matched_contrast"],
            observed["target"]["positive_matched_contrasts"],
            color=color, edgecolor=INK, linewidth=0.7, marker="*", s=160,
            label=f"Observed · seed {seed}", zorder=4,
        )
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_ylim(-0.25, 5.35)
    ax.set_yticks(range(6))
    ax.set_xlabel("Mean P3 − P2 across five times")
    ax.set_ylabel("Positive contrasts (of 5)")
    panel_title(ax, "c", "Frog stage-label alternatives")
    ax.legend(frameon=False, loc="lower right", fontsize=7.0)
    ax.text(0.02, 0.96, "Fraction ≥ observed: 0.40 | 0.30", transform=ax.transAxes, ha="left", va="top", fontsize=7.0, color=MUTED)
    clean_axis(ax, xgrid=True, ygrid=True)

    ax = axes[1, 1]
    for seed, color in [("42", BLUE), ("43", ORANGE)]:
        frame = random.loc[random.seed.eq(int(seed)), "mean_matched_contrast"]
        ax.hist(frame, bins=58, density=True, histtype="step", lw=1.45, color=color, label=f"10,000 random · {seed}")
        observed = result["seeds"][seed]["random_directions"]["observed_mean_matched_contrast"]
        control = result["seeds"][seed]["source_matched_cell_cycle"]["mean_matched_contrast"]
        ax.axvline(observed, color=color, lw=2.2)
        ax.axvline(control, color=color, lw=1.25, ls="--")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Mean P3 − P2 across five times")
    ax.set_ylabel("Density")
    panel_title(ax, "d", "Rare among uniformly sampled directions")
    ax.legend(frameon=False, loc="upper left", fontsize=6.9)
    clean_axis(ax)

    save(fig, "figure6_macrophage_localization")
    print((MAIN_FIGURES / "figure6_macrophage_localization.svg").relative_to(PACKAGE))


if __name__ == "__main__":
    main()
