#!/usr/bin/env python3
"""Render Supplementary Figure 4 from generated sampling-analysis tables."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd


PACKAGE = Path(__file__).resolve().parents[1]
SOURCE = PACKAGE / "analysis" / "sampling_robustness" / "results" / "tables"
FIGURES = PACKAGE / "figures" / "supplementary"

INK = "#173042"
TEXT = "#304550"
MUTED = "#718089"
LINE = "#D6E0E4"
GRID = "#E8EEF0"
BLUE = "#357DA3"
TEAL = "#158D85"
GOLD = "#D3A038"
CORAL = "#CE675E"


def style() -> None:
    font_paths = sorted(
        path
        for path in font_manager.findSystemFonts()
        if Path(path).name.startswith("Arimo-")
    )
    for path in font_paths:
        font_manager.fontManager.addfont(path)
    plt.rcParams.update(
        {
            "font.family": "Arimo" if font_paths else "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.2,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": "#AEBBC2",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "legend.fontsize": 7.2,
            "legend.frameon": False,
            "axes.axisbelow": True,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "path",
            "savefig.dpi": 340,
        }
    )


def clean(ax, xgrid=False, ygrid=False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AEBBC2")
    ax.spines["bottom"].set_color("#AEBBC2")
    ax.grid(False)
    ax.tick_params(width=0.8, color="#AEBBC2")
    if xgrid:
        ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)


def save_all(fig, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix, extra in (("png", {"dpi": 340}), ("pdf", {}), ("svg", {})):
        fig.savefig(
            FIGURES / f"{stem}.{suffix}",
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.07,
            **extra,
        )
    plt.close(fig)


def matrix(frame: pd.DataFrame, value: str, seeds: list[int]) -> np.ndarray:
    return (
        frame.pivot(index="source_seed", columns="target_seed", values=value)
        .loc[seeds, seeds]
        .to_numpy(float)
    )


def matrix_finish(ax: plt.Axes, size: int) -> None:
    """Add quiet cell boundaries without competing with matrix values."""
    ax.set_xticks(np.arange(-0.5, size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, size, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.55, alpha=0.72)
    ax.tick_params(which="minor", bottom=False, left=False)


def canonical_figure() -> None:
    cells = pd.read_csv(SOURCE / "canonical_cell_to_ensemble_cosines.tsv", sep="\t")
    readers = pd.read_csv(SOURCE / "canonical_reader_cosine_matrix.tsv", sep="\t")
    transfer = pd.read_csv(SOURCE / "canonical_10x10_transfer.tsv", sep="\t")
    conv = pd.read_csv(SOURCE / "canonical_nested_convergence.tsv", sep="\t")
    seeds = sorted(transfer.source_seed.astype(int).unique())

    fig, axes = plt.subplots(2, 2, figsize=(7.20, 5.85))
    fig.subplots_adjust(left=0.085, right=0.965, bottom=0.14, top=0.92, wspace=0.39, hspace=0.46)
    ax = axes[0, 0]
    offsets = {"tail": -0.10, "limb": 0.10}
    colors = {"tail": BLUE, "limb": TEAL}
    for dataset in ("tail", "limb"):
        d = cells[cells.dataset.eq(dataset)].sort_values("seed")
        x = d.seed.to_numpy() + offsets[dataset]
        ax.vlines(x, d.q05, d.q95, color=colors[dataset], alpha=0.45, lw=1.1)
        ax.scatter(x, d["median"], s=24, color=colors[dataset], edgecolor="white", lw=0.5,
                   label=dataset, zorder=3)
    ax.set_xticks(seeds)
    ax.set_xlabel("Canonical sampling seed")
    ax.set_ylabel("Cell cosine to 10-seed ensemble")
    ax.set_title("a  Sampling convergence", loc="left", color=INK)
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.10, 1.005))
    clean(ax, ygrid=True)

    ax = axes[0, 1]
    rm = readers.pivot(index="seed_a", columns="seed_b", values="reader_cosine").loc[seeds, seeds]
    arr = rm.to_numpy(float)
    lo = min(0.995, float(arr[np.triu_indices_from(arr, 1)].min()))
    im = ax.imshow(arr, vmin=lo, vmax=1.0, cmap=LinearSegmentedColormap.from_list("reader", ["white", BLUE, INK]))
    ax.set_xticks(range(len(seeds)), seeds)
    ax.set_yticks(range(len(seeds)), seeds)
    ax.set_xlabel("Tail-ruler seed")
    ax.set_ylabel("Tail-ruler seed")
    ax.set_title("b  Tail rulers remain aligned", loc="left", color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("ruler cosine")
    cb.outline.set_linewidth(0.6)
    matrix_finish(ax, len(seeds))

    ax = axes[1, 0]
    eff = matrix(transfer, "stage52_minus_stage58", seeds)
    pmat = matrix(transfer, "stage_exact_p", seeds)
    medorder = matrix(transfer.assign(median_order=transfer.median_order.astype(int)), "median_order", seeds)
    norm = TwoSlopeNorm(vmin=min(-0.005, eff.min()), vcenter=0.0, vmax=max(0.005, eff.max()))
    cmap = LinearSegmentedColormap.from_list("effect", [CORAL, "white", TEAL])
    im = ax.imshow(eff, norm=norm, cmap=cmap)
    for i in range(len(seeds)):
        for j in range(len(seeds)):
            if pmat[i, j] <= 0.05 and medorder[i, j] == 1:
                ax.scatter(j, i, s=8, facecolor=INK, edgecolor="none")
    ax.set_xticks(range(len(seeds)), seeds)
    ax.set_yticks(range(len(seeds)), seeds)
    ax.set_xlabel("Limb embedding seed")
    ax.set_ylabel("Tail-ruler seed")
    ax.set_title("c  Cross-seed effects remain positive", loc="left", color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("stage 52 − stage 58")
    cb.outline.set_linewidth(0.6)
    matrix_finish(ax, len(seeds))

    ax = axes[1, 1]
    ax.plot(conv.M, conv.tail_cell_cosine_to_M10_median, "o-", color=BLUE, lw=1.5, ms=4,
            label="tail cell cosine")
    ax.plot(conv.M, conv.limb_cell_cosine_to_M10_median, "o-", color=TEAL, lw=1.5, ms=4,
            label="limb cell cosine")
    ax.plot(conv.M, conv.reader_cosine_to_M10, "o-", color=INK, lw=1.5, ms=4,
            label="ruler cosine")
    ax.set_xlabel("Canonical seeds averaged")
    ax.set_ylabel("Cosine to 10-seed result")
    ax.set_xticks(conv.M)
    ax2 = ax.twinx()
    ax2.plot(conv.M, conv.stage52_minus_stage58, "s--", color=GOLD, lw=1.2, ms=3.5,
             label="stage effect")
    ax2.set_ylabel("stage 52 − stage 58", color=GOLD)
    ax2.tick_params(axis="y", colors=GOLD)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(
        lines,
        [x.get_label() for x in lines],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.27),
        ncol=2,
        fontsize=6.9,
        columnspacing=1.0,
        handlelength=1.8,
    )
    ax.set_title("d  Ensemble convergence", loc="left", color=INK)
    clean(ax, ygrid=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color("#AEBBC2")

    save_all(fig, "supplementary_figure4_frog_sampling_robustness")


def main() -> None:
    style()
    canonical_figure()
    print("Rendered Supplementary Figure 4 from generated analysis tables", flush=True)


if __name__ == "__main__":
    main()
