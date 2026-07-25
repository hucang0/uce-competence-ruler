#!/usr/bin/env python3
"""Render the locked sampling-robustness figures from exported source-data TSVs."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd


PACKAGE = Path(__file__).resolve().parents[3]
HERE = PACKAGE / "analysis" / "sampling_robustness"
SOURCE = HERE / "results"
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
    for path in sorted(Path("/usr/share/fonts/truetype/croscore").glob("Arimo-*.ttf")):
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "Arimo",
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


def method_figure() -> None:
    canonical = pd.read_csv(SOURCE / "canonical_10x10_transfer.tsv", sep="\t")
    alternative = pd.read_csv(SOURCE / "alternative_2x2_transfer.tsv", sep="\t")
    methods = pd.read_csv(SOURCE / "sampling_method_ensemble_sensitivity.tsv", sep="\t")
    labels = {
        "canonical_weighted_with_replacement": "canonical\nreplacement",
        "weighted_without_replacement": "weighted\nno replacement",
        "top_expression_1024": "top-expression\n1,024",
    }
    order = list(labels)
    colors = {order[0]: BLUE, order[1]: TEAL, order[2]: GOLD}
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 3, figsize=(7.45, 3.15))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.23, top=0.84, wspace=0.50)
    distributions = {
        order[0]: canonical,
        order[1]: alternative[alternative.method.eq(order[1])],
        order[2]: alternative[alternative.method.eq(order[2])],
    }

    ax = axes[0]
    for i, method in enumerate(order):
        d = distributions[method]
        jitter = rng.uniform(-0.15, 0.15, len(d))
        ax.scatter(np.full(len(d), i) + jitter, d.stage52_minus_stage58, s=13,
                   color=colors[method], alpha=0.42, edgecolor="none")
        ens = methods.loc[methods.method.eq(method), "stage52_minus_stage58"].iloc[0]
        ax.scatter(i, ens, marker="D", s=42, color=INK, edgecolor="white", lw=0.6, zorder=4)
    ax.axhline(0, color=LINE, lw=0.8)
    ax.set_xticks(range(3), [labels[x] for x in order])
    ax.set_ylabel("stage 52 − stage 58")
    ax.set_title("a  Endpoint direction", loc="left", color=INK)
    ax.text(0.02, 0.02, "diamond: method ensemble", transform=ax.transAxes, color=MUTED, fontsize=6.7)
    clean(ax, ygrid=True)

    ax = axes[1]
    for i, method in enumerate(order):
        d = distributions[method]
        jitter = rng.uniform(-0.15, 0.15, len(d))
        ax.scatter(np.full(len(d), i) + jitter, d.stage_exact_p, s=13,
                   color=colors[method], alpha=0.42, edgecolor="none")
        ens = methods.loc[methods.method.eq(method), "stage_exact_p"].iloc[0]
        ax.scatter(i, ens, marker="D", s=42, color=INK, edgecolor="white", lw=0.6, zorder=4)
    ax.axhline(0.05, color=CORAL, lw=1.0, ls=(0, (4, 3)))
    ax.set_xticks(range(3), [labels[x] for x in order])
    ax.set_ylabel("exact library-label P")
    ax.set_title("b  Exact library-level evidence", loc="left", color=INK)
    clean(ax, ygrid=True)

    ax = axes[2]
    metric_cols = [
        ("tail_cell_cosine_to_canonical10_median", "tail cells", BLUE),
        ("limb_cell_cosine_to_canonical10_median", "limb cells", TEAL),
        ("reader_cosine_to_canonical10", "reader", INK),
    ]
    x = np.arange(3)
    for k, (col, label, color) in enumerate(metric_cols):
        vals = methods.set_index("method").loc[order, col].to_numpy(float)
        ax.plot(x, vals, "o-", color=color, lw=1.3, ms=4.5, label=label)
    ax.set_xticks(x, [labels[z] for z in order])
    ax.set_ylabel("cosine to canonical 10-seed ensemble")
    lower = max(0.75, float(methods[[x[0] for x in metric_cols]].min().min()) - 0.04)
    ax.set_ylim(lower, 1.01)
    ax.set_title("c  Similarity to canonical ensemble", loc="left", color=INK)
    ax.legend(frameon=False, loc="lower left")
    clean(ax, ygrid=True)

    save_all(fig, "figure2_sampling_method_sensitivity")


def cross_method_figure() -> None:
    d = pd.read_csv(SOURCE / "sampling_method_3x3_transfer.tsv", sep="\t")
    order = [
        "canonical_weighted_with_replacement",
        "weighted_without_replacement",
        "top_expression_1024",
    ]
    labels = ["canonical", "weighted\nno replacement", "top-expression"]
    eff = d.pivot(index="source_method", columns="target_method", values="stage52_minus_stage58").loc[order, order]
    pval = d.pivot(index="source_method", columns="target_method", values="stage_exact_p").loc[order, order]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.25))
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.24, top=0.82, wspace=0.62)
    ax = axes[0]
    vmax = float(np.abs(eff.to_numpy()).max())
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cmap = LinearSegmentedColormap.from_list("cross_effect", [CORAL, "white", TEAL])
    im = ax.imshow(eff.to_numpy(), norm=norm, cmap=cmap)
    for i in range(3):
        for j in range(3):
            value = eff.iloc[i, j]
            ax.text(j, i, f"{value:+.3f}", ha="center", va="center",
                    color="white" if abs(value) > 0.055 else INK, fontsize=7.3, fontweight="bold")
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("limb target selector")
    ax.set_ylabel("tail source-reader selector")
    ax.set_title("a  Target coordinates set effect direction", loc="left", color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.04)
    cb.set_label("stage effect")

    ax = axes[1]
    im = ax.imshow(pval.to_numpy(), vmin=0, vmax=1, cmap=LinearSegmentedColormap.from_list(
        "pval", [TEAL, "white", CORAL]
    ))
    for i in range(3):
        for j in range(3):
            value = pval.iloc[i, j]
            mark = "\nP ≤ 0.05" if value <= 0.05 else ""
            ax.text(j, i, f"{value:.3f}{mark}", ha="center", va="center", color=INK,
                    fontsize=6.9, fontweight="bold" if value <= 0.05 else "normal")
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("limb target selector")
    ax.set_ylabel("")
    ax.set_title("b  Exact evidence follows target geometry", loc="left", color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.04)
    cb.set_label("exact P")
    save_all(fig, "figure3_cross_method_source_target")


def main() -> None:
    style()
    canonical_figure()
    print("Rendered Supplementary Figure 4 from packaged source data", flush=True)


if __name__ == "__main__":
    main()
