#!/usr/bin/env python3
"""Render Supplementary Figure 5 from packaged developmental-skin source data."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd


FIGURE_ROOT = Path(__file__).resolve().parents[1]
SOURCE = FIGURE_ROOT / "source_data" / "supplementary_figure5_hair_breadth"
OUTPUT = FIGURE_ROOT / "supplementary"
OUTPUT.mkdir(parents=True, exist_ok=True)

NAVY = "#173042"
TEAL = "#158D85"
TEAL_LIGHT = "#8FC9C3"
CORAL = "#CE675E"
CORAL_LIGHT = "#ECA9A3"
GOLD = "#D3A038"
VIOLET = "#7567A7"
BLUE = "#357DA3"
MUTED = "#718089"
LINE = "#D6E0E4"
PALE = "#F3F7F8"

# Register the Arial-compatible family used throughout the other figures.
FONT_DIR = Path("/usr/share/fonts/truetype/croscore")
for font_path in sorted(FONT_DIR.glob("Arimo-*.ttf")):
    font_manager.fontManager.addfont(str(font_path))

plt.rcParams.update(
    {
        "font.family": "Arimo",
        "font.size": 8.2,
        "axes.labelsize": 8.1,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "axes.axisbelow": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
    }
)


def panel_label(ax: plt.Axes, letter: str, title: str) -> None:
    ax.set_title(f"{letter}  {title}", loc="left", color=NAVY, fontsize=9.4, weight="bold", pad=6)


def clean_axis(ax: plt.Axes, *, grid: bool = True) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8FA0A9")
    ax.tick_params(width=0.8, color="#8FA0A9")
    ax.grid(False)
    if grid:
        ax.grid(axis="y", color="#E5ECEF", linewidth=0.8, zorder=0)


def rounded_box(ax: plt.Axes, x: float, y: float, w: float, h: float, *, face: str, edge: str, lw: float = 1.2) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            transform=ax.transAxes,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
        )
    )


def draw_design(ax: plt.Axes) -> None:
    panel_label(ax, "a", "Fixed breadth design")
    ax.set_axis_off()

    rounded_box(ax, 0.035, 0.60, 0.26, 0.21, face="#EEF3F7", edge=NAVY)
    ax.text(
        0.165,
        0.745,
        "FROG\nRULER",
        transform=ax.transAxes,
        ha="center",
        va="center",
        color=NAVY,
        fontsize=6.0,
        weight="bold",
        linespacing=0.88,
    )
    ax.text(
        0.165,
        0.645,
        r"frozen $r_{limb}$",
        transform=ax.transAxes,
        ha="center",
        va="center",
        color=NAVY,
        fontsize=5.8,
    )
    ax.add_patch(
        FancyArrowPatch(
            (0.305, 0.705),
            (0.405, 0.705),
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.6,
            color=VIOLET,
        )
    )
    ax.text(0.55, 0.90, "PND2", transform=ax.transAxes, ha="center", color=TEAL, weight="bold", fontsize=7.6)
    ax.text(0.86, 0.90, "PND21", transform=ax.transAxes, ha="center", color=CORAL, weight="bold", fontsize=7.6)
    ax.text(0.705, 0.80, "WOUNDED", transform=ax.transAxes, ha="center", va="center", color=NAVY, fontsize=6.6, weight="bold")
    ax.text(0.705, 0.48, "UNWOUNDED", transform=ax.transAxes, ha="center", va="center", color=NAVY, fontsize=6.6, weight="bold")

    boxes = [
        (0.42, 0.53, TEAL, "regenerative", "3 libraries"),
        (0.73, 0.53, CORAL, "scarring", "3 libraries"),
        (0.42, 0.21, TEAL_LIGHT, "developing", "3 libraries"),
        (0.73, 0.21, CORAL_LIGHT, "homeostatic", "3 libraries"),
    ]
    for x, y, edge, label, n_text in boxes:
        rounded_box(ax, x, y, 0.26, 0.23, face="white", edge=edge, lw=1.6)
        ax.text(
            x + 0.13,
            y + 0.145,
            label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=edge,
            fontsize=5.2,
            weight="bold",
        )
        ax.text(x + 0.13, y + 0.075, n_text, transform=ax.transAxes, ha="center", va="center", color=MUTED, fontsize=6.2)

    ax.text(0.02, 0.03, "Primary: wounded PND2 − PND21\nContext: unwounded and interaction", transform=ax.transAxes, color=MUTED, fontsize=6.4, linespacing=1.30)


def draw_primary(ax: plt.Axes, scores: pd.DataFrame, results: dict) -> None:
    panel_label(ax, "b", "Wounded PND2 exceeds PND21")
    wounded = scores[scores["wound"] == "wounded"].copy()
    positions = {42: (0.0, 0.9), 43: (2.25, 3.15)}
    jitter = np.array([-0.07, 0.0, 0.07])
    for seed, (x_p2, x_p21) in positions.items():
        for phenotype, x, color in [("regenerative", x_p2, TEAL), ("scarring", x_p21, CORAL)]:
            values = wounded[(wounded["seed"] == seed) & (wounded["phenotype"] == phenotype)].sort_values("biological_replicate")["median_score"].to_numpy()
            ax.scatter(x + jitter[: len(values)], values, s=42, color=color, edgecolor="white", linewidth=0.8, zorder=4)
            ax.plot([x - 0.19, x + 0.19], [values.mean(), values.mean()], color=NAVY, linewidth=2.0, zorder=5)
        p = results["primary"][str(seed)]["exact_one_sided_p"]
        top = wounded[wounded["seed"] == seed]["median_score"].max() + 0.006
        ax.plot([x_p2, x_p2, x_p21, x_p21], [top - 0.001, top, top, top - 0.001], color="#7A8992", linewidth=0.9)
        ax.text((x_p2 + x_p21) / 2, top + 0.001, f"exact P = {p:.2f}", ha="center", va="bottom", color=NAVY, fontsize=7.0)

    ax.set_xticks([0.45, 2.70], ["UCE seed 42", "UCE seed 43"])
    ax.set_ylabel("Library median coordinate")
    ax.set_xlim(-0.45, 3.60)
    ax.set_ylim(wounded["median_score"].min() - 0.012, wounded["median_score"].max() + 0.018)
    clean_axis(ax)
    ax.scatter([], [], s=42, color=TEAL, label="PND2 regenerative")
    ax.scatter([], [], s=42, color=CORAL, label="PND21 scarring")
    ax.legend(frameon=False, loc="lower left", fontsize=6.8, ncol=2, borderaxespad=0.2, handletextpad=0.4, columnspacing=0.8)


def draw_context(ax: plt.Axes, results: dict) -> None:
    panel_label(ax, "c", "Age contrast precedes injury")
    labels = ["Wounded", "Unwounded", "Age × wound"]
    x = np.arange(3)
    width = 0.34
    for j, (seed, color) in enumerate([(42, BLUE), (43, VIOLET)]):
        primary = results["primary"][str(seed)]["wounded_P2_minus_P21"]
        secondary = results["secondary"][str(seed)]
        values = [primary, secondary["unwounded_P2_minus_P21"], secondary["age_by_wound_interaction"]]
        ax.bar(x + (j - 0.5) * width, values, width=width, color=color, edgecolor="white", linewidth=0.7, zorder=3, label=f"seed {seed}")
        for xx, yy in zip(x + (j - 0.5) * width, values):
            ax.text(xx, yy + (0.0018 if yy >= 0 else -0.0022), f"{yy:.3f}", ha="center", va="bottom" if yy >= 0 else "top", fontsize=6.3, color=NAVY)
    ax.axhline(0, color="#7F8D95", linewidth=0.9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Group contrast")
    ax.set_ylim(-0.016, 0.058)
    clean_axis(ax)
    ax.legend(frameon=False, fontsize=6.8, loc="upper right")
    ax.text(0.02, 0.02, "Interaction P = 0.605 / 0.580", transform=ax.transAxes, color=MUTED, fontsize=6.4)


def draw_controls(ax: plt.Axes, results: dict, baselines: dict) -> None:
    panel_label(ax, "d", "Representation controls")
    p_values = [
        results["primary"]["42"]["exact_one_sided_p"],
        results["primary"]["43"]["exact_one_sided_p"],
        baselines["representations"]["direct_shared_symbol_expression"]["exact_one_sided_p"],
        baselines["representations"]["source_only_SVD_128"]["exact_one_sided_p"],
    ]
    labels = ["UCE\n42", "UCE\n43", "Shared\nexpression", "Tail SVD"]
    values = -np.log10(p_values)
    colors = [BLUE, VIOLET, "#A8B2B8", "#7F8A91"]
    ax.bar(np.arange(4), values, color=colors, width=0.72, edgecolor="white", linewidth=0.8, zorder=3)
    ax.axhline(-np.log10(0.05), color="#5D6A72", linestyle=":", linewidth=1.0)
    ax.axhline(-np.log10(0.10), color="#7D8990", linestyle="--", linewidth=1.0)
    ax.text(3.48, -np.log10(0.05) + 0.025, "P = 0.05", fontsize=6.9, color="#5D6A72", ha="right")
    ax.text(3.48, -np.log10(0.10) + 0.025, "P = 0.10", fontsize=6.9, color="#7D8990", ha="right")
    ax.set_xticks(np.arange(4), labels)
    ax.set_ylabel(r"$-\log_{10}$(exact $P$)")
    ax.set_ylim(0, 1.52)
    clean_axis(ax)


def draw_robustness(ax: plt.Axes, results: dict) -> None:
    panel_label(ax, "e", "Composition and sampling")
    labels = ["Whole\ntissue", "Equal\nlineage", "Equal-cell\nresampling"]
    x = np.arange(3)
    width = 0.34
    for j, (seed, color) in enumerate([(42, BLUE), (43, VIOLET)]):
        seed_key = str(seed)
        whole = results["primary"][seed_key]["wounded_P2_minus_P21"]
        equal_lineage = results["secondary"][seed_key]["lineage"]["equal_lineage_reweighted"]["P2_minus_P21"]
        res = results["resampling"][seed_key]
        values = np.array([whole, equal_lineage, res["effect_median"]])
        xpos = x + (j - 0.5) * width
        ax.bar(xpos, values, width=width, color=color, edgecolor="white", linewidth=0.7, zorder=3, label=f"seed {seed}")
        low = res["effect_median"] - res["effect_q025"]
        high = res["effect_q975"] - res["effect_median"]
        ax.errorbar(xpos[2], values[2], yerr=np.array([[low], [high]]), fmt="none", ecolor=NAVY, elinewidth=1.0, capsize=2.5, zorder=5)
    ax.axhline(0, color="#7F8D95", linewidth=0.9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("PND2 − PND21 group contrast")
    ax.set_ylim(0, 0.055)
    clean_axis(ax)
    ax.legend(frameon=False, fontsize=6.8, loc="upper left")
    ax.text(
        0.98,
        0.94,
        "1,000/1,000 positive\nfor each seed",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=TEAL,
        fontsize=6.0,
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=LINE, linewidth=0.6),
    )


def main() -> None:
    scores = pd.read_csv(SOURCE / "hair_library_scores.tsv", sep="\t")
    results = json.loads((SOURCE / "hair_results.json").read_text())
    baselines = json.loads((SOURCE / "hair_baseline_results.json").read_text())

    fig = plt.figure(figsize=(7.2, 6.25), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], width_ratios=[1.02, 1.0, 1.0], hspace=0.47, wspace=0.44)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1:])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[1, 2])

    draw_design(ax_a)
    draw_primary(ax_b, scores, results)
    draw_context(ax_c, results)
    draw_controls(ax_d, results, baselines)
    draw_robustness(ax_e, results)

    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.085, top=0.94)

    stem = "supplementary_figure5_hair_breadth"
    for suffix, kwargs in [("svg", {}), ("pdf", {}), ("png", {"dpi": 340})]:
        fig.savefig(OUTPUT / f"{stem}.{suffix}", bbox_inches="tight", pad_inches=0.06, facecolor="white", **kwargs)
    plt.close(fig)

    print(OUTPUT / f"{stem}.svg")
    print(OUTPUT / f"{stem}.pdf")
    print(OUTPUT / f"{stem}.png")


if __name__ == "__main__":
    main()
