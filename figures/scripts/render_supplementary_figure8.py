#!/usr/bin/env python3
"""Render the controlled mouse-to-frog reverse-transfer stress test."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd


PACKAGE = Path(__file__).resolve().parents[2]
ANALYSIS = PACKAGE / "analysis" / "reverse_transfer"
RESULTS = ANALYSIS / "results"
TABLES = RESULTS / "tables"
SOURCE = (
    PACKAGE
    / "figures/source_data/supplementary_figure8_reverse_transfer"
)
OUTPUT = PACKAGE / "figures" / "supplementary"
STEM = "supplementary_figure8_reverse_transfer"

NAVY = "#173042"
BLUE = "#357DA3"
VIOLET = "#7567A7"
TEAL = "#158D85"
CORAL = "#CE675E"
GOLD = "#D3A038"
MUTED = "#718089"
LINE = "#D6E0E4"
PALE = "#F3F7F8"

for font_path in sorted(
    Path("/usr/share/fonts/truetype/croscore").glob("Arimo-*.ttf")
):
    font_manager.fontManager.addfont(str(font_path))

plt.rcParams.update(
    {
        "font.family": "Arimo",
        "font.size": 8.2,
        "axes.labelsize": 8.0,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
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
    ax.set_title(
        f"{letter}  {title}",
        loc="left",
        color=NAVY,
        fontsize=9.2,
        weight="bold",
        pad=6,
    )


def clean_axis(ax: plt.Axes, *, grid: bool = True) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8FA0A9")
    ax.tick_params(width=0.8, color="#8FA0A9")
    ax.grid(False)
    if grid:
        ax.grid(axis="y", color="#E5ECEF", linewidth=0.8, zorder=0)


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    face: str,
    edge: str,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            transform=ax.transAxes,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.25,
        )
    )


def draw_design(ax: plt.Axes) -> None:
    panel_label(ax, "a", "Controlled reverse construction")
    ax.set_axis_off()
    rounded_box(ax, 0.02, 0.60, 0.27, 0.22, face="#EEF3F7", edge=NAVY)
    ax.text(
        0.155,
        0.765,
        "MOUSE\nDIGIT",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=5.8,
        color=NAVY,
        weight="bold",
        linespacing=0.92,
    )
    ax.text(
        0.155,
        0.665,
        "P3 − P2",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.4,
        color=NAVY,
    )
    ax.text(
        0.155,
        0.615,
        "day adjusted",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=5.3,
        color=MUTED,
    )
    ax.add_patch(
        FancyArrowPatch(
            (0.30, 0.71),
            (0.40, 0.71),
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.5,
            color=VIOLET,
        )
    )
    rounded_box(ax, 0.41, 0.56, 0.27, 0.30, face="white", edge=TEAL)
    ax.text(
        0.545,
        0.785,
        "500 UMI",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=5.8,
        color=TEAL,
        weight="bold",
    )
    ax.text(
        0.545,
        0.705,
        "MACROPHAGES",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=4.7,
        color=NAVY,
        weight="bold",
    )
    ax.text(
        0.545,
        0.655,
        "2 states\nequal weight",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=4.7,
        color=NAVY,
        linespacing=1.12,
    )
    ax.text(
        0.545,
        0.605,
        "6 libraries",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=5.3,
        color=MUTED,
    )
    ax.add_patch(
        FancyArrowPatch(
            (0.69, 0.71),
            (0.79, 0.71),
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.5,
            color=VIOLET,
        )
    )
    rounded_box(ax, 0.80, 0.60, 0.18, 0.22, face="#F6F3FA", edge=VIOLET)
    ax.text(
        0.89,
        0.735,
        "FROZEN",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=5.4,
        color=VIOLET,
        weight="bold",
    )
    ax.text(
        0.89,
        0.665,
        "mouse\nruler",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=5.5,
        color=NAVY,
        linespacing=1.0,
    )

    ax.add_patch(
        FancyArrowPatch(
            (0.89, 0.58),
            (0.89, 0.43),
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.5,
            color=VIOLET,
        )
    )
    rounded_box(ax, 0.17, 0.16, 0.30, 0.20, face="white", edge=GOLD)
    rounded_box(ax, 0.57, 0.16, 0.30, 0.20, face="white", edge=CORAL)
    ax.text(
        0.32,
        0.285,
        "FROG LIMB",
        transform=ax.transAxes,
        ha="center",
        fontsize=5.8,
        color=GOLD,
        weight="bold",
    )
    ax.text(
        0.32,
        0.225,
        "stage order\n52 → 56 → 58",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=4.8,
        color=NAVY,
        linespacing=1.05,
    )
    ax.text(
        0.72,
        0.285,
        "FROG TAIL",
        transform=ax.transAxes,
        ha="center",
        fontsize=5.8,
        color=CORAL,
        weight="bold",
    )
    ax.text(
        0.72,
        0.225,
        "ROC − ordinary\nepidermis",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=4.7,
        color=NAVY,
        linespacing=1.05,
    )
    ax.text(
        0.02,
        0.03,
        "Mouse ruler fixed before frog evaluation",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=5.6,
    )


def draw_limb(
    ax: plt.Axes,
    limb: pd.DataFrame,
    results: dict,
) -> None:
    panel_label(ax, "b", "Mouse ruler orders frog limb stages")
    stage_colors = {52: TEAL, 56: GOLD, 58: CORAL}
    base = {42: 0.0, 43: 4.1}
    offsets = {52: 0.0, 56: 1.0, 58: 2.0}
    jitter_values = {
        2: np.array([-0.055, 0.055]),
        3: np.array([-0.075, 0.0, 0.075]),
    }
    for seed in (42, 43):
        seed_frame = limb.loc[limb["seed"].eq(seed)]
        means = []
        xpos = []
        for stage in (52, 56, 58):
            values = (
                seed_frame.loc[seed_frame["stage"].eq(stage), "coordinate"]
                .sort_values()
                .to_numpy()
            )
            x = base[seed] + offsets[stage]
            jitter = jitter_values[len(values)]
            ax.scatter(
                x + jitter,
                values,
                s=34,
                color=stage_colors[stage],
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )
            mean = float(values.mean())
            means.append(mean)
            xpos.append(x)
            ax.plot(
                [x - 0.20, x + 0.20],
                [mean, mean],
                color=NAVY,
                linewidth=1.7,
                zorder=5,
            )
        ax.plot(xpos, means, color="#9AA8AF", linewidth=0.9, zorder=2)
        outcome = results["seeds"][str(seed)]["frog_limb"]
        ax.text(
            base[seed] + 1.35,
            0.98,
            f"Δ52−58 = {outcome['stage52_minus_stage58']:.3f}\n"
            f"exact P = {outcome['exact_one_sided_p']:.3g}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=5.8,
            color=NAVY,
            linespacing=1.15,
        )
    ax.axhline(0, color="#9AA8AF", linewidth=0.8)
    ax.set_xticks(
        [0, 1, 2, 4.1, 5.1, 6.1],
        ["52", "56", "58", "52", "56", "58"],
    )
    ax.text(
        1.0,
        -0.16,
        "UCE seed 42",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=6.4,
        color=NAVY,
    )
    ax.text(
        5.1,
        -0.16,
        "UCE seed 43",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=6.4,
        color=NAVY,
    )
    ax.set_xlabel("Developmental stage", labelpad=18)
    ax.set_ylabel("Library median coordinate")
    ax.set_xlim(-0.55, 6.65)
    clean_axis(ax)


def draw_composition(
    ax: plt.Axes,
    composition: pd.DataFrame,
    results: dict,
) -> None:
    panel_label(ax, "c", "AER-free limb contrast persists")
    for index, (seed, color) in enumerate(((42, BLUE), (43, VIOLET))):
        frame = composition.loc[composition["seed"].eq(seed)]
        means = frame.groupby("stage", observed=True)["coordinate"].mean()
        effect = float(means[52] - means[58])
        ax.bar(
            index,
            effect,
            width=0.58,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.text(
            index,
            effect + 0.0013,
            f"{effect:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.3,
            color=NAVY,
        )
        p_value = results["seeds"][str(seed)][
            "frog_limb_AER_free_composition_standardized"
        ]["exact_one_sided_p"]
        ax.text(
            index,
            effect * 0.55,
            f"exact P = {p_value:.2f}",
            ha="center",
            va="center",
            fontsize=5.7,
            color="white",
            weight="bold",
        )
    ax.axhline(0, color="#8FA0A9", linewidth=0.8)
    ax.set_xticks([0, 1], ["seed 42", "seed 43"])
    ax.set_ylabel("Stage 52 − 58 coordinate")
    ax.set_ylim(0, 0.035)
    clean_axis(ax)
    ax.text(
        0.02,
        0.96,
        "AER removed; six epidermal strata balanced",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.4,
        color=MUTED,
    )


def draw_tail(
    ax: plt.Axes,
    tail: pd.DataFrame,
    results: dict,
) -> None:
    panel_label(ax, "d", "Mouse ruler recovers tail organizers")
    for index, (seed, color) in enumerate(((42, BLUE), (43, VIOLET))):
        values = tail.loc[tail["seed"].eq(seed), "difference"].to_numpy()
        jitter = np.linspace(-0.12, 0.12, len(values))
        ax.scatter(
            index + jitter,
            values,
            s=20,
            color=color,
            alpha=0.82,
            edgecolor="white",
            linewidth=0.45,
            zorder=4,
        )
        mean = float(values.mean())
        ax.plot(
            [index - 0.20, index + 0.20],
            [mean, mean],
            color=NAVY,
            linewidth=1.8,
            zorder=5,
        )
        outcome = results["seeds"][str(seed)]["frog_tail"]
        ax.text(
            index,
            0.965,
            f"{outcome['positive_libraries']}/14 positive\n"
            f"exact P = {outcome['exact_one_sided_p']:.3g}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=5.7,
            color=NAVY,
            linespacing=1.12,
            bbox=dict(
                boxstyle="round,pad=0.10",
                facecolor="white",
                edgecolor="none",
                alpha=0.88,
            ),
        )
    ax.axhline(0, color="#8FA0A9", linewidth=0.8)
    ax.set_xticks([0, 1], ["seed 42", "seed 43"])
    ax.set_ylabel("ROC − epidermis coordinate")
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(-0.019, 0.073)
    clean_axis(ax)


def draw_robustness(
    ax: plt.Axes,
    leave_one_out: pd.DataFrame,
    allocations: pd.DataFrame,
) -> None:
    panel_label(ax, "e", "Source stress tests")
    categories = [
        ("Omit one\n42", 42, "loo"),
        ("Omit one\n43", 43, "loo"),
        ("Relabel\n42", 42, "labels"),
        ("Relabel\n43", 43, "labels"),
    ]
    colors = {42: BLUE, 43: VIOLET}
    for index, (_, seed, kind) in enumerate(categories):
        if kind == "loo":
            values = leave_one_out.loc[
                leave_one_out["seed"].eq(seed),
                "limb_stage52_minus_stage58",
            ].to_numpy()
            ax.scatter(
                index + np.linspace(-0.10, 0.10, len(values)),
                values,
                s=24,
                color=colors[seed],
                edgecolor="white",
                linewidth=0.5,
                zorder=4,
            )
            ax.text(
                index,
                float(values.max()) + 0.0020,
                "6/6",
                ha="center",
                va="bottom",
                fontsize=5.4,
                color=NAVY,
            )
        else:
            frame = allocations.loc[allocations["seed"].eq(seed)]
            null = frame.loc[
                ~frame["is_observed_mouse_labels"],
                "limb_stage52_minus_stage58",
            ].to_numpy()
            observed = float(
                frame.loc[
                    frame["is_observed_mouse_labels"],
                    "limb_stage52_minus_stage58",
                ].iloc[0]
            )
            ax.scatter(
                index + np.linspace(-0.10, 0.10, len(null)),
                null,
                s=21,
                facecolor="white",
                edgecolor=colors[seed],
                linewidth=0.85,
                zorder=3,
            )
            ax.scatter(
                index,
                observed,
                s=72,
                marker="*",
                color=colors[seed],
                edgecolor="white",
                linewidth=0.6,
                zorder=5,
            )
            rank = int(
                frame["limb_stage52_minus_stage58"]
                .rank(ascending=False, method="min")[
                    frame["is_observed_mouse_labels"]
                ]
                .iloc[0]
            )
            ax.text(
                index,
                observed + 0.0030,
                f"rank {rank}/9",
                ha="center",
                va="bottom",
                fontsize=5.2,
                color=NAVY,
            )
    ax.axhline(0, color="#8FA0A9", linewidth=0.8)
    ax.set_xticks(range(4), [item[0] for item in categories])
    ax.set_ylabel("Frog limb stage 52 − 58")
    clean_axis(ax)


def copy_source_data() -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    for name in (
        "reverse_transfer_v4.json",
        "tables/reverse_frog_limb_libraries.tsv",
        "tables/reverse_frog_limb_composition_standardized.tsv",
        "tables/reverse_frog_tail_libraries.tsv",
        "tables/reverse_leave_one_mouse_library_out.tsv",
        "tables/reverse_mouse_outcome_label_allocations.tsv",
        "tables/reverse_mouse_source_libraries.tsv",
    ):
        source = RESULTS / name
        destination = SOURCE / Path(name).name
        if not source.is_file():
            raise FileNotFoundError(f"Missing reverse-transfer result: {source}")
        shutil.copy2(source, destination)


def main() -> None:
    copy_source_data()
    results = json.loads((RESULTS / "reverse_transfer_v4.json").read_text())
    limb = pd.read_csv(TABLES / "reverse_frog_limb_libraries.tsv", sep="\t")
    composition = pd.read_csv(
        TABLES / "reverse_frog_limb_composition_standardized.tsv", sep="\t"
    )
    tail = pd.read_csv(TABLES / "reverse_frog_tail_libraries.tsv", sep="\t")
    leave_one_out = pd.read_csv(
        TABLES / "reverse_leave_one_mouse_library_out.tsv", sep="\t"
    )
    allocations = pd.read_csv(
        TABLES / "reverse_mouse_outcome_label_allocations.tsv", sep="\t"
    )

    fig = plt.figure(figsize=(7.2, 6.2), facecolor="white")
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.0, 1.0],
        width_ratios=[1.02, 1.0, 1.0],
        hspace=0.50,
        wspace=0.46,
    )
    draw_design(fig.add_subplot(grid[0, 0]))
    draw_limb(fig.add_subplot(grid[0, 1:]), limb, results)
    draw_composition(fig.add_subplot(grid[1, 0]), composition, results)
    draw_tail(fig.add_subplot(grid[1, 1]), tail, results)
    draw_robustness(fig.add_subplot(grid[1, 2]), leave_one_out, allocations)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.09, top=0.94)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (
        ("svg", {}),
        ("pdf", {}),
        ("png", {"dpi": 340}),
    ):
        fig.savefig(
            OUTPUT / f"{STEM}.{suffix}",
            bbox_inches="tight",
            pad_inches=0.06,
            facecolor="white",
            **kwargs,
        )
    plt.close(fig)
    print(OUTPUT / f"{STEM}.svg")
    print(OUTPUT / f"{STEM}.pdf")
    print(OUTPUT / f"{STEM}.png")


if __name__ == "__main__":
    main()
