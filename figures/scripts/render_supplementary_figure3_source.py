#!/usr/bin/env python3
"""Render Supplementary Figure 3 from its deposited compact source tables.

The upstream homeolog script recomputes these tables from a large limb H5AD.
This reviewer renderer deliberately starts from the exact exported tables so
the complete figure can be rebuilt in the lightweight environment.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


PACKAGE = Path(__file__).resolve().parents[2]
SOURCE = (
    PACKAGE
    / "figures"
    / "source_data"
    / "supplementary_figure3_homeolog_resolution"
)
OUTPUT = PACKAGE / "figures" / "supplementary"
STEM = "supplementary_figure3_homeolog_resolution"

INK = "#173042"
TEXT = "#304550"
MUTED = "#718089"
LINE = "#D6E0E4"
GRID = "#E8EEF0"
BLUE = "#357DA3"
TEAL = "#158D85"
CORAL = "#CE675E"
NAVY = "#173042"
DENSITY = LinearSegmentedColormap.from_list(
    "homeolog_density", ["#EAF1F6", "#9DC3D8", BLUE, NAVY]
)


def journal_style() -> None:
    font_paths = sorted(
        Path("/usr/share/fonts/truetype/croscore").glob("Arimo-*.ttf")
    )
    for path in font_paths:
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "Arimo" if font_paths else "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 9.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.1,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": "#AEBBC2",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "legend.fontsize": 6.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "path",
            "savefig.dpi": 360,
        }
    )


def clean(axis: plt.Axes, *, ygrid: bool = False, xgrid: bool = False) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines["left"].set_color("#AEBBC2")
    axis.spines["bottom"].set_color("#AEBBC2")
    axis.grid(False)
    if ygrid:
        axis.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    if xgrid:
        axis.grid(axis="x", color=GRID, lw=0.7, zorder=0)


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().eq("true")


def load_inputs() -> tuple[pd.DataFrame, dict[str, str], pd.DataFrame]:
    pairs = pd.read_csv(SOURCE / "supplementary_figure3_pair_effects.tsv", sep="\t")
    aggregate_frame = pd.read_csv(
        SOURCE / "supplementary_figure3_aggregate_stats.tsv",
        sep="\t",
        dtype=str,
    )
    aggregate = dict(
        zip(aggregate_frame["statistic"], aggregate_frame["value"], strict=True)
    )
    focal = pd.read_csv(
        SOURCE / "supplementary_figure3_focal_genes.tsv",
        sep="\t",
    )
    for column in (
        "same_direction",
        "high_effect_pair",
        "low_expression_L",
        "low_expression_S",
        "shown_in_central_panel_a",
    ):
        pairs[column] = as_bool(pairs[column])
    for column in ("low_expression_L", "low_expression_S", "stable"):
        focal[column] = as_bool(focal[column])
    return pairs, aggregate, focal


def main() -> None:
    pairs, aggregate, focal = load_inputs()
    rho = float(aggregate["spearman_rho_full"])
    lolo = [
        float(value.strip())
        for value in aggregate["lolo_rho_values"].split(";")
        if value.strip()
    ]
    same_all = float(aggregate["same_direction_all_frac"])
    same_high = float(aggregate["same_direction_high_frac"])
    central_limit = float(aggregate["central_display_limit"])

    journal_style()
    figure = plt.figure(figsize=(7.20, 3.75))
    outer = figure.add_gridspec(
        1,
        3,
        width_ratios=[0.37, 0.30, 0.33],
        wspace=0.50,
        left=0.062,
        right=0.978,
        bottom=0.255,
        top=0.77,
    )
    axis_a = figure.add_subplot(outer[0, 0])
    axis_b = figure.add_subplot(outer[0, 1])
    c_subgrid = outer[0, 2].subgridspec(
        1, 2, width_ratios=[0.80, 0.20], wspace=0.06
    )
    axis_c = figure.add_subplot(c_subgrid[0, 0])
    axis_c2 = figure.add_subplot(c_subgrid[0, 1])

    axis_a.plot(
        [-central_limit, central_limit],
        [-central_limit, central_limit],
        "--",
        color=CORAL,
        lw=0.9,
        zorder=1,
    )
    axis_a.axhline(0, color=LINE, lw=0.7, zorder=0)
    axis_a.axvline(0, color=LINE, lw=0.7, zorder=0)
    central = pairs["shown_in_central_panel_a"].to_numpy()
    axis_a.hexbin(
        pairs.loc[central, "effect_L"],
        pairs.loc[central, "effect_S"],
        gridsize=42,
        extent=(-central_limit, central_limit, -central_limit, central_limit),
        cmap=DENSITY,
        bins="log",
        mincnt=1,
        linewidths=0,
        zorder=2,
    )
    axis_a.set_xlim(-central_limit, central_limit)
    axis_a.set_ylim(-central_limit, central_limit)
    axis_a.set_xlabel(
        "L-homeolog equal-library\nexpression effect (stage 52 − 58)"
    )
    axis_a.set_ylabel(
        "S-homeolog equal-library\nexpression effect (stage 52 − 58)"
    )
    axis_a.set_title(
        "a  Paired homeolog effects\n"
        f"ρ = {rho:.3f}; permutation P < 1×10⁻⁴",
        loc="left",
        color=INK,
        pad=6,
        fontsize=9.4,
    )
    clean(axis_a)
    axis_a.set_box_aspect(1)
    axis_a.set_anchor("N")
    inset = axis_a.inset_axes([0.66, 0.09, 0.31, 0.31])
    full_range = (
        float(
            np.max(
                np.r_[
                    pairs["abs_effect_L"].to_numpy(),
                    pairs["abs_effect_S"].to_numpy(),
                ]
            )
        )
        * 1.05
    )
    inset.scatter(
        pairs["effect_L"],
        pairs["effect_S"],
        s=1.6,
        color=BLUE,
        alpha=0.35,
        edgecolors="none",
        rasterized=True,
    )
    inset.plot(
        [-full_range, full_range],
        [-full_range, full_range],
        "--",
        color=CORAL,
        lw=0.6,
    )
    inset.axhline(0, color=LINE, lw=0.5)
    inset.axvline(0, color=LINE, lw=0.5)
    inset.set_xlim(-full_range, full_range)
    inset.set_ylim(-full_range, full_range)
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_title(f"all {len(pairs):,} pairs", fontsize=6.9, color=TEXT, pad=2)
    for spine in inset.spines.values():
        spine.set_color("#C4D0D6")
        spine.set_linewidth(0.6)

    axis_b.axhspan(1.62, 2.38, color="#EEF5F8", alpha=0.72, zorder=0)
    axis_b.axhspan(0.62, 1.38, color="#F5F8F9", alpha=0.72, zorder=0)
    axis_b.axhspan(-0.38, 0.38, color="#E7F4F2", alpha=0.78, zorder=0)
    axis_b.axvline(0.5, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
    y_positions = {"rho": 2.0, "all": 1.0, "high": 0.0}
    jitter = np.linspace(-0.16, 0.16, len(lolo))
    axis_b.plot(
        [min(lolo), max(lolo)],
        [y_positions["rho"], y_positions["rho"]],
        color=BLUE,
        lw=1.4,
        alpha=0.5,
        zorder=1,
    )
    axis_b.scatter(
        lolo,
        np.full(len(lolo), y_positions["rho"]) + jitter,
        s=20,
        color=BLUE,
        edgecolor="white",
        lw=0.4,
        zorder=3,
    )
    axis_b.scatter(
        [rho],
        [y_positions["rho"]],
        s=64,
        marker="D",
        color=NAVY,
        edgecolor="white",
        lw=0.7,
        zorder=4,
    )
    axis_b.text(
        0.82,
        y_positions["rho"] + 0.34,
        f"LOLO range {min(lolo):.2f}–{max(lolo):.2f}",
        fontsize=7.0,
        color=MUTED,
        ha="right",
        va="center",
    )
    rows = [
        ("all", same_all, len(pairs)),
        ("high", same_high, int(pairs["high_effect_pair"].sum())),
    ]
    for key, fraction, count in rows:
        axis_b.plot(
            [0.5, fraction],
            [y_positions[key], y_positions[key]],
            color=LINE,
            lw=1.6,
            zorder=1,
        )
        axis_b.scatter(
            [fraction],
            [y_positions[key]],
            s=46,
            color=TEAL,
            edgecolor="white",
            lw=0.7,
            zorder=3,
        )
        offset, alignment = (
            (0.014, "left") if fraction < 0.70 else (-0.014, "right")
        )
        axis_b.text(
            fraction + offset,
            y_positions[key],
            f"{fraction * 100:.1f}%  (n = {count:,})",
            fontsize=7.0,
            color=INK,
            ha=alignment,
            va="center",
        )
    axis_b.set_xlim(0.40, 0.85)
    axis_b.set_ylim(-0.6, 2.6)
    axis_b.set_yticks([2, 1, 0])
    axis_b.set_yticklabels(
        [
            "Spearman ρ\nfull + LOLO",
            "same direction\nall pairs",
            "same direction\nhigh-effect",
        ],
        fontsize=7.9,
    )
    axis_b.set_xlabel("fraction  or  Spearman ρ")
    axis_b.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    axis_b.set_title(
        "b  Aggregate structure is\nstable to library omission",
        loc="left",
        color=INK,
        pad=6,
        fontsize=9.4,
    )
    clean(axis_b, xgrid=True)
    axis_b.set_box_aspect(1)
    axis_b.set_anchor("N")

    order = ["lum", "cst3", "ctsb", None, "lpl", "psap"]
    y_position = {
        gene: len(order) - 1 - index
        for index, gene in enumerate(order)
        if gene is not None
    }
    focal_indexed = focal.set_index("gene")

    def draw_focal(axis: plt.Axes) -> None:
        for gene, y_value in y_position.items():
            effect_l = focal_indexed.loc[gene, "effect_L"]
            effect_s = focal_indexed.loc[gene, "effect_S"]
            axis.plot(
                [effect_l, effect_s],
                [y_value, y_value],
                color="#B9C6CC",
                lw=1.6,
                zorder=1,
            )
            values = [
                (
                    effect_l,
                    focal_indexed.loc[gene, "low_expression_L"],
                    NAVY,
                ),
                (
                    effect_s,
                    focal_indexed.loc[gene, "low_expression_S"],
                    TEAL,
                ),
            ]
            for effect, low_expression, color in values:
                axis.scatter(
                    [effect],
                    [y_value],
                    s=50,
                    facecolor="white" if low_expression else color,
                    edgecolor=color,
                    lw=1.4,
                    zorder=3,
                )

    draw_focal(axis_c)
    draw_focal(axis_c2)
    axis_c.axvline(0, color="#9CAAB2", lw=0.8, zorder=0)
    axis_c.set_xlim(-0.03, 0.35)
    axis_c2.set_xlim(0.5, 1.78)
    for axis in (axis_c, axis_c2):
        axis.set_ylim(-0.6, y_position["lum"] + 0.6)
    axis_c.set_yticks(list(y_position.values()))
    axis_c.set_yticklabels(
        [f"$\\it{{{gene}}}$" for gene in y_position]
    )
    axis_c2.set_yticks([])
    for gene, y_value in y_position.items():
        effect_l = focal_indexed.loc[gene, "effect_L"]
        effect_s = focal_indexed.loc[gene, "effect_S"]
        label = f"L {effect_l:+.2f} / S {effect_s:+.2f}"
        if gene == "lum":
            axis_c.text(
                -0.02,
                y_value,
                label,
                fontsize=6.8,
                color=TEXT,
                ha="left",
                va="center",
            )
        else:
            axis_c.text(
                (effect_l + effect_s) / 2,
                y_value + 0.32,
                label,
                fontsize=6.7,
                color=TEXT,
                ha="center",
                va="bottom",
            )
    axis_c.spines["right"].set_visible(False)
    axis_c2.spines["left"].set_visible(False)
    axis_c2.spines["top"].set_visible(False)
    diagonal = 0.02
    axis_c.plot(
        [1 - diagonal, 1 + diagonal],
        [-diagonal, diagonal],
        transform=axis_c.transAxes,
        color="#8FA0A9",
        clip_on=False,
        lw=0.9,
    )
    axis_c.plot(
        [1 - diagonal, 1 + diagonal],
        [1 - diagonal, 1 + diagonal],
        transform=axis_c.transAxes,
        color="#8FA0A9",
        clip_on=False,
        lw=0.9,
    )
    axis_c2.plot(
        [-diagonal * 2.5, diagonal * 2.5],
        [-diagonal, diagonal],
        transform=axis_c2.transAxes,
        color="#8FA0A9",
        clip_on=False,
        lw=0.9,
    )
    axis_c2.plot(
        [-diagonal * 2.5, diagonal * 2.5],
        [1 - diagonal, 1 + diagonal],
        transform=axis_c2.transAxes,
        color="#8FA0A9",
        clip_on=False,
        lw=0.9,
    )
    axis_c2.set_xticks([0.6, 1.7])
    axis_c.set_title(
        "c  Focal genes show\nstable L/S asymmetry",
        loc="left",
        color=INK,
        pad=6,
        fontsize=9.4,
    )
    legend_handles = [
        Line2D([], [], marker="o", color=NAVY, ls="none", ms=6, label="L copy"),
        Line2D([], [], marker="o", color=TEAL, ls="none", ms=6, label="S copy"),
        Line2D(
            [],
            [],
            marker="o",
            mfc="white",
            mec=MUTED,
            color=MUTED,
            ls="none",
            ms=6,
            label="low-expression copy",
        ),
    ]
    clean(axis_c)
    clean(axis_c2)
    axis_c2.spines["bottom"].set_color("#AEBBC2")

    left_position = axis_c.get_position()
    right_position = axis_c2.get_position()
    c_width_inches = (
        right_position.x1 - left_position.x0
    ) * figure.get_figwidth()
    c_height_fraction = c_width_inches / figure.get_figheight()
    c_top = min(left_position.y1, right_position.y1)
    c_bottom = c_top - c_height_fraction
    for axis, position in (
        (axis_c, left_position),
        (axis_c2, right_position),
    ):
        axis.set_position(
            [position.x0, c_bottom, position.width, c_height_fraction]
        )
    c_center = left_position.x0 + 0.5 * (
        right_position.x1 - left_position.x0
    )
    figure.legend(
        handles=legend_handles,
        frameon=False,
        loc="center",
        bbox_to_anchor=(c_center, c_bottom + 0.43 * c_height_fraction),
        bbox_transform=figure.transFigure,
        fontsize=5.8,
        handletextpad=0.20,
        columnspacing=0.42,
        ncol=3,
    )
    figure.text(
        c_center,
        max(0.035, c_bottom - 0.14),
        "equal-library expression effect\n(stage 52 − 58)",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=TEXT,
        linespacing=1.25,
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix, options in (
        ("png", {"dpi": 360}),
        ("pdf", {}),
        ("svg", {}),
    ):
        path = OUTPUT / f"{STEM}.{suffix}"
        figure.savefig(
            path,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.06,
            **options,
        )
        print(path)
    plt.close(figure)


if __name__ == "__main__":
    main()
