#!/usr/bin/env python3
"""Render Figures 2–4 and Supplementary Figures 1–2 from generated results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Polygon, Rectangle
import numpy as np
import pandas as pd
import seaborn as sns


PACKAGE = Path(__file__).resolve().parents[1]
FROG_RESULTS = PACKAGE / "analysis" / "core_frog" / "results"
MOUSE_RESULTS = PACKAGE / "analysis" / "mouse_digit" / "results"
ROOT = MOUSE_RESULTS
AMPH_RESULTS = FROG_RESULTS
MAIN_FIGURES = PACKAGE / "figures" / "main"
SUPP_FIGURES = PACKAGE / "figures" / "supplementary"
FIGURE2_SOURCE = FROG_RESULTS
FIGURE3_SOURCE = FROG_RESULTS
FIGURE4_SOURCE = FROG_RESULTS
SUPPLEMENTARY1_SOURCE = MOUSE_RESULTS
SUPPLEMENTARY2_SOURCE = MOUSE_RESULTS
MAIN_FIGURES.mkdir(parents=True, exist_ok=True)
SUPP_FIGURES.mkdir(parents=True, exist_ok=True)

ARIMO_FONTS = sorted(
    path
    for path in font_manager.findSystemFonts()
    if Path(path).name.startswith("Arimo-")
)
for font_path in ARIMO_FONTS:
    font_manager.fontManager.addfont(font_path)

INK = "#173042"
TEXT = "#304550"
MUTED = "#718089"
LINE = "#D6E0E4"
GRID = "#E8EEF0"
PALE = "#F5F8F9"
BLUE = "#357DA3"
BLUE_PALE = "#EAF3F7"
TEAL = "#158D85"
TEAL_PALE = "#E7F4F2"
GOLD = "#D3A038"
CORAL = "#CE675E"
CORAL_PALE = "#F8ECEA"
VIOLET = "#7567A7"
VIOLET_PALE = "#F0EDF7"
GREY = "#AAB7BE"
LIGHT_GREY = "#D6DEE2"

DIVERGING = sns.diverging_palette(245, 18, s=70, l=55, center="light", as_cmap=True)
POSITIVE = LinearSegmentedColormap.from_list("positive", ["#FFFFFF", "#C9E7E3", TEAL])
TEAL_DENSITY = LinearSegmentedColormap.from_list("teal_density", ["#F5FAFA", "#B9DDD9", TEAL, INK])
VIOLET_DENSITY = LinearSegmentedColormap.from_list("violet_density", ["#F7F5FA", "#D3CBE4", VIOLET, INK])
MOLECULAR_DENSITY = LinearSegmentedColormap.from_list("molecular_density", ["#FFFFFF", "#DCE8ED", "#8FB2C2", "#3D6F86"])


def journal_style() -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update(
        {
            "font.family": "Arimo" if ARIMO_FONTS else "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.2,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": "#AEBBC2",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "legend.fontsize": 7.2,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.axisbelow": True,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "path",
            "savefig.dpi": 340,
        }
    )


def panel_title(ax, letter: str, title: str) -> None:
    ax.set_title(
        f"{letter}  {title}",
        loc="left",
        color=INK,
        pad=6,
        fontsize=9.5,
        weight="bold",
    )


def clean_axis(ax, *, xgrid=False, ygrid=False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AEBBC2")
    ax.spines["bottom"].set_color("#AEBBC2")
    ax.grid(False)
    ax.tick_params(width=0.8, color="#AEBBC2")
    if xgrid:
        ax.grid(axis="x", color=GRID, lw=0.75, zorder=0)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.75, zorder=0)


def umap_axis(ax, xy: np.ndarray, *, limits=None) -> tuple[tuple[float, float], tuple[float, float]]:
    if limits is None:
        xpad = 0.04 * max(np.ptp(xy[:, 0]), 1e-6)
        ypad = 0.04 * max(np.ptp(xy[:, 1]), 1e-6)
        limits = ((float(xy[:, 0].min() - xpad), float(xy[:, 0].max() + xpad)), (float(xy[:, 1].min() - ypad), float(xy[:, 1].max() + ypad)))
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP 1", labelpad=5)
    ax.set_ylabel("UMAP 2", labelpad=5)
    # A quiet L-shaped frame preserves orientation without implying that UMAP
    # coordinates have a meaningful numerical scale.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(LINE)
    ax.spines["bottom"].set_color(LINE)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    return limits


def save(fig: plt.Figure, name: str) -> None:
    destination = SUPP_FIGURES if name.startswith("supplementary_") else MAIN_FIGURES
    fig.savefig(destination / f"{name}.png", dpi=340, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(destination / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(destination / f"{name}.svg", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


def p_short(value: float) -> str:
    if value < 0.001:
        return f"{value:.1e}"
    return f"{value:.3f}"


def figure2_source_reader() -> None:
    scores = pd.read_csv(FIGURE2_SOURCE / "source_cell_scores.csv.gz")
    centroids = pd.read_csv(
        FIGURE2_SOURCE / "source_centroid_and_lolo_diagnostics.tsv", sep="\t"
    )
    xy = np.load(FIGURE2_SOURCE / "tail_native_uce_umap.npy")
    classes = scores["cluster"].astype(str).to_numpy()

    def natural_key(value: str) -> list[object]:
        import re

        return [
            int(piece) if piece.isdigit() else piece
            for piece in re.split(r"(\d+)", value)
        ]

    libraries = sorted(centroids["library"].unique(), key=natural_key)
    y_lookup = {library: position for position, library in enumerate(libraries)}

    fig = plt.figure(figsize=(7.1, 4.75))
    grid = fig.add_gridspec(1, 3, width_ratios=[0.84, 1.22, 1.10], wspace=0.42)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])
    limits = umap_axis(ax_a, xy)

    for label, color, size, alpha, order in (
        ("Epidermis", LIGHT_GREY, 5.2, 0.58, 1),
        ("ROCs", CORAL, 13.5, 0.86, 3),
    ):
        mask = classes == label
        ax_a.scatter(xy[mask, 0], xy[mask, 1], s=size, c=color, alpha=alpha, edgecolors="none", rasterized=True, label=label, zorder=order)
    panel_title(ax_a, "a", "Tail annotations")
    ax_a.legend(
        frameon=False,
        markerscale=1.6,
        loc="upper right",
        borderaxespad=0.15,
        fontsize=7.0,
    )

    # Panel b displays the actual source construction objects. Each horizontal
    # connector joins the two normalized group centroids from one deposited
    # library; no per-cell projection is shown.
    for library in libraries:
        subset = centroids.loc[centroids["library"].eq(library)]
        yy = y_lookup[library]
        epidermis = subset["epidermis_unit_centroid_coordinate"].to_numpy()
        roc = subset["roc_unit_centroid_coordinate"].to_numpy()
        epidermis_mean = float(epidermis.mean())
        roc_mean = float(roc.mean())
        ax_b.annotate(
            "",
            xy=(roc_mean, yy),
            xytext=(epidermis_mean, yy),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#B8C5CB",
                "lw": 1.35,
                "shrinkA": 4.0,
                "shrinkB": 5.0,
                "mutation_scale": 8.5,
            },
            zorder=1,
        )
        ax_b.hlines(
            yy,
            float(epidermis.min()),
            float(epidermis.max()),
            color=GREY,
            lw=1.2,
            zorder=2,
        )
        ax_b.hlines(
            yy,
            float(roc.min()),
            float(roc.max()),
            color=CORAL,
            lw=1.2,
            zorder=2,
        )
        ax_b.scatter(
            epidermis_mean,
            yy,
            s=31,
            marker="s",
            facecolor=LIGHT_GREY,
            edgecolor=GREY,
            linewidth=0.8,
            zorder=3,
        )
        ax_b.scatter(
            roc_mean,
            yy,
            s=35,
            marker="o",
            facecolor=CORAL,
            edgecolor="white",
            linewidth=0.6,
            zorder=4,
        )
    ax_b.axvline(0, color=LINE, linewidth=0.9, zorder=0)
    ax_b.set_xlim(-0.25, 0.23)
    ax_b.set_yticks(np.arange(len(libraries)), labels=libraries, fontsize=7.3)
    ax_b.set_ylim(len(libraries) - 0.5, -1.35)
    ax_b.set_xlabel("Centroid coordinate on tail ruler")
    panel_title(ax_b, "b", "Library centroid contrasts")
    ax_b.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="s",
                color="none",
                markerfacecolor=LIGHT_GREY,
                markeredgecolor=GREY,
                markersize=5.8,
                label="Epidermis centroid",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=CORAL,
                markeredgecolor=CORAL,
                markersize=5.8,
                label="ROC centroid",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 0.995),
        ncol=2,
        fontsize=6.8,
        handletextpad=0.35,
        columnspacing=0.9,
        borderaxespad=0,
    )
    clean_axis(ax_b, xgrid=True)

    # Panel c reports both prespecified seeds. Filled markers meet the
    # prespecified per-class size threshold; open markers remain descriptive.
    ax_c.axvspan(0.70, 1.015, color=TEAL_PALE, alpha=0.60, zorder=0)
    ax_c.axvline(
        0.70, color=INK, linestyle=(0, (3, 2)), linewidth=1.15, zorder=2
    )
    seed_style = {
        42: {"marker": "o", "color": BLUE, "offset": -0.10},
        43: {"marker": "D", "color": GOLD, "offset": 0.10},
    }
    for library in libraries:
        subset = centroids.loc[centroids["library"].eq(library)].sort_values(
            "seed"
        )
        yy = y_lookup[library]
        ax_c.plot(
            subset["loo_roc_auroc"],
            [
                yy + seed_style[int(seed)]["offset"]
                for seed in subset["seed"]
            ],
            color=LINE,
            lw=0.9,
            zorder=1,
        )
        for row in subset.itertuples(index=False):
            style = seed_style[int(row.seed)]
            ax_c.scatter(
                row.loo_roc_auroc,
                yy + style["offset"],
                s=34,
                marker=style["marker"],
                facecolor=style["color"] if row.loo_auroc_eligible else "white",
                edgecolor=style["color"] if row.loo_auroc_eligible else GREY,
                linewidth=1.0,
                zorder=3,
            )
    ax_c.set_xlim(0.50, 1.015)
    ax_c.set_xticks(np.arange(0.5, 1.01, 0.1))
    ax_c.set_yticks(np.arange(len(libraries)))
    ax_c.tick_params(axis="y", labelleft=False)
    ax_c.set_ylim(len(libraries) - 0.5, -1.35)
    ax_c.set_xlabel("Held-out ROC–epidermis AUROC")
    panel_title(ax_c, "c", "Whole-library holdout")
    ax_c.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=BLUE,
                markeredgecolor=BLUE,
                markersize=5.7,
                label="Seed 42",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="none",
                markerfacecolor=GOLD,
                markeredgecolor=GOLD,
                markersize=5.2,
                label="Seed 43",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="white",
                markeredgecolor=GREY,
                markersize=5.7,
                label="Open: <5/group",
            ),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 0.995),
        ncol=1,
        fontsize=6.7,
        handletextpad=0.3,
        columnspacing=0.75,
        borderaxespad=0,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.94,
    )
    clean_axis(ax_c, xgrid=True)
    fig.subplots_adjust(left=0.075, right=0.992, bottom=0.13, top=0.92)
    save(fig, "figure2_source_reader")


def figure3_limb_validation() -> None:
    scores = pd.read_csv(AMPH_RESULTS / "limb_cell_scores.csv.gz")
    results = json.loads((FIGURE4_SOURCE / "representation_results.json").read_text())
    xy = np.load(AMPH_RESULTS / "limb_native_uce_umap.npy")
    is_aer = scores.cluster.astype(str).eq("AER").to_numpy()
    result42 = results["native_full_gene_UCE_seed42"]
    result43 = results["native_full_gene_UCE_seed43"]
    identity42 = pd.DataFrame(result42["identity_transfer"]["libraries"])[["sample", "difference"]]
    identity43 = pd.DataFrame(result43["identity_transfer"]["libraries"])[["sample", "difference"]]
    identity = identity42.merge(identity43, on="sample", suffixes=("_42", "_43"))
    identity["difference"] = identity[["difference_42", "difference_43"]].mean(axis=1)
    aer_sensitivity = json.loads(
        (FIGURE3_SOURCE / "limb_aer_abundance_sensitivity.json").read_text()
    )

    fig = plt.figure(figsize=(7.1, 4.55))
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[0.82, 1.22, 1.08],
        wspace=0.48,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])
    umap_axis(ax_a, xy)

    ax_a.scatter(xy[~is_aer, 0], xy[~is_aer, 1], s=3.4, c=LIGHT_GREY, alpha=0.48, edgecolors="none", rasterized=True, label="Other Tp63+ epidermis")
    ax_a.scatter(xy[is_aer, 0], xy[is_aer, 1], s=6.2, c=CORAL, alpha=0.78, edgecolors="none", rasterized=True, label="Annotated AER")
    panel_title(ax_a, "a", "Limb annotations")
    ax_a.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=CORAL,
                markeredgecolor="none",
                markersize=5.3,
                label="Annotated AER",
            )
        ],
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.90,
        loc="lower left",
        borderaxespad=0.25,
        fontsize=6.8,
    )

    order = identity.sort_values("difference").reset_index(drop=True)
    y = np.arange(len(order))
    dot_colors = [TEAL if value > 0 else CORAL for value in order.difference]
    ax_b.axvline(0, color="#9CAAB2", lw=1.0, zorder=1)
    ax_b.hlines(y, 0, order.difference, color=dot_colors, alpha=0.34, lw=1.5, zorder=2)
    ax_b.scatter(order.difference, y, c=dot_colors, s=45, edgecolor="white", lw=0.7, zorder=3)
    ax_b.set_yticks(y, order["sample"].astype(str).str.replace("SLX-", "", regex=False), fontsize=7.1)
    ax_b.tick_params(axis="y", pad=1)
    ax_b.set_xlabel("AER − other library contrast")
    ax_b.set_ylim(-0.8, len(order) + 1.3)
    panel_title(ax_b, "b", "Organizer identity by library")
    positive42 = int((identity["difference_42"] > 0).sum())
    positive43 = int((identity["difference_43"] > 0).sum())
    ax_b.text(
        0.98,
        0.97,
        f"positive: {positive42}/{len(order)} | {positive43}/{len(order)}\n"
        f"exact P = {p_short(result42['identity_transfer']['exact_one_sided_p'])} | "
        f"{p_short(result43['identity_transfer']['exact_one_sided_p'])}\n"
        "seeds 42 | 43",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=7.1,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=LINE, linewidth=0.7),
    )
    clean_axis(ax_b, xgrid=True)

    non_aer = aer_sensitivity["non_aer_stage52_minus_stage58"]
    contrast_rows = [
        (
            "All · seed 42",
            result42["competence_ordering"]["stage52_minus_stage58"],
            result42["competence_ordering"]["exact_one_sided_p"],
            TEAL,
        ),
        (
            "All · seed 43",
            result43["competence_ordering"]["stage52_minus_stage58"],
            result43["competence_ordering"]["exact_one_sided_p"],
            TEAL,
        ),
        (
            "AER-free · seed 42",
            non_aer["native_full_gene_UCE_seed42"]["effect"],
            non_aer["native_full_gene_UCE_seed42"]["exact_stage_label_p"],
            VIOLET,
        ),
        (
            "AER-free · seed 43",
            non_aer["native_full_gene_UCE_seed43"]["effect"],
            non_aer["native_full_gene_UCE_seed43"]["exact_stage_label_p"],
            VIOLET,
        ),
    ]
    contrast_y = np.array([3.0, 2.2, 1.0, 0.2])
    ax_c.axvline(0, color="#9CAAB2", lw=1.0, zorder=1)
    for yy, (label, effect, probability, color) in zip(contrast_y, contrast_rows):
        ax_c.hlines(yy, 0, effect, color=color, alpha=0.30, lw=3.2, zorder=2)
        ax_c.scatter(
            effect,
            yy,
            s=70,
            color=color,
            edgecolor="white",
            lw=0.8,
            zorder=3,
        )
        ax_c.text(
            effect + 0.002,
            yy,
            f"Δ={effect:.4f}  P={p_short(probability)}",
            ha="left",
            va="center",
            fontsize=7.0,
            color=INK,
        )
    ax_c.set_yticks(contrast_y, [row[0] for row in contrast_rows])
    ax_c.set_xlim(-0.003, 0.084)
    ax_c.set_ylim(-0.45, 3.45)
    ax_c.set_xlabel("Stage 52 − 58 group contrast")
    panel_title(ax_c, "c", "Developmental-stage contrast at 5 dpa")
    clean_axis(ax_c, xgrid=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.13, top=0.92)
    save(fig, "figure3_limb_validation")


def figure4_representation() -> None:
    rep = json.loads((FIGURE4_SOURCE / "representation_results.json").read_text())
    methods = [
        ("Native UCE · 42", "native_full_gene_UCE_seed42", TEAL),
        ("Native UCE · 43", "native_full_gene_UCE_seed43", TEAL),
        ("Collapsed UCE · 42", "tropicalis_symbol_collapsed_UCE_seed42", VIOLET),
        ("Collapsed UCE · 43", "tropicalis_symbol_collapsed_UCE_seed43", VIOLET),
        ("Tail-trained SVD", "strict_shared_symbol_source_only_SVD", GREY),
        ("Shared expression", "direct_shared_symbol_expression", GREY),
        ("Joint Harmony", "target_aware_Harmony_context", GREY),
    ]
    effects = np.array([rep[key]["competence_ordering"]["standardized_effect_52_vs_58"] for _, key, _ in methods])
    probs = np.array([rep[key]["competence_ordering"]["exact_one_sided_p"] for _, key, _ in methods])
    identity = np.array([rep[key]["identity_transfer"]["standardized_effect"] for _, key, _ in methods])

    fig = plt.figure(figsize=(7.1, 7.15))
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.18, 0.92, 0.90],
        wspace=0.42,
        hspace=0.58,
    )
    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])
    ax_d = fig.add_subplot(grid[2, :])

    y = np.arange(len(methods))[::-1]
    ax_a.axhspan(4.5, 6.5, color=TEAL_PALE, alpha=0.55, zorder=0)
    ax_a.axhspan(2.5, 4.5, color=VIOLET_PALE, alpha=0.55, zorder=0)
    ax_a.axhspan(-0.5, 2.5, color=PALE, alpha=0.70, zorder=0)
    ax_a.axvline(0, color="#9DAAB2", lw=1.0, zorder=1)
    ax_a.barh(y, effects, color=[color for _, _, color in methods], height=0.64, edgecolor="none", zorder=2)
    ax_a.set_yticks(y, [name for name, _, _ in methods])
    ax_a.set_xlabel("Stage 52 − 58 standardized effect")
    panel_title(ax_a, "a", "Transferred competence contrast")
    left = min(-5.1, effects.min() - 1.15)
    right = max(7.4, effects.max() + 1.0)
    ax_a.set_xlim(left, right)
    for yy, value, prob in zip(y, effects, probs):
        if value <= -1.5:
            text_x = value + 0.18
            align = "left"
            text_color = "white"
        else:
            text_x = value + (0.16 if value >= 0 else -0.16)
            align = "left" if value >= 0 else "right"
            text_color = TEXT
        ax_a.text(
            text_x,
            yy,
            f"{value:.2f}  (P={p_short(prob)})",
            va="center",
            ha=align,
            fontsize=7.1,
            color=text_color,
        )
    clean_axis(ax_a, xgrid=True)

    holdout_keys = {
        ("Collapsed", 42): "tropicalis_symbol_collapsed_UCE_seed42",
        ("Collapsed", 43): "tropicalis_symbol_collapsed_UCE_seed43",
        ("Native", 42): "native_full_gene_UCE_seed42",
        ("Native", 43): "native_full_gene_UCE_seed43",
    }
    eligible = [
        library
        for library, keep in rep["native_full_gene_UCE_seed42"]["source"][
            "LOO_AUROC_eligibility"
        ].items()
        if keep
    ]
    seed_style = {
        42: (BLUE, "Seed 42"),
        43: (GOLD, "Seed 43"),
    }
    group_x = {"Collapsed": 0.0, "Native": 1.0}
    seed_offset = {42: -0.035, 43: 0.035}
    for seed, (color, _) in seed_style.items():
        collapsed = rep[holdout_keys[("Collapsed", seed)]]["source"][
            "LOO_ROC_AUROCs"
        ]
        native = rep[holdout_keys[("Native", seed)]]["source"][
            "LOO_ROC_AUROCs"
        ]
        x0 = group_x["Collapsed"] + seed_offset[seed]
        x1 = group_x["Native"] + seed_offset[seed]
        for library in eligible:
            ax_b.plot(
                [x0, x1],
                [collapsed[library], native[library]],
                color=color,
                lw=0.62,
                alpha=0.25,
                zorder=1,
            )
        for representation, values in (
            ("Collapsed", collapsed),
            ("Native", native),
        ):
            x = group_x[representation] + seed_offset[seed]
            y_values = np.array([values[library] for library in eligible])
            ax_b.scatter(
                np.full(y_values.size, x),
                y_values,
                s=18,
                color=color,
                edgecolor="white",
                linewidth=0.35,
                alpha=0.82,
                zorder=3,
            )
            ax_b.plot(
                [x - 0.085, x + 0.085],
                [y_values.mean(), y_values.mean()],
                color=color,
                lw=2.6,
                solid_capstyle="round",
                zorder=4,
            )
    ax_b.axhline(
        0.50,
        color="#9BA9B1",
        lw=0.9,
        linestyle=(0, (3, 2)),
        zorder=0,
    )
    ax_b.set_xticks([0, 1], ["Symbol-collapsed\nUCE", "Species-native\nUCE"])
    ax_b.set_xlim(-0.24, 1.24)
    ax_b.set_ylim(0.45, 1.025)
    ax_b.set_yticks([0.5, 0.7, 0.9, 1.0])
    ax_b.set_ylabel("Held-out AUROC")
    panel_title(ax_b, "b", "Tail-library holdout")
    ax_b.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.4,
                markersize=5.2,
                label=label,
            )
            for color, label in seed_style.values()
        ],
        loc="lower right",
        fontsize=6.9,
        handletextpad=0.35,
        borderaxespad=0.25,
    )
    clean_axis(ax_b, ygrid=True)

    seed_geometry = json.loads(
        (FIGURE4_SOURCE / "reader_seed_cosines.json").read_text()
    )
    query_labels = ["Tail organizer ruler", "Limb competence ruler"]
    query_values = np.array(
        [
            seed_geometry["tail_organizer_query_direction_cosine_seed42_vs_seed43"],
            seed_geometry["limb_competence_query_direction_cosine_seed42_vs_seed43"],
        ]
    )
    query_y = np.array([1, 0])
    query_colors = [CORAL, TEAL]
    for yy, value, color in zip(query_y, query_values, query_colors):
        ax_c.hlines(yy, 0, value, color=color, lw=4.2, alpha=0.24, zorder=1)
        ax_c.scatter(
            value,
            yy,
            s=88,
            color=color,
            edgecolor="white",
            lw=0.9,
            zorder=3,
        )
        ax_c.text(
            value - 0.035,
            yy,
            f"{value:.4f}",
            va="center",
            ha="right",
            fontsize=7.4,
            color=INK,
            weight="bold",
        )
    ax_c.axvline(
        0.80,
        color="#9BA9B1",
        lw=1.0,
        linestyle=(0, (3, 2)),
        zorder=0,
    )
    ax_c.text(
        0.785,
        1.30,
        "prespecified\nminimum 0.80",
        va="top",
        ha="right",
        fontsize=6.8,
        color=MUTED,
    )
    ax_c.set_xlim(0, 1.03)
    ax_c.set_ylim(-0.55, 1.55)
    ax_c.set_yticks(query_y, query_labels)
    ax_c.set_xticks([0, 0.5, 0.8, 1.0])
    ax_c.set_xlabel("Seed 42–43 ruler-direction cosine")
    ax_c.set_ylabel("")
    panel_title(ax_c, "c", "Ruler robustness")
    clean_axis(ax_c, xgrid=True)

    frame = pd.DataFrame(
        np.vstack([identity, effects]),
        index=["AER identity", "Developmental competence"],
        columns=[name for name, _, _ in methods],
    )
    frame.columns = [
        "Native\n42",
        "Native\n43",
        "Collapsed\n42",
        "Collapsed\n43",
        "Tail SVD",
        "Shared\nexpression",
        "Harmony",
    ]
    vmax = max(abs(frame.to_numpy().min()), abs(frame.to_numpy().max()))
    sns.heatmap(
        frame,
        cmap=DIVERGING,
        center=0,
        vmin=-vmax,
        vmax=vmax,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 7.2},
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Standardized effect", "shrink": 0.78, "pad": 0.025},
        ax=ax_d,
    )
    for label, value in zip(ax_d.texts, frame.to_numpy().ravel()):
        label.set_color("white" if abs(value) > 0.56 * vmax else INK)
        if abs(value) > 0.56 * vmax:
            label.set_weight("bold")
    panel_title(ax_d, "d", "Identity and competence effects")
    ax_d.set_xlabel("")
    ax_d.set_ylabel("")
    ax_d.tick_params(axis="x", rotation=0, labelsize=6.9)
    ax_d.tick_params(axis="y", rotation=0, labelsize=7.3)
    fig.subplots_adjust(left=0.19, right=0.975, bottom=0.075, top=0.95)
    save(fig, "figure4_representation")


def digit_schematic(ax) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    for y, color, site, outcome, cut_x in (
        (4.15, TEAL, "P3 distal", "regeneration", 7.6),
        (1.65, CORAL, "P2 proximal", "fibrosis", 4.8),
    ):
        points = np.array(
            [
                [0.85, y - 0.50],
                [2.25, y - 0.62],
                [4.10, y - 0.40],
                [8.65, y - 0.08],
                [9.25, y + 0.28],
                [8.62, y + 0.58],
                [4.15, y + 0.34],
                [2.25, y + 0.52],
            ]
        )
        ax.add_patch(Polygon(points, closed=True, facecolor="#F1F5F6", edgecolor="#94A8B3", lw=1.45, joinstyle="round"))
        # A quiet phalanx chain makes the schematic anatomical without turning
        # it into a decorative illustration.
        for x0, x1 in ((1.35, 3.10), (3.42, 5.15), (5.48, 7.18), (7.48, 8.56)):
            ax.plot([x0, x1], [y, y], color="#C7B17C", lw=7.0, solid_capstyle="round", zorder=2)
            ax.plot([x0, x1], [y, y], color="#EFE2BD", lw=4.1, solid_capstyle="round", zorder=3)
        ax.plot([cut_x, cut_x], [y - 0.72, y + 0.72], color=color, lw=2.7, zorder=4)
        ax.text(cut_x + 0.18, y + 0.88, site, color=color, fontsize=10.5, weight="bold", ha="left", va="center")
        rounded = FancyBboxPatch((0.85, y - 1.22), 2.20, 0.42, boxstyle="round,pad=0.02,rounding_size=0.10", facecolor=TEAL_PALE if color == TEAL else CORAL_PALE, edgecolor="none")
        ax.add_patch(rounded)
        ax.text(1.95, y - 1.01, outcome, color=color, fontsize=10.2, weight="bold", ha="center", va="center")


def supplementary_figure1() -> None:
    primary = json.loads((ROOT / "primary_results.json").read_text())
    first = pd.read_csv(SUPPLEMENTARY1_SOURCE / "mouse_digit_cell_scores.csv.gz")
    second = pd.read_csv(
        SUPPLEMENTARY1_SOURCE / "mouse_digit_confirmation_cell_scores.csv.gz"
    )
    panels = [
        (first, TEAL_DENSITY, "a", "Primary dataset series", float(primary["cell_score_seed_spearman_descriptive"]["limb_competence"])),
        (second, VIOLET_DENSITY, "b", "Second dataset series", float(second[["limb_competence_seed42", "limb_competence_seed43"]].corr(method="spearman").iloc[0, 1])),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.55), gridspec_kw={"wspace": 0.34})
    for ax, (frame, density_cmap, letter, title, rho) in zip(axes, panels):
        x = frame.limb_competence_seed42.to_numpy()
        y = frame.limb_competence_seed43.to_numpy()
        lo = min(x.min(), y.min())
        hi = max(x.max(), y.max())
        pad = 0.04 * max(hi - lo, 1e-6)
        limits = (lo - pad, hi + pad)
        ax.hexbin(
            x,
            y,
            gridsize=74,
            extent=(limits[0], limits[1], limits[0], limits[1]),
            mincnt=1,
            bins="log",
            cmap=density_cmap,
            linewidths=0,
            rasterized=True,
        )
        ax.plot(limits, limits, color="#9CAAB2", lw=1.0, linestyle=(0, (3, 2)))
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Seed 42 coordinate")
        ax.set_ylabel("Seed 43 coordinate")
        panel_title(ax, letter, title)
        ax.text(
            0.04,
            0.96,
            f"Spearman ρ = {rho:.3f}\nn = {len(frame):,} cells",
            transform=ax.transAxes,
            va="top",
            color=INK,
            fontsize=7.4,
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.23", facecolor="white", edgecolor=LINE, linewidth=0.7),
        )
        clean_axis(ax)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.15, top=0.90)
    save(fig, "supplementary_figure1_seed_robustness")


def supplementary_figure2() -> None:
    table = pd.read_csv(SUPPLEMENTARY2_SOURCE / "cross_species_gene_effects.csv.gz")
    frog = "rank_frog_stage52_vs58_epidermis"
    primary = "rank_mouse_primary_P3_vsP2_immune"
    confirmation = "rank_mouse_confirmation_P3_vsP2_immune"
    focal = ["APOE", "LUM", "PSAP", "CST3", "CTSB", "LPL"]
    mouse_repair = ["C1QA", "C1QB", "TREM2", "MRC1"]
    acute = ["IL1B", "PTGS2"]
    highlighted = focal + acute
    heatmap_genes = focal + mouse_repair + acute
    colors = {gene: TEAL for gene in focal} | {gene: CORAL for gene in acute}
    label_layout = {
        0: {
            "APOE": ((-8, -14), "right"),
            "LPL": ((-6, -34), "right"),
            "IL1B": ((5, 8), "left"),
            "PTGS2": ((5, 8), "left"),
        },
        1: {
            "APOE": ((-8, -14), "right"),
            "LPL": ((6, -14), "left"),
            "IL1B": ((5, 5), "left"),
            "PTGS2": ((5, 5), "left"),
        },
    }

    # Panels a and b encode percentile against percentile; square plotting
    # areas make equal horizontal and vertical rank changes visually equal.
    fig = plt.figure(figsize=(7.1, 3.65))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.94], wspace=0.48)
    comparisons = [
        (primary, "mouse_primary_P3_vsP2_immune", "a", "Primary mouse series"),
        (confirmation, "mouse_confirmation_P3_vsP2_immune", "b", "Second mouse series"),
    ]
    for index, (mouse_rank, mouse_effect, letter, title) in enumerate(comparisons):
        ax = fig.add_subplot(grid[0, index])
        rho = table[[frog, mouse_rank]].corr(method="spearman").iloc[0, 1]
        frog_zero = table.loc[table.frog_stage52_vs58_epidermis <= 0, frog].max()
        mouse_zero = table.loc[table[mouse_effect] <= 0, mouse_rank].max()
        ax.add_patch(Rectangle((frog_zero, mouse_zero), 1 - frog_zero, 1 - mouse_zero, facecolor=TEAL, edgecolor="none", alpha=0.065, zorder=0))
        ax.add_patch(Rectangle((0, 0), frog_zero, mouse_zero, facecolor=CORAL, edgecolor="none", alpha=0.045, zorder=0))
        ax.hexbin(
            table[frog],
            table[mouse_rank],
            gridsize=58,
            extent=(0, 1, 0, 1),
            mincnt=1,
            bins="log",
            cmap=MOLECULAR_DENSITY,
            linewidths=0,
            rasterized=True,
            zorder=1,
        )
        for gene in highlighted:
            row = table.loc[table.gene.eq(gene)].iloc[0]
            ax.scatter(row[frog], row[mouse_rank], s=42, color=colors[gene], edgecolor="white", lw=0.7, zorder=4)
            if gene in label_layout[index]:
                offset, horizontal_alignment = label_layout[index][gene]
                ax.annotate(
                    gene,
                    (row[frog], row[mouse_rank]),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=6.7,
                    color=INK,
                    weight="bold",
                    ha=horizontal_alignment,
                    va="center",
                    annotation_clip=False,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.90),
                    arrowprops=dict(arrowstyle="-", color="#7E8F98", lw=0.65, shrinkA=1.5, shrinkB=3.0),
                    zorder=6,
                )
        ax.axvline(frog_zero, color="#B4C0C6", lw=0.8, linestyle=(0, (3, 2)))
        ax.axhline(mouse_zero, color="#B4C0C6", lw=0.8, linestyle=(0, (3, 2)))
        ax.set_xlim(0, 1.06)
        ax.set_ylim(-0.02, 1.10)
        ax.set_box_aspect(1)
        ax.set_anchor("N")
        ax.axhspan(1.0, 1.10, color=PALE, alpha=0.90, zorder=0)
        ax.set_xlabel("Frog 52 − 58 percentile")
        ax.set_ylabel("Mouse P3 − P2 percentile")
        panel_title(ax, letter, title)
        ax.text(
            0.04,
            1.055,
            f"Genome-wide Spearman ρ = {rho:.3f}",
            transform=ax.transData,
            va="center",
            fontsize=6.9,
            color=INK,
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=LINE, linewidth=0.6),
        )
        clean_axis(ax)

    ax = fig.add_subplot(grid[0, 2])
    rank_frame = table.set_index("gene").loc[heatmap_genes, [frog, primary, confirmation]]
    rank_frame = 2 * (rank_frame - 0.5)
    rank_frame.columns = ["Frog", "Primary", "Second"]
    sns.heatmap(
        rank_frame,
        cmap=DIVERGING,
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 6.8},
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Centered percentile", "shrink": 0.79, "pad": 0.025},
        ax=ax,
    )
    for label, value in zip(ax.texts, rank_frame.to_numpy().ravel()):
        label.set_color("white" if abs(value) > 0.62 else INK)
        if abs(value) > 0.62:
            label.set_weight("bold")
    ax.axhline(len(focal), color=INK, lw=1.7)
    ax.axhline(len(focal) + len(mouse_repair), color=INK, lw=1.7)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=0, labelsize=6.8)
    ax.tick_params(axis="y", rotation=0, labelsize=7.0)
    categories = [
        (0, len(focal), TEAL, "Focal shared-symbol"),
        (len(focal), len(focal) + len(mouse_repair), VIOLET, "Mouse-enriched"),
        (len(focal) + len(mouse_repair), len(heatmap_genes), CORAL, "Acute inflammatory"),
    ]
    total_rows = len(heatmap_genes)
    for start, end, color, _ in categories:
        y_bottom = 1.0 - end / total_rows
        height = (end - start) / total_rows
        ax.add_patch(
            Rectangle(
                (-0.055, y_bottom),
                0.018,
                height,
                transform=ax.transAxes,
                facecolor=color,
                edgecolor="none",
                clip_on=False,
            )
        )
    ax.legend(
        handles=[Patch(facecolor=color, edgecolor="none", label=label) for _, _, color, label in categories],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.16),
        ncol=1,
        fontsize=6.7,
        handlelength=0.9,
        borderaxespad=0,
    )
    panel_title(ax, "c", "Focal associations (post hoc)")
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.24, top=0.88)
    save(fig, "supplementary_figure2_molecular_bridge")


def main() -> None:
    journal_style()
    figure2_source_reader()
    figure3_limb_validation()
    figure4_representation()
    supplementary_figure1()
    supplementary_figure2()
    print("Wrote Figures 2–4 and Supplementary Figures 1–2 to figures/")


if __name__ == "__main__":
    main()
