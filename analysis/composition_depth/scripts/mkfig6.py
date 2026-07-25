#!/usr/bin/env python3
"""Render the composition- and depth-controlled mouse analysis for Figure 6.

The plot uses the deposited seed-specific mouse scores rather than a
reconstructed reader. Macrophage-like cells are defined by prespecified marker
modules, depth adjustment is performed within cohort and cell class, and all
displayed outcome comparisons use deposited-library medians.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PACKAGE = Path(__file__).resolve().parents[3]
AMPHIBIAN = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
MOUSE = Path(
    os.environ.get(
        "MOUSE_DIGIT_EXTENSION_ROOT",
        PACKAGE / "analysis" / "mouse_digit",
    )
)
FIGURE_OUT = PACKAGE / "figures" / "main" / "figure6_composition_controlled"
STATS_OUT = PACKAGE / "analysis" / "composition_depth" / "results" / "figure6_composition_controlled_stats.json"

FONT_DIR = Path("/usr/share/fonts/truetype/croscore")
for font_path in sorted(FONT_DIR.glob("Arimo-*.ttf")):
    font_manager.fontManager.addfont(str(font_path))

INK = "#173042"
TEXT = "#304550"
MUTED = "#718089"
LINE = "#D6E0E4"
GRID = "#E8EEF0"
BLUE = "#357DA3"
TEAL = "#158D85"
TEAL_PALE = "#E7F4F2"
PALE = "#F5F8F9"
VIOLET_PALE = "#F2EFF8"
GOLD = "#D3A038"
CORAL = "#CE675E"

MACROPHAGE_MARKERS = ["C1qa", "C1qb", "Adgre1", "Mrc1", "Csf1r", "Cd68"]
NEUTROPHIL_MARKERS = ["S100a8", "S100a9", "Retnlg", "Ly6g", "Mmp9"]
SCORE_COLUMNS = ["limb_competence_seed42", "limb_competence_seed43"]


def journal_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arimo",
            "font.size": 10.2,
            "axes.titlesize": 12.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.6,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": "#AEBBC2",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "legend.fontsize": 8.4,
            "legend.frameon": False,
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


def clean_axis(ax, *, ygrid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AEBBC2")
    ax.spines["bottom"].set_color("#AEBBC2")
    ax.grid(False)
    ax.tick_params(width=0.8, color="#AEBBC2")
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.75, zorder=0)


def module_score(adata: ad.AnnData, markers: list[str]) -> np.ndarray:
    present = [gene for gene in markers if gene in adata.var_names]
    if len(present) < 3:
        raise RuntimeError(f"Too few marker genes found: {present}")
    values = adata[:, present].X
    values = values.toarray() if hasattr(values, "toarray") else np.asarray(values)
    depth = np.asarray(adata.X.sum(axis=1)).ravel()
    normalized = np.log1p(values / np.maximum(depth[:, None], 1.0) * 10_000.0)
    standardized = (normalized - normalized.mean(axis=0)) / (normalized.std(axis=0) + 1e-9)
    return standardized.mean(axis=1)


def load_cohort(label: str, stem: str) -> pd.DataFrame:
    adata = ad.read_h5ad(MOUSE / f"data/processed/mouse_digit{stem}_uce_input.h5ad")
    metadata = pd.read_parquet(MOUSE / f"data/processed/mouse_digit{stem}_metadata.parquet")
    scores = pd.read_csv(MOUSE / f"results/mouse_digit{stem}_cell_scores.csv.gz").set_index("cell_id")
    if not metadata.index.equals(scores.index) or list(adata.obs_names) != list(metadata.index):
        raise RuntimeError(f"Cell order mismatch in {label} cohort")

    frame = metadata.copy()
    frame[SCORE_COLUMNS] = scores[SCORE_COLUMNS]
    frame["competence_ensemble"] = frame[SCORE_COLUMNS].mean(axis=1)
    frame["position"] = np.where(frame["amputation_level"].eq("P3"), "P3", "P2")
    frame["macrophage_module"] = module_score(adata, MACROPHAGE_MARKERS)
    frame["neutrophil_module"] = module_score(adata, NEUTROPHIL_MARKERS)
    frame["macrophage_like"] = frame["broad_lineage"].eq("immune") & frame["macrophage_module"].gt(frame["neutrophil_module"])
    return frame


def adjusted_library_table(frame: pd.DataFrame, score_column: str) -> pd.DataFrame:
    macrophages = frame.loc[frame["macrophage_like"]].copy()
    design = np.column_stack(
        [
            np.ones(len(macrophages)),
            np.log1p(macrophages["total_counts"].to_numpy()),
            np.log1p(macrophages["n_genes_by_counts"].to_numpy()),
        ]
    )
    coefficients = np.linalg.lstsq(design, macrophages[score_column].to_numpy(), rcond=None)[0]
    macrophages["depth_adjusted"] = macrophages[score_column].to_numpy() - design @ coefficients
    return (
        macrophages.groupby("library", observed=True)
        .agg(
            position=("position", "first"),
            cells=(score_column, "size"),
            raw_median=(score_column, "median"),
            adjusted_median=("depth_adjusted", "median"),
        )
        .sort_values(["position", "adjusted_median"])
    )


def cohort_statistics(label: str, frame: pd.DataFrame) -> dict:
    immune = frame.loc[frame["broad_lineage"].eq("immune")]
    composition = immune.groupby("position", observed=True)["macrophage_like"].mean()
    composition_by_library = (
        immune.groupby("library", observed=True)
        .agg(
            position=("position", "first"),
            immune_cells=("macrophage_like", "size"),
            macrophage_fraction=("macrophage_like", "mean"),
        )
        .reset_index()
    )
    rho = spearmanr(immune["competence_ensemble"], immune["total_counts"]).statistic
    tables = {
        column: adjusted_library_table(frame, column)
        for column in SCORE_COLUMNS + ["competence_ensemble"]
    }
    result = {
        "label": label,
        "immune_cells": int(len(immune)),
        "macrophage_like_cells": int(frame["macrophage_like"].sum()),
        "macrophage_fraction": {position: float(composition[position]) for position in ("P3", "P2")},
        "library_macrophage_fractions": [
            {
                "library": str(row.library),
                "position": str(row.position),
                "immune_cells": int(row.immune_cells),
                "macrophage_fraction": float(row.macrophage_fraction),
            }
            for row in composition_by_library.itertuples(index=False)
        ],
        "immune_score_depth_spearman": float(rho),
        "library_results": {},
    }
    for column, table in tables.items():
        p3 = table.loc[table["position"].eq("P3"), "adjusted_median"]
        p2 = table.loc[table["position"].eq("P2"), "adjusted_median"]
        result["library_results"][column] = {
            "all_P3_above_all_P2": bool(p3.min() > p2.max()),
            "mean_adjusted_P3_minus_P2": float(p3.mean() - p2.mean()),
            "libraries": [
                {"library": str(index), **{key: (str(value) if key == "position" else float(value)) for key, value in row.items()}}
                for index, row in table.reset_index().set_index("library").iterrows()
            ],
        }
    return result


def main() -> None:
    journal_style()
    primary = load_cohort("Primary", "")
    confirmation = load_cohort("Confirmation", "_confirmation")
    frames = {"Primary": primary, "Confirmation": confirmation}
    stats = {
        "analysis_status": "post hoc composition and depth control",
        "reader_score": "mean of deposited UCE token-sampling seeds 42 and 43",
        "primary_day_blocked_exact_p": 0.1111,
        "confirmation_status": "cross-accession descriptive consistency",
        "cohorts": {label: cohort_statistics(label, frame) for label, frame in frames.items()},
    }

    fig = plt.figure(figsize=(13.2, 4.35))
    grid = fig.add_gridspec(1, 3, width_ratios=[0.90, 1.12, 1.18], wspace=0.38)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])

    # a: marker-defined immune composition with equal-library summaries + library points
    centers = np.array([0.0, 1.0])
    width = 0.32
    for offset, label, marker in (
        (-width / 2, "Primary (GSE135985)", "o"),
        (width / 2, "Confirmation (GSE293537/267446)", "D"),
    ):
        library_comp = pd.DataFrame(stats["cohorts"][label.split()[0]]["library_macrophage_fractions"])
        mean_fractions = library_comp.groupby("position")["macrophage_fraction"].mean().reindex(["P3", "P2"]).to_numpy()
        bars = ax_a.bar(
            centers + offset,
            mean_fractions,
            width,
            color=[TEAL, CORAL],
            edgecolor=[TEAL, CORAL],
            linewidth=1.1,
            alpha=0.28,
            zorder=2,
        )
        for bar, value in zip(bars, mean_fractions):
            ax_a.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{100 * value:.0f}%", ha="center", va="bottom", fontsize=8.5, color=INK)
        for index, position in enumerate(("P3", "P2")):
            group = library_comp.loc[library_comp["position"].eq(position)]
            jitter = np.linspace(-0.045, 0.045, len(group)) if len(group) > 1 else np.array([0.0])
            ax_a.scatter(
                np.full(len(group), centers[index] + offset) + jitter,
                group["macrophage_fraction"],
                s=32,
                marker=marker,
                color=TEAL if position == "P3" else CORAL,
                edgecolor="white",
                linewidth=0.75,
                zorder=4,
            )
    ax_a.set_xticks(centers, ["P3\nregenerative", "P2\nfibrotic"])
    ax_a.set_ylim(0, 1.02)
    ax_a.set_ylabel("Macrophage-like fraction\nof immune cells")
    ax_a.set_title("a  Marker-defined immune composition", loc="left", color=INK, pad=8)
    ax_a.legend(
        handles=[
            Line2D([], [], color=MUTED, marker="o", linestyle="none", markersize=5.2, label="Primary"),
            Line2D([], [], color=MUTED, marker="D", linestyle="none", markersize=4.8, label="Confirmation"),
        ],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
        fontsize=8.1,
    )
    clean_axis(ax_a, ygrid=True)

    # b: target-side score/depth association
    for frame, label, color in ((primary, "Primary", BLUE), (confirmation, "Confirmation", GOLD)):
        immune = frame.loc[frame["broad_lineage"].eq("immune")]
        x = np.log10(immune["total_counts"].to_numpy())
        y = immune["competence_ensemble"].to_numpy()
        rho = stats["cohorts"][label]["immune_score_depth_spearman"]
        ax_b.scatter(x, y, s=5.0, color=color, alpha=0.22, edgecolors="none", rasterized=True, label=f"{label}  ρ={rho:.2f}")
        coefficients = np.polyfit(x, y, 1)
        line_x = np.linspace(x.min(), x.max(), 80)
        ax_b.plot(line_x, np.polyval(coefficients, line_x), color=color, lw=2.0)
    ax_b.set_xlabel("log10 total counts per immune cell")
    ax_b.set_ylabel("Frog competence score")
    ax_b.set_title("b  Reader score versus depth", loc="left", color=INK, pad=8)
    ax_b.legend(frameon=False, loc="upper left")
    clean_axis(ax_b)

    # c: cohort-level comparison with day and accession encoding
    cohort_centers = {"Primary": 0.0, "Confirmation": 1.85}
    cohort_tables = {
        label: adjusted_library_table(frames[label], "competence_ensemble")
        for label in cohort_centers
    }
    all_adjusted = np.concatenate([table["adjusted_median"].to_numpy() for table in cohort_tables.values()])
    value_span = max(float(np.ptp(all_adjusted)), 1e-6)
    annotation_pad = max(0.0010, 0.05 * value_span)
    ax_c.set_ylim(all_adjusted.min() - 1.4 * annotation_pad, all_adjusted.max() + 6.0 * annotation_pad)
    ax_c.axvspan(-0.48, 0.48, color=PALE, alpha=0.90, zorder=0)
    ax_c.axvspan(1.37, 2.33, color=VIOLET_PALE, alpha=0.65, zorder=0)

    for label, center in cohort_centers.items():
        table = cohort_tables[label]
        p2 = table.loc[table["position"].eq("P2"), "adjusted_median"].to_numpy()
        p3 = table.loc[table["position"].eq("P3"), "adjusted_median"].to_numpy()
        x2, x3 = center - 0.20, center + 0.20
        marker = "o" if label == "Primary" else "D"
        ax_c.scatter(np.full(len(p2), x2), p2, s=65, marker=marker, color=CORAL, edgecolor="white", lw=0.8, zorder=3)
        ax_c.scatter(np.full(len(p3), x3), p3, s=65, marker=marker, color=TEAL, edgecolor="white", lw=0.8, zorder=3)
        ax_c.plot([x2 - 0.12, x2 + 0.12], [p2.mean(), p2.mean()], color=CORAL, lw=2.6, zorder=4)
        ax_c.plot([x3 - 0.12, x3 + 0.12], [p3.mean(), p3.mean()], color=TEAL, lw=2.6, zorder=4)

        bracket_y = max(p2.max(), p3.max()) + 0.75 * annotation_pad
        bracket_h = 0.35 * annotation_pad
        ax_c.plot(
            [x2, x2, x3, x3],
            [bracket_y, bracket_y + bracket_h, bracket_y + bracket_h, bracket_y],
            color=INK,
            lw=0.9,
            zorder=4,
        )
        effect = stats["cohorts"][label]["library_results"]["competence_ensemble"]["mean_adjusted_P3_minus_P2"]
        ax_c.text(
            center,
            bracket_y + 0.55 * annotation_pad,
            f"Δ = {effect:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.1,
            color=INK,
            weight="bold",
        )

    ax_c.axhline(0, color="#9CAAB2", lw=0.9, zorder=1)
    ax_c.set_xticks(list(cohort_centers.values()), ["Primary\n(d10, d14 | GSE135985)", "Confirmation\n(d12, d17, d28 | cross-accession)"])
    ax_c.set_ylabel("Depth-adjusted reader score")
    ax_c.set_title("c  Depth-adjusted macrophage ordering", loc="left", color=INK, pad=8)
    ax_c.text(
        0.50,
        0.97,
        "Primary day-blocked exact P = 0.111\nConfirmation accession-confounded (descriptive)",
        transform=ax_c.transAxes,
        ha="center",
        va="top",
        fontsize=7.7,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=LINE, linewidth=0.6),
    )
    ax_c.scatter([], [], s=60, color=TEAL, label="P3 regenerative")
    ax_c.scatter([], [], s=60, color=CORAL, label="P2 fibrotic")
    ax_c.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.1)
    clean_axis(ax_c, ygrid=True)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.23, top=0.91)
    for suffix, kwargs in (("png", {"dpi": 340}), ("pdf", {}), ("svg", {})):
        fig.savefig(FIGURE_OUT.with_suffix(f".{suffix}"), bbox_inches="tight", pad_inches=0.05, facecolor="white", **kwargs)
    plt.close(fig)
    STATS_OUT.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {FIGURE_OUT}.png/.pdf/.svg")
    print(f"Wrote {STATS_OUT}")


if __name__ == "__main__":
    main()
