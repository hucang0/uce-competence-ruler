#!/usr/bin/env python3
"""Shared plotting functions for Supplementary Figures 6 and 7."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "analysis" / "locked_reanalysis" / "results" / "tables"
FIGURES = ROOT / "figures" / "supplementary"
FIGURES.mkdir(parents=True, exist_ok=True)

COLORS = {
    "blue": "#2B6CB0",
    "orange": "#D97706",
    "green": "#23856D",
    "purple": "#7C4D9E",
    "red": "#B33A3A",
    "grey": "#77808A",
    "light": "#D9DEE3",
    "ink": "#202428",
}


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.fontsize": 7.3,
            "figure.dpi": 180,
            "savefig.dpi": 450,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel(ax, label: str) -> None:
    ax.text(
        -0.16,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
        color=COLORS["ink"],
    )


def save_figure(fig: plt.Figure, stem: str) -> list[Path]:
    outputs = []
    for suffix in ("pdf", "svg", "png"):
        path = FIGURES / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        outputs.append(path)
    plt.close(fig)
    return outputs


def audit_overview(payload: dict) -> list[Path]:
    style()
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.7), constrained_layout=True)

    ax = axes[0, 0]
    weights = pd.read_csv(TABLES / "limb_source_reference_weights.csv", index_col=0).iloc[:, 0]
    labels = [name.replace("basal__", "Basal · ").replace("znf750__", "Znf750 · ") for name in weights.index]
    colors = [COLORS["blue"]] * 3 + [COLORS["green"]] * 3
    ax.barh(np.arange(len(weights)), weights.values, color=colors, height=0.68)
    ax.set_yticks(np.arange(len(weights)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Fixed composition weight")
    ax.set_title("AER-free source standardization", loc="left", fontweight="bold")
    ax.xaxis.grid(True, color="#EBEEF1", lw=0.7)
    ax.set_axisbelow(True)
    panel(ax, "a")

    ax = axes[0, 1]
    xlabels = ["Primary\nd10", "Primary\nd14", "Confirm.\nd12", "Confirm.\nd17", "Confirm.\nd28"]
    x = np.arange(5)
    for offset, seed, color in [(-0.07, "42", COLORS["blue"]), (0.07, "43", COLORS["orange"])]:
        rows = payload["seeds"][seed]["full_AER_free_composition_standardized_reader"]["matched_contrasts"]
        values = [row["P3_minus_P2"] for row in rows]
        ax.plot(x + offset, values, "o-", color=color, lw=1.3, ms=4.5, label=f"UCE seed {seed}")
    ax.axhline(0, color=COLORS["ink"], lw=0.8)
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("P3 − P2 reader score")
    ax.set_title("Depth-matched target contrasts", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="best")
    ax.yaxis.grid(True, color="#EBEEF1", lw=0.7)
    ax.set_axisbelow(True)
    panel(ax, "b")

    ax = axes[0, 2]
    loo = pd.read_csv(TABLES / "leave_one_source_library_out.csv")
    libraries = sorted(loo["heldout_library"].unique())
    short = [value.replace("SLX-", "") for value in libraries]
    y = np.arange(len(libraries))
    for offset, seed, color in [(-0.09, 42, COLORS["blue"]), (0.09, 43, COLORS["orange"])]:
        frame = loo.loc[loo.seed.eq(seed)].set_index("heldout_library").loc[libraries]
        ax.scatter(
            frame["target_mean_matched_contrast"], y + offset,
            color=color, s=27, edgecolor="white", linewidth=0.5, label=f"Seed {seed}", zorder=3,
        )
    ax.axvline(0, color=COLORS["ink"], lw=0.8)
    ax.set_yticks(y, short)
    ax.invert_yaxis()
    ax.set_xlabel("Mean of five target contrasts")
    ax.set_title("Leave-one-source-library-out", loc="left", fontweight="bold")
    ax.xaxis.grid(True, color="#EBEEF1", lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    panel(ax, "c")

    ax = axes[1, 0]
    stage = pd.read_csv(TABLES / "source_stage_allocation_null.csv")
    for seed, color, marker in [(42, COLORS["blue"], "o"), (43, COLORS["orange"], "s")]:
        frame = stage.loc[stage.seed.eq(seed)]
        null = frame.loc[~frame.is_observed_allocation]
        obs = frame.loc[frame.is_observed_allocation]
        ax.scatter(
            null["target_mean_matched_contrast"],
            null["target_positive_matched_contrasts"],
            s=25,
            color=color,
            alpha=0.38,
            marker=marker,
        )
        ax.scatter(
            obs["target_mean_matched_contrast"],
            obs["target_positive_matched_contrasts"],
            s=95,
            color=color,
            marker="*",
            edgecolor=COLORS["ink"],
            linewidth=0.6,
            label=f"Observed, seed {seed}",
            zorder=4,
        )
    ax.axvline(0, color=COLORS["ink"], lw=0.7)
    ax.set_ylim(-0.25, 5.35)
    ax.set_yticks(range(6))
    ax.set_xlabel("Mean of five target contrasts")
    ax.set_ylabel("Positive contrasts (of 5)")
    ax.set_title("All 10 source-stage allocations", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, color="#EBEEF1", lw=0.7)
    ax.set_axisbelow(True)
    panel(ax, "d")

    ax = axes[1, 1]
    roc = pd.read_csv(TABLES / "tail_ROC_label_permutation_null.csv.gz")
    for seed, color in [(42, COLORS["blue"]), (43, COLORS["orange"])]:
        frame = roc.loc[roc.seed.eq(seed)]
        ax.scatter(
            frame["mean_AER_minus_other"],
            frame["standardized_stage52_minus_stage58"],
            s=8,
            color=color,
            alpha=0.10,
            rasterized=True,
        )
        result = payload["seeds"][str(seed)]["tail_ROC_label_permutation"]
        ax.scatter(
            result["observed_mean_AER_minus_other"],
            result["observed_standardized_stage52_minus_stage58"],
            marker="*",
            s=105,
            color=color,
            edgecolor=COLORS["ink"],
            linewidth=0.6,
            label=f"Observed, seed {seed}",
            zorder=5,
        )
    ax.axhline(0, color=COLORS["ink"], lw=0.6)
    ax.axvline(0, color=COLORS["ink"], lw=0.6)
    ax.set_xlabel("Mean AER − other score")
    ax.set_ylabel("Non-AER stage 52 − 58")
    ax.set_title("ROC-label permutation bridge", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="best")
    ax.grid(True, color="#EBEEF1", lw=0.7)
    ax.set_axisbelow(True)
    panel(ax, "e")

    ax = axes[1, 2]
    random = pd.read_csv(TABLES / "random_direction_null.csv.gz")
    for seed, color in [(42, COLORS["blue"]), (43, COLORS["orange"])]:
        frame = random.loc[random.seed.eq(seed), "mean_matched_contrast"]
        ax.hist(frame, bins=55, density=True, histtype="step", lw=1.2, color=color, label=f"Random, seed {seed}")
        observed = payload["seeds"][str(seed)]["random_direction_null"]["observed_mean_matched_contrast"]
        ax.axvline(observed, color=color, lw=1.8)
    ax.axvline(0, color=COLORS["ink"], lw=0.7)
    ax.set_xlabel("Mean of five target contrasts")
    ax.set_ylabel("Density")
    ax.set_title("10,000 isotropic directions / seed", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="best")
    panel(ax, "f")

    return save_figure(fig, "locked_audit_overview")


def state_and_controls(payload: dict) -> list[Path]:
    style()
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.4), constrained_layout=True)

    ax = axes[0, 0]
    primary = payload["macrophage_state_definition"]["primary"]
    confirmation = payload["macrophage_state_definition"]["confirmation"]
    rows = primary["state_counts_by_library"] + confirmation["state_counts_by_library"]
    frame = pd.DataFrame(rows).set_index("library")
    states = list(payload["macrophage_state_definition"]["primary"]["genes_present"].keys())
    states = [state for state in states if state not in {"macrophage_identity", "neutrophil_identity"}]
    matrix = frame[states].to_numpy(float)
    image = ax.imshow(matrix, cmap="Blues", aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(len(states)), [value.replace("_", "\n") for value in states])
    ax.set_yticks(np.arange(len(frame)), [str(value).replace("GSM", "").replace("GSE", "") for value in frame.index])
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, f"{int(matrix[row, col])}", ha="center", va="center", fontsize=6.6, color=COLORS["ink"])
    ax.set_title("Locked macrophage-state counts", loc="left", fontweight="bold")
    fig.colorbar(image, ax=ax, shrink=0.72, pad=0.02, label="Cells")
    panel(ax, "a")

    ax = axes[0, 1]
    plotted = False
    for offset, seed, color in [(-0.07, "42", COLORS["blue"]), (0.07, "43", COLORS["orange"])]:
        result = payload["seeds"][seed]["macrophage_state_balanced"]
        if not result["combined_evaluable"]:
            continue
        values = [row["P3_minus_P2"] for row in result["matched_contrasts"]]
        ax.plot(np.arange(5) + offset, values, "o-", color=color, lw=1.3, ms=4.5, label=f"Seed {seed}")
        plotted = True
    ax.axhline(0, color=COLORS["ink"], lw=0.8)
    ax.set_xticks(np.arange(5), ["P d10", "P d14", "C d12", "C d17", "C d28"])
    ax.set_ylabel("State-balanced P3 − P2")
    ax.set_title("Macrophage-state-balanced transfer", loc="left", fontweight="bold")
    if plotted:
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "Non-evaluable under\nlocked eligibility rules", transform=ax.transAxes, ha="center", va="center", color=COLORS["grey"])
    ax.yaxis.grid(True, color="#EBEEF1", lw=0.7)
    ax.set_axisbelow(True)
    panel(ax, "b")

    ax = axes[1, 0]
    labels = []
    values = []
    colors = []
    for seed, color in [("42", COLORS["blue"]), ("43", COLORS["orange"])]:
        seed_result = payload["seeds"][seed]
        labels.extend([f"Competence\nseed {seed}", f"Cell cycle\nseed {seed}"])
        values.extend(
            [
                seed_result["full_AER_free_composition_standardized_reader"]["mean_matched_contrast"],
                seed_result["source_matched_cell_cycle_control"]["target"]["mean_matched_contrast"],
            ]
        )
        colors.extend([color, COLORS["grey"]])
    positions = np.arange(len(labels))
    ax.bar(positions, values, color=colors, width=0.68)
    ax.axhline(0, color=COLORS["ink"], lw=0.8)
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Mean of five target contrasts")
    ax.set_title("Source-matched biological control", loc="left", fontweight="bold")
    ax.yaxis.grid(True, color="#EBEEF1", lw=0.7)
    ax.set_axisbelow(True)
    panel(ax, "c")

    ax = axes[1, 1]
    labels = []
    values = []
    for seed in ("42", "43"):
        seed_result = payload["seeds"][seed]
        labels.extend([f"Stage\n{seed}", f"ROC joint\n{seed}", f"Random\n{seed}"])
        values.extend(
            [
                seed_result["source_stage_allocation_null"]["exact_fraction_mean_endpoint_at_least_observed"],
                seed_result["tail_ROC_label_permutation"]["empirical_p_joint_both_metrics"],
                seed_result["random_direction_null"]["empirical_p_mean_matched_contrast"],
            ]
        )
    positions = np.arange(len(labels))
    ax.bar(positions, values, color=[COLORS["purple"], COLORS["green"], COLORS["red"]] * 2, width=0.68)
    ax.axhline(0.05, color=COLORS["ink"], lw=0.7, ls="--")
    ax.set_xticks(positions, labels)
    ax.set_ylim(0, max(0.12, max(values) * 1.15))
    ax.set_ylabel("Exact / empirical probability")
    ax.set_title("Prespecified specificity controls", loc="left", fontweight="bold")
    ax.yaxis.grid(True, color="#EBEEF1", lw=0.7)
    ax.set_axisbelow(True)
    panel(ax, "d")

    return save_figure(fig, "locked_audit_states_and_controls")

