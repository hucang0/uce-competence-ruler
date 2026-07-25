#!/usr/bin/env python3
"""Render the complete locked audit as publication-style figures and HTML."""
from __future__ import annotations

import html
import json
from pathlib import Path

import markdown
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from locked_common import ROOT, load_config, sha256, verify_lock, write_json


RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = ROOT / "figures"
REPORT = ROOT / "report"
FIGURES.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)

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


def fmt(value: float) -> str:
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.3f}"


def result_table(payload: dict) -> str:
    lines = [
        "| Endpoint | Seed 42 | Seed 43 |",
        "|---|---:|---:|",
    ]
    for label, path, formatter in [
        ("Full reader: positive contrasts", ("full_AER_free_composition_standardized_reader", "positive_matched_contrasts"), lambda x: f"{x}/5"),
        ("Full reader: mean contrast", ("full_AER_free_composition_standardized_reader", "mean_matched_contrast"), fmt),
        ("Primary exact P", ("full_AER_free_composition_standardized_reader", "primary_exact_one_sided_p"), fmt),
        ("LOLO readers with 5/5 positive", ("leave_one_source_library_out", None), None),
        ("Stage-allocation exact fraction", ("source_stage_allocation_null", "exact_fraction_mean_endpoint_at_least_observed"), fmt),
        ("ROC-label joint empirical P", ("tail_ROC_label_permutation", "empirical_p_joint_both_metrics"), fmt),
        ("Random mean empirical P", ("random_direction_null", "empirical_p_mean_matched_contrast"), fmt),
        ("Random directions with 5/5", ("random_direction_null", "random_all_five_positive_fraction"), fmt),
        ("Cell-cycle control: positive contrasts", ("source_matched_cell_cycle_control", "target"), None),
    ]:
        cells = []
        for seed in ("42", "43"):
            root = payload["seeds"][seed]
            if label.startswith("LOLO"):
                rows = root["leave_one_source_library_out"]
                value = f"{sum(row['target']['all_five_positive'] for row in rows)}/{len(rows)}"
            elif label.startswith("Cell-cycle"):
                value = f"{root['source_matched_cell_cycle_control']['target']['positive_matched_contrasts']}/5"
            else:
                value = root[path[0]][path[1]]
                value = formatter(value)
            cells.append(value)
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def render_text(payload: dict, config: dict) -> str:
    mac = payload["macrophage_state_definition"]
    mac_sentence = (
        f"The locked macrophage analysis was evaluable in both cohorts. Primary eligible states: "
        f"{', '.join(mac['primary']['eligible_states'])}; confirmation eligible states: "
        f"{', '.join(mac['confirmation']['eligible_states'])}."
        if mac["primary"]["evaluable"] and mac["confirmation"]["evaluable"]
        else "The macrophage analysis was non-evaluable under its locked minimum-state rule; no fallback was used."
    )
    summary = payload["both_seed_summary"]
    return f"""# Locked end-to-end reanalysis report

**Analysis:** `{config['analysis_id']}`

**Status:** {config['analysis_status']}

**Analysis lock SHA-256:** `{sha256(ROOT / 'provenance' / 'ANALYSIS_LOCK.sha256')}`

## Design

The reader was rebuilt from five condition-B frog limb libraries after removing
AER cells and standardizing each library to the same six-way epidermal-family ×
cell-cycle composition. Every retained mouse cell was rarefied to exactly 500
raw UMIs before the unchanged UCE model was run with token seeds 42 and 43.
All target endpoints use deposited-library summaries; no post-inference depth
regression was performed.

This is a locked reanalysis of previously examined data. It is not a
preregistration and not validation on unseen observations.

## Headline audit results

{result_table(payload)}

The full reader produced five-of-five positive matched P3-minus-P2 contrasts in
both seeds: **{summary['full_reader_all_five_positive_both_seeds']}**. The
primary time-adjusted effect was positive in both seeds:
**{summary['full_reader_primary_effect_positive_both_seeds']}**. All ten
leave-one-source-library-out readers (five omissions × two seeds) retained
five-of-five target ordering: **{summary['all_LOLO_readers_all_five_positive_both_seeds']}**.

{mac_sentence}

## Figures

![Locked audit overview](../figures/locked_audit_overview.png)

![Macrophage states and controls](../figures/locked_audit_states_and_controls.png)

## Interpretation boundaries

- The exact source-stage allocation test has only 10 possible allocations; its
  attainable resolution is therefore coarse and should be shown as an exact
  fraction, not dressed up as a high-powered P value.
- The five matched time contrasts contain repeated times within two mouse data
  sources; sign consistency is corroborating evidence, not five independent
  cohorts.
- ROC-label permutations test the upstream tail-to-limb bridge. Limb-stage
  allocations are the direct source-label test for the mouse competence ruler.
- The cell-cycle direction is source matched but is only one biologically
  unrelated comparator. The isotropic null supplies a broader geometric
  reference distribution.
- All prespecified outcomes are included regardless of direction. No thresholds
  or subtype definitions were changed after inspection.

## Reproducibility

The complete contract is in
[`LOCKED_ANALYSIS_CONTRACT.md`](../config/LOCKED_ANALYSIS_CONTRACT.md), the
machine-readable configuration is in
[`locked_reanalysis.json`](../config/locked_reanalysis.json), and all compact
tables are in [`results/tables`](../results/tables/). Input, executable, and
result checksums are retained under [`provenance`](../provenance/).
"""


def write_html(markdown_text: str) -> Path:
    body = markdown.markdown(markdown_text, extensions=["tables", "fenced_code"])
    css = """
    :root { color-scheme: light; }
    body { max-width: 1040px; margin: 42px auto 80px; padding: 0 32px;
           color: #202428; font: 16px/1.62 -apple-system, BlinkMacSystemFont,
           "Segoe UI", Arial, sans-serif; }
    h1 { font-size: 2.15rem; line-height: 1.15; margin-bottom: 1.2rem; }
    h2 { margin-top: 2.2rem; border-bottom: 1px solid #dfe3e7; padding-bottom: .35rem; }
    code { background: #f3f5f6; padding: .12rem .32rem; border-radius: 3px; }
    table { border-collapse: collapse; width: 100%; margin: 1.2rem 0 1.7rem; font-size: .94rem; }
    th, td { border-bottom: 1px solid #dfe3e7; padding: .6rem .7rem; text-align: left; }
    th { background: #f5f7f8; }
    img { display: block; width: 100%; height: auto; margin: 1.4rem auto 2.2rem; }
    a { color: #2b6cb0; }
    """
    document = f"<!doctype html><html><head><meta charset='utf-8'><title>Locked reanalysis report</title><style>{css}</style></head><body>{body}</body></html>"
    path = REPORT / "locked_reanalysis_report.html"
    path.write_text(document)
    return path


def main() -> None:
    verify_lock()
    config = load_config()
    payload = json.loads((RESULTS / "locked_audit_results.json").read_text())
    figure_paths = audit_overview(payload) + state_and_controls(payload)
    text = render_text(payload, config)
    markdown_path = REPORT / "locked_reanalysis_report.md"
    markdown_path.write_text(text)
    html_path = write_html(text)
    write_json(
        ROOT / "provenance" / "report_manifest.json",
        {
            "markdown": {"path": str(markdown_path), "sha256": sha256(markdown_path)},
            "html": {"path": str(html_path), "sha256": sha256(html_path)},
            "figures": [
                {"path": str(path), "sha256": sha256(path)} for path in figure_paths
            ],
        },
    )
    print(html_path)


if __name__ == "__main__":
    main()
