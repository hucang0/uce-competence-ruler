#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import markdown
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXTENSION = Path(__file__).resolve().parents[1]
AUDIT = EXTENSION.parents[1]
sys.path.insert(0, str(AUDIT / "scripts"))
from locked_common import sha256, write_json  # noqa: E402


COLORS = {"42": "#2B6CB0", "43": "#D97706", "grey": "#7A838C", "ink": "#202428", "green": "#23856D"}


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.4,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "legend.fontsize": 7.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 450,
        }
    )


def panel(ax, label: str) -> None:
    ax.text(-0.15, 1.08, label, transform=ax.transAxes, fontsize=11, weight="bold", va="top")


def main() -> None:
    style()
    result_path = EXTENSION / "results" / "state_balanced_control_results.json"
    result = json.loads(result_path.read_text())
    random = pd.read_csv(EXTENSION / "results" / "state_balanced_random_direction_null.csv.gz")
    figure_dir = EXTENSION / "figures"
    report_dir = EXTENSION / "report"
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.5), constrained_layout=True)

    ax = axes[0, 0]
    labels = ["Primary\nd10", "Primary\nd14", "Confirm.\nd12", "Confirm.\nd17", "Confirm.\nd28"]
    for offset, seed in [(-0.06, "42"), (0.06, "43")]:
        rows = result["seeds"][seed]["full_reader_reproduction"]["matched_contrasts"]
        ax.plot(
            np.arange(5) + offset,
            [row["P3_minus_P2"] for row in rows],
            "o-",
            color=COLORS[seed],
            lw=1.4,
            ms=4.6,
            label=f"UCE seed {seed}",
        )
    ax.axhline(0, color=COLORS["ink"], lw=0.8)
    ax.set_xticks(np.arange(5), labels)
    ax.set_ylabel("State-balanced P3 − P2")
    ax.set_title("Fixed macrophage-state aggregation", loc="left", weight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#E8ECEF", lw=0.7)
    ax.set_axisbelow(True)
    panel(ax, "a")

    ax = axes[0, 1]
    libraries = [row["heldout_library"] for row in result["seeds"]["42"]["leave_one_source_library_out"]]
    y = np.arange(len(libraries))
    for offset, seed in [(-0.09, "42"), (0.09, "43")]:
        rows = result["seeds"][seed]["leave_one_source_library_out"]
        means = [row["target"]["mean_matched_contrast"] for row in rows]
        complete = [row["target"]["all_five_positive"] for row in rows]
        for yi, value, passed in zip(y + offset, means, complete):
            ax.scatter(
                value,
                yi,
                s=34,
                facecolor=COLORS[seed] if passed else "white",
                edgecolor=COLORS[seed],
                linewidth=1.1,
                zorder=3,
            )
    ax.axvline(0, color=COLORS["ink"], lw=0.8)
    ax.set_yticks(y, [value.replace("SLX-", "") for value in libraries])
    ax.invert_yaxis()
    ax.set_xlabel("Mean of five state-balanced contrasts")
    ax.set_title("Leave-one-source-library-out", loc="left", weight="bold")
    ax.text(0.99, 0.02, "Filled: 5/5 positive", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.1, color=COLORS["grey"])
    ax.grid(axis="x", color="#E8ECEF", lw=0.7)
    ax.set_axisbelow(True)
    panel(ax, "b")

    ax = axes[1, 0]
    for seed, marker in [("42", "o"), ("43", "s")]:
        rows = result["seeds"][seed]["source_stage_allocations"]["allocations"]
        null = [row for row in rows if not row["is_observed"]]
        observed = next(row for row in rows if row["is_observed"])
        ax.scatter(
            [row["target"]["mean_matched_contrast"] for row in null],
            [row["target"]["positive_matched_contrasts"] for row in null],
            color=COLORS[seed], alpha=0.35, s=27, marker=marker,
        )
        ax.scatter(
            observed["target"]["mean_matched_contrast"],
            observed["target"]["positive_matched_contrasts"],
            color=COLORS[seed], edgecolor=COLORS["ink"], linewidth=0.6,
            marker="*", s=110, label=f"Observed, seed {seed}", zorder=4,
        )
    ax.axvline(0, color=COLORS["ink"], lw=0.7)
    ax.set_ylim(-0.25, 5.35)
    ax.set_yticks(range(6))
    ax.set_xlabel("Mean of five state-balanced contrasts")
    ax.set_ylabel("Positive contrasts (of 5)")
    ax.set_title("All 10 source-stage allocations", loc="left", weight="bold")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, color="#E8ECEF", lw=0.7)
    ax.set_axisbelow(True)
    panel(ax, "c")

    ax = axes[1, 1]
    for seed in ("42", "43"):
        frame = random.loc[random.seed.eq(int(seed)), "mean_matched_contrast"]
        ax.hist(frame, bins=58, density=True, histtype="step", lw=1.25, color=COLORS[seed], label=f"Random, seed {seed}")
        observed = result["seeds"][seed]["random_directions"]["observed_mean_matched_contrast"]
        control = result["seeds"][seed]["source_matched_cell_cycle"]["mean_matched_contrast"]
        ax.axvline(observed, color=COLORS[seed], lw=1.9)
        ax.axvline(control, color=COLORS[seed], lw=1.0, ls="--")
    ax.axvline(0, color=COLORS["ink"], lw=0.7)
    ax.set_xlabel("Mean of five state-balanced contrasts")
    ax.set_ylabel("Density")
    ax.set_title("Isotropic null and cell-cycle control", loc="left", weight="bold")
    ax.legend(frameon=False, loc="best")
    ax.text(0.02, 0.97, "Solid: competence\nDashed: cell cycle", transform=ax.transAxes, va="top", fontsize=7.2, color=COLORS["grey"])
    panel(ax, "d")

    outputs = []
    for suffix in ("pdf", "svg", "png"):
        path = figure_dir / f"state_balanced_specificity_controls.{suffix}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        outputs.append(path)
    plt.close(fig)

    md = f"""# State-balanced control-completion report

**Status:** {result['status']}.

The fixed macrophage-state-balanced competence reader produced five positive
matched P3-minus-P2 contrasts in both seeds. Its mean contrast was
{result['seeds']['42']['full_reader_reproduction']['mean_matched_contrast']:.5f}
for seed 42 and
{result['seeds']['43']['full_reader_reproduction']['mean_matched_contrast']:.5f}
for seed 43.

Against 10,000 isotropic directions per seed, the empirical probabilities of a
mean contrast at least this large were
{result['seeds']['42']['random_directions']['empirical_p_mean_matched_contrast']:.5f}
and
{result['seeds']['43']['random_directions']['empirical_p_mean_matched_contrast']:.5f}.
A bare five-of-five sign pattern occurred for
{100*result['seeds']['42']['random_directions']['random_all_five_positive_fraction']:.2f}%
and
{100*result['seeds']['43']['random_directions']['random_all_five_positive_fraction']:.2f}%
of random directions, showing that effect magnitude—not the sign count alone—is
the discriminating statistic.

The source-matched cell-cycle reader had mean contrasts of
{result['seeds']['42']['source_matched_cell_cycle']['mean_matched_contrast']:.5f}
and
{result['seeds']['43']['source_matched_cell_cycle']['mean_matched_contrast']:.5f}.
All ten LOLO mean effects were positive, while six of ten retained all five
positive contrasts. The exact source-stage allocation fractions were
{result['seeds']['42']['source_stage_allocations']['exact_fraction_mean_at_least_observed']:.1f}
and
{result['seeds']['43']['source_stage_allocations']['exact_fraction_mean_at_least_observed']:.1f};
five source libraries therefore do not establish unique stage-label specificity.

![State-balanced controls](../figures/state_balanced_specificity_controls.png)
"""
    md_path = report_dir / "state_balanced_control_report.md"
    md_path.write_text(md)
    body = markdown.markdown(md, extensions=["tables"])
    css = "body{max-width:980px;margin:42px auto;padding:0 30px;color:#202428;font:16px/1.6 -apple-system,BlinkMacSystemFont,'Segoe UI',Arial,sans-serif}h1{line-height:1.15}img{width:100%;margin:1.4rem 0}code{background:#f2f4f5;padding:.1rem .3rem}"
    html_path = report_dir / "state_balanced_control_report.html"
    html_path.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>")
    write_json(
        EXTENSION / "provenance" / "presentation_manifest.json",
        {
            "input_result": {"path": str(result_path), "sha256": sha256(result_path)},
            "renderer": {"path": str(Path(__file__)), "sha256": sha256(Path(__file__))},
            "outputs": [
                {"path": str(path), "sha256": sha256(path)}
                for path in [*outputs, md_path, html_path]
            ],
        },
    )
    print(html_path)


if __name__ == "__main__":
    main()
