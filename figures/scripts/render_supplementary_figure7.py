#!/usr/bin/env python3
"""Render locked macrophage-state panels with manuscript terminology.

The locked analysis renderer and numerical results remain unchanged. This
publication wrapper updates display labels only.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

from matplotlib.axes import Axes
import matplotlib.pyplot as plt
from matplotlib import font_manager


PACKAGE = Path(__file__).resolve().parents[2]
LOCKED_ROOT = PACKAGE / "analysis" / "locked_reanalysis"
LOCKED_SCRIPTS = LOCKED_ROOT / "scripts"
EXTENSION_RESULTS = (
    LOCKED_ROOT
    / "extensions"
    / "state_balanced_controls_20260721"
    / "results"
    / "state_balanced_control_results.json"
)
OUTPUT = PACKAGE / "figures" / "supplementary"
STEM = "supplementary_figure7_locked_state_counts"


def load_locked_renderer():
    sys.path.insert(0, str(LOCKED_SCRIPTS))
    path = LOCKED_SCRIPTS / "03_render_report.py"
    spec = importlib.util.spec_from_file_location("locked_render_report_states", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load locked renderer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    renderer = load_locked_renderer()
    payload = json.loads(
        (LOCKED_ROOT / "results" / "locked_audit_results.json").read_text()
    )
    extension = json.loads(EXTENSION_RESULTS.read_text())
    for seed in ("42", "43"):
        state_balanced = extension["seeds"][seed]
        payload["seeds"][seed]["full_AER_free_composition_standardized_reader"][
            "mean_matched_contrast"
        ] = state_balanced["full_reader_reproduction"]["mean_matched_contrast"]
        payload["seeds"][seed]["source_matched_cell_cycle_control"]["target"][
            "mean_matched_contrast"
        ] = state_balanced["source_matched_cell_cycle"]["mean_matched_contrast"]
        payload["seeds"][seed]["source_stage_allocation_null"][
            "exact_fraction_mean_endpoint_at_least_observed"
        ] = state_balanced["source_stage_allocations"][
            "exact_fraction_mean_at_least_observed"
        ]
        payload["seeds"][seed]["random_direction_null"][
            "empirical_p_mean_matched_contrast"
        ] = state_balanced["random_directions"][
            "empirical_p_mean_matched_contrast"
        ]
    specificity_probabilities = [
        payload["seeds"][seed][key][field]
        for seed in ("42", "43")
        for key, field in (
            (
                "source_stage_allocation_null",
                "exact_fraction_mean_endpoint_at_least_observed",
            ),
            ("tail_ROC_label_permutation", "empirical_p_joint_both_metrics"),
            ("random_direction_null", "empirical_p_mean_matched_contrast"),
        )
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def save_publication_figure(fig, _stem):
        for ax in fig.axes:
            if ax.get_title(loc="left") != "Specificity controls":
                continue
            ax.set_yscale("log")
            ax.set_ylim(5e-5, 0.65)
            for bar, value in zip(ax.patches, specificity_probabilities):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value * 1.08,
                    f"{value:.3g}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                )
        outputs = []
        for suffix in ("pdf", "svg", "png"):
            path = OUTPUT / f"{STEM}.{suffix}"
            fig.savefig(
                path,
                bbox_inches="tight",
                pad_inches=0.06,
                facecolor="white",
                **({"dpi": 340} if suffix == "png" else {}),
            )
            outputs.append(path)
        plt.close(fig)
        return outputs

    original_subplots = renderer.plt.subplots
    original_style = renderer.style
    original_panel = renderer.panel
    original_colors = dict(renderer.COLORS)

    def publication_subplots(*args, **kwargs):
        if kwargs.get("figsize") == (10.6, 7.4):
            kwargs["figsize"] = (7.2, 5.9)
        return original_subplots(*args, **kwargs)

    def publication_style():
        original_style()
        for path in sorted(Path("/usr/share/fonts/truetype/croscore").glob("Arimo-*.ttf")):
            font_manager.fontManager.addfont(str(path))
        plt.rcParams.update(
            {
                "font.family": "Arimo",
                "font.size": 8.2,
                "text.color": "#173042",
                "axes.titlesize": 9.2,
                "axes.labelsize": 8.0,
                "axes.labelcolor": "#304550",
                "axes.edgecolor": "#AEBBC2",
                "axes.linewidth": 0.8,
                "xtick.labelsize": 7.0,
                "ytick.labelsize": 7.0,
                "xtick.color": "#304550",
                "ytick.color": "#304550",
                "legend.fontsize": 6.9,
                "svg.fonttype": "path",
                "savefig.dpi": 340,
            }
        )

    def publication_panel(ax, label):
        ax.text(
            -0.13,
            1.07,
            label,
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
            ha="left",
            color="#173042",
        )

    renderer.COLORS.update(
        {
            "blue": "#357DA3",
            "orange": "#D97706",
            "green": "#158D85",
            "purple": "#7567A7",
            "red": "#CE675E",
            "grey": "#718089",
            "light": "#D6E0E4",
            "ink": "#173042",
        }
    )
    renderer.plt.subplots = publication_subplots
    renderer.style = publication_style
    renderer.panel = publication_panel

    ylabel = Axes.set_ylabel
    title = Axes.set_title
    xticks = Axes.set_xticks
    y_map = {
        "Mean of five target contrasts": "Mean of five mouse contrasts",
    }
    title_map = {
        "Locked macrophage-state counts": "Macrophage-state counts",
        "Macrophage-state-balanced transfer": "State-balanced transfer",
        "Source-matched biological control": "Frog cell-cycle control",
        "Prespecified specificity controls": "Specificity controls",
    }

    def set_ylabel(ax, value, *args, **kwargs):
        return ylabel(ax, y_map.get(value, value), *args, **kwargs)

    def set_title(ax, value, *args, **kwargs):
        return title(ax, title_map.get(value, value), *args, **kwargs)

    def set_xticks(ax, ticks, labels=None, *args, **kwargs):
        if labels is not None:
            cleaned = []
            for value in labels:
                if not isinstance(value, str):
                    cleaned.append(value)
                    continue
                value = value.replace("C d", "S d")
                value = value.replace("Competence\nseed", "Frog ruler\nseed")
                value = value.replace("Cell cycle\nseed", "Cell-cycle\ncontrol")
                value = value.replace("ROC joint\n", "ROC\n")
                cleaned.append(value)
            labels = cleaned
        return xticks(ax, ticks, labels, *args, **kwargs)

    renderer.save_figure = save_publication_figure
    Axes.set_ylabel = set_ylabel
    Axes.set_title = set_title
    Axes.set_xticks = set_xticks
    try:
        renderer.state_and_controls(payload)
    finally:
        Axes.set_ylabel = ylabel
        Axes.set_title = title
        Axes.set_xticks = xticks
        renderer.plt.subplots = original_subplots
        renderer.style = original_style
        renderer.panel = original_panel
        renderer.COLORS.clear()
        renderer.COLORS.update(original_colors)

    print(OUTPUT / f"{STEM}.svg")


if __name__ == "__main__":
    main()
