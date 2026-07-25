#!/usr/bin/env python3
"""Render the locked-audit overview with publication-layer terminology.

The locked analysis renderer remains checksum-identical. This wrapper changes
only display labels while reusing its data-loading and plotting code. It
distinguishes frog-query construction from mouse evaluation and describes
P3-minus-P2 and AER-minus-other quantities as group contrasts.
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
OUTPUT = PACKAGE / "figures" / "supplementary"
STEM = "supplementary_figure6_locked_audit_scope"


def load_locked_renderer():
    sys.path.insert(0, str(LOCKED_SCRIPTS))
    path = LOCKED_SCRIPTS / "03_render_report.py"
    spec = importlib.util.spec_from_file_location("locked_render_report", path)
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
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def save_publication_figure(fig, _stem):
        # Panel e compares two continuous group-contrast coordinates. A square
        # plotting area prevents one coordinate from receiving greater visual
        # weight solely because of a portrait-shaped axis.
        for ax in fig.axes:
            if ax.get_title(loc="left") == "ROC-label permutations":
                ax.set_box_aspect(1)
                ax.set_anchor("N")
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
        if kwargs.get("figsize") == (12.4, 7.7):
            kwargs["figsize"] = (7.2, 6.2)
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
            -0.14,
            1.14 if label == "e" else 1.07,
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

    xlabel = Axes.set_xlabel
    ylabel = Axes.set_ylabel
    title = Axes.set_title
    xticks = Axes.set_xticks
    x_map = {
        "Mean AER − other score": "Mean AER − other\ngroup contrast",
        "Mean of five target contrasts": "Mean of five mouse contrasts",
    }
    y_map = {"P3 − P2 reader score": "P3 − P2 group contrast"}
    title_map = {
        "AER-free source standardization": "AER-free frog composition",
        "Depth-matched target contrasts": "Depth-matched tissue contrasts",
        "Leave-one-source-library-out": "Leave-one-frog-library-out",
        "All 10 source-stage allocations": "Frog stage-label allocations",
        "ROC-label permutation bridge": "ROC-label permutations",
        "10,000 isotropic directions / seed": "Random-direction null",
    }

    def set_xlabel(ax, value, *args, **kwargs):
        return xlabel(ax, x_map.get(value, value), *args, **kwargs)

    def set_ylabel(ax, value, *args, **kwargs):
        return ylabel(ax, y_map.get(value, value), *args, **kwargs)

    def set_title(ax, value, *args, **kwargs):
        return title(ax, title_map.get(value, value), *args, **kwargs)

    def set_xticks(ax, ticks, labels=None, *args, **kwargs):
        if labels is not None:
            labels = [
                value.replace("Confirm.", "Second") if isinstance(value, str) else value
                for value in labels
            ]
        return xticks(ax, ticks, labels, *args, **kwargs)

    renderer.save_figure = save_publication_figure
    Axes.set_xlabel = set_xlabel
    Axes.set_ylabel = set_ylabel
    Axes.set_title = set_title
    Axes.set_xticks = set_xticks
    try:
        renderer.audit_overview(payload)
    finally:
        Axes.set_xlabel = xlabel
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
