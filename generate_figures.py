#!/usr/bin/env python3
"""Run the manuscript analysis from downloaded inputs and generate every figure."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Stage:
    name: str
    script: str
    outputs: tuple[str, ...]
    gpu: bool = False


def figure_files(*stems: str) -> tuple[str, ...]:
    return tuple(
        f"figures/{stem}.{suffix}"
        for stem in stems
        for suffix in ("svg", "pdf", "png")
    )


STAGES = (
    Stage(
        "prepare frog inputs",
        "analysis/core_frog/scripts/00_prepare.py",
        ("provenance/preparation_manifest.json",),
    ),
    Stage(
        "prepare human expression context",
        "analysis/core_frog/scripts/00b_prepare_human_context.py",
        ("data/processed/human_epithelial_context_counts.h5ad",),
    ),
    Stage(
        "build native frog protein tokens",
        "analysis/core_frog/scripts/01_embed_xla_proteins.py",
        ("assets/xla_pe_tokens.torch",),
        gpu=True,
    ),
    Stage(
        "embed frog cells",
        "analysis/core_frog/scripts/02_embed_xla_cells.py",
        ("provenance/uce_cell_embedding_summary.json",),
        gpu=True,
    ),
    Stage(
        "analyze frog source and limb",
        "analysis/core_frog/scripts/03_analyze.py",
        (
            "analysis/core_frog/results/source_cell_scores.csv.gz",
            "analysis/core_frog/results/limb_cell_scores.csv.gz",
            "analysis/core_frog/results/representation_results.json",
        ),
    ),
    Stage(
        "prepare primary mouse digit data",
        "analysis/mouse_digit/scripts/00_prepare_primary.py",
        ("analysis/mouse_digit/data/processed/mouse_digit_uce_input.h5ad",),
    ),
    Stage(
        "prepare confirmation mouse digit data",
        "analysis/mouse_digit/scripts/03_prepare_confirmation.py",
        (
            "analysis/mouse_digit/data/processed/"
            "mouse_digit_confirmation_uce_input.h5ad",
        ),
    ),
    Stage(
        "embed mouse digit cells",
        "analysis/mouse_digit/scripts/01_embed_mouse.py",
        ("analysis/mouse_digit/provenance/embedding_manifest.json",),
        gpu=True,
    ),
    Stage(
        "analyze primary mouse transfer",
        "analysis/mouse_digit/scripts/02_analyze_primary.py",
        ("analysis/mouse_digit/results/primary_results.json",),
    ),
    Stage(
        "analyze confirmation mouse transfer",
        "analysis/mouse_digit/scripts/04_analyze_confirmation.py",
        ("analysis/mouse_digit/results/confirmation_results.json",),
    ),
    Stage(
        "analyze expression controls",
        "analysis/mouse_digit/scripts/05_expression_controls.py",
        ("analysis/mouse_digit/results/expression_control_results.json",),
    ),
    Stage(
        "analyze cross-species gene programs",
        "analysis/mouse_digit/scripts/07_gene_programs.py",
        ("analysis/mouse_digit/results/cross_species_gene_effects.csv.gz",),
    ),
    Stage(
        "rarefy mouse cells",
        "analysis/locked_reanalysis/scripts/00_prepare_rarefied.py",
        ("analysis/locked_reanalysis/provenance/rarefaction_manifest.json",),
    ),
    Stage(
        "embed rarefied mouse cells",
        "analysis/locked_reanalysis/scripts/01_embed_rarefied.py",
        ("analysis/locked_reanalysis/provenance/embedding_manifest.json",),
        gpu=True,
    ),
    Stage(
        "run locked audit",
        "analysis/locked_reanalysis/scripts/02_run_locked_audit.py",
        ("analysis/locked_reanalysis/results/locked_audit_results.json",),
    ),
    Stage(
        "run state-balanced controls",
        (
            "analysis/locked_reanalysis/extensions/"
            "state_balanced_controls_20260721/scripts/run_extension.py"
        ),
        (
            "analysis/locked_reanalysis/extensions/"
            "state_balanced_controls_20260721/results/"
            "state_balanced_control_results.json",
        ),
        gpu=True,
    ),
    Stage(
        "run selection and source-geometry controls",
        "analysis/v5_controls/scripts/run_v5_controls.py",
        ("analysis/v5_controls/results/v5_control_summary.json",),
        gpu=True,
    ),
    Stage(
        "run reverse-transfer analysis",
        "analysis/reverse_transfer/scripts/run_reverse_transfer_v4.py",
        ("analysis/reverse_transfer/results/reverse_transfer_v4.json",),
    ),
    Stage(
        "prepare hair data",
        "analysis/hair_breadth/scripts/02_prepare_hair.py",
        ("analysis/hair_breadth/data/processed/hair_uce_input.h5ad",),
    ),
    Stage(
        "embed hair cells",
        "analysis/hair_breadth/scripts/03_embed_hair_uce.py",
        ("analysis/hair_breadth/provenance/hair_embedding_manifest.json",),
        gpu=True,
    ),
    Stage(
        "analyze hair transfer",
        "analysis/hair_breadth/scripts/04_test_hair.py",
        ("analysis/hair_breadth/results/hair_results.json",),
    ),
    Stage(
        "analyze hair expression baselines",
        "analysis/hair_breadth/scripts/04b_hair_baselines.py",
        ("analysis/hair_breadth/results/hair_baseline_results.json",),
    ),
    Stage(
        "embed frog sampling replicates",
        "analysis/sampling_robustness/scripts/01_embed_canonical.py",
        (
            "analysis/sampling_robustness/provenance/"
            "canonical_embedding_manifest.json",
        ),
        gpu=True,
    ),
    Stage(
        "analyze frog sampling robustness",
        "analysis/sampling_robustness/scripts/03_analyze_sampling_robustness.py",
        (
            "analysis/sampling_robustness/results/"
            "sampling_robustness_results.json",
        ),
    ),
    Stage(
        "analyze frog homeologs",
        "analysis/homeolog/scripts/compute_homeolog.py",
        (
            "analysis/homeolog/results/"
            "supplementary_figure3_aggregate_stats.tsv",
        ),
    ),
    Stage(
        "derive plotting inputs",
        "analysis/prepare_plot_inputs.py",
        (
            "analysis/core_frog/results/source_centroid_and_lolo_diagnostics.tsv",
            "analysis/core_frog/results/tail_native_uce_umap.npy",
            "analysis/core_frog/results/limb_native_uce_umap.npy",
            "analysis/core_frog/results/reader_seed_cosines.json",
            "analysis/core_frog/results/limb_aer_abundance_sensitivity.json",
        ),
    ),
    Stage(
        "render Figures 2–4 and Supplementary Figures 1–2",
        "renderers/core.py",
        figure_files(
            "main/figure2_source_reader",
            "main/figure3_limb_validation",
            "main/figure4_representation",
            "supplementary/supplementary_figure1_seed_robustness",
            "supplementary/supplementary_figure2_molecular_bridge",
        ),
    ),
    Stage(
        "render Figure 5",
        "renderers/figure5.py",
        figure_files("main/figure5_mouse_transfer"),
    ),
    Stage(
        "render Figure 6",
        "renderers/figure6.py",
        figure_files("main/figure6_macrophage_localization"),
    ),
    Stage(
        "render Supplementary Figure 3",
        "renderers/supplementary3.py",
        figure_files("supplementary/supplementary_figure3_homeolog_resolution"),
    ),
    Stage(
        "render Supplementary Figure 4",
        "renderers/supplementary4.py",
        figure_files("supplementary/supplementary_figure4_frog_sampling_robustness"),
    ),
    Stage(
        "render Supplementary Figure 5",
        "renderers/supplementary5.py",
        figure_files("supplementary/supplementary_figure5_hair_breadth"),
    ),
    Stage(
        "render Supplementary Figure 6",
        "renderers/supplementary6.py",
        figure_files("supplementary/supplementary_figure6_locked_audit_scope"),
    ),
    Stage(
        "render Supplementary Figure 7",
        "renderers/supplementary7.py",
        figure_files("supplementary/supplementary_figure7_locked_state_counts"),
    ),
    Stage(
        "render Supplementary Figure 8",
        "renderers/supplementary8.py",
        figure_files("supplementary/supplementary_figure8_reverse_transfer"),
    ),
    Stage(
        "render Supplementary Figure 9",
        "renderers/supplementary9.py",
        figure_files("supplementary/supplementary_figure9_v5_controls"),
    ),
)


REQUIRED_INPUTS = (
    "data/raw/E-MTAB-7716/ArrayExpress/countsMatrix.mtx",
    "data/raw/E-MTAB-7716/ArrayExpress/genes.csv",
    "data/raw/E-MTAB-7716/ArrayExpress/cells.csv",
    "data/raw/E-MTAB-7716/ArrayExpress/meta.csv",
    "data/raw/E-MTAB-9104/processed/countsMatrix.mtx",
    "data/raw/E-MTAB-9104/processed/genes.csv",
    "data/raw/E-MTAB-9104/processed/cells.csv",
    "data/raw/E-MTAB-9104/processed/meta.csv",
    "assets/XL_9.1_v1.8.3.2.primaryTranscripts.pep.fa.gz",
    "assets/XL_9.1_v1.8.3.2.primaryTranscripts.gff3.gz",
    "assets/XL9.1_v1.8.3.2_mappings.txt",
    "assets/33l_8ep_1024t_1280.torch",
    "assets/species_offsets.pkl",
    "assets/species_chrom.csv",
    "assets/Mus_musculus.GRCm39.gene_symbol_to_embedding_ESM2.pt",
    (
        "assets/"
        "Xenopus_tropicalis.Xenopus_tropicalis_v9.1."
        "gene_symbol_to_embedding_ESM2.pt"
    ),
    "assets/esm2_t48_15B_UR50D.pt",
    "assets/esm2_t48_15B_UR50D-contact-regression.pt",
)

REQUIRED_GROUPS = (
    ("data/raw/GSE165816/GSM*_G*counts.csv.gz", 14),
    ("analysis/mouse_digit/data/raw/GSE135985/processed/*/matrix.mtx*", 6),
    ("analysis/mouse_digit/data/raw/GSE135985/processed/*/genes.tsv*", 6),
    ("analysis/mouse_digit/data/raw/GSE135985/processed/*/barcodes.tsv*", 6),
    ("analysis/mouse_digit/data/raw/GSE293537/*_matrix.mtx.gz", 3),
    ("analysis/mouse_digit/data/raw/GSE293537/*_features.tsv.gz", 3),
    ("analysis/mouse_digit/data/raw/GSE293537/*_barcodes.tsv.gz", 3),
    ("analysis/mouse_digit/data/raw/GSE267446/*_matrix.mtx.gz", 3),
    ("analysis/mouse_digit/data/raw/GSE267446/*.tsv.gz", 6),
    ("analysis/hair_breadth/data/raw/GSE153596/loom/*.loom.gz", 12),
)

FIGURE_STEMS = (
    "main/figure2_source_reader",
    "main/figure3_limb_validation",
    "main/figure4_representation",
    "main/figure5_mouse_transfer",
    "main/figure6_macrophage_localization",
    "supplementary/supplementary_figure1_seed_robustness",
    "supplementary/supplementary_figure2_molecular_bridge",
    "supplementary/supplementary_figure3_homeolog_resolution",
    "supplementary/supplementary_figure4_frog_sampling_robustness",
    "supplementary/supplementary_figure5_hair_breadth",
    "supplementary/supplementary_figure6_locked_audit_scope",
    "supplementary/supplementary_figure7_locked_state_counts",
    "supplementary/supplementary_figure8_reverse_transfer",
    "supplementary/supplementary_figure9_v5_controls",
)


def complete(stage: Stage) -> bool:
    return all((ROOT / output).is_file() for output in stage.outputs)


def check_inputs() -> None:
    missing = [path for path in REQUIRED_INPUTS if not (ROOT / path).is_file()]
    for pattern, minimum in REQUIRED_GROUPS:
        found = list(ROOT.glob(pattern))
        if len(found) < minimum:
            missing.append(f"{pattern} (found {len(found)}, need {minimum})")
    if missing:
        raise RuntimeError(
            "Public inputs are incomplete. Run "
            "`python download_data.py all --accept-large-downloads` first.\n"
            + "\n".join(f"  - {item}" for item in missing)
        )


def check_cuda(stages: list[Stage]) -> None:
    if not any(stage.gpu for stage in stages):
        return
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("Install requirements before running the analysis") from error
    if not torch.cuda.is_available():
        raise RuntimeError("The pending UCE/ESM2 stages require a CUDA GPU")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze downloaded public data and generate the manuscript figures"
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="run every stage again; resumable embedding files are still reused",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show which analysis stages would run",
    )
    args = parser.parse_args()

    pending = [stage for stage in STAGES if args.rerun or not complete(stage)]
    if args.dry_run:
        for stage in STAGES:
            status = "run" if stage in pending else "ready"
            hardware = " [GPU]" if stage.gpu else ""
            print(f"{status:5} {stage.name}{hardware}")
        return 0
    if not pending:
        print("All analysis outputs and figures are already complete.")
        return 0

    check_inputs()
    check_cuda(pending)
    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONHASHSEED"] = "0"
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(ROOT / "src"), str(ROOT / "renderers"))
    )

    for index, stage in enumerate(STAGES, start=1):
        if not args.rerun and complete(stage):
            print(f"[{index:02d}/{len(STAGES):02d}] ready  {stage.name}", flush=True)
            continue
        print(f"[{index:02d}/{len(STAGES):02d}] run    {stage.name}", flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / stage.script)],
            cwd=ROOT,
            env=environment,
            check=True,
        )
        missing = [output for output in stage.outputs if not (ROOT / output).is_file()]
        if missing:
            raise RuntimeError(
                f"{stage.name} did not create:\n"
                + "\n".join(f"  - {output}" for output in missing)
            )

    missing_figures = [
        f"figures/{stem}.{suffix}"
        for stem in FIGURE_STEMS
        for suffix in ("svg", "pdf", "png")
        if not (ROOT / "figures" / f"{stem}.{suffix}").is_file()
    ]
    if missing_figures:
        raise RuntimeError(
            "Figure generation is incomplete:\n"
            + "\n".join(f"  - {path}" for path in missing_figures)
        )
    print(f"Generated {len(FIGURE_STEMS)} figures in figures/")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted; completed stages were kept for resume.")
        raise SystemExit(130)
