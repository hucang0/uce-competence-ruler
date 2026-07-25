#!/usr/bin/env python3
"""Named entry points for preparation, UCE inference and downstream analyses.

The orchestrator does not download inputs implicitly and never substitutes a
compact result for a requested upstream stage. Use ``download_data.py`` first,
then run only the stages whose prerequisites are available.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


STAGES: dict[str, dict[str, object]] = {
    "prepare-frog": {
        "group": "frog",
        "description": "Build tail/limb H5ADs and native/collapsed gene assets",
        "script": "analysis/core_frog/scripts/00_prepare.py",
        "requires": [
            "data/raw/E-MTAB-7716/ArrayExpress/countsMatrix.mtx",
            "data/raw/E-MTAB-9104/processed/countsMatrix.mtx",
            "assets/XL_9.1_v1.8.3.2.primaryTranscripts.pep.fa.gz",
            "assets/XL_9.1_v1.8.3.2.primaryTranscripts.gff3.gz",
            "assets/XL9.1_v1.8.3.2_mappings.txt",
            "assets/Xenopus_tropicalis.Xenopus_tropicalis_v9.1.gene_symbol_to_embedding_ESM2.pt",
            "assets/species_chrom.csv",
        ],
    },
    "build-xla-proteins": {
        "group": "frog",
        "description": "Generate assayed X. laevis ESM2 protein tokens",
        "script": "analysis/core_frog/scripts/01_embed_xla_proteins.py",
        "gpu": True,
        "requires": [
            "assets/xla_assayed_proteins.fasta",
            "assets/33l_8ep_1024t_1280.torch",
        ],
    },
    "embed-frog": {
        "group": "frog",
        "description": "Run frozen UCE for native and symbol-collapsed frog inputs",
        "script": "analysis/core_frog/scripts/02_embed_xla_cells.py",
        "gpu": True,
        "requires": [
            "data/processed/tail_roc_epidermis_counts.h5ad",
            "data/processed/limb_tp63_epidermis_counts.h5ad",
            "assets/xla_pe_tokens.torch",
            "assets/33l_8ep_1024t_1280.torch",
            "assets/Xenopus_tropicalis.Xenopus_tropicalis_v9.1.gene_symbol_to_embedding_ESM2.pt",
        ],
    },
    "analyze-frog": {
        "group": "frog",
        "description": "Recompute source, limb and representation statistics",
        "script": "analysis/core_frog/scripts/03_analyze.py",
        "notes": "Also requires the human DFU H5AD and corresponding UCE embeddings.",
        "requires": [
            "embeddings/tail_native_uce_seed42.npy",
            "embeddings/tail_native_uce_seed43.npy",
            "embeddings/limb_native_uce_seed42.npy",
            "embeddings/limb_native_uce_seed43.npy",
            "data/raw/gse165816_dfu_outcome_counts.h5ad",
            "embeddings/human_dfu_uce_seed42.npy",
            "embeddings/human_dfu_uce_seed43.npy",
        ],
    },
    "prepare-mouse-primary": {
        "group": "mouse",
        "description": "Prepare and blindly annotate GSE135985",
        "script": "analysis/mouse_digit/scripts/00_prepare_primary.py",
        "requires": [
            "analysis/mouse_digit/data/raw/GSE135985/processed/2_Processed_10DPA/matrix.mtx",
            "analysis/mouse_digit/data/raw/GSE135985/processed/9_Processed_NonRegen_10DPA_1/matrix.mtx",
        ],
    },
    "prepare-mouse-second": {
        "group": "mouse",
        "description": "Prepare matched GSE293537/GSE267446 second-series libraries",
        "script": "analysis/mouse_digit/scripts/03_prepare_confirmation.py",
        "requires": [
            "analysis/mouse_digit/data/raw/GSE293537/GSM8884811_P212dpa_BRI2450_matrix.mtx.gz",
            "analysis/mouse_digit/data/raw/GSE267446/GSE267446_12dpa_BRI074_matrix.mtx.gz",
        ],
    },
    "embed-mouse": {
        "group": "mouse",
        "description": "Run frozen UCE on both mouse digit series",
        "script": "analysis/mouse_digit/scripts/01_embed_mouse.py",
        "gpu": True,
        "requires": [
            "analysis/mouse_digit/data/processed/mouse_digit_uce_input.h5ad",
            "analysis/mouse_digit/data/processed/mouse_digit_confirmation_uce_input.h5ad",
            "assets/Mus_musculus.GRCm39.gene_symbol_to_embedding_ESM2.pt",
            "assets/33l_8ep_1024t_1280.torch",
        ],
    },
    "analyze-mouse-primary": {
        "group": "mouse",
        "description": "Apply the frozen frog ruler to GSE135985",
        "script": "analysis/mouse_digit/scripts/02_analyze_primary.py",
        "requires": [
            "embeddings/limb_native_uce_seed42.npy",
            "embeddings/limb_native_uce_seed43.npy",
            "analysis/mouse_digit/embeddings/mouse_digit_native_uce_seed42.npy",
            "analysis/mouse_digit/embeddings/mouse_digit_native_uce_seed43.npy",
        ],
    },
    "analyze-mouse-second": {
        "group": "mouse",
        "description": "Score and combine the matched second mouse series",
        "script": "analysis/mouse_digit/scripts/04_analyze_confirmation.py",
        "requires": [
            "analysis/mouse_digit/results/primary_results.json",
            "analysis/mouse_digit/embeddings/mouse_digit_confirmation_native_uce_seed42.npy",
            "analysis/mouse_digit/embeddings/mouse_digit_confirmation_native_uce_seed43.npy",
        ],
    },
    "mouse-expression-controls": {
        "group": "mouse",
        "description": "Compute direct-expression and source-only SVD controls",
        "script": "analysis/mouse_digit/scripts/05_expression_controls.py",
        "requires": [
            "data/processed/limb_tp63_epidermis_counts.h5ad",
            "analysis/mouse_digit/data/processed/mouse_digit_uce_input.h5ad",
            "analysis/mouse_digit/data/processed/mouse_digit_confirmation_uce_input.h5ad",
        ],
    },
    "mouse-lineages": {
        "group": "mouse",
        "description": "Compute broad-lineage matched contrasts",
        "script": "analysis/mouse_digit/scripts/06_lineage_analysis.py",
        "requires": [
            "analysis/mouse_digit/results/mouse_digit_cell_scores.csv.gz",
            "analysis/mouse_digit/results/mouse_digit_confirmation_cell_scores.csv.gz",
        ],
    },
    "mouse-gene-programs": {
        "group": "mouse",
        "description": "Compute the orthology-restricted molecular bridge",
        "script": "analysis/mouse_digit/scripts/07_gene_programs.py",
        "requires": [
            "data/processed/limb_tp63_epidermis_counts.h5ad",
            "analysis/mouse_digit/data/processed/mouse_digit_uce_input.h5ad",
            "analysis/mouse_digit/data/processed/mouse_digit_confirmation_uce_input.h5ad",
        ],
    },
    "mouse-immune-state": {
        "group": "mouse",
        "description": "Resolve immune-state localization",
        "script": "analysis/mouse_digit/scripts/08_immune_state.py",
        "requires": [
            "analysis/mouse_digit/results/mouse_digit_cell_scores.csv.gz",
            "analysis/mouse_digit/results/mouse_digit_confirmation_cell_scores.csv.gz",
        ],
    },
    "prepare-hair": {
        "group": "hair",
        "description": "Prepare and blindly annotate GSE153596",
        "script": "analysis/hair_breadth/scripts/02_prepare_hair.py",
        "requires": [
            "analysis/hair_breadth/data/raw/GSE153596/loom/GSM4647785_P2_1.loom.gz"
        ],
    },
    "embed-hair": {
        "group": "hair",
        "description": "Run frozen UCE on developmental skin",
        "script": "analysis/hair_breadth/scripts/03_embed_hair_uce.py",
        "gpu": True,
        "requires": [
            "analysis/hair_breadth/data/processed/hair_uce_input.h5ad",
            "assets/Mus_musculus.GRCm39.gene_symbol_to_embedding_ESM2.pt",
            "assets/33l_8ep_1024t_1280.torch",
        ],
    },
    "analyze-hair": {
        "group": "hair",
        "description": "Evaluate frozen developmental-skin contrasts",
        "script": "analysis/hair_breadth/scripts/04_test_hair.py",
        "requires": [
            "analysis/hair_breadth/embeddings/hair_native_uce_seed42.npy",
            "analysis/hair_breadth/embeddings/hair_native_uce_seed43.npy",
            "reproducibility/frozen_readers/frog_limb_competence_reader_seed42.npy",
            "reproducibility/frozen_readers/frog_limb_competence_reader_seed43.npy",
        ],
    },
    "hair-expression-controls": {
        "group": "hair",
        "description": "Compute matched developmental-skin expression controls",
        "script": "analysis/hair_breadth/scripts/04b_hair_baselines.py",
        "requires": [
            "analysis/hair_breadth/data/processed/hair_uce_input.h5ad",
            "data/processed/limb_tp63_epidermis_counts.h5ad",
        ],
    },
    "reverse-transfer": {
        "group": "advanced",
        "description": "Run the controlled mouse-to-frog reciprocal stress test",
        "script": "analysis/reverse_transfer/scripts/run_reverse_transfer_v4.py",
        "notes": "Requires the 500-UMI mouse embeddings generated by the locked reanalysis.",
        "requires": [
            "analysis/locked_reanalysis/embeddings/mouse_digit_primary_rarefied500_uce_seed42.npy",
            "analysis/locked_reanalysis/embeddings/mouse_digit_confirmation_rarefied500_uce_seed42.npy",
        ],
    },
}


PIPELINES = {
    "frog": [
        "prepare-frog",
        "build-xla-proteins",
        "embed-frog",
        "analyze-frog",
    ],
    "mouse": [
        "prepare-mouse-primary",
        "prepare-mouse-second",
        "embed-mouse",
        "analyze-mouse-primary",
        "analyze-mouse-second",
        "mouse-expression-controls",
        "mouse-lineages",
        "mouse-gene-programs",
        "mouse-immune-state",
    ],
    "hair": [
        "prepare-hair",
        "embed-hair",
        "analyze-hair",
        "hair-expression-controls",
    ],
}


def list_stages() -> None:
    print("STAGE                       TYPE       DESCRIPTION")
    print("-" * 104)
    for name, stage in STAGES.items():
        marker = "GPU" if stage.get("gpu") else "CPU"
        print(
            f"{name:<27} {str(stage['group']):<10} "
            f"[{marker}] {stage['description']}"
        )
        if stage.get("notes"):
            print(f"{'':<40} note: {stage['notes']}")


def environment() -> dict[str, str]:
    values = os.environ.copy()
    python_paths = [
        str(ROOT / "src"),
        str(ROOT / "analysis" / "core_frog" / "scripts"),
        values.get("PYTHONPATH", ""),
    ]
    values.update(
        {
            "AMPHIBIAN_COMPETENCE_ROOT": str(ROOT),
            "BMI_UCE_WORKSPACE": str(ROOT),
            "MOUSE_DIGIT_EXTENSION_ROOT": str(
                ROOT / "analysis" / "mouse_digit"
            ),
            "HAIR_BREADTH_ROOT": str(ROOT / "analysis" / "hair_breadth"),
            "PYTHONPATH": os.pathsep.join(
                value for value in python_paths if value
            ),
            "MPLBACKEND": "Agg",
            "PYTHONHASHSEED": "0",
        }
    )
    return values


def preflight(name: str, stage: dict[str, object]) -> None:
    missing = [
        ROOT / str(relative)
        for relative in stage.get("requires", [])
        if not (ROOT / str(relative)).exists()
    ]
    if missing:
        formatted = "\n".join(
            f"  - {path.relative_to(ROOT)}" for path in missing
        )
        raise RuntimeError(
            f"Stage {name} is missing prerequisite files:\n{formatted}"
        )
    if stage.get("gpu"):
        try:
            import torch
        except ImportError as error:
            raise RuntimeError(
                "GPU stage requires the full environment and PyTorch"
            ) from error
        if not torch.cuda.is_available():
            raise RuntimeError(f"Stage {name} requires an available CUDA GPU")


def stage_command(stage: dict[str, object]) -> list[str]:
    if "command" in stage:
        values = stage["command"]
        if not isinstance(values, list) or not values:
            raise RuntimeError("Invalid command registration")
        return [PYTHON, str(ROOT / str(values[0])), *(str(v) for v in values[1:])]
    return [PYTHON, str(ROOT / str(stage["script"]))]


def run_stage(
    name: str,
    *,
    dry_run: bool,
    skip_preflight: bool,
) -> dict[str, object]:
    stage = STAGES[name]
    command = stage_command(stage)
    print(f"\n[{name}] {stage['description']}", flush=True)
    print("    " + " ".join(command), flush=True)
    if dry_run:
        missing = [
            relative
            for relative in stage.get("requires", [])
            if not (ROOT / str(relative)).exists()
        ]
        if missing:
            print(f"    prerequisites currently absent: {len(missing)}", flush=True)
        return {"stage": name, "status": "planned", "command": command}
    if not skip_preflight:
        preflight(name, stage)
    started = time.monotonic()
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment(),
        check=False,
    )
    elapsed = time.monotonic() - started
    if completed.returncode:
        raise RuntimeError(
            f"Stage {name} failed with exit code {completed.returncode}"
        )
    print(f"PASS    {name} in {elapsed:.1f} s", flush=True)
    return {
        "stage": name,
        "status": "complete",
        "seconds": round(elapsed, 3),
        "command": command,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run named competence-ruler analysis stages"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--list", action="store_true", help="list stages")
    selection.add_argument(
        "--stage",
        nargs="+",
        metavar="NAME",
        help="run one or more named stages in the supplied order",
    )
    selection.add_argument(
        "--pipeline",
        choices=sorted(PIPELINES),
        help="run a predefined sequence",
    )
    parser.add_argument("--dry-run", action="store_true", help="print commands only")
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="let the underlying script diagnose missing prerequisites",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="continue to later requested stages after a failure",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.list or (not args.stage and not args.pipeline):
        list_stages()
        return 0
    names = PIPELINES[args.pipeline] if args.pipeline else args.stage
    unknown = [name for name in names if name not in STAGES]
    if unknown:
        raise SystemExit(
            "Unknown stage(s): " + ", ".join(unknown) + ". Use --list."
        )

    records = []
    failures = []
    for name in names:
        try:
            records.append(
                run_stage(
                    name,
                    dry_run=args.dry_run,
                    skip_preflight=args.skip_preflight,
                )
            )
        except Exception as error:
            failures.append({"stage": name, "error": str(error)})
            print(f"FAIL    {name}: {error}", file=sys.stderr, flush=True)
            if not args.continue_on_error:
                break

    if not args.dry_run:
        report = ROOT / "provenance" / "runtime" / "analysis_run.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            json.dumps(
                {
                    "records": records,
                    "failures": failures,
                    "environment_roots": {
                        key: environment()[key]
                        for key in (
                            "AMPHIBIAN_COMPETENCE_ROOT",
                            "MOUSE_DIGIT_EXTENSION_ROOT",
                            "HAIR_BREADTH_ROOT",
                        )
                    },
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"\nReport: {report.relative_to(ROOT)}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
