#!/usr/bin/env python
"""Run frozen UCE on native X. laevis and the orthology-collapsed ablation."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from torch import nn


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
WORKSPACE = Path(os.environ.get("BMI_UCE_WORKSPACE", PACKAGE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(WORKSPACE / "src"))
from bmi_uce.uce_inference import load_published_uce_model
from uce_runtime import (
    build_native_gene_map,
    build_published_gene_map,
    load_counts,
    run_dataset,
)


ASSETS = ROOT / "assets"
PROCESSED = ROOT / "data" / "processed"
EMBEDDINGS = ROOT / "embeddings"
PROVENANCE = ROOT / "provenance"
LOGS = ROOT / "logs"


def paths(stem: str, seed: int) -> dict[str, Path]:
    name = f"{stem}_uce_seed{seed}"
    return {
        "output_path": EMBEDDINGS / f"{name}.npy",
        "barcode_path": EMBEDDINGS / f"{name}_barcodes.txt.gz",
        "progress_path": LOGS / f"{name}_progress.json",
        "metadata_path": PROVENANCE / f"{name}.json",
    }


def main() -> None:
    for directory in (EMBEDDINGS, PROVENANCE, LOGS):
        directory.mkdir(parents=True, exist_ok=True)
    checkpoint = ASSETS / "33l_8ep_1024t_1280.torch"
    device = torch.device("cuda")
    model = load_published_uce_model(checkpoint, device, official_float_padding_mask=True)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    common_settings = {
        "sample_size": 1024,
        "pad_length": 1536,
        "batch_size": 500,
        "workers": 8,
    }
    summaries: list[dict[str, object]] = []

    # Attach protein tokens generated directly from the assayed X. laevis
    # proteome.  Transformer weights remain untouched.  Native jobs run first
    # so the locked biological endpoints can be inspected while the ablation
    # jobs continue.
    native_token_path = ASSETS / "xla_pe_tokens.torch"
    native_tokens = torch.load(native_token_path, map_location="cpu", weights_only=True)
    model.pe_embedding = nn.Embedding.from_pretrained(native_tokens, freeze=True).to(device)
    del native_tokens
    torch.cuda.empty_cache()
    native_jobs = {
        "tail_native": PROCESSED / "tail_roc_epidermis_counts.h5ad",
        "limb_native": PROCESSED / "limb_tp63_epidermis_counts.h5ad",
    }
    for stem, input_path in native_jobs.items():
        _, _, genes = load_counts(input_path)
        gene_map = build_native_gene_map(
            genes,
            ASSETS / "xla_gene_symbol_to_embedding_ESM2.pt",
            ASSETS / "xla_to_chrom_pos.csv",
        )
        for seed in (42, 43):
            summaries.append(
                run_dataset(
                    model=model,
                    **common_settings,
                    input_path=input_path,
                    gene_map=gene_map,
                    seed=seed,
                    species="Xenopus laevis native full-gene zero-shot UCE",
                    **paths(stem, seed),
                )
            )
    (PROVENANCE / "native_cell_embeddings_complete.json").write_text(
        json.dumps({"complete": True, "jobs": len(summaries)}, indent=2) + "\n"
    )

    # Reload the released global protein-token table for the published
    # X. tropicalis-symbol ablation.  This is a token-table swap only; the
    # frozen transformer is identical to the native arm.
    del model
    torch.cuda.empty_cache()
    model = load_published_uce_model(checkpoint, device, official_float_padding_mask=True)
    collapsed_jobs = {
        "tail_tropicalis_collapsed": PROCESSED / "tail_roc_epidermis_tropicalis_collapsed_counts.h5ad",
        "limb_tropicalis_collapsed": PROCESSED / "limb_tp63_epidermis_tropicalis_collapsed_counts.h5ad",
    }
    for stem, input_path in collapsed_jobs.items():
        _, _, genes = load_counts(input_path)
        gene_map = build_published_gene_map(
            genes,
            ASSETS / "Xenopus_tropicalis.Xenopus_tropicalis_v9.1.gene_symbol_to_embedding_ESM2.pt",
            ASSETS / "species_offsets.pkl",
            ASSETS / "species_chrom.csv",
            "frog",
        )
        for seed in (42, 43):
            summaries.append(
                run_dataset(
                    model=model,
                    **common_settings,
                    input_path=input_path,
                    gene_map=gene_map,
                    seed=seed,
                    species="X. laevis collapsed to published X. tropicalis symbols",
                    **paths(stem, seed),
                )
            )
    (PROVENANCE / "uce_cell_embedding_summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n"
    )
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
