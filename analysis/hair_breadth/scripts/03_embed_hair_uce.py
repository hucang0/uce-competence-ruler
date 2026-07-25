#!/usr/bin/env python3
"""Embed the frozen GSE153596 target with released mouse UCE tokens."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anndata as ad
import torch


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("HAIR_BREADTH_ROOT", PACKAGE / "analysis/hair_breadth"))
AMPHIBIAN = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
WORKSPACE = Path(os.environ.get("BMI_UCE_WORKSPACE", PACKAGE))
sys.path.insert(0, str(PACKAGE / "analysis" / "core_frog" / "scripts"))
sys.path.insert(0, str(WORKSPACE / "src"))

from bmi_uce.uce_inference import load_published_uce_model  # noqa: E402
from uce_runtime import build_published_gene_map, run_dataset  # noqa: E402


def main() -> None:
    input_path = ROOT / "data/processed/hair_uce_input.h5ad"
    obj = ad.read_h5ad(input_path, backed="r")
    genes = obj.var_names.astype(str).to_numpy(copy=True)
    obj.file.close()
    model_assets = AMPHIBIAN / "assets"
    gene_map = build_published_gene_map(
        genes,
        model_assets / "Mus_musculus.GRCm39.gene_symbol_to_embedding_ESM2.pt",
        model_assets / "species_offsets.pkl",
        model_assets / "species_chrom.csv",
        "mouse",
    )
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_published_uce_model(
        AMPHIBIAN / "assets/33l_8ep_1024t_1280.torch",
        torch.device("cuda"),
        official_float_padding_mask=True,
    )
    records = {}
    for seed in (42, 43):
        records[str(seed)] = run_dataset(
            model=model,
            input_path=input_path,
            gene_map=gene_map,
            output_path=ROOT / f"embeddings/hair_native_uce_seed{seed}.npy",
            barcode_path=ROOT / f"embeddings/hair_native_uce_seed{seed}_barcodes.txt.gz",
            progress_path=ROOT / f"logs/hair_native_uce_seed{seed}_progress.json",
            metadata_path=ROOT / f"provenance/hair_native_uce_seed{seed}.json",
            seed=seed,
            sample_size=1024,
            pad_length=1536,
            batch_size=96,
            workers=10,
            species="Mus musculus released UCE vocabulary",
        )
    (ROOT / "provenance/hair_embedding_manifest.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(records, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
