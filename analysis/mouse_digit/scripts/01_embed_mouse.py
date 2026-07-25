#!/usr/bin/env python3
"""Embed the frozen GSE135985 target with released mouse UCE tokens."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch


PACKAGE = Path(__file__).resolve().parents[3]
AMPHIBIAN = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
ROOT = Path(os.environ.get("MOUSE_DIGIT_EXTENSION_ROOT", PACKAGE / "analysis" / "mouse_digit"))
sys.path.insert(0, str(PACKAGE / "analysis" / "core_frog" / "scripts"))
sys.path.insert(0, str(PACKAGE / "src"))

from bmi_uce.uce_inference import load_published_uce_model  # noqa: E402
from uce_runtime import build_published_gene_map, run_dataset  # noqa: E402


EMBEDDINGS = ROOT / "embeddings"
LOGS = ROOT / "logs"
PROVENANCE = ROOT / "provenance"
MODEL_ASSETS = AMPHIBIAN / "assets"


def main() -> None:
    import anndata as ad

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_published_uce_model(
        AMPHIBIAN / "assets" / "33l_8ep_1024t_1280.torch",
        torch.device("cuda"),
        official_float_padding_mask=True,
    )
    records = {}
    inputs = {
        "primary": ROOT / "data" / "processed" / "mouse_digit_uce_input.h5ad",
        "confirmation": ROOT / "data" / "processed" / "mouse_digit_confirmation_uce_input.h5ad",
    }
    for cohort, input_path in inputs.items():
        if not input_path.exists():
            continue
        obj = ad.read_h5ad(input_path, backed="r")
        genes = obj.var_names.astype(str).to_numpy(copy=True)
        obj.file.close()
        gene_map = build_published_gene_map(
            genes,
            MODEL_ASSETS / "Mus_musculus.GRCm39.gene_symbol_to_embedding_ESM2.pt",
            MODEL_ASSETS / "species_offsets.pkl",
            MODEL_ASSETS / "species_chrom.csv",
            "mouse",
        )
        for seed in (42, 43):
            stem = "mouse_digit" if cohort == "primary" else "mouse_digit_confirmation"
            records[f"{cohort}_seed{seed}"] = run_dataset(
                model=model,
                input_path=input_path,
                gene_map=gene_map,
                output_path=EMBEDDINGS / f"{stem}_native_uce_seed{seed}.npy",
                barcode_path=EMBEDDINGS / f"{stem}_native_uce_seed{seed}_barcodes.txt.gz",
                progress_path=LOGS / f"{stem}_native_uce_seed{seed}_progress.json",
                metadata_path=PROVENANCE / f"{stem}_native_uce_seed{seed}.json",
                seed=seed,
                sample_size=1024,
                pad_length=1536,
                batch_size=96,
                workers=10,
                species="Mus musculus released UCE vocabulary",
            )
    (PROVENANCE / "embedding_manifest.json").write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
