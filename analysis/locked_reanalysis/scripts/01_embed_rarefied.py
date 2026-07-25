#!/usr/bin/env python3
"""Run the unchanged published UCE model on the locked rarefied matrices."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import torch

from locked_common import ROOT, load_config, resolve_root, verify_lock, write_json


PACKAGE = ROOT.parents[1]
AMPHIBIAN = PACKAGE
sys.path.insert(0, str(PACKAGE / "analysis" / "core_frog" / "scripts"))
sys.path.insert(0, str(PACKAGE / "src"))

from bmi_uce.uce_inference import load_published_uce_model  # noqa: E402
from uce_runtime import build_published_gene_map, run_dataset  # noqa: E402


def main() -> None:
    verified = verify_lock()
    config = load_config()
    embed = config["embedding"]
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("The locked embedding run requires CUDA")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    checkpoint = resolve_root(embed["model_checkpoint"])
    model = load_published_uce_model(
        checkpoint,
        device,
        official_float_padding_mask=bool(embed["official_float_padding_mask"]),
    )
    model_assets = resolve_root(embed["model_assets"])
    records = {}
    for cohort in ("primary", "confirmation"):
        input_path = ROOT / "data" / "processed" / f"mouse_digit_{cohort}_rarefied500.h5ad"
        obj = ad.read_h5ad(input_path, backed="r")
        genes = obj.var_names.astype(str).to_numpy(copy=True)
        obj.file.close()
        gene_map = build_published_gene_map(
            genes,
            model_assets / "Mus_musculus.GRCm39.gene_symbol_to_embedding_ESM2.pt",
            model_assets / "species_offsets.pkl",
            model_assets / "species_chrom.csv",
            embed["species_key"],
        )
        for seed in embed["seeds"]:
            stem = f"mouse_digit_{cohort}_rarefied500_uce_seed{seed}"
            records[f"{cohort}_seed{seed}"] = run_dataset(
                model=model,
                input_path=input_path,
                gene_map=gene_map,
                output_path=ROOT / "embeddings" / f"{stem}.npy",
                barcode_path=ROOT / "embeddings" / f"{stem}_barcodes.txt.gz",
                progress_path=ROOT / "logs" / f"{stem}_progress.json",
                metadata_path=ROOT / "provenance" / f"{stem}.json",
                seed=int(seed),
                sample_size=int(embed["sample_size"]),
                pad_length=int(embed["pad_length"]),
                batch_size=int(embed["batch_size"]),
                workers=int(embed["workers"]),
                species="Mus musculus released UCE vocabulary; locked 500-UMI input",
            )
    write_json(
        ROOT / "provenance" / "embedding_manifest.json",
        {
            "analysis_id": config["analysis_id"],
            "lock_verified_files": verified,
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "records": records,
        },
    )
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
