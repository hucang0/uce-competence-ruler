#!/usr/bin/env python3
"""Generate full-gene canonical UCE embeddings for seeds 44--51 in an isolated folder."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from torch import nn


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
HERE = PACKAGE / "analysis" / "sampling_robustness"
WORKSPACE = Path(os.environ.get("BMI_UCE_WORKSPACE", PACKAGE))
sys.path.insert(0, str(PACKAGE / "analysis" / "core_frog" / "scripts"))
sys.path.insert(0, str(WORKSPACE / "src"))

from bmi_uce.uce_inference import load_published_uce_model
from uce_runtime import build_native_gene_map, load_counts, run_dataset


ASSETS = ROOT / "assets"
PROCESSED = ROOT / "data/processed"
OUT = HERE / "embeddings/canonical"
PROV = HERE / "provenance"
NEW_SEEDS = tuple(range(44, 52))
ALL_SEEDS = tuple(range(42, 52))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def out_paths(stem: str, seed: int) -> dict[str, Path]:
    name = f"{stem}_full_gene_canonical_seed{seed}"
    return {
        "output_path": OUT / f"{name}.npy",
        "barcode_path": OUT / f"{name}_barcodes.txt.gz",
        "progress_path": PROV / f"{name}_progress.json",
        "metadata_path": PROV / f"{name}_metadata.json",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PROV.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    checkpoint = ASSETS / "33l_8ep_1024t_1280.torch"
    device = torch.device("cuda")
    model = load_published_uce_model(checkpoint, device, official_float_padding_mask=True)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    native_tokens = torch.load(ASSETS / "xla_pe_tokens.torch", map_location="cpu", weights_only=True)
    model.pe_embedding = nn.Embedding.from_pretrained(native_tokens, freeze=True).to(device)
    del native_tokens
    torch.cuda.empty_cache()

    jobs = {
        "tail": PROCESSED / "tail_roc_epidermis_counts.h5ad",
        "limb": PROCESSED / "limb_tp63_epidermis_counts.h5ad",
    }
    maps = {}
    for stem, path in jobs.items():
        _, _, genes = load_counts(path)
        maps[stem] = build_native_gene_map(
            genes,
            ASSETS / "xla_gene_symbol_to_embedding_ESM2.pt",
            ASSETS / "xla_to_chrom_pos.csv",
        )

    summaries = []
    for seed in NEW_SEEDS:
        for stem, path in jobs.items():
            print(f"START canonical {stem} seed {seed}", flush=True)
            meta = run_dataset(
                model=model,
                input_path=path,
                gene_map=maps[stem],
                seed=seed,
                sample_size=1024,
                pad_length=1536,
                batch_size=500,
                workers=8,
                species=f"X. laevis {stem} native full-gene canonical",
                **out_paths(stem, seed),
            )
            summaries.append(meta)
            print(f"DONE canonical {stem} seed {seed}", flush=True)

    manifest = {
        "design": "full-gene canonical UCE; 1024 expression-weighted draws with replacement",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "native_tokens": str(ASSETS / "xla_pe_tokens.torch"),
        "native_tokens_sha256": sha256(ASSETS / "xla_pe_tokens.torch"),
        "all_seeds": list(ALL_SEEDS),
        "new_seeds_generated_here": list(NEW_SEEDS),
        "reused_external": {
            str(seed): {
                stem: str(ROOT / f"embeddings/{stem}_native_uce_seed{seed}.npy")
                for stem in jobs
            }
            for seed in (42, 43)
        },
        "new_jobs": summaries,
    }
    (PROV / "canonical_embedding_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps({"complete": True, "new_jobs": len(summaries)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
