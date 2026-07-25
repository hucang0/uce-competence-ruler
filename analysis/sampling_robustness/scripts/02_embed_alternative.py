#!/usr/bin/env python3
"""Generate full-gene UCE embeddings under two prespecified alternative token selectors.

These are method-sensitivity audits. They do not replace the checkpoint's canonical
expression-weighted, with-replacement inference distribution.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
HERE = PACKAGE / "analysis" / "sampling_robustness"
WORKSPACE = Path(os.environ.get("BMI_UCE_WORKSPACE", PACKAGE))
sys.path.insert(0, str(PACKAGE / "analysis" / "core_frog" / "scripts"))
sys.path.insert(0, str(WORKSPACE / "src"))

from bmi_uce.uce_inference import load_published_uce_model
from uce_runtime import build_native_gene_map, collate, load_counts


ASSETS = ROOT / "assets"
PROCESSED = ROOT / "data/processed"
OUT = HERE / "embeddings/alternative"
PROV = HERE / "provenance"
METHODS = ("weighted_without_replacement", "top_expression_1024")
SEEDS = (42, 43)


class AlternativeSentenceDataset(Dataset):
    def __init__(
        self,
        counts,
        gene_map,
        indices: np.ndarray,
        sample_size: int,
        pad_length: int,
        seed: int,
        method: str,
    ) -> None:
        if method not in METHODS:
            raise ValueError(method)
        self.counts = counts[:, gene_map.source_columns].tocsr()
        self.tokens = gene_map.token_indices
        self.chromosomes = gene_map.chromosome_codes
        self.starts = gene_map.starts
        self.chrom_offset = int(gene_map.chrom_token_offset)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.sample_size = int(sample_size)
        self.pad_length = int(pad_length)
        self.seed = int(seed)
        self.method = method

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int) -> tuple[np.ndarray, int]:
        cell = int(self.indices[item])
        left, right = self.counts.indptr[cell : cell + 2]
        local = self.counts.indices[left:right]
        values = self.counts.data[left:right].astype(np.float64, copy=False)
        positive = values > 0
        local, values = local[positive], values[positive]
        if values.size == 0:
            raise RuntimeError(f"Cell {cell} has no UCE-recognized expressed gene")
        n_take = min(self.sample_size, len(local))
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, cell]))

        if self.method == "weighted_without_replacement":
            weights = np.log1p(values)
            weights /= weights.sum()
            selected = rng.choice(local, size=n_take, replace=False, p=weights)
        else:
            # log1p is monotone, so ranking raw counts is identical. The local index is an explicit,
            # deterministic tie breaker. Seed affects chromosome-block order only.
            order = np.lexsort((local, -values))
            selected = local[order[:n_take]]

        selected_chrom = self.chromosomes[selected]
        unique_chrom = np.unique(selected_chrom)
        rng.shuffle(unique_chrom)
        sentence: list[int] = [3]
        for code in unique_chrom:
            block = selected[selected_chrom == code]
            block = block[np.argsort(self.starts[block], kind="stable")]
            sentence.append(int(code) + self.chrom_offset)
            sentence.extend(self.tokens[block].astype(int).tolist())
            sentence.append(2)
        if len(sentence) > self.pad_length:
            raise RuntimeError(f"Cell {cell} sentence length {len(sentence)} > {self.pad_length}")
        return np.asarray(sentence, dtype=np.int64), cell


def paths(dataset: str, method: str, seed: int) -> dict[str, Path]:
    stem = f"{dataset}_full_gene_{method}_seed{seed}"
    return {
        "output": OUT / f"{stem}.npy",
        "barcodes": OUT / f"{stem}_barcodes.txt.gz",
        "progress": PROV / f"{stem}_progress.json",
        "metadata": PROV / f"{stem}_metadata.json",
    }


def run_variant(
    *, model, input_path: Path, gene_map, dataset_name: str, method: str, seed: int
) -> dict[str, object]:
    p = paths(dataset_name, method, seed)
    counts, barcodes, _ = load_counts(input_path)
    n = counts.shape[0]
    p["output"].parent.mkdir(parents=True, exist_ok=True)
    p["progress"].parent.mkdir(parents=True, exist_ok=True)
    if p["output"].exists():
        embeddings = np.lib.format.open_memmap(p["output"], mode="r+")
        if embeddings.shape != (n, 1280):
            raise ValueError(f"Unexpected output shape {embeddings.shape}")
    else:
        embeddings = np.lib.format.open_memmap(
            p["output"], mode="w+", dtype=np.float32, shape=(n, 1280)
        )
    completed = 0
    if p["progress"].exists():
        completed = int(json.loads(p["progress"].read_text()).get("completed", 0))
    if completed >= n and p["metadata"].exists():
        print(f"Reusing {p['output'].name}", flush=True)
        return json.loads(p["metadata"].read_text())

    with gzip.open(p["barcodes"], "wt") as handle:
        for barcode in barcodes:
            handle.write(str(barcode) + "\n")
    ds = AlternativeSentenceDataset(
        counts, gene_map, np.arange(completed, n), 1024, 1536, seed, method
    )
    loader = DataLoader(
        ds,
        batch_size=500,
        shuffle=False,
        num_workers=8,
        collate_fn=collate,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    device = next(model.parameters()).device
    started = time.time()
    processed = 0
    last = started
    with torch.inference_mode():
        for batch_no, (tokens, mask, indices) in enumerate(loader, start=1):
            tokens = tokens.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            vectors = model.pe_embedding(tokens)
            vectors = nn.functional.normalize(vectors, dim=2).permute(1, 0, 2)
            _, output = model(vectors, mask)
            rows = indices.numpy()
            embeddings[rows] = output.float().cpu().numpy()
            processed += len(rows)
            now = time.time()
            if batch_no == 1 or now - last > 30 or completed + processed == n:
                elapsed = max(now - started, 1e-9)
                rate = processed / elapsed
                done = completed + processed
                embeddings.flush()
                p["progress"].write_text(
                    json.dumps(
                        {"completed": done, "total": n, "cells_per_second": rate}, indent=2
                    )
                )
                print(
                    f"[{dataset_name} {method} seed {seed}] {done:,}/{n:,}; "
                    f"{rate:.2f} cells/s; ETA {(n-done)/max(rate,1e-9)/3600:.2f} h; "
                    f"GPU {torch.cuda.max_memory_allocated()/2**30:.1f} GiB",
                    flush=True,
                )
                last = now

    embeddings.flush()
    recognized = counts[:, gene_map.source_columns].tocsr()
    detected = np.diff(recognized.indptr)
    selected_unique = np.minimum(detected, 1024)
    norms = np.linalg.norm(np.asarray(embeddings), axis=1)
    metadata = {
        "input": str(input_path),
        "output": str(p["output"]),
        "dataset": dataset_name,
        "selection_method": method,
        "seed": seed,
        "n_cells": n,
        "n_source_genes": int(gene_map.n_source_genes),
        "n_recognized_genes": int(len(gene_map.source_columns)),
        "sample_size_maximum": 1024,
        "replacement": False,
        "detected_recognized_q05_q25_median_q75_q95": np.quantile(
            detected, [0.05, 0.25, 0.5, 0.75, 0.95]
        ).tolist(),
        "selected_unique_q05_q25_median_q75_q95": np.quantile(
            selected_unique, [0.05, 0.25, 0.5, 0.75, 0.95]
        ).tolist(),
        "mean_embedding_norm": float(norms.mean()),
        "min_embedding_norm": float(norms.min()),
        "max_embedding_norm": float(norms.max()),
        "device": torch.cuda.get_device_name(0),
    }
    p["metadata"].write_text(json.dumps(metadata, indent=2) + "\n")
    p["progress"].write_text(json.dumps({"completed": n, "total": n}, indent=2) + "\n")
    return metadata


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PROV.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    model = load_published_uce_model(
        ASSETS / "33l_8ep_1024t_1280.torch",
        device,
        official_float_padding_mask=True,
    )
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
    for name, path in jobs.items():
        _, _, genes = load_counts(path)
        maps[name] = build_native_gene_map(
            genes,
            ASSETS / "xla_gene_symbol_to_embedding_ESM2.pt",
            ASSETS / "xla_to_chrom_pos.csv",
        )

    summaries = []
    for method in METHODS:
        for seed in SEEDS:
            for name, path in jobs.items():
                print(f"START alternative {method} {name} seed {seed}", flush=True)
                summaries.append(
                    run_variant(
                        model=model,
                        input_path=path,
                        gene_map=maps[name],
                        dataset_name=name,
                        method=method,
                        seed=seed,
                    )
                )
                print(f"DONE alternative {method} {name} seed {seed}", flush=True)
    (PROV / "alternative_embedding_manifest.json").write_text(
        json.dumps(
            {
                "scope": "secondary full-gene method-sensitivity audit",
                "methods": list(METHODS),
                "seeds": list(SEEDS),
                "jobs": summaries,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"complete": True, "jobs": len(summaries)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
