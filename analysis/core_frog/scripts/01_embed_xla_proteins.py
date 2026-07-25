#!/usr/bin/env python
"""Embed assayed X. laevis proteins with the exact ESM2-15B UCE encoder."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import OrderedDict
from pathlib import Path

import esm
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
ASSETS = ROOT / "assets"
PROVENANCE = ROOT / "provenance"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--toks-per-batch", type=int, default=4096)
    parser.add_argument("--precision", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fasta = ASSETS / "xla_assayed_proteins.fasta"
    matrix_path = ASSETS / "xla_esm2_15b_mean.npy"
    progress_path = PROVENANCE / "xla_esm2_progress.json"
    output_path = ASSETS / "xla_gene_symbol_to_embedding_ESM2.pt"
    token_path = ASSETS / "xla_pe_tokens.torch"
    meta_path = PROVENANCE / "xla_esm2_embedding.json"
    if output_path.exists() and token_path.exists() and meta_path.exists() and not args.force:
        print(f"Reusing complete protein embeddings: {output_path}")
        return
    if args.force:
        for path in (matrix_path, progress_path, output_path, token_path, meta_path):
            path.unlink(missing_ok=True)

    dataset = esm.data.FastaBatchedDataset.from_file(str(fasta))
    labels = list(dataset.sequence_labels)
    sequences = [sequence[:1022] for sequence in dataset.sequence_strs]
    dataset = esm.data.FastaBatchedDataset(labels, sequences)
    if len(set(labels)) != len(labels):
        raise ValueError("Protein FASTA labels are not unique")
    rows_by_label = {label: row for row, label in enumerate(labels)}
    n = len(labels)
    if matrix_path.exists():
        matrix = np.lib.format.open_memmap(matrix_path, mode="r+")
        if matrix.shape != (n, 5120):
            raise ValueError(f"Existing matrix shape {matrix.shape}, expected {(n, 5120)}")
    else:
        matrix = np.lib.format.open_memmap(matrix_path, mode="w+", dtype=np.float32, shape=(n, 5120))
        matrix[:] = np.nan
        matrix.flush()

    model_name = "esm2_t48_15B_UR50D"
    checkpoint = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / f"{model_name}.pt"
    expected_bytes = 30_258_341_762
    if not checkpoint.exists() or checkpoint.stat().st_size != expected_bytes:
        raise RuntimeError(f"Incomplete ESM2-15B checkpoint: {checkpoint}")
    print(f"Loading {model_name} ({checkpoint.stat().st_size / 2**30:.1f} GiB)", flush=True)
    model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
    model = model.eval().requires_grad_(False)
    if args.precision == "float16":
        model = model.half()
    elif args.precision == "bfloat16":
        model = model.bfloat16()
    model = model.to(torch.device("cuda"))
    converter = alphabet.get_batch_converter(truncation_seq_length=1022)
    batches = dataset.get_batch_indices(args.toks_per_batch, extra_toks_per_seq=1)
    loader = DataLoader(dataset, collate_fn=converter, batch_sampler=batches, num_workers=0)
    complete = np.isfinite(np.asarray(matrix)[:, 0])
    started = time.time()
    newly_done = 0
    print(
        f"Proteins={n:,}; batches={len(batches):,}; already={complete.sum():,}; "
        f"token budget={args.toks_per_batch:,}; precision={args.precision}",
        flush=True,
    )
    with torch.inference_mode():
        for batch_no, (batch_labels, batch_sequences, tokens) in enumerate(loader, start=1):
            rows = np.asarray([rows_by_label[label] for label in batch_labels], dtype=int)
            if complete[rows].all():
                continue
            tokens = tokens.to("cuda", non_blocking=True)
            representations = model(tokens, repr_layers=[48], return_contacts=False)["representations"][48]
            for i, (label, sequence) in enumerate(zip(batch_labels, batch_sequences)):
                row = rows_by_label[label]
                length = min(1022, len(sequence))
                matrix[row] = representations[i, 1 : length + 1].mean(0).float().cpu().numpy()
                complete[row] = True
                newly_done += 1
            if batch_no == 1 or batch_no % 25 == 0 or complete.all():
                matrix.flush()
                elapsed = max(time.time() - started, 1e-9)
                rate = newly_done / elapsed
                remaining = int((~complete).sum())
                write_json(
                    progress_path,
                    {
                        "complete": int(complete.sum()),
                        "total": n,
                        "proteins_per_second_this_run": rate,
                        "eta_hours": remaining / max(rate, 1e-9) / 3600,
                        "last_batch": batch_no,
                    },
                )
                print(
                    f"[{batch_no:,}/{len(batches):,}] {complete.sum():,}/{n:,}; "
                    f"{rate:.2f} proteins/s; ETA {remaining / max(rate, 1e-9) / 3600:.2f} h; "
                    f"GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                    flush=True,
                )
    matrix.flush()
    if not np.isfinite(np.asarray(matrix)).all():
        raise RuntimeError("Protein embedding matrix is incomplete")

    protein_dict = OrderedDict(
        (label.upper(), torch.from_numpy(np.asarray(matrix[row]).copy()))
        for row, label in enumerate(labels)
    )
    torch.save(protein_dict, output_path)
    chrom = pd.read_csv(ASSETS / "xla_to_chrom_pos.csv")
    chromosome_levels = sorted(chrom["chromosome"].astype(str).unique())
    checkpoint_state = torch.load(
        ASSETS / "33l_8ep_1024t_1280.torch", map_location="cpu", weights_only=True, mmap=True
    )
    special = checkpoint_state["pe_embedding.weight"][:4].clone()
    del checkpoint_state
    proteins = torch.stack(list(protein_dict.values())).float()
    prior_state = torch.random.get_rng_state()
    torch.manual_seed(8355)  # NCBI taxonomy ID for X. laevis.
    chromosome_tokens = torch.normal(0, 1, size=(len(chromosome_levels), 5120))
    torch.random.set_rng_state(prior_state)
    token_table = torch.vstack([special.float(), proteins, chromosome_tokens]).contiguous()
    token_table.requires_grad_(False)
    torch.save(token_table, token_path)

    metadata = {
        "model": model_name,
        "layer": 48,
        "precision": args.precision,
        "representation": "mean residue representation",
        "max_residues": 1022,
        "n_proteins": n,
        "embedding_dim": 5120,
        "protein_fasta": str(fasta),
        "protein_fasta_sha256": sha256(fasta),
        "checkpoint_sha256": sha256(checkpoint),
        "protein_embeddings_sha256": sha256(output_path),
        "token_file_sha256": sha256(token_path),
        "gene_token_offset": 4,
        "chrom_token_offset": 4 + n,
        "n_chromosome_tokens": len(chromosome_levels),
        "chromosome_levels": chromosome_levels,
        "chromosome_seed": 8355,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "esm": esm.__version__,
    }
    write_json(meta_path, metadata)
    write_json(progress_path, {"complete": n, "total": n})
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
