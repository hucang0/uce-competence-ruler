from __future__ import annotations

import gzip
import json
import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .uce_model import TransformerModel


CHROM_TOKEN_OFFSET = 143574
PAD_TOKEN_INDEX = 0
CHROM_CLOSE_INDEX = 2
CLS_TOKEN_INDEX = 3


@dataclass(frozen=True)
class UCEGeneMap:
    source_columns: np.ndarray
    token_indices: np.ndarray
    chrom_codes: np.ndarray
    starts: np.ndarray
    recognized_gene_names: np.ndarray
    n_source_genes: int


def load_sparse_counts_and_metadata(
    h5ad_path: Path,
    counts_layer: str,
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    backed = ad.read_h5ad(h5ad_path, backed="r")
    try:
        var_names = backed.var_names.astype(str).to_numpy(copy=True)
        obs_names = backed.obs_names.astype(str).to_numpy(copy=True)
        source = backed.layers[counts_layer] if counts_layer in backed.layers else backed.X
        counts = source[:]
    finally:
        backed.file.close()
    if not sparse.issparse(counts):
        counts = sparse.csr_matrix(np.asarray(counts))
    counts = counts.tocsr()
    counts.sort_indices()
    return counts, obs_names, var_names


def build_mouse_gene_map(
    var_names: Sequence[str],
    mouse_protein_embeddings_path: Path,
    species_offsets_path: Path,
    species_chrom_path: Path,
) -> UCEGeneMap:
    protein_dict = torch.load(
        mouse_protein_embeddings_path,
        map_location="cpu",
        weights_only=False,
    )
    protein_genes = [str(gene).upper() for gene in protein_dict.keys()]
    del protein_dict
    with species_offsets_path.open("rb") as handle:
        offsets = pickle.load(handle)
    offset = int(offsets["mouse"])
    gene_to_token = {gene: offset + idx for idx, gene in enumerate(protein_genes)}

    chrom = pd.read_csv(species_chrom_path)
    # This categorical construction exactly follows the released UCE helper.
    chrom["spec_chrom"] = pd.Categorical(chrom["species"] + "_" + chrom["chromosome"].astype(str))
    chrom["chrom_code"] = chrom["spec_chrom"].cat.codes.astype(np.int32)
    chrom = chrom.loc[chrom["species"] == "mouse"].copy()
    chrom["gene_symbol"] = chrom["gene_symbol"].astype(str).str.upper()
    chrom = chrom.drop_duplicates("gene_symbol", keep="first").set_index("gene_symbol")

    source_columns: list[int] = []
    token_indices: list[int] = []
    chrom_codes: list[int] = []
    starts: list[float] = []
    recognized: list[str] = []
    for column, original in enumerate(var_names):
        gene = str(original).upper()
        if gene not in gene_to_token or gene not in chrom.index:
            continue
        source_columns.append(column)
        token_indices.append(gene_to_token[gene])
        chrom_codes.append(int(chrom.at[gene, "chrom_code"]))
        starts.append(float(chrom.at[gene, "start"]))
        recognized.append(str(original))

    if not source_columns:
        raise RuntimeError("No input genes matched the released UCE mouse vocabulary")
    return UCEGeneMap(
        source_columns=np.asarray(source_columns, dtype=np.int64),
        token_indices=np.asarray(token_indices, dtype=np.int64),
        chrom_codes=np.asarray(chrom_codes, dtype=np.int32),
        starts=np.asarray(starts, dtype=np.float64),
        recognized_gene_names=np.asarray(recognized, dtype=str),
        n_source_genes=len(var_names),
    )


class SparseCellSentenceDataset(Dataset):
    def __init__(
        self,
        counts: sparse.csr_matrix,
        gene_map: UCEGeneMap,
        cell_indices: np.ndarray,
        sample_size: int,
        pad_length: int,
        seed: int,
    ) -> None:
        self.counts = counts[:, gene_map.source_columns].tocsr()
        self.token_indices = gene_map.token_indices
        self.chrom_codes = gene_map.chrom_codes
        self.starts = gene_map.starts
        self.cell_indices = np.asarray(cell_indices, dtype=np.int64)
        self.sample_size = int(sample_size)
        self.pad_length = int(pad_length)
        self.seed = int(seed)

    def __len__(self) -> int:
        return int(self.cell_indices.size)

    def __getitem__(self, item: int) -> tuple[np.ndarray, int]:
        cell_idx = int(self.cell_indices[item])
        start = int(self.counts.indptr[cell_idx])
        end = int(self.counts.indptr[cell_idx + 1])
        nonzero_gene_idx = self.counts.indices[start:end]
        values = self.counts.data[start:end].astype(np.float64, copy=False)
        positive = values > 0
        nonzero_gene_idx = nonzero_gene_idx[positive]
        values = values[positive]
        if values.size == 0:
            raise RuntimeError(f"Cell {cell_idx} has no expressed UCE-recognized genes")

        weights = np.log1p(values)
        weights /= weights.sum()
        # A cell-index-derived RNG makes each embedding reproducible independent
        # of DataLoader worker count and resume position.
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, cell_idx]))
        sampled_local = rng.choice(
            nonzero_gene_idx,
            size=self.sample_size,
            replace=True,
            p=weights,
        )
        sampled_chroms = self.chrom_codes[sampled_local]
        unique_chroms = np.unique(sampled_chroms)
        rng.shuffle(unique_chroms)

        sentence: list[int] = [CLS_TOKEN_INDEX]
        for chrom_code in unique_chroms:
            local = sampled_local[sampled_chroms == chrom_code]
            local = local[np.argsort(self.starts[local], kind="stable")]
            sentence.append(int(chrom_code) + CHROM_TOKEN_OFFSET)
            sentence.extend(self.token_indices[local].astype(int).tolist())
            sentence.append(CHROM_CLOSE_INDEX)
        if len(sentence) > self.pad_length:
            raise RuntimeError(
                f"Cell {cell_idx} sentence length {len(sentence)} exceeds pad_length={self.pad_length}"
            )
        return np.asarray(sentence, dtype=np.int64), cell_idx


def collate_sentences(batch: list[tuple[np.ndarray, int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(sentence.size for sentence, _ in batch)
    tokens = torch.full((len(batch), max_len), PAD_TOKEN_INDEX, dtype=torch.long)
    mask = torch.zeros((len(batch), max_len), dtype=torch.float32)
    indices = torch.empty(len(batch), dtype=torch.long)
    for row, (sentence, cell_idx) in enumerate(batch):
        length = sentence.size
        tokens[row, :length] = torch.from_numpy(sentence)
        mask[row, :length] = 1.0
        indices[row] = cell_idx
    return tokens, mask, indices


def load_published_uce_model(
    checkpoint: Path,
    device: torch.device,
    official_float_padding_mask: bool,
) -> TransformerModel:
    print(f"[uce] Loading checkpoint with mmap: {checkpoint}", flush=True)
    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if "pe_embedding.weight" not in state:
        raise KeyError("Published checkpoint lacks pe_embedding.weight")
    model = TransformerModel(
        token_dim=5120,
        d_model=1280,
        nhead=20,
        d_hid=5120,
        nlayers=33,
        output_dim=1280,
        dropout=0.05,
        official_float_padding_mask=official_float_padding_mask,
    )
    model.pe_embedding = nn.Embedding.from_pretrained(
        state["pe_embedding.weight"],
        freeze=True,
    )
    incompatible = model.load_state_dict(state, strict=True, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint incompatibility: {incompatible}")
    del state
    model = model.eval().to(device)
    return model


def write_barcodes(path: Path, barcodes: np.ndarray) -> None:
    with gzip.open(path, "wt") as handle:
        for barcode in barcodes:
            handle.write(f"{barcode}\n")


def run_uce_inference(
    *,
    input_h5ad: Path,
    output_path: Path,
    metadata_path: Path,
    progress_path: Path,
    barcode_path: Path,
    checkpoint: Path,
    mouse_protein_embeddings: Path,
    species_offsets: Path,
    species_chrom: Path,
    counts_layer: str,
    sample_size: int,
    pad_length: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    official_float_padding_mask: bool,
    limit: int | None = None,
    force: bool = False,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("The published 33-layer UCE inference run requires CUDA")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[uce] Loading counts: {input_h5ad}", flush=True)
    counts, all_barcodes, var_names = load_sparse_counts_and_metadata(input_h5ad, counts_layer)
    n_total = counts.shape[0]
    n_target = min(n_total, int(limit)) if limit is not None else n_total
    barcodes = all_barcodes[:n_target]
    print(
        f"[uce] cells={n_target:,}/{n_total:,}; genes={counts.shape[1]:,}; nnz={counts.nnz:,}",
        flush=True,
    )
    gene_map = build_mouse_gene_map(
        var_names,
        mouse_protein_embeddings,
        species_offsets,
        species_chrom,
    )
    print(
        f"[uce] recognized genes={gene_map.source_columns.size:,}/{gene_map.n_source_genes:,} "
        f"({gene_map.source_columns.size / gene_map.n_source_genes:.1%})",
        flush=True,
    )

    if force:
        for path in (output_path, metadata_path, progress_path, barcode_path):
            if path.exists():
                path.unlink()
    if output_path.exists():
        embeddings = np.lib.format.open_memmap(output_path, mode="r+")
        if embeddings.shape != (n_target, 1280):
            raise ValueError(f"Existing output has shape {embeddings.shape}; expected {(n_target, 1280)}")
    else:
        embeddings = np.lib.format.open_memmap(
            output_path,
            mode="w+",
            dtype=np.float32,
            shape=(n_target, 1280),
        )
    completed = 0
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        completed = int(progress.get("completed", 0))
    if completed >= n_target and metadata_path.exists():
        print(f"[uce] Reusing complete output: {output_path}", flush=True)
        return json.loads(metadata_path.read_text())
    write_barcodes(barcode_path, barcodes)

    model = load_published_uce_model(checkpoint, device, official_float_padding_mask)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    cell_indices = np.arange(completed, n_target, dtype=np.int64)
    dataset = SparseCellSentenceDataset(
        counts=counts,
        gene_map=gene_map,
        cell_indices=cell_indices,
        sample_size=sample_size,
        pad_length=pad_length,
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_sentences,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    started = time.time()
    last_report = started
    processed_this_run = 0
    with torch.inference_mode():
        for batch_no, (tokens, mask, indices) in enumerate(loader, start=1):
            tokens = tokens.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            token_vectors = model.pe_embedding(tokens)
            token_vectors = nn.functional.normalize(token_vectors, dim=2).permute(1, 0, 2)
            _, batch_embeddings = model(token_vectors, mask)
            batch_np = batch_embeddings.float().cpu().numpy()
            index_np = indices.numpy()
            embeddings[index_np] = batch_np
            processed_this_run += index_np.size

            now = time.time()
            if batch_no == 1 or now - last_report >= 30 or completed + processed_this_run == n_target:
                elapsed = max(now - started, 1e-6)
                rate = processed_this_run / elapsed
                done = completed + processed_this_run
                eta_hours = (n_target - done) / max(rate, 1e-9) / 3600
                print(
                    f"[uce] {done:,}/{n_target:,} cells; {rate:.2f} cells/s; ETA {eta_hours:.2f} h; "
                    f"GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                    flush=True,
                )
                embeddings.flush()
                progress_path.write_text(
                    json.dumps(
                        {
                            "completed": done,
                            "n_target": n_target,
                            "elapsed_seconds_this_run": elapsed,
                            "cells_per_second": rate,
                        },
                        indent=2,
                    )
                )
                last_report = now

    embeddings.flush()
    norms = np.linalg.norm(np.asarray(embeddings), axis=1)
    metadata = {
        "input_h5ad": str(input_h5ad.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "output": str(output_path.resolve()),
        "n_cells": int(n_target),
        "n_source_cells": int(n_total),
        "n_source_genes": int(gene_map.n_source_genes),
        "n_recognized_genes": int(gene_map.source_columns.size),
        "recognized_gene_fraction": float(gene_map.source_columns.size / gene_map.n_source_genes),
        "sample_size": int(sample_size),
        "seed_scheme": f"SeedSequence([{seed}, cell_index])",
        "batch_size": int(batch_size),
        "official_float_padding_mask": bool(official_float_padding_mask),
        "embedding_dim": 1280,
        "mean_embedding_norm": float(norms.mean()),
        "min_embedding_norm": float(norms.min()),
        "max_embedding_norm": float(norms.max()),
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    progress_path.write_text(json.dumps({"completed": n_target, "n_target": n_target}, indent=2))
    print(f"[uce] complete: {output_path}", flush=True)
    return metadata
