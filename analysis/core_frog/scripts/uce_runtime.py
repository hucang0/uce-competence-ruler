from __future__ import annotations

import gzip
import json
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


ROOT = Path(__file__).resolve().parents[3]


def public_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return path.name


@dataclass(frozen=True)
class GeneMap:
    source_columns: np.ndarray
    token_indices: np.ndarray
    chromosome_codes: np.ndarray
    starts: np.ndarray
    recognized_names: np.ndarray
    chrom_token_offset: int
    n_source_genes: int


def load_counts(path: Path) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    obj = ad.read_h5ad(path, backed="r")
    try:
        source = obj.layers["counts"] if "counts" in obj.layers else obj.X
        counts = source[:]
        barcodes = obj.obs_names.astype(str).to_numpy(copy=True)
        genes = obj.var_names.astype(str).to_numpy(copy=True)
    finally:
        obj.file.close()
    if not sparse.issparse(counts):
        counts = sparse.csr_matrix(np.asarray(counts))
    counts = counts.tocsr()
    counts.sort_indices()
    return counts, barcodes, genes


def _assemble(
    genes: Sequence[str],
    gene_to_token: dict[str, int],
    chromosome: pd.DataFrame,
    chrom_token_offset: int,
) -> GeneMap:
    columns: list[int] = []
    tokens: list[int] = []
    codes: list[int] = []
    starts: list[float] = []
    names: list[str] = []
    for column, original in enumerate(genes):
        gene = str(original).upper()
        if gene not in gene_to_token or gene not in chromosome.index:
            continue
        columns.append(column)
        tokens.append(gene_to_token[gene])
        codes.append(int(chromosome.at[gene, "chrom_code"]))
        starts.append(float(chromosome.at[gene, "start"]))
        names.append(str(original))
    if not columns:
        raise RuntimeError("No genes matched the requested UCE vocabulary")
    return GeneMap(
        source_columns=np.asarray(columns, dtype=np.int64),
        token_indices=np.asarray(tokens, dtype=np.int64),
        chromosome_codes=np.asarray(codes, dtype=np.int32),
        starts=np.asarray(starts, dtype=np.float64),
        recognized_names=np.asarray(names, dtype=str),
        chrom_token_offset=int(chrom_token_offset),
        n_source_genes=len(genes),
    )


def build_published_gene_map(
    genes: Sequence[str],
    protein_path: Path,
    offsets_path: Path,
    chromosome_path: Path,
    species: str,
) -> GeneMap:
    proteins = torch.load(protein_path, map_location="cpu", weights_only=False)
    protein_genes = [str(gene).upper() for gene in proteins]
    del proteins
    with offsets_path.open("rb") as handle:
        offset = int(pickle.load(handle)[species])
    gene_to_token = {gene: offset + idx for idx, gene in enumerate(protein_genes)}
    chromosome = pd.read_csv(chromosome_path)
    chromosome["spec_chrom"] = pd.Categorical(
        chromosome["species"] + "_" + chromosome["chromosome"].astype(str)
    )
    chromosome["chrom_code"] = chromosome["spec_chrom"].cat.codes.astype(int)
    chromosome = chromosome.loc[chromosome.species.eq(species)].copy()
    chromosome["gene_symbol"] = chromosome["gene_symbol"].astype(str).str.upper()
    chromosome = chromosome.drop_duplicates("gene_symbol").set_index("gene_symbol")
    return _assemble(genes, gene_to_token, chromosome, 143574)


def build_native_gene_map(genes: Sequence[str], protein_path: Path, chromosome_path: Path) -> GeneMap:
    proteins = torch.load(protein_path, map_location="cpu", weights_only=False)
    protein_genes = [str(gene).upper() for gene in proteins]
    del proteins
    gene_to_token = {gene: 4 + idx for idx, gene in enumerate(protein_genes)}
    chromosome = pd.read_csv(chromosome_path)
    levels = sorted(chromosome["chromosome"].astype(str).unique())
    level_to_code = {level: idx for idx, level in enumerate(levels)}
    chromosome["chrom_code"] = chromosome["chromosome"].astype(str).map(level_to_code).astype(int)
    chromosome["gene_symbol"] = chromosome["gene_symbol"].astype(str).str.upper()
    chromosome = chromosome.drop_duplicates("gene_symbol").set_index("gene_symbol")
    return _assemble(genes, gene_to_token, chromosome, 4 + len(protein_genes))


class CellSentenceDataset(Dataset):
    def __init__(
        self,
        counts: sparse.csr_matrix,
        gene_map: GeneMap,
        indices: np.ndarray,
        sample_size: int,
        pad_length: int,
        seed: int,
    ) -> None:
        self.counts = counts[:, gene_map.source_columns].tocsr()
        self.tokens = gene_map.token_indices
        self.chromosomes = gene_map.chromosome_codes
        self.starts = gene_map.starts
        self.chrom_offset = gene_map.chrom_token_offset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.sample_size = int(sample_size)
        self.pad_length = int(pad_length)
        self.seed = int(seed)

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
        weights = np.log1p(values)
        weights /= weights.sum()
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, cell]))
        sampled = rng.choice(local, size=self.sample_size, replace=True, p=weights)
        sampled_chrom = self.chromosomes[sampled]
        unique_chrom = np.unique(sampled_chrom)
        rng.shuffle(unique_chrom)
        sentence: list[int] = [3]
        for code in unique_chrom:
            block = sampled[sampled_chrom == code]
            block = block[np.argsort(self.starts[block], kind="stable")]
            sentence.append(int(code) + self.chrom_offset)
            sentence.extend(self.tokens[block].astype(int).tolist())
            sentence.append(2)
        if len(sentence) > self.pad_length:
            raise RuntimeError(f"Cell {cell} sentence length {len(sentence)} > {self.pad_length}")
        return np.asarray(sentence, dtype=np.int64), cell


def collate(batch: list[tuple[np.ndarray, int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    longest = max(len(sentence) for sentence, _ in batch)
    tokens = torch.zeros((len(batch), longest), dtype=torch.long)
    mask = torch.zeros((len(batch), longest), dtype=torch.float32)
    indices = torch.empty(len(batch), dtype=torch.long)
    for row, (sentence, cell) in enumerate(batch):
        length = len(sentence)
        tokens[row, :length] = torch.from_numpy(sentence)
        mask[row, :length] = 1
        indices[row] = cell
    return tokens, mask, indices


def run_dataset(
    *,
    model: nn.Module,
    input_path: Path,
    gene_map: GeneMap,
    output_path: Path,
    barcode_path: Path,
    progress_path: Path,
    metadata_path: Path,
    seed: int,
    sample_size: int,
    pad_length: int,
    batch_size: int,
    workers: int,
    species: str,
) -> dict[str, object]:
    counts, barcodes, _ = load_counts(input_path)
    n = counts.shape[0]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        embeddings = np.lib.format.open_memmap(output_path, mode="r+")
        if embeddings.shape != (n, 1280):
            raise ValueError(f"Unexpected output shape {embeddings.shape}")
    else:
        embeddings = np.lib.format.open_memmap(
            output_path, mode="w+", dtype=np.float32, shape=(n, 1280)
        )
    completed = 0
    if progress_path.exists():
        completed = int(json.loads(progress_path.read_text()).get("completed", 0))
    if completed >= n and metadata_path.exists():
        print(f"Reusing {public_path(output_path)}", flush=True)
        return json.loads(metadata_path.read_text())
    with gzip.open(barcode_path, "wt") as handle:
        for barcode in barcodes:
            handle.write(str(barcode) + "\n")
    dataset = CellSentenceDataset(
        counts, gene_map, np.arange(completed, n), sample_size, pad_length, seed
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers > 0 else None,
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
                progress_path.write_text(
                    json.dumps({"completed": done, "total": n, "cells_per_second": rate}, indent=2)
                )
                print(
                    f"[{species} seed {seed}] {done:,}/{n:,}; {rate:.2f} cells/s; "
                    f"ETA {(n-done)/max(rate,1e-9)/3600:.2f} h; "
                    f"GPU {torch.cuda.max_memory_allocated()/2**30:.1f} GiB",
                    flush=True,
                )
                last = now
    embeddings.flush()
    norms = np.linalg.norm(np.asarray(embeddings), axis=1)
    recognized = counts[:, gene_map.source_columns]
    detected = np.diff(recognized.indptr)
    metadata = {
        "input": public_path(input_path),
        "output": public_path(output_path),
        "species": species,
        "seed": seed,
        "n_cells": n,
        "n_source_genes": gene_map.n_source_genes,
        "n_recognized_genes": int(len(gene_map.source_columns)),
        "recognized_gene_fraction": float(len(gene_map.source_columns) / gene_map.n_source_genes),
        "median_detected_recognized_genes_per_cell": float(np.median(detected)),
        "cells_with_fewer_than_100_recognized_genes": int((detected < 100).sum()),
        "sample_size": sample_size,
        "pad_length": pad_length,
        "mean_embedding_norm": float(norms.mean()),
        "min_embedding_norm": float(norms.min()),
        "max_embedding_norm": float(norms.max()),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    progress_path.write_text(json.dumps({"completed": n, "total": n}, indent=2) + "\n")
    return metadata
