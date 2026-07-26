#!/usr/bin/env python3
"""Rarefy every retained mouse cell to the locked pre-inference depth."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from locked_common import (
    ROOT,
    load_config,
    public_path,
    resolve_root,
    sha256,
    verify_lock,
    write_json,
)


def cell_rng(base_seed: int, cell_id: str) -> np.random.Generator:
    digest = hashlib.blake2b(
        f"{base_seed}|{cell_id}".encode("utf-8"), digest_size=16
    ).digest()
    words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)]
    return np.random.default_rng(np.random.SeedSequence([base_seed, *words]))


def rarefy_rows(
    counts: sparse.csr_matrix, cells: np.ndarray, depth: int, base_seed: int
) -> sparse.csr_matrix:
    counts = counts.tocsr()
    counts.sort_indices()
    data_parts: list[np.ndarray] = []
    index_parts: list[np.ndarray] = []
    indptr = np.zeros(counts.shape[0] + 1, dtype=np.int64)
    for row, cell_id in enumerate(cells):
        left, right = counts.indptr[row : row + 2]
        values = counts.data[left:right]
        columns = counts.indices[left:right]
        if np.any(values < 0) or np.any(values != np.rint(values)):
            raise RuntimeError(f"Noninteger or negative count in {cell_id}")
        values = values.astype(np.int64, copy=False)
        total = int(values.sum())
        if total < depth:
            raise RuntimeError(f"{cell_id} has {total} UMIs, below locked depth {depth}")
        rng = cell_rng(base_seed, str(cell_id))
        sampled = rng.multivariate_hypergeometric(values, depth, method="marginals")
        keep = sampled > 0
        data_parts.append(sampled[keep].astype(np.int32, copy=False))
        index_parts.append(columns[keep].astype(np.int32, copy=False))
        indptr[row + 1] = indptr[row] + int(keep.sum())
        if (row + 1) % 1000 == 0 or row + 1 == len(cells):
            print(f"rarefied {row + 1:,}/{len(cells):,} cells", flush=True)
    data = np.concatenate(data_parts) if data_parts else np.array([], dtype=np.int32)
    indices = np.concatenate(index_parts) if index_parts else np.array([], dtype=np.int32)
    result = sparse.csr_matrix((data, indices, indptr), shape=counts.shape, dtype=np.int32)
    totals = np.asarray(result.sum(axis=1)).ravel()
    if not np.all(totals == depth):
        raise RuntimeError("Rarefaction did not produce the exact locked depth")
    return result


def process(cohort: str, input_path: Path, metadata_path: Path, depth: int, seed: int) -> dict:
    obj = ad.read_h5ad(input_path)
    source = obj.layers["counts"] if "counts" in obj.layers else obj.X
    counts = source.tocsr()
    cells = obj.obs_names.astype(str).to_numpy()
    genes = obj.var_names.astype(str).to_numpy()
    metadata = pd.read_parquet(metadata_path)
    if not metadata.index.astype(str).equals(pd.Index(cells)):
        if set(metadata.index.astype(str)) != set(cells):
            raise RuntimeError(f"{cohort} H5AD and metadata cell IDs differ")
        metadata = metadata.loc[cells]
    original_totals = np.asarray(counts.sum(axis=1)).ravel()
    rare = rarefy_rows(counts, cells, depth, seed)
    obs = metadata.copy()
    obs.index = pd.Index(cells, name="cell_id")
    out = ad.AnnData(X=rare, obs=obs, var=obj.var.copy())
    out.layers["counts"] = rare.copy()
    out.uns["locked_rarefaction"] = {
        "depth": depth,
        "base_seed": seed,
        "sampling": "multivariate hypergeometric without replacement",
        "cell_rng": "BLAKE2b-128(base_seed|cell_id), little-endian uint32 SeedSequence",
        "input_path": public_path(input_path),
        "input_sha256": sha256(input_path),
    }
    output_path = ROOT / "data" / "processed" / f"mouse_digit_{cohort}_rarefied500.h5ad"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(output_path, compression="gzip")
    obj.file.close() if getattr(obj, "file", None) is not None else None
    return {
        "cohort": cohort,
        "input": public_path(input_path),
        "input_sha256": sha256(input_path),
        "metadata": public_path(metadata_path),
        "metadata_sha256": sha256(metadata_path),
        "output": public_path(output_path),
        "output_sha256": sha256(output_path),
        "n_cells": int(rare.shape[0]),
        "n_genes": int(rare.shape[1]),
        "depth": depth,
        "original_total_min": int(original_totals.min()),
        "original_total_median": float(np.median(original_totals)),
        "original_total_max": int(original_totals.max()),
        "rarefied_total_min": int(np.asarray(rare.sum(axis=1)).min()),
        "rarefied_total_max": int(np.asarray(rare.sum(axis=1)).max()),
    }


def main() -> None:
    verified = verify_lock()
    config = load_config()
    rare = config["rarefaction"]
    target = config["target"]
    records = []
    for cohort, input_key, metadata_key in (
        ("primary", "primary_h5ad", "primary_metadata"),
        ("confirmation", "confirmation_h5ad", "confirmation_metadata"),
    ):
        records.append(
            process(
                cohort,
                resolve_root(target[input_key]),
                resolve_root(target[metadata_key]),
                int(rare["depth_raw_umis_per_cell"]),
                int(rare["base_seed"]),
            )
        )
    payload = {
        "analysis_id": config["analysis_id"],
        "lock_verified_files": verified,
        "python": sys.version,
        "numpy": np.__version__,
        "anndata": ad.__version__,
        "records": records,
    }
    write_json(ROOT / "provenance" / "rarefaction_manifest.json", payload)
    print("Locked rarefaction complete")


if __name__ == "__main__":
    main()
