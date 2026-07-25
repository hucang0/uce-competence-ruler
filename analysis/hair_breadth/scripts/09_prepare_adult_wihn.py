#!/usr/bin/env python3
"""Prepare the explicitly exploratory, single-pooled-library GSE141814 check."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import io, sparse


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("HAIR_BREADTH_ROOT", PACKAGE / "analysis/hair_breadth"))
RAW = ROOT / "data/raw/GSE141814"
PROCESSED = ROOT / "data/processed"

SAMPLES = {
    "GSM4213632": ("fibrotic", "GSM4213632_Fibroticbarcodes.tsv.gz", "GSM4213632_fibrotic_matrix.mtx.gz"),
    "GSM4213633": ("regenerative", "GSM4213633_Regenerativebarcodes.tsv.gz", "GSM4213633_regenerative_matrix.mtx.gz"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hair_helpers():
    path = ROOT / "scripts/02_prepare_hair.py"
    spec = importlib.util.spec_from_file_location("hair_prepare_helpers", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import hair preparation helpers")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    helper = hair_helpers()
    features = pd.read_csv(
        RAW / "GSE141814_features.tsv.gz", sep="\t", header=None, names=["ensembl", "symbol", "feature_type"]
    )
    datasets = []
    manifest = {}
    for gsm, (outcome, barcode_name, matrix_name) in SAMPLES.items():
        barcode_path = RAW / barcode_name
        matrix_path = RAW / matrix_name
        barcodes = pd.read_csv(barcode_path, sep="\t", header=None)[0].astype(str).tolist()
        with gzip.open(matrix_path, "rb") as handle:
            matrix = io.mmread(handle).tocsr().T.astype(np.float32)
        if matrix.shape != (len(barcodes), len(features)):
            raise RuntimeError(f"Shape mismatch for {gsm}: {matrix.shape}")
        data = ad.AnnData(X=matrix)
        data.var_names = pd.Index(features["symbol"].astype(str), name="gene_symbol")
        data.obs_names = pd.Index([f"{gsm}|{barcode}" for barcode in barcodes], name="cell_id")
        data = helper.collapse_duplicate_symbols(data)
        data.obs["library"] = gsm
        data.obs["outcome"] = outcome
        datasets.append(data)
        manifest[gsm] = {
            "outcome": outcome,
            "cells_before_qc": int(data.n_obs),
            "barcode_sha256": sha256(barcode_path),
            "matrix_sha256": sha256(matrix_path),
        }
    combined = ad.concat(datasets, join="inner", merge="same", index_unique=None)
    combined.var["mt"] = combined.var_names.astype(str).str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(combined, qc_vars=["mt"], percent_top=None, inplace=True, log1p=False)
    keep = (
        (combined.obs["n_genes_by_counts"] >= 200)
        & (combined.obs["n_genes_by_counts"] <= 6500)
        & (combined.obs["total_counts"] >= 500)
        & (combined.obs["pct_counts_mt"] <= 20)
    )
    combined = combined[keep].copy()
    blind_obs, cluster_table = helper.annotate_blindly(combined)
    combined.obs = combined.obs.join(blind_obs)
    cluster_table.to_csv(PROCESSED / "adult_wihn_blind_cluster_annotation.tsv", sep="\t")
    selected = helper.proportional_equal_cap(combined.obs, cap=700)
    target = combined[selected].copy()
    target.X = target.X.tocsr().astype(np.float32)
    target.layers["counts"] = target.X.copy()
    metadata = target.obs.copy()
    metadata.to_parquet(PROCESSED / "adult_wihn_uce_metadata.parquet")
    target.obs = target.obs[["library", "blind_cluster", "broad_lineage"]].copy()
    target.uns.clear()
    target.obsm.clear()
    target.varm.clear()
    target.write_h5ad(PROCESSED / "adult_wihn_uce_input.h5ad", compression="gzip")
    payload = {
        "status": "post_hoc_exploratory_not_a_pre_registered_gate",
        "accession": "GSE141814",
        "design": "one pooled fibrotic and one pooled regenerative library; 6-8 wounds pooled per analysis",
        "biological_inference_p_values_allowed": False,
        "outcome_hidden_from_qc_clustering_lineage_assignment_and_sampling": True,
        "n_cells_after_qc": int(combined.n_obs),
        "n_cells_for_uce": int(target.n_obs),
        "n_genes": int(target.n_vars),
        "cells_per_library_after_qc": combined.obs.library.value_counts().sort_index().astype(int).to_dict(),
        "cells_per_library_for_uce": metadata.library.value_counts().sort_index().astype(int).to_dict(),
        "inputs": manifest,
    }
    (ROOT / "provenance/adult_wihn_preparation_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
