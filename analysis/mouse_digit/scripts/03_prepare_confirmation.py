#!/usr/bin/env python3
"""Prepare the independent matched P2/P3 mouse digit confirmation cohort."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc


PACKAGE = Path(__file__).resolve().parents[3]
AMPHIBIAN = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
ROOT = Path(os.environ.get("MOUSE_DIGIT_EXTENSION_ROOT", PACKAGE / "analysis" / "mouse_digit"))
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PROVENANCE = ROOT / "provenance"
sys.path.insert(0, str(ROOT / "scripts"))
import importlib

primary_prep = importlib.import_module("00_prepare_primary")

SAMPLES = [
    ("GSE293537", "GSM8884811_P212dpa_BRI2450", 12, "nonregenerative", "P2"),
    ("GSE293537", "GSM8884812_P217dpa_BRI2272", 17, "nonregenerative", "P2"),
    ("GSE293537", "GSM8884813_P228dpa_BRI2282", 28, "nonregenerative", "P2"),
    ("GSE267446", "GSE267446_12dpa_BRI074", 12, "regenerative", "P3"),
    ("GSE267446", "GSE267446_17dpa_BRI231", 17, "regenerative", "P3"),
    ("GSE267446", "GSE267446_28dpa_BRI348", 28, "regenerative", "P3"),
]


def read_prefix(accession: str, prefix: str) -> ad.AnnData:
    directory = RAW / accession
    barcode_path = directory / f"{prefix}_barcodes.tsv.gz"
    feature_path = directory / f"{prefix}_features.tsv.gz"
    if not feature_path.exists():
        feature_path = directory / f"{prefix}_genes.tsv.gz"
    matrix_path = directory / f"{prefix}_matrix.mtx.gz"
    import scipy.io

    features = pd.read_csv(feature_path, sep="\t", header=None, dtype=str)
    barcodes = pd.read_csv(barcode_path, sep="\t", header=None, dtype=str)[0]
    matrix = scipy.io.mmread(matrix_path).tocsr().T.astype(np.float32)
    symbols = features[1] if features.shape[1] > 1 else features[0]
    data = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(index=pd.Index(barcodes.astype(str), name="barcode")),
        var=pd.DataFrame({"gene_id": features[0].astype(str).to_numpy()}, index=pd.Index(symbols.astype(str), name="gene_symbol")),
    )
    data.var_names_make_unique()
    return data


def main() -> None:
    rng = np.random.default_rng(293537)
    datasets = []
    counts_before = {}
    counts_after = {}
    for accession, prefix, day, outcome, level in SAMPLES:
        data = read_prefix(accession, prefix)
        library = prefix
        counts_before[library] = int(data.n_obs)
        data.obs_names = pd.Index([f"{library}|{barcode}" for barcode in data.obs_names], name="cell_id")
        data.obs["library"] = library
        data.obs["day"] = day
        data.obs["outcome"] = outcome
        data.obs["amputation_level"] = level
        data.var["mt"] = data.var_names.astype(str).str.upper().str.startswith("MT-")
        sc.pp.calculate_qc_metrics(data, qc_vars=["mt"], inplace=True, log1p=False)
        keep = (
            (data.obs["n_genes_by_counts"] >= 200)
            & (data.obs["n_genes_by_counts"] <= 6500)
            & (data.obs["total_counts"] >= 500)
            & (data.obs["pct_counts_mt"] <= 20)
        )
        data = data[keep].copy()
        counts_after[library] = int(data.n_obs)
        take = min(1000, data.n_obs)
        selected = np.sort(rng.choice(data.n_obs, take, replace=False))
        datasets.append(data[selected].copy())
    combined = ad.concat(datasets, join="outer", merge="same", fill_value=0, index_unique=None)
    blind_obs, cluster_table = primary_prep.annotate_blindly(combined)
    combined.obs = combined.obs.join(blind_obs)
    combined.X = combined.X.tocsr().astype(np.float32)
    combined.layers["counts"] = combined.X.copy()
    metadata = combined.obs.copy()
    metadata.to_parquet(PROCESSED / "mouse_digit_confirmation_metadata.parquet")
    cluster_table.to_csv(PROCESSED / "confirmation_blind_cluster_annotation.tsv", sep="\t")
    combined.obs = combined.obs[["library", "blind_cluster", "broad_lineage"]].copy()
    combined.uns.clear()
    combined.obsm.clear()
    combined.varm.clear()
    combined.write_h5ad(PROCESSED / "mouse_digit_confirmation_uce_input.h5ad", compression="gzip")
    manifest = {
        "p2_accession": "GSE293537",
        "p3_accessions": ["GSE267446", "GSE143888"],
        "matched_days": [12, 17, 28],
        "cells_before_qc": counts_before,
        "cells_after_qc": counts_after,
        "cells_for_uce": metadata["library"].value_counts().sort_index().to_dict(),
        "n_cells_for_uce": int(combined.n_obs),
        "n_genes_union": int(combined.n_vars),
        "outcome_and_time_hidden_from_subsampling_and_annotation": True,
    }
    (PROVENANCE / "confirmation_preparation_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
