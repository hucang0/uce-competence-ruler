#!/usr/bin/env python3
"""Prepare the frozen GSE135985 mouse digit target without using outcomes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.cluster import KMeans


PACKAGE = Path(__file__).resolve().parents[3]
AMPHIBIAN = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
ROOT = Path(os.environ.get("MOUSE_DIGIT_EXTENSION_ROOT", PACKAGE / "analysis" / "mouse_digit"))
RAW = ROOT / "data" / "raw" / "GSE135985" / "processed"
PROCESSED = ROOT / "data" / "processed"
PROVENANCE = ROOT / "provenance"
PROCESSED.mkdir(parents=True, exist_ok=True)
PROVENANCE.mkdir(parents=True, exist_ok=True)

SAMPLES = {
    "2_Processed_10DPA": ("GSM4038977", 10, "regenerative"),
    "3_Processed_14DPA": ("GSM4038978", 14, "regenerative"),
    "4_Processed_14DPA_2": ("GSM4038979", 14, "regenerative"),
    "9_Processed_NonRegen_10DPA_1": ("GSM4038984", 10, "nonregenerative"),
    "10_Processed_NonRegen_10DPA_2": ("GSM4038985", 10, "nonregenerative"),
    "11_Processed_NonRegen_14DPA": ("GSM4038986", 14, "nonregenerative"),
}

MARKERS = {
    "mesenchymal": ["Col1a1", "Col1a2", "Col3a1", "Dcn", "Lum", "Pdgfra", "Col5a1", "Col6a1"],
    "epidermal": ["Krt5", "Krt14", "Krt15", "Krt17", "Krt19", "Krt1", "Krt10"],
    "endothelial": ["Pecam1", "Cdh5", "Kdr", "Emcn", "Esam", "Klf2"],
    "immune": ["Ptprc", "Lyz2", "Csf1r", "Tyrobp", "Cd68", "Spi1"],
    "mural": ["Rgs5", "Pdgfrb", "Cspg4", "Acta2", "Tagln", "Myh11"],
    "neural": ["Sox10", "S100b", "Plp1", "Mpz", "Sox2", "Fabp7"],
    "osteogenic": ["Sp7", "Runx2", "Bglap", "Ibsp", "Spp1", "Alpl"],
    "erythroid": ["Hba-a1", "Hba-a2", "Hbb-bs", "Hbb-bt", "Alas2", "Gypa"],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def marker_indices(names: pd.Index, genes: list[str]) -> list[int]:
    lookup = {}
    for index, name in enumerate(names.astype(str)):
        lookup.setdefault(name.upper(), index)
    return [lookup[g.upper()] for g in genes if g.upper() in lookup]


def annotate_blindly(data: ad.AnnData) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = data.copy()
    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)
    sc.pp.highly_variable_genes(work, n_top_genes=3000, flavor="seurat")
    sc.pp.pca(work, n_comps=50, use_highly_variable=True, random_state=135985)
    cluster = KMeans(n_clusters=16, random_state=135985, n_init=20).fit_predict(work.obsm["X_pca"])
    cell_scores = {}
    for label, panel in MARKERS.items():
        indices = marker_indices(work.var_names, panel)
        cell_scores[label] = np.asarray(work.X[:, indices].mean(axis=1)).ravel()
    score = pd.DataFrame(cell_scores, index=work.obs_names)
    score["blind_cluster"] = cluster
    cluster_score = score.groupby("blind_cluster").mean()
    robust = cluster_score.copy()
    for column in robust:
        median = float(cluster_score[column].median())
        mad = float(np.median(np.abs(cluster_score[column] - median)))
        robust[column] = (cluster_score[column] - median) / max(1.4826 * mad, 1e-5)
    assignment = robust.idxmax(axis=1)
    obs = pd.DataFrame(index=work.obs_names)
    obs["blind_cluster"] = cluster.astype(str)
    obs["broad_lineage"] = pd.Series(cluster, index=work.obs_names).map(assignment).astype(str)
    for label, values in cell_scores.items():
        obs[f"marker_{label}"] = values
    table = cluster_score.copy()
    table.insert(0, "n_cells", pd.Series(cluster).value_counts().sort_index())
    table.insert(1, "broad_lineage", assignment)
    return obs, pd.concat([table, robust.add_prefix("robust_")], axis=1)


def main() -> None:
    datasets = []
    checksums = {}
    for directory_name, (gsm, day, outcome) in SAMPLES.items():
        directory = RAW / directory_name
        data = sc.read_10x_mtx(directory, var_names="gene_symbols", make_unique=True)
        data.X = data.X.tocsr().astype(np.float32)
        data.obs_names = pd.Index([f"{gsm}|{barcode}" for barcode in data.obs_names], name="cell_id")
        data.obs["library"] = gsm
        # Outcome and time are carried through for evaluation but never supplied
        # to clustering, subsampling or UCE inference.
        data.obs["day"] = day
        data.obs["outcome"] = outcome
        data.obs["amputation_level"] = "P3" if outcome == "regenerative" else "P2"
        datasets.append(data)
        for path in directory.iterdir():
            if path.is_file() and not path.name.startswith("._"):
                checksums[str(path.relative_to(ROOT))] = sha256(path)
    combined = ad.concat(datasets, join="outer", merge="same", fill_value=0, index_unique=None)
    combined.var["mt"] = combined.var_names.astype(str).str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(combined, qc_vars=["mt"], inplace=True, log1p=False)
    keep = (
        (combined.obs["n_genes_by_counts"] >= 200)
        & (combined.obs["n_genes_by_counts"] <= 6500)
        & (combined.obs["total_counts"] >= 500)
        & (combined.obs["pct_counts_mt"] <= 20)
    )
    combined = combined[keep].copy()
    blind_obs, cluster_table = annotate_blindly(combined)
    combined.obs = combined.obs.join(blind_obs)
    cluster_table.to_csv(PROCESSED / "blind_cluster_annotation.tsv", sep="\t")
    combined.obs.to_csv(PROCESSED / "all_cell_metadata.tsv.gz", sep="\t", compression="gzip")

    # Equal cell budgets prevent the largest deposited library from dominating
    # compute or visualizations. Sampling is performed independently within
    # blind clusters and libraries, without access to outcome or time.
    rng = np.random.default_rng(135985)
    selected = []
    cap = min(700, int(combined.obs["library"].value_counts().min()))
    for library, frame in combined.obs.groupby("library", observed=True):
        positions = combined.obs_names.get_indexer(frame.index)
        allocation = frame["blind_cluster"].value_counts(normalize=True)
        chosen = []
        for cluster_name, fraction in allocation.items():
            pool = positions[frame["blind_cluster"].to_numpy() == cluster_name]
            take = min(len(pool), max(1, int(round(cap * fraction))))
            chosen.extend(rng.choice(pool, take, replace=False).tolist())
        if len(chosen) > cap:
            chosen = rng.choice(np.asarray(chosen), cap, replace=False).tolist()
        elif len(chosen) < cap:
            remaining = np.setdiff1d(positions, np.asarray(chosen), assume_unique=False)
            chosen.extend(rng.choice(remaining, cap - len(chosen), replace=False).tolist())
        selected.extend(chosen)
    selected = np.asarray(sorted(selected), dtype=np.int64)
    target = combined[selected].copy()
    target.X = target.X.tocsr().astype(np.float32)
    target.layers["counts"] = target.X.copy()
    metadata = target.obs.copy()
    metadata.to_parquet(PROCESSED / "mouse_digit_metadata.parquet")
    target.obs = target.obs[["library", "blind_cluster", "broad_lineage"]].copy()
    target.uns.clear()
    target.obsm.clear()
    target.varm.clear()
    target.write_h5ad(PROCESSED / "mouse_digit_uce_input.h5ad", compression="gzip")

    manifest = {
        "accession": "GSE135985",
        "n_cells_before_qc": int(sum(x.n_obs for x in datasets)),
        "n_cells_after_qc": int(combined.n_obs),
        "n_cells_for_uce": int(target.n_obs),
        "cells_per_library_for_uce": metadata["library"].value_counts().sort_index().to_dict(),
        "n_genes": int(target.n_vars),
        "outcome_and_time_hidden_from_preprocessing": True,
        "raw_file_sha256": checksums,
    }
    (PROVENANCE / "preparation_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
