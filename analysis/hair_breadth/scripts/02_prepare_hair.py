#!/usr/bin/env python3
"""Prepare GSE153596 without using age/wound labels in data-driven steps."""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.cluster import KMeans


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = PACKAGE / "analysis" / "hair_breadth"
RAW = ROOT / "data/raw/GSE153596/loom"
PROCESSED = ROOT / "data/processed"

SAMPLES = {
    "GSM4647785": (2, "unwounded", "developing", 1),
    "GSM4647786": (2, "unwounded", "developing", 2),
    "GSM4647787": (2, "unwounded", "developing", 3),
    "GSM4647788": (21, "unwounded", "homeostatic", 1),
    "GSM4647789": (21, "unwounded", "homeostatic", 2),
    "GSM4647790": (21, "unwounded", "homeostatic", 3),
    "GSM4647791": (2, "wounded", "regenerative", 1),
    "GSM4647792": (2, "wounded", "regenerative", 2),
    "GSM4647793": (2, "wounded", "regenerative", 3),
    "GSM4647794": (21, "wounded", "scarring", 1),
    "GSM4647795": (21, "wounded", "scarring", 2),
    "GSM4647796": (21, "wounded", "scarring", 3),
}

MARKERS = {
    "mesenchymal": ["Col1a1", "Col1a2", "Col3a1", "Dcn", "Lum", "Pdgfra", "Col5a1", "Col6a1"],
    "epithelial": ["Krt5", "Krt14", "Krt15", "Krt17", "Krt19", "Krt1", "Krt10", "Epcam", "Krt8", "Krt18"],
    "endothelial": ["Pecam1", "Cdh5", "Kdr", "Emcn", "Esam", "Klf2"],
    "immune": ["Ptprc", "Lyz2", "Csf1r", "Tyrobp", "Cd68", "Spi1", "Cd3d", "Ms4a1"],
    "mural": ["Rgs5", "Pdgfrb", "Cspg4", "Acta2", "Tagln", "Myh11"],
    "neural": ["Sox10", "S100b", "Plp1", "Mpz", "Sox2", "Fabp7"],
    "melanocyte": ["Pmel", "Dct", "Tyr", "Tyrp1", "Mlana", "Mitf"],
    "adipocyte": ["Adipoq", "Fabp4", "Plin1", "Lpl", "Cebpa"],
    "erythroid": ["Hba-a1", "Hba-a2", "Hbb-bs", "Hbb-bt", "Alas2", "Gypa"],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decompress_all() -> list[Path]:
    paths = []
    for compressed in sorted(RAW.glob("*.loom.gz")):
        output = compressed.with_suffix("")
        if not output.exists():
            with gzip.open(compressed, "rb") as source, output.open("wb") as target:
                shutil.copyfileobj(source, target, length=16 * 1024 * 1024)
        paths.append(output)
    if len(paths) != 12:
        raise RuntimeError(f"Expected 12 loom files, found {len(paths)}")
    return paths


def collapse_duplicate_symbols(data: ad.AnnData) -> ad.AnnData:
    symbols = data.var_names.astype(str)
    unique = pd.Index(pd.unique(symbols), name="gene_symbol")
    if len(unique) == len(symbols):
        return data
    lookup = {symbol: index for index, symbol in enumerate(unique)}
    mapping = sparse.csr_matrix(
        (
            np.ones(len(symbols), dtype=np.float32),
            (np.arange(len(symbols)), np.asarray([lookup[symbol] for symbol in symbols])),
        ),
        shape=(len(symbols), len(unique)),
    )
    collapsed = ad.AnnData(X=(data.X.tocsr() @ mapping).astype(np.float32))
    collapsed.obs = data.obs.copy()
    collapsed.var_names = unique
    return collapsed


def read_samples(paths: list[Path]) -> tuple[ad.AnnData, dict[str, object]]:
    datasets = []
    manifest = {}
    reference_genes: list[str] | None = None
    for path in paths:
        gsm = path.name.split("_")[0]
        if gsm not in SAMPLES:
            raise RuntimeError(f"Unexpected sample {gsm}")
        age, wound, phenotype, replicate = SAMPLES[gsm]
        data = sc.read_loom(path, sparse=True, X_name="")
        data.X = data.X.tocsr().astype(np.float32)
        original_genes = int(data.n_vars)
        data = collapse_duplicate_symbols(data)
        genes = data.var_names.astype(str).tolist()
        if reference_genes is None:
            reference_genes = genes
        elif genes != reference_genes:
            raise RuntimeError(f"Gene order differs for {gsm}")
        original_ids = data.obs_names.astype(str)
        data.obs_names = pd.Index([f"{gsm}|{value}" for value in original_ids], name="cell_id")
        data.obs["library"] = gsm
        # These fields are carried through to the evaluation metadata but are
        # never supplied to QC, clustering, lineage assignment, or sampling.
        data.obs["age"] = age
        data.obs["wound"] = wound
        data.obs["phenotype"] = phenotype
        data.obs["biological_replicate"] = replicate
        datasets.append(data)
        manifest[gsm] = {
            "file": path.name,
            "sha256_uncompressed": sha256(path),
            "cells_before_qc": int(data.n_obs),
            "genes_original": original_genes,
            "genes_after_symbol_collapse": int(data.n_vars),
        }
    return ad.concat(datasets, join="inner", merge="same", index_unique=None), manifest


def marker_indices(names: pd.Index, genes: list[str]) -> list[int]:
    lookup = {str(name).upper(): index for index, name in enumerate(names)}
    return [lookup[gene.upper()] for gene in genes if gene.upper() in lookup]


def annotate_blindly(data: ad.AnnData) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = data.copy()
    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)
    sc.pp.highly_variable_genes(work, n_top_genes=3000, flavor="seurat")
    sc.pp.pca(work, n_comps=50, use_highly_variable=True, random_state=153596)
    cluster = KMeans(n_clusters=16, random_state=153596, n_init=20).fit_predict(work.obsm["X_pca"])
    scores = {}
    for lineage, panel in MARKERS.items():
        indices = marker_indices(work.var_names, panel)
        if not indices:
            raise RuntimeError(f"No markers found for {lineage}")
        scores[lineage] = np.asarray(work.X[:, indices].mean(axis=1)).ravel()
    cell_scores = pd.DataFrame(scores, index=work.obs_names)
    cell_scores["blind_cluster"] = cluster
    cluster_scores = cell_scores.groupby("blind_cluster").mean()
    robust = cluster_scores.copy()
    for column in robust:
        median = float(cluster_scores[column].median())
        mad = float(np.median(np.abs(cluster_scores[column] - median)))
        robust[column] = (cluster_scores[column] - median) / max(1.4826 * mad, 1e-5)
    assignment = robust.idxmax(axis=1)
    obs = pd.DataFrame(index=work.obs_names)
    obs["blind_cluster"] = cluster.astype(str)
    obs["broad_lineage"] = pd.Series(cluster, index=work.obs_names).map(assignment).astype(str)
    for lineage, values in scores.items():
        obs[f"marker_{lineage}"] = values
    table = cluster_scores.copy()
    table.insert(0, "n_cells", pd.Series(cluster).value_counts().sort_index())
    table.insert(1, "broad_lineage", assignment)
    return obs, pd.concat([table, robust.add_prefix("robust_")], axis=1)


def proportional_equal_cap(obs: pd.DataFrame, cap: int = 700) -> np.ndarray:
    rng = np.random.default_rng(153596)
    selected = []
    for library, frame in obs.groupby("library", observed=True):
        positions = obs.index.get_indexer(frame.index)
        allocation = frame["blind_cluster"].value_counts(normalize=True)
        chosen: list[int] = []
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
    return np.asarray(sorted(selected), dtype=np.int64)


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (ROOT / "provenance").mkdir(parents=True, exist_ok=True)
    combined, input_manifest = read_samples(decompress_all())
    n_before = int(combined.n_obs)
    combined.var["mt"] = combined.var_names.astype(str).str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(combined, qc_vars=["mt"], percent_top=None, inplace=True, log1p=False)
    keep = (
        (combined.obs["n_genes_by_counts"] >= 200)
        & (combined.obs["n_genes_by_counts"] <= 6500)
        & (combined.obs["total_counts"] >= 500)
        & (combined.obs["pct_counts_mt"] <= 20)
    )
    combined = combined[keep].copy()
    if combined.obs.groupby("library", observed=True).size().min() < 700:
        raise RuntimeError("At least one library has fewer than the frozen 700-cell cap after QC")

    blind_obs, cluster_table = annotate_blindly(combined)
    combined.obs = combined.obs.join(blind_obs)
    cluster_table.to_csv(PROCESSED / "hair_blind_cluster_annotation.tsv", sep="\t")
    combined.obs.to_parquet(PROCESSED / "hair_all_qc_metadata.parquet")

    selected = proportional_equal_cap(combined.obs, cap=700)
    target = combined[selected].copy()
    target.X = target.X.tocsr().astype(np.float32)
    target.layers["counts"] = target.X.copy()
    metadata = target.obs.copy()
    metadata.to_parquet(PROCESSED / "hair_uce_metadata.parquet")
    target.obs = target.obs[["library", "blind_cluster", "broad_lineage"]].copy()
    target.uns.clear()
    target.obsm.clear()
    target.varm.clear()
    target.write_h5ad(PROCESSED / "hair_uce_input.h5ad", compression="gzip")

    payload = {
        "accession": "GSE153596",
        "target_labels_hidden_from_qc_clustering_lineage_assignment_and_sampling": True,
        "n_cells_before_qc": n_before,
        "n_cells_after_qc": int(combined.n_obs),
        "n_cells_for_uce": int(target.n_obs),
        "n_genes": int(target.n_vars),
        "cells_per_library_after_qc": combined.obs["library"].value_counts().sort_index().astype(int).to_dict(),
        "cells_per_library_for_uce": metadata["library"].value_counts().sort_index().astype(int).to_dict(),
        "broad_lineage_counts_for_uce": metadata["broad_lineage"].value_counts().sort_index().astype(int).to_dict(),
        "marker_panels": MARKERS,
        "input_files": input_manifest,
    }
    (ROOT / "provenance/hair_preparation_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
