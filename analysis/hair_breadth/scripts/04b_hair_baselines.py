#!/usr/bin/env python3
"""Matched source-only, shared-symbol expression controls for the hair test."""
from __future__ import annotations

import itertools
import json
import os
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("HAIR_BREADTH_ROOT", PACKAGE / "analysis/hair_breadth"))
AMPHIBIAN = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
RESULTS = ROOT / "results"
HOMEOL = re.compile(r"\.(?:L|S)$", re.IGNORECASE)


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).ravel()
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def l2_rows(matrix):
    if sparse.issparse(matrix):
        norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
        norm[norm == 0] = 1
        return sparse.diags(1 / norm) @ matrix
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def lognorm(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    matrix = matrix.astype(np.float64).tocsr()
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    totals[totals == 0] = 1
    result = sparse.diags(1e4 / totals) @ matrix
    result.data = np.log1p(result.data)
    return result.tocsr()


def base_symbol(gene: str, xla: bool) -> str:
    value = str(gene).upper()
    return HOMEOL.sub("", value) if xla else value


def read_counts(path: Path) -> tuple[sparse.csr_matrix, pd.DataFrame, np.ndarray]:
    obj = ad.read_h5ad(path)
    matrix = obj.layers["counts"] if "counts" in obj.layers else obj.X
    result = matrix.tocsr().astype(np.float64), obj.obs.copy(), obj.var_names.astype(str).to_numpy()
    return result


def collapse(
    counts: sparse.csr_matrix, genes: np.ndarray, shared: np.ndarray, xla: bool
) -> sparse.csr_matrix:
    lookup = {gene: index for index, gene in enumerate(shared)}
    rows, columns = [], []
    for row, gene in enumerate(genes):
        symbol = base_symbol(gene, xla)
        if symbol in lookup:
            rows.append(row)
            columns.append(lookup[symbol])
    mapper = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, columns)), shape=(len(genes), len(shared))
    )
    return (counts @ mapper).tocsr()


def fit_reader(matrix, obs: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    x = l2_rows(matrix)
    centroids = []
    for sample, frame in obs.loc[obs.condition.astype(str).eq("B")].groupby("sample", observed=True):
        stage = int(frame.stage.iloc[0])
        if stage not in (52, 58):
            continue
        mask = obs["sample"].astype(str).eq(str(sample)).to_numpy()
        centroids.append((str(sample), stage, unit(np.asarray(x[mask].mean(axis=0)).ravel())))
    early = unit(np.mean([value for _, stage, value in centroids if stage == 52], axis=0))
    late = unit(np.mean([value for _, stage, value in centroids if stage == 58], axis=0))
    direction = unit(early - late)
    cell_score = np.asarray(x @ direction).ravel()
    rows = []
    for sample, stage, _ in centroids:
        mask = obs["sample"].astype(str).eq(sample).to_numpy()
        rows.append(
            {
                "sample": sample,
                "stage": stage,
                "median_score": float(np.median(cell_score[mask])),
                "n_cells": int(mask.sum()),
            }
        )
    return direction, pd.DataFrame(rows)


def exact_binary(values: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=str)
    positive = labels == "regenerative"
    observed = float(values[positive].mean() - values[~positive].mean())
    null = []
    for chosen in itertools.combinations(range(len(values)), int(positive.sum())):
        mask = np.zeros(len(values), dtype=bool)
        mask[list(chosen)] = True
        null.append(float(values[mask].mean() - values[~mask].mean()))
    return observed, float(np.mean(np.asarray(null) >= observed - 1e-12))


def score_target(
    name: str, matrix, obs: pd.DataFrame, direction: np.ndarray
) -> tuple[pd.DataFrame, dict[str, object]]:
    values = np.asarray(l2_rows(matrix) @ direction).ravel()
    frame = obs[["library", "age", "wound", "phenotype", "biological_replicate"]].copy()
    frame["score"] = values
    table = (
        frame.groupby(["library", "age", "wound", "phenotype", "biological_replicate"], observed=True)
        .agg(median_score=("score", "median"), n_cells=("score", "size"))
        .reset_index()
    )
    table.insert(0, "representation", name)
    wounded = table.loc[table.wound.eq("wounded")]
    effect, pvalue = exact_binary(wounded.median_score.to_numpy(), wounded.phenotype.to_numpy())
    reg = wounded.loc[wounded.phenotype.eq("regenerative"), "median_score"]
    scar = wounded.loc[wounded.phenotype.eq("scarring"), "median_score"]
    result = {
        "wounded_P2_minus_P21": effect,
        "exact_one_sided_p": pvalue,
        "complete_library_separation": bool(reg.min() > scar.max()),
    }
    return table, result


def main() -> None:
    source_counts, source_obs, source_genes = read_counts(
        AMPHIBIAN / "data/processed/limb_tp63_epidermis_counts.h5ad"
    )
    target_counts, target_obs_blind, target_genes = read_counts(
        ROOT / "data/processed/hair_uce_input.h5ad"
    )
    target_metadata = pd.read_parquet(ROOT / "data/processed/hair_uce_metadata.parquet")
    if target_obs_blind.index.astype(str).tolist() != target_metadata.index.astype(str).tolist():
        raise RuntimeError("Target counts and evaluation metadata are not aligned")
    shared = np.asarray(
        sorted(
            {base_symbol(gene, True) for gene in source_genes}
            & {base_symbol(gene, False) for gene in target_genes}
        ),
        dtype=str,
    )
    if len(shared) < 1000:
        raise RuntimeError(f"Only {len(shared)} shared symbols; baseline map is not valid")
    source = lognorm(collapse(source_counts, source_genes, shared, True))
    target = lognorm(collapse(target_counts, target_genes, shared, False))

    tables = []
    payload = {
        "shared_symbols": int(len(shared)),
        "target_labels_used_for_fit": False,
        "mapping_required": "shared upper-case gene symbols with Xenopus .L/.S homeolog collapse",
        "representations": {},
    }
    direct_reader, direct_source = fit_reader(source, source_obs)
    table, result = score_target("direct_shared_symbol_expression", target, target_metadata, direct_reader)
    result["source_library_score_sd"] = float(direct_source.median_score.std(ddof=1))
    result["effect_over_source_library_sd"] = float(
        result["wounded_P2_minus_P21"] / result["source_library_score_sd"]
    )
    payload["representations"]["direct_shared_symbol_expression"] = result
    tables.append(table)

    svd = TruncatedSVD(n_components=128, n_iter=7, random_state=153596)
    source_svd = svd.fit_transform(source)
    target_svd = svd.transform(target)
    svd_reader, svd_source = fit_reader(source_svd, source_obs)
    table, result = score_target("source_only_SVD_128", target_svd, target_metadata, svd_reader)
    result["source_library_score_sd"] = float(svd_source.median_score.std(ddof=1))
    result["effect_over_source_library_sd"] = float(
        result["wounded_P2_minus_P21"] / result["source_library_score_sd"]
    )
    payload["representations"]["source_only_SVD_128"] = result
    tables.append(table)

    pd.concat(tables, ignore_index=True).to_csv(
        RESULTS / "hair_baseline_library_scores.tsv", sep="\t", index=False
    )
    pd.Series(shared).to_csv(ROOT / "data/processed/hair_shared_symbols.tsv", sep="\t", index=False, header=False)
    (RESULTS / "hair_baseline_results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
