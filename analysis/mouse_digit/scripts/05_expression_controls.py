#!/usr/bin/env python3
"""Compare UCE competence transfer with strict shared-symbol controls."""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


PACKAGE = Path(__file__).resolve().parents[3]
AMPHIBIAN = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
ROOT = Path(os.environ.get("MOUSE_DIGIT_EXTENSION_ROOT", PACKAGE / "analysis" / "mouse_digit"))
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
HOMEOL = re.compile(r"\.(?:L|S)$", re.IGNORECASE)


def base_symbol(gene: str, xla: bool) -> str:
    value = str(gene).upper()
    return HOMEOL.sub("", value) if xla else value


def read(path: Path) -> tuple[sparse.csr_matrix, pd.DataFrame, np.ndarray]:
    obj = ad.read_h5ad(path)
    x = obj.layers["counts"] if "counts" in obj.layers else obj.X
    x = x.tocsr().astype(np.float64)
    return x, obj.obs.copy(), obj.var_names.astype(str).to_numpy()


def collapse(counts: sparse.csr_matrix, genes: np.ndarray, shared: np.ndarray, xla: bool) -> sparse.csr_matrix:
    lookup = {gene: index for index, gene in enumerate(shared)}
    rows, cols = [], []
    for row, gene in enumerate(genes):
        symbol = base_symbol(gene, xla)
        if symbol in lookup:
            rows.append(row)
            cols.append(lookup[symbol])
    matrix = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(genes), len(shared)))
    return (counts @ matrix).tocsr()


def lognorm(x: sparse.csr_matrix) -> sparse.csr_matrix:
    x = x.astype(np.float64).tocsr()
    totals = np.asarray(x.sum(axis=1)).ravel()
    totals[totals == 0] = 1
    result = sparse.diags(1e4 / totals) @ x
    result.data = np.log1p(result.data)
    return result.tocsr()


def l2(x):
    if sparse.issparse(x):
        norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
        norms[norms == 0] = 1
        return sparse.diags(1 / norms) @ x
    x = np.asarray(x, float)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def unit(x):
    x = np.asarray(x, float).ravel()
    return x / max(np.linalg.norm(x), 1e-12)


def reader(matrix, obs: pd.DataFrame) -> np.ndarray:
    x = l2(matrix)
    centroids = []
    for sample, frame in obs.loc[obs["condition"].eq("B")].groupby("sample", observed=True):
        stage = int(frame["stage"].iloc[0])
        if stage not in (52, 58):
            continue
        mask = obs.index.isin(frame.index)
        centroids.append((stage, unit(np.asarray(x[mask].mean(axis=0)).ravel())))
    early = unit(np.mean([v for stage, v in centroids if stage == 52], axis=0))
    late = unit(np.mean([v for stage, v in centroids if stage == 58], axis=0))
    return unit(early - late)


def score_libraries(matrix, metadata: pd.DataFrame, direction: np.ndarray) -> pd.DataFrame:
    score = np.asarray(l2(matrix) @ direction).ravel()
    frame = metadata[["library", "day", "outcome"]].copy()
    frame["score"] = score
    return frame.groupby(["library", "day", "outcome"], observed=True).score.median().reset_index(name="median_score")


def contrasts(primary: pd.DataFrame, confirmation: pd.DataFrame) -> list[dict]:
    rows = []
    for cohort, frame in (("GSE135985", primary), ("GSE293537_vs_GSE267446", confirmation)):
        for day, group in frame.groupby("day", observed=True):
            reg = group.loc[group.outcome.eq("regenerative"), "median_score"].mean()
            non = group.loc[group.outcome.eq("nonregenerative"), "median_score"].mean()
            rows.append({"cohort": cohort, "day": int(day), "P3_minus_P2": float(reg - non)})
    return rows


def summarize(name: str, source, primary, confirmation, limb_obs, primary_meta, confirmation_meta) -> dict:
    direction = reader(source, limb_obs)
    p = score_libraries(primary, primary_meta, direction)
    c = score_libraries(confirmation, confirmation_meta, direction)
    matched = contrasts(p, c)
    n = sum(row["P3_minus_P2"] > 0 for row in matched)
    sign_p = sum(math.comb(len(matched), k) for k in range(n, len(matched) + 1)) / (2 ** len(matched))
    return {
        "name": name,
        "shared_features": int(source.shape[1]),
        "primary_libraries": p.to_dict("records"),
        "confirmation_libraries": c.to_dict("records"),
        "matched_contrasts": matched,
        "positive_contrasts": int(n),
        "exact_one_sided_sign_p": float(sign_p),
        "mean_P3_minus_P2": float(np.mean([row["P3_minus_P2"] for row in matched])),
    }


def main() -> None:
    limb_counts, limb_obs, limb_genes = read(AMPHIBIAN / "data" / "processed" / "limb_tp63_epidermis_counts.h5ad")
    primary_counts, _, primary_genes = read(PROCESSED / "mouse_digit_uce_input.h5ad")
    confirmation_counts, _, confirmation_genes = read(PROCESSED / "mouse_digit_confirmation_uce_input.h5ad")
    primary_meta = pd.read_parquet(PROCESSED / "mouse_digit_metadata.parquet")
    confirmation_meta = pd.read_parquet(PROCESSED / "mouse_digit_confirmation_metadata.parquet")
    shared = np.asarray(sorted(
        {base_symbol(g, True) for g in limb_genes}
        & {base_symbol(g, False) for g in primary_genes}
        & {base_symbol(g, False) for g in confirmation_genes}
    ), dtype=str)
    limb = lognorm(collapse(limb_counts, limb_genes, shared, True))
    primary = lognorm(collapse(primary_counts, primary_genes, shared, False))
    confirmation = lognorm(collapse(confirmation_counts, confirmation_genes, shared, False))
    payload = {"direct_shared_symbol_expression": summarize(
        "direct_shared_symbol_expression", limb, primary, confirmation,
        limb_obs, primary_meta, confirmation_meta,
    )}
    svd = TruncatedSVD(n_components=128, random_state=20260715, n_iter=7)
    limb_svd = svd.fit_transform(limb)
    primary_svd = svd.transform(primary)
    confirmation_svd = svd.transform(confirmation)
    payload["source_only_SVD"] = summarize(
        "source_only_SVD", limb_svd, primary_svd, confirmation_svd,
        limb_obs, primary_meta, confirmation_meta,
    )
    pd.Series(shared).to_csv(RESULTS / "mouse_shared_gene_symbols.csv.gz", index=False, header=False, compression="gzip")
    (RESULTS / "expression_control_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
