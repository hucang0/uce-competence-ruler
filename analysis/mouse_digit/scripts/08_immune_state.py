#!/usr/bin/env python3
"""Interpret the transferred competence score within mouse immune cells.

Cells are split above/below the within-library median of the seed-ensemble
UCE competence score.  Expression effects are therefore estimated within
each deposited library and cannot be created by an outcome or batch shift.
This analysis is descriptive: the genes help interpret the representation
score, whereas the pre-specified library-level outcome contrasts remain the
inferential endpoint.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


PACKAGE = Path(__file__).resolve().parents[3]
AMPHIBIAN = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
ROOT = Path(os.environ.get("MOUSE_DIGIT_EXTENSION_ROOT", PACKAGE / "analysis" / "mouse_digit"))
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

CURATED = [
    "Apoe", "C1qa", "C1qb", "C1qc", "Trem2", "Lpl", "Mrc1",
    "Il1b", "S100a8", "S100a9", "Cxcl2", "Ptgs2",
]
GENE_SETS = {
    "resolution_lipid_phagocyte": ["Apoe", "C1qa", "C1qb", "C1qc", "Trem2", "Lpl", "Mrc1"],
    "acute_inflammatory": ["Il1b", "S100a8", "S100a9", "Cxcl2", "Ptgs2"],
}


def lognorm(counts: sparse.spmatrix) -> sparse.csr_matrix:
    matrix = counts.tocsr().astype(np.float64)
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    totals[totals == 0] = 1.0
    normalized = sparse.diags(1e4 / totals) @ matrix
    normalized.data = np.log1p(normalized.data)
    return normalized.tocsr()


def analyse_cohort(name: str, h5ad_path: Path, score_path: Path) -> tuple[pd.DataFrame, dict]:
    obj = ad.read_h5ad(h5ad_path)
    scores = pd.read_csv(score_path).set_index("cell_id")
    if not obj.obs_names.equals(scores.index):
        scores = scores.loc[obj.obs_names]
    immune = scores["broad_lineage"].eq("immune").to_numpy()
    score = scores[["limb_competence_seed42", "limb_competence_seed43"]].mean(axis=1).to_numpy()
    counts = obj.layers["counts"] if "counts" in obj.layers else obj.X
    expression = lognorm(counts[immune])
    immune_scores = scores.loc[immune].copy()
    immune_scores["ensemble_score"] = score[immune]

    library_effects = []
    for library, frame in immune_scores.groupby("library", observed=True):
        positions = np.flatnonzero(immune_scores.index.isin(frame.index))
        values = frame["ensemble_score"].to_numpy()
        threshold = float(np.median(values))
        high = values > threshold
        low = values <= threshold
        effect = (
            np.asarray(expression[positions[high]].mean(axis=0)).ravel()
            - np.asarray(expression[positions[low]].mean(axis=0)).ravel()
        )
        library_effects.append((str(library), int(high.sum()), int(low.sum()), effect))

    genes = obj.var_names.astype(str).to_numpy()
    effects = np.stack([row[3] for row in library_effects])
    table = pd.DataFrame({
        "gene": genes,
        "mean_high_minus_low": effects.mean(axis=0),
        "median_high_minus_low": np.median(effects, axis=0),
        "positive_libraries": (effects > 0).sum(axis=0),
        "negative_libraries": (effects < 0).sum(axis=0),
        "eligible_libraries": effects.shape[0],
    }).sort_values("mean_high_minus_low", ascending=False)
    table.insert(0, "cohort", name)
    lookup = {gene.upper(): gene for gene in genes}
    indices = {gene.upper(): index for index, gene in enumerate(genes)}
    selected_rows = []
    for gene in CURATED:
        native = lookup.get(gene.upper())
        if native is None:
            continue
        selected_rows.append(table.loc[table.gene.eq(native)].iloc[0].to_dict())
    set_summaries = []
    for set_name, members in GENE_SETS.items():
        take = [indices[gene.upper()] for gene in members if gene.upper() in indices]
        library_values = effects[:, take].mean(axis=1)
        set_summaries.append({
            "gene_set": set_name,
            "genes_present": [genes[index] for index in take],
            "mean_high_minus_low": float(library_values.mean()),
            "positive_libraries": int((library_values > 0).sum()),
            "negative_libraries": int((library_values < 0).sum()),
            "eligible_libraries": int(len(library_values)),
            "library_effects": [
                {"library": row[0], "high_minus_low": float(value)}
                for row, value in zip(library_effects, library_values)
            ],
        })
    summary = {
        "cohort": name,
        "immune_cells": int(immune.sum()),
        "libraries": int(len(library_effects)),
        "library_cell_splits": [
            {"library": lib, "high_cells": hi, "low_cells": lo}
            for lib, hi, lo, _ in library_effects
        ],
        "curated_markers": selected_rows,
        "gene_set_summaries": set_summaries,
        "interpretation": (
            "Within-library descriptive association with the frozen UCE competence score; "
            "not an independent gene-level test or causal mechanism."
        ),
    }
    return table, summary


def main() -> None:
    cohorts = [
        (
            "primary_GSE135985",
            PROCESSED / "mouse_digit_uce_input.h5ad",
            RESULTS / "mouse_digit_cell_scores.csv.gz",
        ),
        (
            "confirmation_GSE293537_vs_GSE267446",
            PROCESSED / "mouse_digit_confirmation_uce_input.h5ad",
            RESULTS / "mouse_digit_confirmation_cell_scores.csv.gz",
        ),
    ]
    tables, summaries = [], []
    for cohort in cohorts:
        table, summary = analyse_cohort(*cohort)
        tables.append(table)
        summaries.append(summary)
    pd.concat(tables, ignore_index=True).to_csv(
        RESULTS / "immune_score_gene_associations.csv.gz", index=False, compression="gzip"
    )
    selected = pd.DataFrame([
        row for summary in summaries for row in summary["curated_markers"]
    ])
    selected.to_csv(RESULTS / "immune_score_curated_markers.csv", index=False)
    payload = {
        "analysis": "within-library median split of seed-ensemble UCE competence score in immune cells",
        "cohorts": summaries,
        "predeclared_interpretive_sets": GENE_SETS,
    }
    (RESULTS / "immune_state_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(selected[["cohort", "gene", "mean_high_minus_low", "positive_libraries", "negative_libraries"]].to_string(index=False))


if __name__ == "__main__":
    main()
