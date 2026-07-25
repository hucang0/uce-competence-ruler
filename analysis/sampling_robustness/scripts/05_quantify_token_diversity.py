#!/usr/bin/env python3
"""Reproduce canonical token draws without model inference and export distinct-gene diversity."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
HERE = PACKAGE / "analysis" / "sampling_robustness"
sys.path.insert(0, str(PACKAGE / "analysis" / "core_frog" / "scripts"))
from uce_runtime import build_native_gene_map, load_counts


ASSETS = ROOT / "assets"
SEEDS = tuple(range(42, 52))


def qs(values: np.ndarray, prefix: str) -> dict[str, float]:
    q = np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        f"{prefix}_q05": float(q[0]),
        f"{prefix}_q25": float(q[1]),
        f"{prefix}_median": float(q[2]),
        f"{prefix}_q75": float(q[3]),
        f"{prefix}_q95": float(q[4]),
    }


def main() -> None:
    rows = []
    paths = {
        "tail": ROOT / "data/processed/tail_roc_epidermis_counts.h5ad",
        "limb": ROOT / "data/processed/limb_tp63_epidermis_counts.h5ad",
    }
    for dataset, path in paths.items():
        counts, _, genes = load_counts(path)
        gene_map = build_native_gene_map(
            genes,
            ASSETS / "xla_gene_symbol_to_embedding_ESM2.pt",
            ASSETS / "xla_to_chrom_pos.csv",
        )
        matrix = counts[:, gene_map.source_columns].tocsr()
        detected = np.empty(matrix.shape[0], dtype=int)
        for cell in range(matrix.shape[0]):
            left, right = matrix.indptr[cell : cell + 2]
            detected[cell] = int((matrix.data[left:right] > 0).sum())

        for seed in SEEDS:
            distinct = np.empty(matrix.shape[0], dtype=int)
            for cell in range(matrix.shape[0]):
                left, right = matrix.indptr[cell : cell + 2]
                values = matrix.data[left:right].astype(np.float64, copy=False)
                values = values[values > 0]
                weights = np.log1p(values)
                weights /= weights.sum()
                rng = np.random.default_rng(np.random.SeedSequence([seed, cell]))
                draw = rng.choice(len(values), size=1024, replace=True, p=weights)
                distinct[cell] = np.unique(draw).size
            rows.append(
                {
                    "dataset": dataset,
                    "method": "canonical_weighted_with_replacement",
                    "seed": seed,
                    "n_cells": matrix.shape[0],
                    "cells_detected_lt_1024": int((detected < 1024).sum()),
                    **qs(detected, "detected_recognized"),
                    **qs(distinct, "selected_distinct"),
                    "median_duplicate_fraction_of_1024": float(1 - np.median(distinct) / 1024),
                }
            )

        selected_unique = np.minimum(detected, 1024)
        for method in ("weighted_without_replacement", "top_expression_1024"):
            rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "seed": "deterministic_gene_count",
                    "n_cells": matrix.shape[0],
                    "cells_detected_lt_1024": int((detected < 1024).sum()),
                    **qs(detected, "detected_recognized"),
                    **qs(selected_unique, "selected_distinct"),
                    "median_duplicate_fraction_of_1024": 0.0,
                }
            )

    out = pd.DataFrame(rows)
    (HERE / "source_data").mkdir(parents=True, exist_ok=True)
    out.to_csv(HERE / "source_data/token_sampling_diversity.tsv", sep="\t", index=False)
    print(out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
