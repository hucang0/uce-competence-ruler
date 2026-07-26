#!/usr/bin/env python3
"""Derive the small plotting inputs from the current analysis outputs."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import umap


ROOT = Path(__file__).resolve().parents[1]
FROG = ROOT / "analysis" / "core_frog" / "results"
MOUSE = ROOT / "analysis" / "mouse_digit" / "results"
SEEDS = (42, 43)


def unit(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm <= 0:
        raise RuntimeError("Cannot normalize a zero vector")
    return value / norm


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def source_centroids() -> None:
    metadata = pd.read_csv(FROG / "source_cell_scores.csv.gz")
    archived = json.loads((FROG / "representation_results.json").read_text())
    samples = metadata["sample"].astype(str)
    clusters = metadata["cluster"].astype(str)
    records = []
    for seed in SEEDS:
        key = f"native_full_gene_UCE_seed{seed}"
        matrix = np.asarray(
            np.load(ROOT / "embeddings" / f"tail_native_uce_seed{seed}.npy"),
            dtype=np.float64,
        )
        if matrix.shape != (len(metadata), 1280):
            raise RuntimeError(f"Unexpected tail embedding shape for seed {seed}: {matrix.shape}")
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-15)
        centroids = {}
        directions = {}
        for sample in sorted(samples.unique()):
            centroids[sample] = {}
            for group in ("Epidermis", "ROCs"):
                mask = samples.eq(sample).to_numpy() & clusters.eq(group).to_numpy()
                if not mask.any():
                    raise RuntimeError(f"{sample} has no {group} cells")
                centroids[sample][group] = unit(matrix[mask].mean(axis=0))
            directions[sample] = unit(
                centroids[sample]["ROCs"] - centroids[sample]["Epidermis"]
            )
        reader = unit(np.mean(np.stack(list(directions.values())), axis=0))
        reconstructed = matrix @ reader
        if np.max(np.abs(reconstructed - metadata[key].to_numpy())) > 1e-10:
            raise RuntimeError(f"Tail score reconstruction failed for seed {seed}")
        source_result = archived[key]["source"]
        for sample in sorted(samples.unique()):
            epidermis = float(centroids[sample]["Epidermis"] @ reader)
            roc = float(centroids[sample]["ROCs"] @ reader)
            counts = clusters.loc[samples.eq(sample)].value_counts()
            records.append(
                {
                    "library": sample,
                    "seed": seed,
                    "n_epidermis": int(counts.get("Epidermis", 0)),
                    "n_roc": int(counts.get("ROCs", 0)),
                    "epidermis_unit_centroid_coordinate": epidermis,
                    "roc_unit_centroid_coordinate": roc,
                    "roc_minus_epidermis_centroid_coordinate": roc - epidermis,
                    "library_direction_cosine_to_ensemble": float(
                        directions[sample] @ reader
                    ),
                    "loo_direction_cosine": float(
                        source_result["LOO_direction_cosines"][sample]
                    ),
                    "loo_roc_auroc": float(source_result["LOO_ROC_AUROCs"][sample]),
                    "loo_auroc_eligible": bool(
                        source_result["LOO_AUROC_eligibility"][sample]
                    ),
                }
            )
    pd.DataFrame(records).sort_values(["library", "seed"]).to_csv(
        FROG / "source_centroid_and_lolo_diagnostics.tsv",
        sep="\t",
        index=False,
        float_format="%.12g",
    )


def coordinates() -> None:
    for stem in ("tail", "limb"):
        matrix = np.load(ROOT / "embeddings" / f"{stem}_native_uce_seed42.npy", mmap_mode="r")
        xy = umap.UMAP(
            n_neighbors=30,
            min_dist=0.25,
            metric="cosine",
            random_state=20260715,
            low_memory=True,
        ).fit_transform(matrix)
        np.save(FROG / f"{stem}_native_uce_umap.npy", xy)


def reader_agreement() -> None:
    values = json.loads((MOUSE / "primary_results.json").read_text())[
        "reader_seed_cosines"
    ]
    write_json(
        FROG / "reader_seed_cosines.json",
        {
            "tail_organizer_query_direction_cosine_seed42_vs_seed43": float(
                values["tail_organizer"]
            ),
            "limb_competence_query_direction_cosine_seed42_vs_seed43": float(
                values["limb_competence"]
            ),
            "source": "analysis/mouse_digit/results/primary_results.json:reader_seed_cosines",
            "interpretation": (
                "Query-level direction agreement; no individual-cell or "
                "library coordinates are displayed."
            ),
        },
    )


def aer_abundance() -> None:
    cells = pd.read_csv(FROG / "limb_cell_scores.csv.gz")
    cells = cells.loc[cells["condition"].eq("B")].copy()
    stages = sorted(cells["stage"].astype(int).unique())
    fractions = {}
    for stage in stages:
        subset = cells.loc[cells["stage"].astype(int).eq(stage)]
        aer = int(subset["cluster"].eq("AER").sum())
        fractions[str(stage)] = {
            "aer_cells": aer,
            "all_cells": int(len(subset)),
            "fraction": aer / len(subset),
        }

    non_aer = cells.loc[cells["cluster"].ne("AER")].copy()
    sample_stage = (
        non_aer[["sample", "stage"]].drop_duplicates().set_index("sample")["stage"].astype(int)
    )
    samples = sorted(sample_stage.index)
    results = {}
    for seed in SEEDS:
        column = f"native_full_gene_UCE_seed{seed}"
        medians = non_aer.groupby("sample", observed=True)[column].median()

        def contrast(early: tuple[str, ...], late: tuple[str, ...]) -> float:
            return float(medians.loc[list(early)].mean() - medians.loc[list(late)].mean())

        observed_early = tuple(sample_stage.loc[sample_stage.eq(52)].index)
        observed_late = tuple(sample_stage.loc[sample_stage.eq(58)].index)
        observed = contrast(observed_early, observed_late)
        null = []
        for early in itertools.combinations(samples, len(observed_early)):
            remaining = [sample for sample in samples if sample not in early]
            for late in itertools.combinations(remaining, len(observed_late)):
                null.append(contrast(early, late))
        exceedance = int(np.sum(np.asarray(null) >= observed - 1e-12))
        results[column] = {
            "effect": observed,
            "exact_stage_label_p": exceedance / len(null),
            "exceedances": exceedance,
            "allocations": len(null),
        }
    write_json(
        FROG / "limb_aer_abundance_sensitivity.json",
        {
            "analysis": (
                "post hoc AER-abundance sensitivity within condition-B "
                "Tp63-positive limb epidermis"
            ),
            "source_file": "analysis/core_frog/results/limb_cell_scores.csv.gz",
            "inferential_unit": "deposited library",
            "aer_fraction_by_stage": fractions,
            "non_aer_stage52_minus_stage58": results,
            "scope": (
                "AER cells are excluded; other epidermal substates are not "
                "balanced. This sensitivity does not define a replacement "
                "reader or claim composition independence."
            ),
        },
    )


def main() -> None:
    FROG.mkdir(parents=True, exist_ok=True)
    source_centroids()
    coordinates()
    reader_agreement()
    aer_abundance()
    print("Prepared plotting inputs from current analysis outputs")


if __name__ == "__main__":
    main()
