#!/usr/bin/env python3
"""Direction-only scoring of the two pooled adult WIHN libraries."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("HAIR_BREADTH_ROOT", PACKAGE / "analysis/hair_breadth"))
READER_ROOT = PACKAGE / "reproducibility/frozen_readers"


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).ravel()
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def l2_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def main() -> None:
    metadata = pd.read_parquet(ROOT / "data/processed/adult_wihn_uce_metadata.parquet")
    cell_table = metadata[["library", "outcome", "blind_cluster", "broad_lineage"]].copy()
    payload = {
        "status": "post_hoc_exploratory_direction_only",
        "no_biological_inference_p_value": True,
        "design_boundary": "one pooled library per outcome; 6-8 wounds pooled per analysis",
        "by_seed": {},
    }
    rng = np.random.default_rng(141814)
    resampling_rows = []
    for seed in (42, 43):
        embedding = np.load(ROOT / f"embeddings/adult_wihn_native_uce_seed{seed}.npy", mmap_mode="r")
        with gzip.open(ROOT / f"embeddings/adult_wihn_native_uce_seed{seed}_barcodes.txt.gz", "rt") as handle:
            barcodes = [line.rstrip("\n") for line in handle]
        if barcodes != metadata.index.astype(str).tolist():
            raise RuntimeError(f"Adult WIHN row alignment failed for seed {seed}")
        reader = unit(np.load(READER_ROOT / f"frog_limb_competence_reader_seed{seed}.npy"))
        score = l2_rows(embedding) @ reader
        cell_table[f"score_seed{seed}"] = score
        library = (
            pd.DataFrame({"library": metadata.library, "outcome": metadata.outcome, "score": score})
            .groupby(["library", "outcome"], observed=True)
            .agg(median_score=("score", "median"), n_cells=("score", "size"))
            .reset_index()
        )
        effect = float(
            library.loc[library.outcome.eq("regenerative"), "median_score"].iloc[0]
            - library.loc[library.outcome.eq("fibrotic"), "median_score"].iloc[0]
        )
        lineage = (
            pd.DataFrame(
                {
                    "library": metadata.library,
                    "outcome": metadata.outcome,
                    "broad_lineage": metadata.broad_lineage,
                    "score": score,
                }
            )
            .groupby(["library", "outcome", "broad_lineage"], observed=True)
            .agg(median_score=("score", "median"), n_cells=("score", "size"))
            .reset_index()
        )
        eligible = []
        differences = {}
        for name, frame in lineage.groupby("broad_lineage", observed=True):
            if frame.library.nunique() == 2 and frame.n_cells.min() >= 20:
                eligible.append(str(name))
                differences[str(name)] = float(
                    frame.loc[frame.outcome.eq("regenerative"), "median_score"].iloc[0]
                    - frame.loc[frame.outcome.eq("fibrotic"), "median_score"].iloc[0]
                )
        equal_lineage = float(np.mean([differences[name] for name in eligible]))
        for iteration in range(1000):
            medians = {}
            for outcome in ("regenerative", "fibrotic"):
                pool = np.flatnonzero(metadata.outcome.eq(outcome).to_numpy())
                medians[outcome] = float(np.median(score[rng.choice(pool, 300, replace=False)]))
            diff = medians["regenerative"] - medians["fibrotic"]
            resampling_rows.append({"seed": seed, "iteration": iteration, "effect": diff, "positive": diff > 0})
        payload["by_seed"][str(seed)] = {
            "regenerative_minus_fibrotic_pooled_library_median": effect,
            "direction_positive": bool(effect > 0),
            "eligible_equal_weight_lineages": eligible,
            "lineage_differences": differences,
            "equal_lineage_reweighted_difference": equal_lineage,
            "equal_lineage_direction_positive": bool(equal_lineage > 0),
            "libraries": library.to_dict("records"),
        }
    resampling = pd.DataFrame(resampling_rows)
    for seed in (42, 43):
        frame = resampling.loc[resampling.seed.eq(seed)]
        payload["by_seed"][str(seed)]["equal_cell_resampling_positive_fraction"] = float(frame.positive.mean())
        payload["by_seed"][str(seed)]["equal_cell_resampling_effect_q025_q975"] = [
            float(frame.effect.quantile(0.025)), float(frame.effect.quantile(0.975))
        ]
    whole_tissue = bool(
        all(payload["by_seed"][str(seed)]["direction_positive"] for seed in (42, 43))
    )
    equal_lineage = bool(
        all(payload["by_seed"][str(seed)]["equal_lineage_direction_positive"] for seed in (42, 43))
    )
    payload["whole_tissue_direction_positive_both_seeds"] = whole_tissue
    payload["equal_lineage_direction_positive_both_seeds"] = equal_lineage
    payload["descriptively_concordant"] = bool(whole_tissue and equal_lineage)
    payload["classification"] = (
        "composition_robust_descriptive_concordance"
        if whole_tissue and equal_lineage
        else "whole_tissue_composition_dependent"
        if whole_tissue
        else "no_descriptive_concordance"
    )
    cell_table.to_parquet(ROOT / "results/adult_wihn_cell_scores.parquet")
    resampling.to_csv(ROOT / "results/adult_wihn_equal_cell_resampling.tsv", sep="\t", index=False)
    (ROOT / "results/adult_wihn_results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
