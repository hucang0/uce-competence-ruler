#!/usr/bin/env python3
"""Score independent P2/P3 libraries and combine frozen matched contrasts."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


PACKAGE = Path(__file__).resolve().parents[3]
AMPHIBIAN = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
ROOT = Path(os.environ.get("MOUSE_DIGIT_EXTENSION_ROOT", PACKAGE / "analysis" / "mouse_digit"))
PROCESSED = ROOT / "data" / "processed"
EMBEDDINGS = ROOT / "embeddings"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
import importlib

primary_analysis = importlib.import_module("02_analyze_primary")


def unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def main() -> None:
    metadata = pd.read_parquet(PROCESSED / "mouse_digit_confirmation_metadata.parquet")
    primary = json.loads((RESULTS / "primary_results.json").read_text())
    payload = {"seeds": {}, "combined_matched_contrasts": {}}
    cell_table = metadata[["library", "day", "outcome", "amputation_level", "broad_lineage", "blind_cluster"]].copy()
    for seed in (42, 43):
        reader = primary_analysis.competence_reader(seed)
        target = unit_rows(np.load(EMBEDDINGS / f"mouse_digit_confirmation_native_uce_seed{seed}.npy", mmap_mode="r"))
        scores = target @ reader
        cell_table[f"limb_competence_seed{seed}"] = scores
        frame = metadata[["library", "day", "outcome", "amputation_level"]].copy()
        frame["score"] = scores
        library = (
            frame.groupby(["library", "day", "outcome", "amputation_level"], observed=True)
            .agg(median_score=("score", "median"), n_cells=("score", "size"))
            .reset_index()
        )
        matched = []
        for day, group in library.groupby("day", observed=True):
            reg = float(group.loc[group.outcome.eq("regenerative"), "median_score"].mean())
            non = float(group.loc[group.outcome.eq("nonregenerative"), "median_score"].mean())
            matched.append({"cohort": "GSE293537_vs_GSE267446", "day": int(day), "P3_minus_P2": reg - non})
        primary_library = pd.DataFrame(primary[f"limb_competence_seed{seed}"]["libraries"])
        primary_matched = []
        for day, group in primary_library.groupby("day", observed=True):
            reg = float(group.loc[group.outcome.eq("regenerative"), "median_score"].mean())
            non = float(group.loc[group.outcome.eq("nonregenerative"), "median_score"].mean())
            primary_matched.append({"cohort": "GSE135985", "day": int(day), "P3_minus_P2": reg - non})
        all_contrasts = primary_matched + matched
        n_positive = sum(row["P3_minus_P2"] > 0 for row in all_contrasts)
        sign_p = float(sum(__import__("math").comb(len(all_contrasts), k) for k in range(n_positive, len(all_contrasts) + 1)) / (2 ** len(all_contrasts)))
        cohort_summaries = []
        for cohort in sorted({row["cohort"] for row in all_contrasts}):
            values = [row["P3_minus_P2"] for row in all_contrasts if row["cohort"] == cohort]
            cohort_summaries.append({
                "cohort": cohort,
                "matched_times": int(len(values)),
                "mean_P3_minus_P2": float(np.mean(values)),
                "minimum_P3_minus_P2": float(np.min(values)),
                "maximum_P3_minus_P2": float(np.max(values)),
                "all_matched_times_positive": bool(all(value > 0 for value in values)),
            })
        payload["seeds"][str(seed)] = {
            "confirmation_libraries": library.to_dict("records"),
            "confirmation_matched_contrasts": matched,
            "positive_confirmation_contrasts": int(sum(row["P3_minus_P2"] > 0 for row in matched)),
            "all_five_matched_contrasts": all_contrasts,
            "positive_all_contrasts": int(n_positive),
            "exact_one_sided_sign_p_all_contrasts": sign_p,
            "independent_cohort_summaries": cohort_summaries,
        }
    payload["confirmation_positive_both_seeds"] = bool(
        all(row["P3_minus_P2"] > 0 for row in payload["seeds"]["42"]["confirmation_matched_contrasts"])
        and all(row["P3_minus_P2"] > 0 for row in payload["seeds"]["43"]["confirmation_matched_contrasts"])
    )
    payload["paper_mouse_rule_pass"] = bool(primary["primary_direction_positive_both_seeds"] and payload["confirmation_positive_both_seeds"])
    payload["inference_structure"] = {
        "independent_mouse_cohorts": 2,
        "repeated_matched_time_contrasts": 5,
        "primary_inference": "cohort-specific direction and effect size",
        "corroborating_inference": "exact sign consistency across repeated matched cohort-time contrasts",
        "mixed_cohort_random_effect_not_fit": "Only two cohort levels are available, which is insufficient for reliable random-effect variance estimation.",
    }
    cell_table.to_csv(RESULTS / "mouse_digit_confirmation_cell_scores.csv.gz", compression="gzip")
    (RESULTS / "confirmation_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
