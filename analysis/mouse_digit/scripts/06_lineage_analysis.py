#!/usr/bin/env python3
"""Test whether the mouse effect persists within broad target lineages."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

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


def cohort_effects(cohort: str, metadata: pd.DataFrame, scores: np.ndarray) -> list[dict]:
    frame = metadata[["library", "day", "outcome", "broad_lineage"]].copy()
    frame["score"] = scores
    library = (
        frame.groupby(["library", "day", "outcome", "broad_lineage"], observed=True)
        .agg(median_score=("score", "median"), n_cells=("score", "size"))
        .reset_index()
    )
    rows = []
    for (lineage, day), group in library.groupby(["broad_lineage", "day"], observed=True):
        if set(group["outcome"]) != {"regenerative", "nonregenerative"}:
            continue
        if group.groupby("outcome")["n_cells"].sum().min() < 20:
            continue
        reg = group.loc[group.outcome.eq("regenerative"), "median_score"].mean()
        non = group.loc[group.outcome.eq("nonregenerative"), "median_score"].mean()
        rows.append({
            "cohort": cohort,
            "broad_lineage": str(lineage),
            "day": int(day),
            "P3_minus_P2": float(reg - non),
            "regenerative_cells": int(group.loc[group.outcome.eq("regenerative"), "n_cells"].sum()),
            "nonregenerative_cells": int(group.loc[group.outcome.eq("nonregenerative"), "n_cells"].sum()),
        })
    return rows


def main() -> None:
    metadata = {
        "GSE135985": pd.read_parquet(PROCESSED / "mouse_digit_metadata.parquet"),
        "GSE293537_vs_GSE267446": pd.read_parquet(PROCESSED / "mouse_digit_confirmation_metadata.parquet"),
    }
    stems = {"GSE135985": "mouse_digit", "GSE293537_vs_GSE267446": "mouse_digit_confirmation"}
    payload = {"seeds": {}}
    for seed in (42, 43):
        direction = primary_analysis.competence_reader(seed)
        rows = []
        for cohort, meta in metadata.items():
            embedding = unit_rows(np.load(EMBEDDINGS / f"{stems[cohort]}_native_uce_seed{seed}.npy", mmap_mode="r"))
            rows.extend(cohort_effects(cohort, meta, embedding @ direction))
        table = pd.DataFrame(rows)
        summaries = []
        for lineage, group in table.groupby("broad_lineage", observed=True):
            n = len(group)
            positive = int((group.P3_minus_P2 > 0).sum())
            p = sum(math.comb(n, k) for k in range(positive, n + 1)) / (2 ** n)
            summaries.append({
                "broad_lineage": str(lineage),
                "eligible_matched_contrasts": int(n),
                "positive_contrasts": positive,
                "mean_P3_minus_P2": float(group.P3_minus_P2.mean()),
                "exact_one_sided_sign_p": float(p),
            })
        payload["seeds"][str(seed)] = {"contrasts": rows, "lineage_summary": summaries}
        table.to_csv(RESULTS / f"lineage_matched_contrasts_seed{seed}.csv", index=False)
    immune42 = next(x for x in payload["seeds"]["42"]["lineage_summary"] if x["broad_lineage"] == "immune")
    immune43 = next(x for x in payload["seeds"]["43"]["lineage_summary"] if x["broad_lineage"] == "immune")
    payload["immune_effect_reproduced"] = bool(
        immune42["positive_contrasts"] == immune42["eligible_matched_contrasts"] == 5
        and immune43["positive_contrasts"] == immune43["eligible_matched_contrasts"] == 5
    )
    (RESULTS / "lineage_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
