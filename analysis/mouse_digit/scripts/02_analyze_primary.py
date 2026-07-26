#!/usr/bin/env python3
"""Apply frozen amphibian readers to GSE135985 at deposited-library level."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats


PACKAGE = Path(__file__).resolve().parents[3]
AMPHIBIAN = PACKAGE
ROOT = PACKAGE / "analysis" / "mouse_digit"
sys.path.insert(0, str(PACKAGE / "analysis" / "core_frog" / "scripts"))
import importlib

analysis = importlib.import_module("03_analyze")

PROCESSED = ROOT / "data" / "processed"
EMBEDDINGS = ROOT / "embeddings"
RESULTS = ROOT / "results"
READERS = PACKAGE / "results" / "readers"
RESULTS.mkdir(parents=True, exist_ok=True)


def unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    return x / max(np.linalg.norm(x), 1e-12)


def competence_reader(seed: int) -> np.ndarray:
    obj = ad.read_h5ad(AMPHIBIAN / "data" / "processed" / "limb_tp63_epidermis_counts.h5ad", backed="r")
    obs = obj.obs.copy()
    obj.file.close()
    emb = unit_rows(np.load(AMPHIBIAN / "embeddings" / f"limb_native_uce_seed{seed}.npy", mmap_mode="r"))
    library_centroids = []
    for sample, frame in obs.loc[obs["condition"].eq("B")].groupby("sample", observed=True):
        stage = int(frame["stage"].iloc[0])
        if stage not in (52, 58):
            continue
        mask = obs.index.isin(frame.index)
        library_centroids.append((sample, stage, unit(emb[mask].mean(axis=0))))
    early = unit(np.mean([x[2] for x in library_centroids if x[1] == 52], axis=0))
    late = unit(np.mean([x[2] for x in library_centroids if x[1] == 58], axis=0))
    return unit(early - late)


def exact_within_time_p(frame: pd.DataFrame) -> tuple[float, float]:
    def statistic(labels: np.ndarray) -> float:
        temp = frame.assign(permuted=labels)
        effects = []
        for _, group in temp.groupby("day", observed=True):
            effects.append(group.loc[group.permuted == "regenerative", "median_score"].mean() - group.loc[group.permuted == "nonregenerative", "median_score"].mean())
        return float(np.mean(effects))

    observed_labels = frame["outcome"].to_numpy(str)
    observed = statistic(observed_labels)
    day_groups = []
    for _, group in frame.groupby("day", sort=True, observed=True):
        n_reg = int(group["outcome"].eq("regenerative").sum())
        indices = group.index.to_numpy()
        allocations = []
        for chosen in itertools.combinations(indices, n_reg):
            labels = {index: "nonregenerative" for index in indices}
            labels.update({index: "regenerative" for index in chosen})
            allocations.append(labels)
        day_groups.append(allocations)
    null = []
    for allocation_tuple in itertools.product(*day_groups):
        merged = {}
        for allocation in allocation_tuple:
            merged.update(allocation)
        labels = np.asarray([merged[index] for index in frame.index])
        null.append(statistic(labels))
    return observed, float(np.mean(np.asarray(null) >= observed - 1e-12))


def evaluate_reader(name: str, reader: np.ndarray, target: np.ndarray, metadata: pd.DataFrame) -> dict:
    scores = unit_rows(target) @ reader
    cells = metadata.copy()
    cells["score"] = scores
    library = (
        cells.groupby(["library", "day", "outcome", "amputation_level"], observed=True)
        .agg(median_score=("score", "median"), mean_score=("score", "mean"), n_cells=("score", "size"))
        .reset_index()
    )
    effect, pvalue = exact_within_time_p(library)
    lineage = (
        cells.groupby(["library", "day", "outcome", "broad_lineage"], observed=True)
        .agg(median_score=("score", "median"), n_cells=("score", "size"))
        .reset_index()
    )
    lineage_effects = []
    for lineage_name, group in lineage.groupby("broad_lineage", observed=True):
        if group["library"].nunique() < 4 or group.groupby("outcome")["library"].nunique().min() < 1:
            continue
        model = stats.linregress(
            group["outcome"].eq("regenerative").astype(float),
            group["median_score"],
        )
        reg = group.loc[group.outcome.eq("regenerative"), "median_score"].mean()
        non = group.loc[group.outcome.eq("nonregenerative"), "median_score"].mean()
        lineage_effects.append({"broad_lineage": str(lineage_name), "regenerative_minus_nonregenerative": float(reg - non), "libraries": int(group.library.nunique()), "cells": int(group.n_cells.sum()), "descriptive_r": float(model.rvalue)})
    return {
        "name": name,
        "time_adjusted_regenerative_minus_nonregenerative": effect,
        "exact_within_time_one_sided_p": pvalue,
        "libraries": library.to_dict("records"),
        "lineage_effects_descriptive": lineage_effects,
        "cell_scores": scores,
    }


def main() -> None:
    READERS.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_parquet(PROCESSED / "mouse_digit_metadata.parquet")
    source_obj = ad.read_h5ad(AMPHIBIAN / "data" / "processed" / "tail_roc_epidermis_counts.h5ad", backed="r")
    source_obs = source_obj.obs.copy()
    source_obj.file.close()
    payload = {}
    cell_table = metadata[["library", "day", "outcome", "amputation_level", "broad_lineage", "blind_cluster"]].copy()
    directions = {}
    for seed in (42, 43):
        source = np.load(AMPHIBIAN / "embeddings" / f"tail_native_uce_seed{seed}.npy", mmap_mode="r")
        organizer = analysis.fit_source_reader(source, source_obs).direction
        competence = competence_reader(seed)
        np.save(READERS / f"frog_limb_competence_reader_seed{seed}.npy", competence)
        directions[f"organizer_seed{seed}"] = organizer
        directions[f"competence_seed{seed}"] = competence
        target = np.load(EMBEDDINGS / f"mouse_digit_native_uce_seed{seed}.npy", mmap_mode="r")
        for reader_name, reader in (("tail_organizer", organizer), ("limb_competence", competence)):
            key = f"{reader_name}_seed{seed}"
            result = evaluate_reader(key, reader, target, metadata)
            cell_table[key] = result.pop("cell_scores")
            payload[key] = result
    payload["reader_seed_cosines"] = {
        "tail_organizer": float(np.dot(directions["organizer_seed42"], directions["organizer_seed43"])),
        "limb_competence": float(np.dot(directions["competence_seed42"], directions["competence_seed43"])),
    }
    for reader_name in ("tail_organizer", "limb_competence"):
        a = cell_table[f"{reader_name}_seed42"].to_numpy()
        b = cell_table[f"{reader_name}_seed43"].to_numpy()
        payload.setdefault("cell_score_seed_spearman_descriptive", {})[reader_name] = float(stats.spearmanr(a, b).statistic)
    payload["primary_direction_positive_both_seeds"] = bool(
        payload["limb_competence_seed42"]["time_adjusted_regenerative_minus_nonregenerative"] > 0
        and payload["limb_competence_seed43"]["time_adjusted_regenerative_minus_nonregenerative"] > 0
    )
    cell_table.to_csv(RESULTS / "mouse_digit_cell_scores.csv.gz", compression="gzip")
    (RESULTS / "primary_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
