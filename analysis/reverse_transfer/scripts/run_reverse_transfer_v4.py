#!/usr/bin/env python3
"""Rebuild the controlled mouse-to-frog reciprocity stress test for Version 4."""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
PACKAGE = SCRIPT.parents[3]
AMPHIBIAN = PACKAGE
LOCKED_EXTERNAL = PACKAGE / "analysis" / "locked_reanalysis"
CONFIG_PATH = ROOT / "config" / "reverse_transfer_v4.json"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
PROVENANCE = ROOT / "provenance"


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0:
        raise RuntimeError("Cannot normalize a zero or non-finite vector")
    return vector / norm


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0):
        raise RuntimeError("Embedding matrix contains zero or non-finite rows")
    return matrix / norms


def read_obs(path: Path) -> pd.DataFrame:
    obj = ad.read_h5ad(path, backed="r")
    try:
        return obj.obs.copy()
    finally:
        obj.file.close()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def serializable(value):
    if isinstance(value, dict):
        return {str(key): serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return public_path(value)
    return value


def public_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PACKAGE))
    except ValueError:
        return path.name


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(serializable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def input_paths(seeds: list[int]) -> dict[str, Path]:
    paths = {
        "mouse_metadata": (
            PACKAGE
            / "analysis/mouse_digit/data/processed/mouse_digit_metadata.parquet"
        ),
        "mouse_state_assignments": (
            PACKAGE
            / "analysis/locked_reanalysis/results/tables/"
            "primary_macrophage_state_assignments.csv.gz"
        ),
        "limb_h5ad": AMPHIBIAN / "data/processed/limb_tp63_epidermis_counts.h5ad",
        "tail_h5ad": AMPHIBIAN / "data/processed/tail_roc_epidermis_counts.h5ad",
        "limb_reference_weights": (
            PACKAGE
            / "analysis/locked_reanalysis/results/tables/"
            "limb_source_reference_weights.csv"
        ),
    }
    for seed in seeds:
        paths[f"mouse_embedding_seed{seed}"] = (
            LOCKED_EXTERNAL
            / f"embeddings/mouse_digit_primary_rarefied500_uce_seed{seed}.npy"
        )
        paths[f"mouse_barcodes_seed{seed}"] = (
            LOCKED_EXTERNAL
            / f"embeddings/mouse_digit_primary_rarefied500_uce_seed{seed}_barcodes.txt.gz"
        )
        paths[f"limb_embedding_seed{seed}"] = (
            AMPHIBIAN / f"embeddings/limb_native_uce_seed{seed}.npy"
        )
        paths[f"tail_embedding_seed{seed}"] = (
            AMPHIBIAN / f"embeddings/tail_native_uce_seed{seed}.npy"
        )
    missing = [
        f"{key}: {public_path(path)}"
        for key, path in paths.items()
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing reverse-transfer input(s):\n" + "\n".join(missing))
    return paths


def load_mouse_inputs(
    seed: int,
    paths: dict[str, Path],
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    metadata = pd.read_parquet(paths["mouse_metadata"])
    states = pd.read_csv(paths["mouse_state_assignments"]).set_index("cell_id")
    with gzip.open(paths[f"mouse_barcodes_seed{seed}"], "rt") as handle:
        barcodes = [line.rstrip("\n") for line in handle]
    expected = metadata.index.astype(str).tolist()
    if barcodes != expected or states.index.astype(str).tolist() != expected:
        raise RuntimeError(f"Mouse row alignment failed for seed {seed}")
    embedding = unit_rows(
        np.load(paths[f"mouse_embedding_seed{seed}"], mmap_mode="r")
    )
    if len(embedding) != len(metadata):
        raise RuntimeError(f"Mouse embedding row count failed for seed {seed}")
    return embedding, metadata, states


def mouse_library_centroids(
    embedding: np.ndarray,
    metadata: pd.DataFrame,
    states: pd.DataFrame,
    eligible_states: list[str],
) -> pd.DataFrame:
    rows = []
    for library, frame in metadata.groupby("library", sort=True, observed=True):
        state_means = []
        counts = {}
        for state in eligible_states:
            mask = (
                metadata["library"].astype(str).eq(str(library)).to_numpy()
                & states["macrophage_state"].astype(str).eq(state).to_numpy()
            )
            count = int(mask.sum())
            if count < 10:
                raise RuntimeError(
                    f"{library} has only {count} cells in required state {state}"
                )
            counts[f"n_{state}"] = count
            state_means.append(embedding[mask].mean(axis=0))
        rows.append(
            {
                "library": str(library),
                "day": int(frame["day"].iloc[0]),
                "outcome": str(frame["outcome"].iloc[0]),
                "amputation_level": str(frame["amputation_level"].iloc[0]),
                **counts,
                "centroid": unit(np.mean(state_means, axis=0)),
            }
        )
    result = pd.DataFrame(rows)
    if len(result) != 6:
        raise RuntimeError(f"Expected six mouse source libraries, found {len(result)}")
    return result


def fit_mouse_ruler(
    centroids: pd.DataFrame,
    regenerative_libraries: set[str] | None = None,
    held_out: str | None = None,
) -> np.ndarray:
    frame = centroids.copy()
    if held_out is not None:
        frame = frame.loc[frame["library"].ne(held_out)].copy()
    if regenerative_libraries is not None:
        frame["outcome"] = np.where(
            frame["library"].isin(regenerative_libraries),
            "regenerative",
            "nonregenerative",
        )
    design = np.column_stack(
        [
            np.ones(len(frame)),
            frame["day"].eq(14).astype(float).to_numpy(),
            frame["outcome"].eq("regenerative").astype(float).to_numpy(),
        ]
    )
    if np.linalg.matrix_rank(design) != 3:
        raise RuntimeError(f"Rank-deficient mouse ruler fit after omitting {held_out}")
    response = np.stack(frame["centroid"].to_list())
    coefficients = np.linalg.lstsq(design, response, rcond=None)[0]
    return unit(coefficients[2])


def exact_stage_test(frame: pd.DataFrame) -> dict:
    values = frame["coordinate"].to_numpy(float)
    stages = frame["stage"].to_numpy(int)
    n52 = int((stages == 52).sum())
    n56 = int((stages == 56).sum())
    observed = float(values[stages == 52].mean() - values[stages == 58].mean())
    all_indices = set(range(len(values)))
    null = []
    for chosen52 in itertools.combinations(range(len(values)), n52):
        index52 = set(chosen52)
        remaining = sorted(all_indices - index52)
        for chosen56 in itertools.combinations(remaining, n56):
            index56 = set(chosen56)
            index58 = sorted(all_indices - index52 - index56)
            null.append(
                float(values[list(index52)].mean() - values[index58].mean())
            )
    null_array = np.asarray(null)
    return {
        "stage52_minus_stage58": observed,
        "exact_one_sided_p": float(np.mean(null_array >= observed - 1e-12)),
        "allocations": int(len(null)),
    }


def exact_two_group_test(frame: pd.DataFrame) -> dict:
    values = frame["coordinate"].to_numpy(float)
    stages = frame["stage"].to_numpy(int)
    n52 = int((stages == 52).sum())
    observed = float(values[stages == 52].mean() - values[stages == 58].mean())
    null = []
    for chosen52 in itertools.combinations(range(len(values)), n52):
        index52 = set(chosen52)
        index58 = sorted(set(range(len(values))) - index52)
        null.append(
            float(values[list(index52)].mean() - values[index58].mean())
        )
    null_array = np.asarray(null)
    return {
        "stage52_minus_stage58": observed,
        "exact_one_sided_p": float(np.mean(null_array >= observed - 1e-12)),
        "allocations": int(len(null)),
    }


def exact_sign_flip(differences: np.ndarray) -> dict:
    differences = np.asarray(differences, dtype=np.float64)
    observed = float(differences.mean())
    null = [
        float(np.mean(differences * np.asarray(signs)))
        for signs in itertools.product([-1.0, 1.0], repeat=len(differences))
    ]
    return {
        "mean_difference": observed,
        "exact_one_sided_p": float(
            np.mean(np.asarray(null) >= observed - 1e-12)
        ),
        "sign_flips": int(len(null)),
    }


def limb_library_summaries(
    seed: int,
    ruler: np.ndarray,
    paths: dict[str, Path],
    obs: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    embedding = unit_rows(
        np.load(paths[f"limb_embedding_seed{seed}"], mmap_mode="r")
    )
    if len(embedding) != len(obs):
        raise RuntimeError(f"Limb row alignment failed for seed {seed}")
    coordinates = embedding @ ruler
    eligible = obs["condition"].astype(str).eq("B")
    rows = []
    for sample, frame in obs.loc[eligible].groupby(
        "sample", sort=True, observed=True
    ):
        mask = (
            eligible.to_numpy()
            & obs["sample"].astype(str).eq(str(sample)).to_numpy()
        )
        rows.append(
            {
                "seed": seed,
                "sample": str(sample),
                "stage": int(frame["stage"].iloc[0]),
                "n_cells": int(mask.sum()),
                "coordinate": float(np.median(coordinates[mask])),
            }
        )
    table = pd.DataFrame(rows)
    test = exact_stage_test(table)
    stage_means = (
        table.groupby("stage", observed=True)["coordinate"].mean().to_dict()
    )
    result = {
        **test,
        "stage_group_means": {
            str(stage): float(value) for stage, value in stage_means.items()
        },
        "strict_order_52_gt_56_gt_58": bool(
            stage_means[52] > stage_means[56] > stage_means[58]
        ),
        "libraries": int(len(table)),
    }
    return result, table


def epidermal_family(cluster: pd.Series) -> pd.Series:
    text = cluster.astype(str)
    family = pd.Series(pd.NA, index=cluster.index, dtype="string")
    family.loc[text.str.startswith("Tp63+ Basal")] = "basal"
    family.loc[text.str.startswith("Tp63+ Znf750+")] = "znf750"
    return family


def composition_standardized_limb(
    seed: int,
    ruler: np.ndarray,
    paths: dict[str, Path],
    raw_obs: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    obs = raw_obs.reset_index(drop=False).rename(columns={"index": "cell_id"})
    embedding = unit_rows(
        np.load(paths[f"limb_embedding_seed{seed}"], mmap_mode="r")
    )
    obs["family"] = epidermal_family(obs["cluster"])
    eligible = (
        obs["condition"].astype(str).eq("B")
        & obs["stage"].astype(int).isin([52, 58])
        & obs["cluster"].astype(str).ne("AER")
        & obs["family"].notna()
        & obs["CellCyclePhase"].astype(str).isin(["G1", "S", "G2M"])
    )
    selected = obs.loc[eligible].copy()
    selected["stage"] = selected["stage"].astype(int)
    selected["stratum"] = (
        selected["family"].astype(str)
        + "__"
        + selected["CellCyclePhase"].astype(str)
    )
    weights = pd.read_csv(paths["limb_reference_weights"]).set_index("stratum")[
        "reference_weight"
    ]
    rows = []
    for library in sorted(selected["sample"].astype(str).unique()):
        weighted = np.zeros(embedding.shape[1], dtype=np.float64)
        counts = {}
        for stratum, weight in weights.items():
            mask = (
                selected["sample"].astype(str).eq(library)
                & selected["stratum"].astype(str).eq(stratum)
            )
            indices = selected.index[mask].to_numpy(int)
            if len(indices) < 5:
                raise RuntimeError(
                    f"{library} has only {len(indices)} cells in {stratum}"
                )
            counts[f"n_{stratum}"] = int(len(indices))
            weighted += float(weight) * embedding[indices].mean(axis=0)
        centroid = unit(weighted)
        rows.append(
            {
                "seed": seed,
                "sample": library,
                "stage": int(
                    selected.loc[
                        selected["sample"].astype(str).eq(library), "stage"
                    ].iloc[0]
                ),
                "coordinate": float(centroid @ ruler),
                **counts,
            }
        )
    table = pd.DataFrame(rows)
    return {**exact_two_group_test(table), "libraries": int(len(table))}, table


def tail_library_summaries(
    seed: int,
    ruler: np.ndarray,
    paths: dict[str, Path],
    obs: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    embedding = unit_rows(
        np.load(paths[f"tail_embedding_seed{seed}"], mmap_mode="r")
    )
    if len(embedding) != len(obs):
        raise RuntimeError(f"Tail row alignment failed for seed {seed}")
    coordinates = embedding @ ruler
    rows = []
    for sample, _ in obs.groupby("sample", sort=True, observed=True):
        sample_mask = obs["sample"].astype(str).eq(str(sample)).to_numpy()
        roc = sample_mask & obs["cluster"].astype(str).eq("ROCs").to_numpy()
        epidermis = (
            sample_mask & obs["cluster"].astype(str).eq("Epidermis").to_numpy()
        )
        if not roc.any() or not epidermis.any():
            continue
        roc_coordinate = float(np.median(coordinates[roc]))
        epidermis_coordinate = float(np.median(coordinates[epidermis]))
        rows.append(
            {
                "seed": seed,
                "sample": str(sample),
                "n_ROC": int(roc.sum()),
                "n_epidermis": int(epidermis.sum()),
                "ROC_coordinate": roc_coordinate,
                "epidermis_coordinate": epidermis_coordinate,
                "difference": roc_coordinate - epidermis_coordinate,
            }
        )
    table = pd.DataFrame(rows)
    test = exact_sign_flip(table["difference"].to_numpy())
    result = {
        **test,
        "positive_libraries": int(table["difference"].gt(0).sum()),
        "eligible_libraries": int(len(table)),
        "median_difference": float(table["difference"].median()),
    }
    return result, table


def mouse_outcome_allocations(centroids: pd.DataFrame):
    possibilities = []
    for _, frame in centroids.groupby("day", sort=True, observed=True):
        libraries = frame["library"].astype(str).tolist()
        n_regenerative = int(frame["outcome"].eq("regenerative").sum())
        possibilities.append(
            [
                set(chosen)
                for chosen in itertools.combinations(libraries, n_regenerative)
            ]
        )
    for allocation_id, combination in enumerate(itertools.product(*possibilities)):
        yield allocation_id, set().union(*combination)


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    seeds = [int(seed) for seed in config["embedding_seeds"]]
    states = list(config["mouse_source"]["eligible_macrophage_states"])
    paths = input_paths(seeds)
    RESULTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    PROVENANCE.mkdir(parents=True, exist_ok=True)

    limb_obs = read_obs(paths["limb_h5ad"])
    tail_obs = read_obs(paths["tail_h5ad"])
    payload = {
        "analysis_id": config["analysis_id"],
        "analysis_status": config["analysis_status"],
        "construction": config["mouse_source"],
        "seeds": {},
    }
    rulers = {}
    source_tables = []
    limb_tables = []
    composition_tables = []
    tail_tables = []
    leave_one_out_rows = []
    allocation_rows = []

    for seed in seeds:
        mouse_x, mouse_metadata, state_assignments = load_mouse_inputs(seed, paths)
        source = mouse_library_centroids(
            mouse_x, mouse_metadata, state_assignments, states
        )
        ruler = fit_mouse_ruler(source)
        rulers[seed] = ruler
        np.save(RESULTS / f"mouse_reverse_ruler_seed{seed}.npy", ruler)

        source_export = source.drop(columns=["centroid"]).copy()
        source_export.insert(0, "seed", seed)
        source_tables.append(source_export)

        limb_result, limb_table = limb_library_summaries(
            seed, ruler, paths, limb_obs
        )
        composition_result, composition_table = composition_standardized_limb(
            seed, ruler, paths, limb_obs
        )
        tail_result, tail_table = tail_library_summaries(
            seed, ruler, paths, tail_obs
        )
        limb_tables.append(limb_table)
        composition_tables.append(composition_table)
        tail_tables.append(tail_table)

        for held_out in source["library"].astype(str):
            held_ruler = fit_mouse_ruler(source, held_out=held_out)
            held_limb, _ = limb_library_summaries(
                seed, held_ruler, paths, limb_obs
            )
            held_composition, _ = composition_standardized_limb(
                seed, held_ruler, paths, limb_obs
            )
            held_tail, _ = tail_library_summaries(
                seed, held_ruler, paths, tail_obs
            )
            source_row = source.loc[source["library"].eq(held_out)].iloc[0]
            leave_one_out_rows.append(
                {
                    "seed": seed,
                    "held_out_mouse_library": held_out,
                    "held_out_day": int(source_row["day"]),
                    "held_out_outcome": str(source_row["outcome"]),
                    "reader_cosine_to_full": float(held_ruler @ ruler),
                    "limb_stage52_minus_stage58": float(
                        held_limb["stage52_minus_stage58"]
                    ),
                    "limb_direction_positive": bool(
                        held_limb["stage52_minus_stage58"] > 0
                    ),
                    "limb_strict_stage_order": bool(
                        held_limb["strict_order_52_gt_56_gt_58"]
                    ),
                    "composition_standardized_stage52_minus_stage58": float(
                        held_composition["stage52_minus_stage58"]
                    ),
                    "tail_mean_ROC_minus_epidermis": float(
                        held_tail["mean_difference"]
                    ),
                }
            )

        observed_libraries = set(
            source.loc[
                source["outcome"].eq("regenerative"), "library"
            ].astype(str)
        )
        for allocation_id, regenerative_libraries in mouse_outcome_allocations(
            source
        ):
            allocated_ruler = fit_mouse_ruler(
                source, regenerative_libraries=regenerative_libraries
            )
            allocated_limb, _ = limb_library_summaries(
                seed, allocated_ruler, paths, limb_obs
            )
            allocated_composition, _ = composition_standardized_limb(
                seed, allocated_ruler, paths, limb_obs
            )
            allocated_tail, _ = tail_library_summaries(
                seed, allocated_ruler, paths, tail_obs
            )
            allocation_rows.append(
                {
                    "seed": seed,
                    "allocation_id": allocation_id,
                    "is_observed_mouse_labels": bool(
                        regenerative_libraries == observed_libraries
                    ),
                    "regenerative_libraries": ",".join(
                        sorted(regenerative_libraries)
                    ),
                    "reader_cosine_to_observed": float(allocated_ruler @ ruler),
                    "limb_stage52_minus_stage58": float(
                        allocated_limb["stage52_minus_stage58"]
                    ),
                    "limb_strict_stage_order": bool(
                        allocated_limb["strict_order_52_gt_56_gt_58"]
                    ),
                    "composition_standardized_stage52_minus_stage58": float(
                        allocated_composition["stage52_minus_stage58"]
                    ),
                    "tail_mean_ROC_minus_epidermis": float(
                        allocated_tail["mean_difference"]
                    ),
                }
            )

        payload["seeds"][str(seed)] = {
            "frog_limb": limb_result,
            "frog_limb_AER_free_composition_standardized": composition_result,
            "frog_tail": tail_result,
        }

    leave_one_out = pd.DataFrame(leave_one_out_rows)
    allocations = pd.DataFrame(allocation_rows)
    for seed in seeds:
        seed_key = str(seed)
        loo = leave_one_out.loc[leave_one_out["seed"].eq(seed)]
        allocation = allocations.loc[allocations["seed"].eq(seed)].copy()
        observed = allocation.loc[
            allocation["is_observed_mouse_labels"]
        ].iloc[0]
        payload["seeds"][seed_key]["leave_one_mouse_library_out"] = {
            "omissions": int(len(loo)),
            "minimum_reader_cosine_to_full": float(
                loo["reader_cosine_to_full"].min()
            ),
            "limb_positive_omissions": int(
                loo["limb_direction_positive"].sum()
            ),
            "limb_strict_order_omissions": int(
                loo["limb_strict_stage_order"].sum()
            ),
            "minimum_limb_stage52_minus_stage58": float(
                loo["limb_stage52_minus_stage58"].min()
            ),
            "minimum_composition_standardized_stage52_minus_stage58": float(
                loo[
                    "composition_standardized_stage52_minus_stage58"
                ].min()
            ),
        }
        payload["seeds"][seed_key]["mouse_outcome_label_allocations"] = {
            "allocations": int(len(allocation)),
            "observed_allocation_id": int(observed["allocation_id"]),
            "observed_limb_rank_descending": int(
                allocation["limb_stage52_minus_stage58"]
                .rank(ascending=False, method="min")[
                    allocation["is_observed_mouse_labels"]
                ]
                .iloc[0]
            ),
            "observed_composition_rank_descending": int(
                allocation["composition_standardized_stage52_minus_stage58"]
                .rank(ascending=False, method="min")[
                    allocation["is_observed_mouse_labels"]
                ]
                .iloc[0]
            ),
            "observed_tail_rank_descending": int(
                allocation["tail_mean_ROC_minus_epidermis"]
                .rank(ascending=False, method="min")[
                    allocation["is_observed_mouse_labels"]
                ]
                .iloc[0]
            ),
            "exact_fraction_limb_at_least_observed": float(
                np.mean(
                    allocation["limb_stage52_minus_stage58"]
                    >= float(observed["limb_stage52_minus_stage58"]) - 1e-12
                )
            ),
        }

    payload["reader_seed_cosine"] = float(rulers[seeds[0]] @ rulers[seeds[1]])
    payload["interpretation"] = (
        "The mouse-derived ruler recovers frog contrasts in reverse under "
        "depth and state balancing. Because mouse outcomes define the ruler "
        "and the analysis was designed after the forward results were known, "
        "this is a post hoc reciprocity stress test rather than independent validation."
    )

    pd.concat(source_tables, ignore_index=True).to_csv(
        TABLES / "reverse_mouse_source_libraries.tsv", sep="\t", index=False
    )
    pd.concat(limb_tables, ignore_index=True).to_csv(
        TABLES / "reverse_frog_limb_libraries.tsv", sep="\t", index=False
    )
    pd.concat(composition_tables, ignore_index=True).to_csv(
        TABLES / "reverse_frog_limb_composition_standardized.tsv",
        sep="\t",
        index=False,
    )
    pd.concat(tail_tables, ignore_index=True).to_csv(
        TABLES / "reverse_frog_tail_libraries.tsv", sep="\t", index=False
    )
    leave_one_out.to_csv(
        TABLES / "reverse_leave_one_mouse_library_out.tsv",
        sep="\t",
        index=False,
    )
    allocations.to_csv(
        TABLES / "reverse_mouse_outcome_label_allocations.tsv",
        sep="\t",
        index=False,
    )
    write_json(RESULTS / "reverse_transfer_v4.json", payload)
    write_json(
        PROVENANCE / "input_checksums.json",
        {
            key: {
                "path": public_path(path),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for key, path in sorted(paths.items())
        },
    )
    generated = sorted(
        path for path in RESULTS.rglob("*") if path.is_file()
    )
    write_json(
        PROVENANCE / "result_checksums.json",
        {
            str(path.relative_to(ROOT)): {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in generated
        },
    )
    print(json.dumps(serializable(payload), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
