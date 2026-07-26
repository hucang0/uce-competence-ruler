#!/usr/bin/env python3
"""Execute every endpoint and control in the checksum-locked audit."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from locked_common import (
    ROOT,
    build_cell_cycle_reader,
    evaluate_target_reader,
    exact_within_day_p,
    library_score_table,
    load_config,
    load_limb_source,
    load_rarefied_counts,
    load_target_metadata,
    matched_contrasts,
    public_path,
    read_obs,
    reader_from_library_centroids,
    resolve_root,
    sha256,
    sign_p,
    unit,
    unit_rows,
    verify_lock,
    write_json,
)


RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
PROVENANCE = ROOT / "provenance"
RESULTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


def compact_target(result: dict) -> dict:
    return {key: value for key, value in result.items() if key not in {"primary_scores", "confirmation_scores"}}


def target_embeddings(seed: int) -> tuple[np.ndarray, np.ndarray]:
    primary = np.load(
        ROOT / "embeddings" / f"mouse_digit_primary_rarefied500_uce_seed{seed}.npy",
        mmap_mode="r",
    )
    confirmation = np.load(
        ROOT / "embeddings" / f"mouse_digit_confirmation_rarefied500_uce_seed{seed}.npy",
        mmap_mode="r",
    )
    return np.asarray(primary), np.asarray(confirmation)


def classify_macrophage_states(
    counts: sparse.csr_matrix,
    cells: np.ndarray,
    genes: np.ndarray,
    metadata: pd.DataFrame,
    rules: dict,
    cohort: str,
) -> tuple[pd.DataFrame, dict]:
    metadata = metadata.copy()
    metadata.index = metadata.index.astype(str)
    if not metadata.index.equals(pd.Index(cells)):
        if set(metadata.index) != set(cells):
            raise RuntimeError(f"{cohort}: rarefied cells and metadata differ")
        metadata = metadata.loc[cells]
    immune = metadata["broad_lineage"].astype(str).eq(rules["starting_lineage"]).to_numpy()
    immune_rows = np.flatnonzero(immune)
    lookup = {str(gene).upper(): index for index, gene in enumerate(genes)}
    module_definitions = {
        "macrophage_identity": rules["macrophage_identity"],
        "neutrophil_identity": rules["neutrophil_identity"],
        **rules["state_modules"],
    }
    present = {}
    for module, members in module_definitions.items():
        present[module] = [lookup[gene.upper()] for gene in members if gene.upper() in lookup]
        if len(present[module]) < int(rules["minimum_genes_present_per_module"]):
            raise RuntimeError(
                f"{cohort}: module {module} has only {len(present[module])} present genes"
            )
    union = sorted({index for indices in present.values() for index in indices})
    position = {column: offset for offset, column in enumerate(union)}
    expression = counts[immune_rows][:, union].toarray().astype(np.float64)
    expression = np.log1p(expression * (10000.0 / 500.0))
    mean = expression.mean(axis=0)
    sd = expression.std(axis=0, ddof=0)
    sd[sd < 1e-12] = 1.0
    z = (expression - mean) / sd

    def score(module: str) -> np.ndarray:
        columns = [position[index] for index in present[module]]
        return z[:, columns].mean(axis=1)

    macrophage_score = score("macrophage_identity")
    neutrophil_score = score("neutrophil_identity")
    macrophage_like = macrophage_score > neutrophil_score
    state_names = list(rules["state_modules"])
    raw_state_scores = np.column_stack([score(state) for state in state_names])
    assigned = np.full(len(immune_rows), "not_macrophage_like", dtype=object)
    immune_libraries = metadata.iloc[immune_rows]["library"].astype(str).to_numpy()
    for library in sorted(np.unique(immune_libraries)):
        local = (immune_libraries == library) & macrophage_like
        if not local.any():
            continue
        values = raw_state_scores[local]
        median = np.median(values, axis=0)
        mad = np.median(np.abs(values - median), axis=0)
        scale = np.maximum(1.4826 * mad, 1e-6)
        robust = (values - median) / scale
        assigned[local] = np.asarray(state_names, dtype=object)[np.argmax(robust, axis=1)]

    table = pd.DataFrame(
        {
            "cell_id": cells,
            "library": metadata["library"].astype(str).to_numpy(),
            "day": metadata["day"].astype(int).to_numpy(),
            "outcome": metadata["outcome"].astype(str).to_numpy(),
            "broad_lineage": metadata["broad_lineage"].astype(str).to_numpy(),
            "macrophage_like": False,
            "macrophage_state": "not_immune",
        }
    )
    table.loc[immune_rows, "macrophage_like"] = macrophage_like
    table.loc[immune_rows, "macrophage_state"] = assigned
    counts_table = (
        table.loc[table["macrophage_like"]]
        .groupby(["library", "macrophage_state"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(
            index=sorted(metadata["library"].astype(str).unique()),
            columns=state_names,
            fill_value=0,
        )
    )
    minimum = int(rules["minimum_cells_per_state_per_library"])
    eligible_states = [state for state in state_names if bool((counts_table[state] >= minimum).all())]
    evaluable = len(eligible_states) >= int(rules["minimum_eligible_states"])
    summary = {
        "cohort": cohort,
        "immune_cells": int(immune.sum()),
        "macrophage_like_cells": int(macrophage_like.sum()),
        "state_counts_by_library": counts_table.reset_index().to_dict("records"),
        "minimum_cells_per_state_per_library": minimum,
        "eligible_states": eligible_states,
        "minimum_eligible_states": int(rules["minimum_eligible_states"]),
        "evaluable": bool(evaluable),
        "genes_present": {
            module: [str(genes[index]) for index in indices]
            for module, indices in present.items()
        },
    }
    return table, summary


def balanced_library_table(
    scores: np.ndarray,
    metadata: pd.DataFrame,
    states: pd.DataFrame,
    eligible_states: list[str],
) -> pd.DataFrame:
    if not eligible_states:
        raise RuntimeError("Cannot aggregate without eligible macrophage states")
    frame = metadata[["library", "day", "outcome", "amputation_level"]].copy()
    frame["macrophage_state"] = states["macrophage_state"].to_numpy()
    frame["macrophage_like"] = states["macrophage_like"].to_numpy(bool)
    frame["score"] = np.asarray(scores, dtype=float)
    frame = frame.loc[
        frame["macrophage_like"] & frame["macrophage_state"].isin(eligible_states)
    ]
    state_library = (
        frame.groupby(
            ["library", "day", "outcome", "amputation_level", "macrophage_state"],
            observed=True,
        )
        .agg(state_median=("score", "median"), state_cells=("score", "size"))
        .reset_index()
    )
    observed_per_library = state_library.groupby("library", observed=True)["macrophage_state"].nunique()
    if not bool((observed_per_library == len(eligible_states)).all()):
        raise RuntimeError("An eligible macrophage state is absent during aggregation")
    library = (
        state_library.groupby(["library", "day", "outcome", "amputation_level"], observed=True)
        .agg(
            median_score=("state_median", "mean"),
            n_cells=("state_cells", "sum"),
            balanced_states=("macrophage_state", "nunique"),
        )
        .reset_index()
        .sort_values(["day", "outcome", "library"])
        .reset_index(drop=True)
    )
    return library


def evaluate_macrophage_balance(
    primary_scores: np.ndarray,
    confirmation_scores: np.ndarray,
    primary_metadata: pd.DataFrame,
    confirmation_metadata: pd.DataFrame,
    primary_states: pd.DataFrame,
    confirmation_states: pd.DataFrame,
    primary_summary: dict,
    confirmation_summary: dict,
) -> dict:
    payload = {
        "primary_state_eligibility": primary_summary,
        "confirmation_state_eligibility": confirmation_summary,
        "combined_evaluable": bool(primary_summary["evaluable"] and confirmation_summary["evaluable"]),
    }
    if not payload["combined_evaluable"]:
        payload["reason"] = "At least one cohort failed the locked minimum of two states with >=10 cells in every library; no fallback was used."
        return payload
    primary_library = balanced_library_table(
        primary_scores,
        primary_metadata,
        primary_states,
        primary_summary["eligible_states"],
    )
    confirmation_library = balanced_library_table(
        confirmation_scores,
        confirmation_metadata,
        confirmation_states,
        confirmation_summary["eligible_states"],
    )
    contrasts = matched_contrasts(primary_library, "GSE135985") + matched_contrasts(
        confirmation_library, "GSE293537_vs_GSE267446"
    )
    values = np.asarray([row["P3_minus_P2"] for row in contrasts], dtype=float)
    effect, pvalue, allocations = exact_within_day_p(primary_library)
    payload.update(
        {
            "primary_time_adjusted_effect": effect,
            "primary_exact_one_sided_p": pvalue,
            "primary_exact_allocations": allocations,
            "matched_contrasts": contrasts,
            "positive_matched_contrasts": int((values > 0).sum()),
            "all_five_positive": bool((values > 0).all()),
            "mean_matched_contrast": float(values.mean()),
            "minimum_matched_contrast": float(values.min()),
            "exact_one_sided_sign_p": sign_p(values),
            "primary_libraries": primary_library.to_dict("records"),
            "confirmation_libraries": confirmation_library.to_dict("records"),
        }
    )
    return payload


def tail_reader(
    x: np.ndarray,
    obs: pd.DataFrame,
    roc_masks: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    directions = {}
    sample_values = obs["sample"].astype(str).to_numpy()
    cluster = obs["cluster"].astype(str).to_numpy()
    for library in sorted(np.unique(sample_values)):
        rows = np.flatnonzero(sample_values == library)
        if roc_masks is None:
            roc = rows[cluster[rows] == "ROCs"]
        else:
            roc = rows[roc_masks[library]]
        epi = np.setdiff1d(rows, roc, assume_unique=True)
        if not len(roc) or not len(epi):
            raise RuntimeError(f"Tail library {library} lacks one class")
        directions[library] = unit(unit(x[roc].mean(axis=0)) - unit(x[epi].mean(axis=0)))
    return unit(np.mean(list(directions.values()), axis=0)), directions


def project_gpu(x: np.ndarray, directions: np.ndarray, batch_size: int = 256) -> np.ndarray:
    device = torch.device("cuda")
    xt = torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
    result = np.empty((len(x), len(directions)), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(directions), batch_size):
            stop = min(start + batch_size, len(directions))
            dt = torch.as_tensor(directions[start:stop], dtype=torch.float32, device=device)
            result[:, start:stop] = (xt @ dt.T).cpu().numpy()
    del xt
    torch.cuda.empty_cache()
    return result


def tail_label_permutation_audit(seed: int, config: dict, limb: dict) -> tuple[dict, pd.DataFrame]:
    tail_obs = read_obs(resolve_root(config["source"]["tail_h5ad"])).reset_index(drop=False)
    tail_x = unit_rows(
        np.load(
            Path(str(resolve_root(config["source"]["tail_embeddings_pattern"])).format(seed=seed)),
            mmap_mode="r",
        )
    )
    observed, _ = tail_reader(tail_x, tail_obs)
    n_permutations = int(config["controls"]["tail_roc_label_permutations"])
    rng = np.random.default_rng(
        np.random.SeedSequence([int(config["controls"]["tail_permutation_seed"]), seed])
    )
    samples = tail_obs["sample"].astype(str).to_numpy()
    clusters = tail_obs["cluster"].astype(str).to_numpy()
    libraries = sorted(np.unique(samples))
    rows_by_library = {library: np.flatnonzero(samples == library) for library in libraries}
    n_roc = {
        library: int((clusters[rows_by_library[library]] == "ROCs").sum())
        for library in libraries
    }
    null_directions = np.empty((n_permutations, tail_x.shape[1]), dtype=np.float32)
    for draw in range(n_permutations):
        masks = {}
        for library in libraries:
            rows = rows_by_library[library]
            chosen = rng.choice(len(rows), size=n_roc[library], replace=False)
            mask = np.zeros(len(rows), dtype=bool)
            mask[chosen] = True
            masks[library] = mask
        null_directions[draw] = tail_reader(tail_x, tail_obs, masks)[0].astype(np.float32)
        if (draw + 1) % 100 == 0:
            print(f"seed {seed}: built {draw + 1}/{n_permutations} ROC-label null readers", flush=True)

    all_directions = np.vstack([observed.astype(np.float32), null_directions])
    limb_scores = project_gpu(limb["x"], all_directions)
    obs = limb["obs"]
    sample_values = obs["sample"].astype(str).to_numpy()
    clusters_limb = obs["cluster"].astype(str).to_numpy()
    aer_differences = []
    identity_rows = []
    for library in sorted(np.unique(sample_values)):
        rows = sample_values == library
        aer = rows & (clusters_limb == "AER")
        other = rows & (clusters_limb != "AER")
        if aer.sum() < 10 or other.sum() < 10:
            continue
        difference = np.median(limb_scores[aer], axis=0) - np.median(limb_scores[other], axis=0)
        aer_differences.append(difference)
        identity_rows.append(
            {
                "library": library,
                "n_AER": int(aer.sum()),
                "n_other": int(other.sum()),
                "observed_AER_minus_other": float(difference[0]),
            }
        )
    aer_metric = np.mean(np.stack(aer_differences), axis=0)
    standardized = np.stack([limb["library_centroids"][library] for library in limb["libraries"]])
    centroid_scores = standardized @ all_directions.T
    early_indices = [i for i, library in enumerate(limb["libraries"]) if limb["stages"][library] == 52]
    late_indices = [i for i, library in enumerate(limb["libraries"]) if limb["stages"][library] == 58]
    stage_metric = centroid_scores[early_indices].mean(axis=0) - centroid_scores[late_indices].mean(axis=0)
    null_aer = aer_metric[1:]
    null_stage = stage_metric[1:]
    observed_aer = float(aer_metric[0])
    observed_stage = float(stage_metric[0])
    p_aer = float((1 + (null_aer >= observed_aer - 1e-12).sum()) / (n_permutations + 1))
    p_stage = float((1 + (null_stage >= observed_stage - 1e-12).sum()) / (n_permutations + 1))
    p_joint = float(
        (
            1
            + ((null_aer >= observed_aer - 1e-12) & (null_stage >= observed_stage - 1e-12)).sum()
        )
        / (n_permutations + 1)
    )
    table = pd.DataFrame(
        {
            "seed": seed,
            "draw": np.arange(1, n_permutations + 1),
            "mean_AER_minus_other": null_aer,
            "standardized_stage52_minus_stage58": null_stage,
        }
    )
    payload = {
        "seed": seed,
        "source_libraries": len(libraries),
        "permutations": n_permutations,
        "observed_mean_AER_minus_other": observed_aer,
        "observed_standardized_stage52_minus_stage58": observed_stage,
        "empirical_p_AER_metric": p_aer,
        "empirical_p_stage_metric": p_stage,
        "empirical_p_joint_both_metrics": p_joint,
        "null_AER_metric_mean": float(null_aer.mean()),
        "null_AER_metric_95pct": float(np.quantile(null_aer, 0.95)),
        "null_stage_metric_mean": float(null_stage.mean()),
        "null_stage_metric_95pct": float(np.quantile(null_stage, 0.95)),
        "eligible_limb_libraries": identity_rows,
    }
    return payload, table


def direction_contrasts_gpu(
    primary_x: np.ndarray,
    confirmation_x: np.ndarray,
    primary_metadata: pd.DataFrame,
    confirmation_metadata: pd.DataFrame,
    directions: np.ndarray,
) -> np.ndarray:
    device = torch.device("cuda")
    xp = torch.as_tensor(unit_rows(primary_x).astype(np.float32), device=device)
    xc = torch.as_tensor(unit_rows(confirmation_x).astype(np.float32), device=device)

    def summaries(score_matrix: torch.Tensor, metadata: pd.DataFrame) -> list[torch.Tensor]:
        results = []
        library_values = metadata["library"].astype(str).to_numpy()
        for day in sorted(metadata["day"].astype(int).unique()):
            positive_medians = []
            negative_medians = []
            for library in sorted(metadata.loc[metadata["day"].astype(int).eq(day), "library"].astype(str).unique()):
                rows = np.flatnonzero(library_values == library)
                median = torch.median(score_matrix[torch.as_tensor(rows, device=device)], dim=0).values
                outcome = str(metadata.loc[metadata["library"].astype(str).eq(library), "outcome"].iloc[0])
                if outcome == "regenerative":
                    positive_medians.append(median)
                else:
                    negative_medians.append(median)
            results.append(torch.stack(positive_medians).mean(dim=0) - torch.stack(negative_medians).mean(dim=0))
        return results

    output = np.empty((len(directions), 5), dtype=np.float32)
    batch_size = 128
    with torch.inference_mode():
        for start in range(0, len(directions), batch_size):
            stop = min(start + batch_size, len(directions))
            d = torch.as_tensor(directions[start:stop], dtype=torch.float32, device=device)
            primary_scores = xp @ d.T
            confirmation_scores = xc @ d.T
            contrasts = summaries(primary_scores, primary_metadata) + summaries(
                confirmation_scores, confirmation_metadata
            )
            output[start:stop] = torch.stack(contrasts, dim=1).cpu().numpy()
            if stop % 1024 < batch_size or stop == len(directions):
                print(f"random-direction projection {stop:,}/{len(directions):,}", flush=True)
    del xp, xc
    torch.cuda.empty_cache()
    return output


def random_direction_audit(
    seed: int,
    observed_reader: np.ndarray,
    primary_x: np.ndarray,
    confirmation_x: np.ndarray,
    primary_metadata: pd.DataFrame,
    confirmation_metadata: pd.DataFrame,
    config: dict,
) -> tuple[dict, pd.DataFrame]:
    n = int(config["controls"]["random_directions"])
    rng = np.random.default_rng(
        np.random.SeedSequence([int(config["controls"]["random_direction_seed"]), seed])
    )
    directions = rng.standard_normal((n, len(observed_reader)), dtype=np.float32)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    null_contrasts = direction_contrasts_gpu(
        primary_x,
        confirmation_x,
        primary_metadata,
        confirmation_metadata,
        directions,
    )
    observed = compact_target(
        evaluate_target_reader(
            observed_reader,
            primary_x,
            primary_metadata,
            confirmation_x,
            confirmation_metadata,
        )
    )
    observed_mean = float(observed["mean_matched_contrast"])
    null_mean = null_contrasts.mean(axis=1)
    null_positive = (null_contrasts > 0).sum(axis=1)
    success = null_positive == 5
    p_mean = float((1 + (null_mean >= observed_mean - 1e-12).sum()) / (n + 1))
    table = pd.DataFrame(
        {
            "seed": seed,
            "draw": np.arange(1, n + 1),
            "mean_matched_contrast": null_mean,
            "positive_matched_contrasts": null_positive,
            "all_five_positive": success,
        }
    )
    payload = {
        "seed": seed,
        "directions": n,
        "observed_mean_matched_contrast": observed_mean,
        "observed_all_five_positive": observed["all_five_positive"],
        "random_all_five_positive_count": int(success.sum()),
        "random_all_five_positive_fraction": float(success.mean()),
        "empirical_p_mean_matched_contrast": p_mean,
        "null_mean_contrast_mean": float(null_mean.mean()),
        "null_mean_contrast_sd": float(null_mean.std(ddof=1)),
        "null_mean_contrast_95pct": float(np.quantile(null_mean, 0.95)),
        "null_mean_contrast_99pct": float(np.quantile(null_mean, 0.99)),
    }
    return payload, table


def input_manifest(config: dict) -> dict:
    paths = {
        "limb_h5ad": resolve_root(config["source"]["limb_h5ad"]),
        "tail_h5ad": resolve_root(config["source"]["tail_h5ad"]),
        "primary_h5ad": resolve_root(config["target"]["primary_h5ad"]),
        "primary_metadata": resolve_root(config["target"]["primary_metadata"]),
        "confirmation_h5ad": resolve_root(config["target"]["confirmation_h5ad"]),
        "confirmation_metadata": resolve_root(config["target"]["confirmation_metadata"]),
        "model_checkpoint": resolve_root(config["embedding"]["model_checkpoint"]),
    }
    for seed in config["embedding"]["seeds"]:
        paths[f"limb_embedding_seed{seed}"] = Path(
            str(resolve_root(config["source"]["limb_embeddings_pattern"])).format(seed=seed)
        )
        paths[f"tail_embedding_seed{seed}"] = Path(
            str(resolve_root(config["source"]["tail_embeddings_pattern"])).format(seed=seed)
        )
        paths[f"primary_rarefied_embedding_seed{seed}"] = (
            ROOT / "embeddings" / f"mouse_digit_primary_rarefied500_uce_seed{seed}.npy"
        )
        paths[f"confirmation_rarefied_embedding_seed{seed}"] = (
            ROOT / "embeddings" / f"mouse_digit_confirmation_rarefied500_uce_seed{seed}.npy"
        )
    return {
        name: {
            "path": public_path(path),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for name, path in paths.items()
    }


def main() -> None:
    verified = verify_lock()
    config = load_config()
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the locked null projections")
    primary_metadata, confirmation_metadata = load_target_metadata(config)
    primary_counts, primary_cells, primary_genes = load_rarefied_counts("primary")
    confirmation_counts, confirmation_cells, confirmation_genes = load_rarefied_counts("confirmation")
    primary_states, primary_state_summary = classify_macrophage_states(
        primary_counts,
        primary_cells,
        primary_genes,
        primary_metadata,
        config["macrophage_balance"],
        "GSE135985",
    )
    confirmation_states, confirmation_state_summary = classify_macrophage_states(
        confirmation_counts,
        confirmation_cells,
        confirmation_genes,
        confirmation_metadata,
        config["macrophage_balance"],
        "GSE293537_vs_GSE267446",
    )
    primary_states.to_csv(TABLES / "primary_macrophage_state_assignments.csv.gz", index=False, compression="gzip")
    confirmation_states.to_csv(
        TABLES / "confirmation_macrophage_state_assignments.csv.gz", index=False, compression="gzip"
    )

    payload = {
        "analysis_id": config["analysis_id"],
        "analysis_status": config["analysis_status"],
        "lock_verified_files": verified,
        "depth_alignment": {
            "raw_umis_per_cell": int(config["rarefaction"]["depth_raw_umis_per_cell"]),
            "performed_before_UCE": True,
            "posthoc_depth_regression": False,
        },
        "macrophage_state_definition": {
            "primary": primary_state_summary,
            "confirmation": confirmation_state_summary,
        },
        "seeds": {},
    }
    source_design_written = False
    stage_tables = []
    loo_tables = []
    roc_tables = []
    random_tables = []

    for seed in config["embedding"]["seeds"]:
        seed = int(seed)
        print(f"Starting locked audit for UCE seed {seed}", flush=True)
        limb = load_limb_source(seed, config)
        primary_x, confirmation_x = target_embeddings(seed)
        full_reader = reader_from_library_centroids(limb["library_centroids"], limb["stages"])
        full_evaluation_raw = evaluate_target_reader(
            full_reader,
            primary_x,
            primary_metadata,
            confirmation_x,
            confirmation_metadata,
        )
        full_evaluation = compact_target(full_evaluation_raw)
        unrelated_reader, unrelated_libraries = build_cell_cycle_reader(limb)
        unrelated_evaluation = compact_target(
            evaluate_target_reader(
                unrelated_reader,
                primary_x,
                primary_metadata,
                confirmation_x,
                confirmation_metadata,
            )
        )

        loo_results = []
        for heldout in limb["libraries"]:
            loo_reader = reader_from_library_centroids(
                limb["library_centroids"], limb["stages"], omit=heldout
            )
            training = [library for library in limb["libraries"] if library != heldout]
            if limb["stages"][heldout] == 52:
                comparator = np.mean(
                    [
                        np.dot(limb["library_centroids"][library], loo_reader)
                        for library in training
                        if limb["stages"][library] == 58
                    ]
                )
                heldout_margin = float(
                    np.dot(limb["library_centroids"][heldout], loo_reader) - comparator
                )
            else:
                comparator = np.mean(
                    [
                        np.dot(limb["library_centroids"][library], loo_reader)
                        for library in training
                        if limb["stages"][library] == 52
                    ]
                )
                heldout_margin = float(
                    comparator - np.dot(limb["library_centroids"][heldout], loo_reader)
                )
            target = compact_target(
                evaluate_target_reader(
                    loo_reader,
                    primary_x,
                    primary_metadata,
                    confirmation_x,
                    confirmation_metadata,
                )
            )
            row = {
                "seed": seed,
                "heldout_library": heldout,
                "heldout_stage": int(limb["stages"][heldout]),
                "cosine_to_full_reader": float(np.dot(loo_reader, full_reader)),
                "heldout_source_margin": heldout_margin,
                "target": target,
            }
            loo_results.append(row)
            loo_tables.append(
                {
                    "seed": seed,
                    "heldout_library": heldout,
                    "heldout_stage": int(limb["stages"][heldout]),
                    "cosine_to_full_reader": row["cosine_to_full_reader"],
                    "heldout_source_margin": heldout_margin,
                    "target_mean_matched_contrast": target["mean_matched_contrast"],
                    "target_positive_matched_contrasts": target["positive_matched_contrasts"],
                    "target_all_five_positive": target["all_five_positive"],
                }
            )

        allocation_results = []
        observed_early = tuple(
            sorted(library for library in limb["libraries"] if limb["stages"][library] == 52)
        )
        for early_tuple in itertools.combinations(limb["libraries"], 3):
            early = set(early_tuple)
            allocation = {
                library: (52 if library in early else 58) for library in limb["libraries"]
            }
            direction = reader_from_library_centroids(limb["library_centroids"], allocation)
            target = compact_target(
                evaluate_target_reader(
                    direction,
                    primary_x,
                    primary_metadata,
                    confirmation_x,
                    confirmation_metadata,
                )
            )
            observed = tuple(sorted(early_tuple)) == observed_early
            row = {
                "seed": seed,
                "early_libraries": sorted(early_tuple),
                "late_libraries": sorted(set(limb["libraries"]) - early),
                "is_observed_allocation": observed,
                "cosine_to_observed_reader": float(np.dot(direction, full_reader)),
                "target": target,
            }
            allocation_results.append(row)
            stage_tables.append(
                {
                    "seed": seed,
                    "early_libraries": ";".join(sorted(early_tuple)),
                    "is_observed_allocation": observed,
                    "cosine_to_observed_reader": row["cosine_to_observed_reader"],
                    "target_mean_matched_contrast": target["mean_matched_contrast"],
                    "target_positive_matched_contrasts": target["positive_matched_contrasts"],
                    "target_all_five_positive": target["all_five_positive"],
                }
            )
        observed_allocation = next(row for row in allocation_results if row["is_observed_allocation"])
        observed_mean = observed_allocation["target"]["mean_matched_contrast"]
        allocation_p = float(
            np.mean(
                [
                    row["target"]["mean_matched_contrast"] >= observed_mean - 1e-12
                    for row in allocation_results
                ]
            )
        )
        allocation_five_fraction = float(
            np.mean([row["target"]["all_five_positive"] for row in allocation_results])
        )

        macrophage = evaluate_macrophage_balance(
            full_evaluation_raw["primary_scores"],
            full_evaluation_raw["confirmation_scores"],
            primary_metadata,
            confirmation_metadata,
            primary_states,
            confirmation_states,
            primary_state_summary,
            confirmation_state_summary,
        )
        roc_payload, roc_table = tail_label_permutation_audit(seed, config, limb)
        roc_tables.append(roc_table)
        random_payload, random_table = random_direction_audit(
            seed,
            full_reader,
            primary_x,
            confirmation_x,
            primary_metadata,
            confirmation_metadata,
            config,
        )
        random_tables.append(random_table)
        np.savez_compressed(
            RESULTS / f"locked_reader_directions_seed{seed}.npz",
            competence=full_reader.astype(np.float32),
            cell_cycle_control=unrelated_reader.astype(np.float32),
            **{
                f"loo_{library}": reader_from_library_centroids(
                    limb["library_centroids"], limb["stages"], omit=library
                ).astype(np.float32)
                for library in limb["libraries"]
            },
        )
        payload["seeds"][str(seed)] = {
            "source_reader": {
                "libraries": limb["libraries"],
                "stages": limb["stages"],
                "reference_weights": limb["reference_weights"].to_dict(),
                "stratum_counts": limb["stratum_counts"].reset_index().to_dict("records"),
            },
            "full_AER_free_composition_standardized_reader": full_evaluation,
            "macrophage_state_balanced": macrophage,
            "leave_one_source_library_out": loo_results,
            "source_stage_allocation_null": {
                "allocations": allocation_results,
                "exact_fraction_mean_endpoint_at_least_observed": allocation_p,
                "fraction_all_five_positive": allocation_five_fraction,
            },
            "source_matched_cell_cycle_control": {
                "cosine_to_competence_reader": float(np.dot(unrelated_reader, full_reader)),
                "library_direction_cosines_to_competence": {
                    library: float(np.dot(direction, full_reader))
                    for library, direction in unrelated_libraries.items()
                },
                "target": unrelated_evaluation,
            },
            "tail_ROC_label_permutation": roc_payload,
            "random_direction_null": random_payload,
        }
        if not source_design_written:
            limb["stratum_counts"].to_csv(TABLES / "limb_source_stratum_counts.csv")
            limb["reference_weights"].rename("reference_weight").to_csv(
                TABLES / "limb_source_reference_weights.csv"
            )
            source_design_written = True

    payload["both_seed_summary"] = {
        "full_reader_all_five_positive_both_seeds": bool(
            all(
                payload["seeds"][str(seed)]["full_AER_free_composition_standardized_reader"][
                    "all_five_positive"
                ]
                for seed in config["embedding"]["seeds"]
            )
        ),
        "full_reader_primary_effect_positive_both_seeds": bool(
            all(
                payload["seeds"][str(seed)]["full_AER_free_composition_standardized_reader"][
                    "primary_time_adjusted_effect"
                ]
                > 0
                for seed in config["embedding"]["seeds"]
            )
        ),
        "all_LOLO_readers_all_five_positive_both_seeds": bool(
            all(
                row["target"]["all_five_positive"]
                for seed in config["embedding"]["seeds"]
                for row in payload["seeds"][str(seed)]["leave_one_source_library_out"]
            )
        ),
        "macrophage_analysis_evaluable_both_seeds": bool(
            all(
                payload["seeds"][str(seed)]["macrophage_state_balanced"]["combined_evaluable"]
                for seed in config["embedding"]["seeds"]
            )
        ),
    }
    pd.DataFrame(loo_tables).to_csv(TABLES / "leave_one_source_library_out.csv", index=False)
    pd.DataFrame(stage_tables).to_csv(TABLES / "source_stage_allocation_null.csv", index=False)
    pd.concat(roc_tables, ignore_index=True).to_csv(
        TABLES / "tail_ROC_label_permutation_null.csv.gz", index=False, compression="gzip"
    )
    pd.concat(random_tables, ignore_index=True).to_csv(
        TABLES / "random_direction_null.csv.gz", index=False, compression="gzip"
    )
    write_json(RESULTS / "locked_audit_results.json", payload)
    write_json(PROVENANCE / "input_checksums.json", input_manifest(config))
    write_json(
        PROVENANCE / "result_checksums.json",
        {
            str(path.relative_to(ROOT)): sha256(path)
            for path in sorted(RESULTS.rglob("*"))
            if path.is_file()
        },
    )
    print(json.dumps(payload["both_seed_summary"], indent=2))


if __name__ == "__main__":
    main()
