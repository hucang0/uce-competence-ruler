#!/usr/bin/env python3
"""Analyze full-gene UCE Monte Carlo and sampling-method robustness at library level."""
from __future__ import annotations

import importlib.util
import itertools
import json
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
HERE = PACKAGE / "analysis" / "sampling_robustness"
RESULTS = HERE / "results"
SOURCE = HERE / "source_data"
CANON_OUT = HERE / "embeddings/canonical"
ALT_OUT = HERE / "embeddings/alternative"
SEEDS = tuple(range(42, 52))
ALT_SEEDS = (42, 43)
METHODS = ("weighted_without_replacement", "top_expression_1024")


def load_manuscript_analysis():
    path = PACKAGE / "analysis/core_frog/scripts/03_analyze.py"
    spec = importlib.util.spec_from_file_location("manuscript_analysis", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MA = load_manuscript_analysis()


def serializable(value):
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(serializable(value), indent=2, sort_keys=True) + "\n")


def l2_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return v / np.linalg.norm(v)


def canonical_path(dataset: str, seed: int) -> Path:
    if seed in (42, 43):
        return ROOT / f"embeddings/{dataset}_native_uce_seed{seed}.npy"
    return CANON_OUT / f"{dataset}_full_gene_canonical_seed{seed}.npy"


def alternative_path(dataset: str, method: str, seed: int) -> Path:
    return ALT_OUT / f"{dataset}_full_gene_{method}_seed{seed}.npy"


def load_normalized(path: Path, expected_rows: int) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    x = np.load(path)
    if x.shape != (expected_rows, 1280):
        raise ValueError(f"{path}: expected {(expected_rows,1280)}, found {x.shape}")
    return l2_rows(x)


def mean_unit_embedding(arrays: list[np.ndarray]) -> np.ndarray:
    total = np.zeros(arrays[0].shape, dtype=np.float64)
    for x in arrays:
        total += x
    return l2_rows(total)


def evaluate_target(direction: np.ndarray, limb_x: np.ndarray, limb_obs: pd.DataFrame) -> dict:
    scores = np.asarray(limb_x @ direction).ravel()
    libs = limb_obs["sample"].astype(str).to_numpy()
    aer_mask = limb_obs["cluster"].astype(str).eq("AER").to_numpy()
    identity_rows = []
    for lib in sorted(pd.unique(libs)):
        in_lib = libs == lib
        aer = in_lib & aer_mask
        other = in_lib & ~aer_mask
        if aer.sum() < 10 or other.sum() < 10:
            continue
        diff = float(np.median(scores[aer]) - np.median(scores[other]))
        identity_rows.append(
            {
                "sample": lib,
                "difference": diff,
                "n_AER": int(aer.sum()),
                "n_other": int(other.sum()),
            }
        )
    identity = pd.DataFrame(identity_rows)
    identity_p = float(MA.exact_sign_flip_p(identity.difference.to_numpy()))

    condition_b = limb_obs["condition"].astype(str).eq("B").to_numpy()
    stages = limb_obs["stage"].to_numpy(int)
    competence_rows = []
    for lib in sorted(pd.unique(libs[condition_b])):
        mask = (libs == lib) & condition_b
        competence_rows.append(
            {
                "sample": lib,
                "stage": int(stages[mask][0]),
                "n_cells": int(mask.sum()),
                "median_score": float(np.median(scores[mask])),
            }
        )
    competence = pd.DataFrame(competence_rows)
    effect, pvalue = MA.exact_stage_permutation_p(competence)
    means = competence.groupby("stage").median_score.mean().to_dict()
    medians = competence.groupby("stage").median_score.median().to_dict()
    s52 = competence.loc[competence.stage.eq(52), "median_score"].to_numpy()
    s58 = competence.loc[competence.stage.eq(58), "median_score"].to_numpy()
    return {
        "identity_positive_libraries": int((identity.difference > 0).sum()),
        "identity_n_libraries": int(len(identity)),
        "identity_exact_signflip_p": identity_p,
        "identity_library_rows": identity_rows,
        "stage52_minus_stage58": float(effect),
        "stage_exact_permutation_p": float(pvalue),
        "stage_group_means": means,
        "stage_group_medians": medians,
        "mean_order_52_gt_56_gt_58": bool(means[52] > means[56] > means[58]),
        "median_order_52_gt_56_gt_58": bool(medians[52] > medians[56] > medians[58]),
        "perfect_stage52_gt_stage58": bool(s52.min() > s58.max()),
        "competence_library_rows": competence_rows,
    }


def endpoint_row(label: str, source_seed, target_seed, endpoint: dict) -> dict:
    return {
        "label": label,
        "source_seed": source_seed,
        "target_seed": target_seed,
        "AER_positive": endpoint["identity_positive_libraries"],
        "AER_total": endpoint["identity_n_libraries"],
        "AER_exact_p": endpoint["identity_exact_signflip_p"],
        "stage52_minus_stage58": endpoint["stage52_minus_stage58"],
        "stage_exact_p": endpoint["stage_exact_permutation_p"],
        "mean_order": endpoint["mean_order_52_gt_56_gt_58"],
        "median_order": endpoint["median_order_52_gt_56_gt_58"],
        "perfect_52_gt_58": endpoint["perfect_stage52_gt_stage58"],
    }


def summarize_rows(frame: pd.DataFrame) -> dict:
    return {
        "n_technical_combinations": int(len(frame)),
        "effect_min_median_max": [
            float(frame.stage52_minus_stage58.min()),
            float(frame.stage52_minus_stage58.median()),
            float(frame.stage52_minus_stage58.max()),
        ],
        "exact_p_min_median_max": [
            float(frame.stage_exact_p.min()),
            float(frame.stage_exact_p.median()),
            float(frame.stage_exact_p.max()),
        ],
        "n_effect_positive": int((frame.stage52_minus_stage58 > 0).sum()),
        "n_exact_p_le_0_05": int((frame.stage_exact_p <= 0.05).sum()),
        "n_mean_order": int(frame.mean_order.sum()),
        "n_median_order": int(frame.median_order.sum()),
        "n_perfect_52_gt_58": int(frame.perfect_52_gt_58.sum()),
        "n_AER_exact_p_le_0_05": int((frame.AER_exact_p <= 0.05).sum()),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    tail_obj = ad.read_h5ad(ROOT / "data/processed/tail_roc_epidermis_counts.h5ad", backed="r")
    tail_obs = tail_obj.obs.copy().reset_index(drop=True)
    tail_names = tail_obj.obs_names.astype(str).to_numpy(copy=True)
    tail_obj.file.close()
    limb_obj = ad.read_h5ad(ROOT / "data/processed/limb_tp63_epidermis_counts.h5ad", backed="r")
    limb_obs = limb_obj.obs.copy().reset_index(drop=True)
    limb_names = limb_obj.obs_names.astype(str).to_numpy(copy=True)
    limb_obj.file.close()

    # Load ten canonical Monte Carlo realizations.
    canonical_tail = {
        seed: load_normalized(canonical_path("tail", seed), len(tail_obs)) for seed in SEEDS
    }
    canonical_limb = {
        seed: load_normalized(canonical_path("limb", seed), len(limb_obs)) for seed in SEEDS
    }
    ensemble_tail = mean_unit_embedding([canonical_tail[s] for s in SEEDS])
    ensemble_limb = mean_unit_embedding([canonical_limb[s] for s in SEEDS])
    np.save(RESULTS / "tail_full_gene_10seed_ensemble.npy", ensemble_tail.astype(np.float32))
    np.save(RESULTS / "limb_full_gene_10seed_ensemble.npy", ensemble_limb.astype(np.float32))

    fits = {seed: MA.fit_source_reader(canonical_tail[seed], tail_obs) for seed in SEEDS}
    directions = {seed: unit(fits[seed].direction) for seed in SEEDS}
    ensemble_fit = MA.fit_source_reader(ensemble_tail, tail_obs)
    ensemble_direction = unit(ensemble_fit.direction)
    np.save(RESULTS / "tail_full_gene_10seed_ensemble_reader.npy", ensemble_direction)

    # Same-cell technical stability to the ten-seed extrinsic mean.
    cell_rows = []
    for dataset, arrays, ensemble in (
        ("tail", canonical_tail, ensemble_tail),
        ("limb", canonical_limb, ensemble_limb),
    ):
        for seed in SEEDS:
            cosine = np.sum(arrays[seed] * ensemble, axis=1)
            cell_rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "q05": float(np.quantile(cosine, 0.05)),
                    "q25": float(np.quantile(cosine, 0.25)),
                    "median": float(np.median(cosine)),
                    "q75": float(np.quantile(cosine, 0.75)),
                    "q95": float(np.quantile(cosine, 0.95)),
                    "mean": float(np.mean(cosine)),
                }
            )
    cell_frame = pd.DataFrame(cell_rows)
    cell_frame.to_csv(SOURCE / "canonical_cell_to_ensemble_cosines.tsv", sep="\t", index=False)

    # Pairwise same-cell and source-reader cosines.
    pairwise_rows = []
    reader_rows = []
    for a, b in itertools.product(SEEDS, repeat=2):
        pairwise_rows.extend(
            [
                {
                    "dataset": "tail",
                    "seed_a": a,
                    "seed_b": b,
                    "median_same_cell_cosine": float(
                        np.median(np.sum(canonical_tail[a] * canonical_tail[b], axis=1))
                    ),
                },
                {
                    "dataset": "limb",
                    "seed_a": a,
                    "seed_b": b,
                    "median_same_cell_cosine": float(
                        np.median(np.sum(canonical_limb[a] * canonical_limb[b], axis=1))
                    ),
                },
            ]
        )
        reader_rows.append(
            {"seed_a": a, "seed_b": b, "reader_cosine": float(directions[a] @ directions[b])}
        )
    pairwise_frame = pd.DataFrame(pairwise_rows)
    reader_frame = pd.DataFrame(reader_rows)
    pairwise_frame.to_csv(SOURCE / "canonical_pairwise_cell_cosines.tsv", sep="\t", index=False)
    reader_frame.to_csv(SOURCE / "canonical_reader_cosine_matrix.tsv", sep="\t", index=False)

    # All 10 x 10 end-to-end source-reader/target-embedding combinations.
    cross_rows = []
    cross_details = {}
    for source_seed, target_seed in itertools.product(SEEDS, repeat=2):
        endpoint = evaluate_target(directions[source_seed], canonical_limb[target_seed], limb_obs)
        key = f"source{source_seed}_target{target_seed}"
        cross_details[key] = endpoint
        cross_rows.append(endpoint_row(key, source_seed, target_seed, endpoint))
    cross_frame = pd.DataFrame(cross_rows)
    cross_frame.to_csv(SOURCE / "canonical_10x10_transfer.tsv", sep="\t", index=False)

    ensemble_endpoint = evaluate_target(ensemble_direction, ensemble_limb, limb_obs)

    # Nested convergence curve relative to the ten-seed ensemble.
    convergence_rows = []
    for m in (1, 2, 3, 4, 6, 8, 10):
        chosen = SEEDS[:m]
        tail_m = mean_unit_embedding([canonical_tail[s] for s in chosen])
        limb_m = mean_unit_embedding([canonical_limb[s] for s in chosen])
        fit_m = MA.fit_source_reader(tail_m, tail_obs)
        direction_m = unit(fit_m.direction)
        endpoint_m = evaluate_target(direction_m, limb_m, limb_obs)
        row = endpoint_row(f"nested_first_{m}_seeds", "ensemble", "ensemble", endpoint_m)
        row.update(
            {
                "M": m,
                "tail_cell_cosine_to_M10_median": float(
                    np.median(np.sum(tail_m * ensemble_tail, axis=1))
                ),
                "limb_cell_cosine_to_M10_median": float(
                    np.median(np.sum(limb_m * ensemble_limb, axis=1))
                ),
                "reader_cosine_to_M10": float(direction_m @ ensemble_direction),
            }
        )
        convergence_rows.append(row)
    convergence_frame = pd.DataFrame(convergence_rows)
    convergence_frame.to_csv(SOURCE / "canonical_nested_convergence.tsv", sep="\t", index=False)

    # Leave-one-seed-out ensemble stability.
    loseed_rows = []
    for omitted in SEEDS:
        chosen = tuple(s for s in SEEDS if s != omitted)
        tail_loo = mean_unit_embedding([canonical_tail[s] for s in chosen])
        limb_loo = mean_unit_embedding([canonical_limb[s] for s in chosen])
        fit_loo = MA.fit_source_reader(tail_loo, tail_obs)
        direction_loo = unit(fit_loo.direction)
        endpoint_loo = evaluate_target(direction_loo, limb_loo, limb_obs)
        row = endpoint_row(f"omit_seed_{omitted}", "ensemble", "ensemble", endpoint_loo)
        row.update(
            {
                "omitted_seed": omitted,
                "reader_cosine_to_full_ensemble": float(direction_loo @ ensemble_direction),
                "tail_cell_cosine_to_full_ensemble_median": float(
                    np.median(np.sum(tail_loo * ensemble_tail, axis=1))
                ),
                "limb_cell_cosine_to_full_ensemble_median": float(
                    np.median(np.sum(limb_loo * ensemble_limb, axis=1))
                ),
            }
        )
        loseed_rows.append(row)
    loseed_frame = pd.DataFrame(loseed_rows)
    loseed_frame.to_csv(SOURCE / "canonical_leave_one_seed_out.tsv", sep="\t", index=False)

    # Alternative full-gene sampling-method sensitivity.
    alt_cross_rows = []
    method_rows = []
    alternative_details = {}
    method_ensemble_directions = {
        "canonical_weighted_with_replacement": ensemble_direction,
    }
    method_ensemble_limbs = {
        "canonical_weighted_with_replacement": ensemble_limb,
    }
    for method in METHODS:
        alt_tail = {
            seed: load_normalized(alternative_path("tail", method, seed), len(tail_obs))
            for seed in ALT_SEEDS
        }
        alt_limb = {
            seed: load_normalized(alternative_path("limb", method, seed), len(limb_obs))
            for seed in ALT_SEEDS
        }
        alt_fits = {seed: MA.fit_source_reader(alt_tail[seed], tail_obs) for seed in ALT_SEEDS}
        alt_dirs = {seed: unit(alt_fits[seed].direction) for seed in ALT_SEEDS}
        detail = {"cross_seed": {}}
        for source_seed, target_seed in itertools.product(ALT_SEEDS, repeat=2):
            endpoint = evaluate_target(alt_dirs[source_seed], alt_limb[target_seed], limb_obs)
            key = f"source{source_seed}_target{target_seed}"
            detail["cross_seed"][key] = endpoint
            row = endpoint_row(f"{method}_{key}", source_seed, target_seed, endpoint)
            row["method"] = method
            alt_cross_rows.append(row)

        alt_tail_ens = mean_unit_embedding([alt_tail[s] for s in ALT_SEEDS])
        alt_limb_ens = mean_unit_embedding([alt_limb[s] for s in ALT_SEEDS])
        alt_ens_fit = MA.fit_source_reader(alt_tail_ens, tail_obs)
        alt_ens_dir = unit(alt_ens_fit.direction)
        alt_endpoint = evaluate_target(alt_ens_dir, alt_limb_ens, limb_obs)
        method_ensemble_directions[method] = alt_ens_dir
        method_ensemble_limbs[method] = alt_limb_ens
        detail["ensemble_endpoint"] = alt_endpoint
        method_rows.append(
            {
                "method": method,
                "n_seeds": 2,
                "tail_cell_cosine_to_canonical10_median": float(
                    np.median(np.sum(alt_tail_ens * ensemble_tail, axis=1))
                ),
                "limb_cell_cosine_to_canonical10_median": float(
                    np.median(np.sum(alt_limb_ens * ensemble_limb, axis=1))
                ),
                "reader_cosine_to_canonical10": float(alt_ens_dir @ ensemble_direction),
                **endpoint_row(method, "ensemble", "ensemble", alt_endpoint),
            }
        )
        alternative_details[method] = detail

    # Include canonical ensemble as the reference row in the method table.
    canonical_method_row = {
        "method": "canonical_weighted_with_replacement",
        "n_seeds": 10,
        "tail_cell_cosine_to_canonical10_median": 1.0,
        "limb_cell_cosine_to_canonical10_median": 1.0,
        "reader_cosine_to_canonical10": 1.0,
        **endpoint_row(
            "canonical_weighted_with_replacement",
            "ensemble",
            "ensemble",
            ensemble_endpoint,
        ),
    }
    method_frame = pd.DataFrame([canonical_method_row] + method_rows)
    alt_cross_frame = pd.DataFrame(alt_cross_rows)
    method_frame.to_csv(SOURCE / "sampling_method_ensemble_sensitivity.tsv", sep="\t", index=False)
    alt_cross_frame.to_csv(SOURCE / "alternative_2x2_transfer.tsv", sep="\t", index=False)

    # Cross source-method and target-method ensembles to localize method dependence.
    method_cross_rows = []
    method_cross_details = {}
    method_order = (
        "canonical_weighted_with_replacement",
        "weighted_without_replacement",
        "top_expression_1024",
    )
    for source_method, target_method in itertools.product(method_order, repeat=2):
        endpoint = evaluate_target(
            method_ensemble_directions[source_method], method_ensemble_limbs[target_method], limb_obs
        )
        key = f"source={source_method}|target={target_method}"
        method_cross_details[key] = endpoint
        row = endpoint_row(key, source_method, target_method, endpoint)
        row.update({"source_method": source_method, "target_method": target_method})
        method_cross_rows.append(row)
    method_cross_frame = pd.DataFrame(method_cross_rows)
    method_cross_frame.to_csv(SOURCE / "sampling_method_3x3_transfer.tsv", sep="\t", index=False)

    payload = {
        "design": {
            "canonical_seeds": list(SEEDS),
            "canonical_cross_combinations": 100,
            "alternative_methods": list(METHODS),
            "alternative_seeds": list(ALT_SEEDS),
            "biological_inference_unit": "deposited library",
            "technical_seed_combinations_are_not_independent_samples": True,
        },
        "canonical_summary": summarize_rows(cross_frame),
        "canonical_ensemble_endpoint": ensemble_endpoint,
        "canonical_cross_details": cross_details,
        "canonical_cell_to_ensemble": cell_rows,
        "canonical_nested_convergence": convergence_rows,
        "canonical_leave_one_seed_out": loseed_rows,
        "sampling_method_ensemble_rows": method_frame.to_dict("records"),
        "sampling_method_3x3_rows": method_cross_frame.to_dict("records"),
        "sampling_method_3x3_details": method_cross_details,
        "alternative_details": alternative_details,
        "cell_order": {
            "tail_n": len(tail_names),
            "limb_n": len(limb_names),
            "tail_first_last": [tail_names[0], tail_names[-1]],
            "limb_first_last": [limb_names[0], limb_names[-1]],
        },
    }
    write_json(RESULTS / "sampling_robustness_results.json", payload)
    print(json.dumps(serializable({
        "canonical_summary": payload["canonical_summary"],
        "canonical_ensemble": endpoint_row("ensemble", "ensemble", "ensemble", ensemble_endpoint),
        "method_rows": method_frame.to_dict("records"),
    }), indent=2), flush=True)


if __name__ == "__main__":
    main()
