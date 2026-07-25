#!/usr/bin/env python
"""Execute the frozen biological endpoints and comparator analysis."""
from __future__ import annotations

import itertools
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import harmonypy as hm
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
EMBEDDINGS = ROOT / "embeddings"
RESULTS = PACKAGE / "analysis" / "core_frog" / "results"
PROVENANCE = ROOT / "provenance"
RESULTS.mkdir(parents=True, exist_ok=True)


def serializable(value):
    if isinstance(value, dict):
        return {str(key): serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(serializable(payload), indent=2, sort_keys=True) + "\n")


def l2_normalize(matrix):
    if sparse.issparse(matrix):
        norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
        norms[norms == 0] = 1
        return sparse.diags(1.0 / norms) @ matrix
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return matrix / norms


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).ravel()
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise RuntimeError("Zero-length reader direction")
    return vector / norm


def mean_rows(matrix, mask: np.ndarray) -> np.ndarray:
    return np.asarray(matrix[mask].mean(axis=0)).ravel()


def dot_rows(matrix, direction: np.ndarray) -> np.ndarray:
    return np.asarray(matrix @ direction).ravel()


@dataclass
class ReaderFit:
    direction: np.ndarray
    source_scores: np.ndarray
    source_threshold_95: float
    library_directions: dict[str, np.ndarray]
    loo_direction_cosines: dict[str, float]
    loo_aurocs: dict[str, float]
    loo_auroc_eligible: dict[str, bool]


def fit_source_reader(matrix, obs: pd.DataFrame) -> ReaderFit:
    x = l2_normalize(matrix)
    directions: dict[str, np.ndarray] = {}
    for sample in sorted(obs["sample"].astype(str).unique()):
        sample_mask = obs["sample"].astype(str).eq(sample).to_numpy()
        roc = sample_mask & obs["cluster"].eq("ROCs").to_numpy()
        epidermis = sample_mask & obs["cluster"].eq("Epidermis").to_numpy()
        if roc.sum() == 0 or epidermis.sum() == 0:
            continue
        roc_centroid = unit(mean_rows(x, roc))
        epi_centroid = unit(mean_rows(x, epidermis))
        directions[sample] = unit(roc_centroid - epi_centroid)
    if len(directions) < 2:
        raise RuntimeError("Too few source libraries for an equal-library reader")
    direction = unit(np.mean(np.stack(list(directions.values())), axis=0))
    scores = dot_rows(x, direction)
    threshold = float(np.quantile(scores[obs.cluster.eq("Epidermis").to_numpy()], 0.95))
    loo_cosines: dict[str, float] = {}
    loo_aurocs: dict[str, float] = {}
    loo_eligible: dict[str, bool] = {}
    for held_out in directions:
        loo = unit(np.mean(np.stack([value for key, value in directions.items() if key != held_out]), axis=0))
        loo_cosines[held_out] = float(np.dot(direction, loo))
        mask = obs["sample"].astype(str).eq(held_out).to_numpy()
        labels = obs.loc[mask, "cluster"].eq("ROCs").astype(int).to_numpy()
        loo_aurocs[held_out] = float(roc_auc_score(labels, dot_rows(x[mask], loo)))
        loo_eligible[held_out] = bool(labels.sum() >= 5 and (len(labels) - labels.sum()) >= 5)
    return ReaderFit(direction, scores, threshold, directions, loo_cosines, loo_aurocs, loo_eligible)


def exact_sign_flip_p(differences: np.ndarray) -> float:
    differences = np.asarray(differences, dtype=float)
    observed = differences.mean()
    statistics = []
    for signs in itertools.product([-1.0, 1.0], repeat=len(differences)):
        statistics.append(np.mean(differences * np.asarray(signs)))
    return float(np.mean(np.asarray(statistics) >= observed - 1e-12))


def exact_stage_permutation_p(frame: pd.DataFrame) -> tuple[float, float]:
    values = frame["median_score"].to_numpy(float)
    stages = frame["stage"].to_numpy(int)
    n52, n56 = int((stages == 52).sum()), int((stages == 56).sum())
    observed = float(values[stages == 52].mean() - values[stages == 58].mean())
    all_indices = set(range(len(values)))
    null: list[float] = []
    for idx52_tuple in itertools.combinations(range(len(values)), n52):
        idx52 = set(idx52_tuple)
        remaining = sorted(all_indices - idx52)
        for idx56_tuple in itertools.combinations(remaining, n56):
            idx56 = set(idx56_tuple)
            idx58 = sorted(all_indices - idx52 - idx56)
            null.append(values[list(idx52)].mean() - values[idx58].mean())
    return observed, float(np.mean(np.asarray(null) >= observed - 1e-12))


def exact_group_permutation_p(values: np.ndarray, labels: np.ndarray, positive: str) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=str)
    n_positive = int((labels == positive).sum())
    observed = float(values[labels == positive].mean() - values[labels != positive].mean())
    null = []
    indices = np.arange(len(values))
    for chosen in itertools.combinations(indices, n_positive):
        mask = np.zeros(len(values), dtype=bool)
        mask[list(chosen)] = True
        null.append(values[mask].mean() - values[~mask].mean())
    return observed, float(np.mean(np.asarray(null) >= observed - 1e-12))


def standardized_mean(values_a: np.ndarray, values_b: np.ndarray) -> float:
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    pooled = math.sqrt(
        ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1))
        / max(len(a) + len(b) - 2, 1)
    )
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else float("nan")


def evaluate_representation(
    name: str,
    source,
    limb,
    human,
    source_obs: pd.DataFrame,
    limb_obs: pd.DataFrame,
    human_obs: pd.DataFrame,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    fit = fit_source_reader(source, source_obs)
    limb_scores = dot_rows(l2_normalize(limb), fit.direction)
    human_scores = dot_rows(l2_normalize(human), fit.direction)

    eligible_rows: list[dict[str, object]] = []
    for sample in sorted(limb_obs["sample"].astype(str).unique()):
        mask = limb_obs["sample"].astype(str).eq(sample).to_numpy()
        aer = mask & limb_obs.cluster.eq("AER").to_numpy()
        other = mask & limb_obs.cluster.ne("AER").to_numpy()
        if aer.sum() < 10 or other.sum() < 10:
            continue
        eligible_rows.append(
            {
                "sample": sample,
                "stage": int(limb_obs.loc[mask, "stage"].iloc[0]),
                "condition": str(limb_obs.loc[mask, "condition"].iloc[0]),
                "n_AER": int(aer.sum()),
                "n_other": int(other.sum()),
                "median_AER": float(np.median(limb_scores[aer])),
                "median_other": float(np.median(limb_scores[other])),
                "difference": float(np.median(limb_scores[aer]) - np.median(limb_scores[other])),
            }
        )
    identity = pd.DataFrame(eligible_rows)
    identity_p = exact_sign_flip_p(identity.difference.to_numpy())
    identity_pass = bool((identity.difference > 0).all() and identity_p <= 0.05)

    competence_rows: list[dict[str, object]] = []
    for sample in sorted(limb_obs.loc[limb_obs.condition.eq("B"), "sample"].astype(str).unique()):
        mask = limb_obs["sample"].astype(str).eq(sample).to_numpy()
        competence_rows.append(
            {
                "sample": sample,
                "stage": int(limb_obs.loc[mask, "stage"].iloc[0]),
                "n_cells": int(mask.sum()),
                "median_score": float(np.median(limb_scores[mask])),
            }
        )
    competence = pd.DataFrame(competence_rows)
    competence_effect, competence_p = exact_stage_permutation_p(competence)
    stage_means = competence.groupby("stage").median_score.mean().to_dict()
    competence_ordered = bool(stage_means[52] > stage_means[56] > stage_means[58])
    competence_pass = bool(competence_ordered and competence_p <= 0.05)

    donor = (
        pd.DataFrame(
            {
                "donor": human_obs["donor"].astype(str).to_numpy(),
                "outcome": human_obs["outcome"].astype(str).to_numpy(),
                "score": human_scores,
                "above_source_epi_95": human_scores > fit.source_threshold_95,
            }
        )
        .groupby(["donor", "outcome"], observed=True)
        .agg(median_score=("score", "median"), fraction_above_source_epi_95=("above_source_epi_95", "mean"), n_cells=("score", "size"))
        .reset_index()
    )
    human_effect, human_p = exact_group_permutation_p(
        donor.median_score.to_numpy(), donor.outcome.astype(str).to_numpy(), "healer"
    )
    sensitivity_effect, sensitivity_p = exact_group_permutation_p(
        donor.fraction_above_source_epi_95.to_numpy(), donor.outcome.astype(str).to_numpy(), "healer"
    )
    human_pass = bool(human_effect > 0 and human_p <= 0.05)

    identity_std = float(identity.difference.mean() / identity.difference.std(ddof=1))
    competence_std = standardized_mean(
        competence.loc[competence.stage.eq(52), "median_score"].to_numpy(),
        competence.loc[competence.stage.eq(58), "median_score"].to_numpy(),
    )
    human_std = standardized_mean(
        donor.loc[donor.outcome.eq("healer"), "median_score"].to_numpy(),
        donor.loc[donor.outcome.eq("nonhealer"), "median_score"].to_numpy(),
    )
    mean_std = float(np.nanmean([identity_std, competence_std, human_std]))
    result = {
        "name": name,
        "source": {
            "n_libraries": len(fit.library_directions),
            "source_epi_95_threshold": fit.source_threshold_95,
            "min_LOO_direction_cosine": min(fit.loo_direction_cosines.values()),
            "min_LOO_ROC_AUROC_all_descriptive": min(fit.loo_aurocs.values()),
            "min_LOO_ROC_AUROC_eligible": min(
                value for key, value in fit.loo_aurocs.items() if fit.loo_auroc_eligible[key]
            ),
            "LOO_AUROC_eligibility": fit.loo_auroc_eligible,
            "LOO_direction_cosines": fit.loo_direction_cosines,
            "LOO_ROC_AUROCs": fit.loo_aurocs,
        },
        "identity_transfer": {
            "eligible_libraries": len(identity),
            "positive_libraries": int((identity.difference > 0).sum()),
            "exact_one_sided_p": identity_p,
            "mean_library_difference": float(identity.difference.mean()),
            "standardized_effect": identity_std,
            "pass": identity_pass,
            "libraries": identity.to_dict("records"),
        },
        "competence_ordering": {
            "stage_group_means": {str(key): float(value) for key, value in stage_means.items()},
            "stage52_minus_stage58": competence_effect,
            "exact_one_sided_p": competence_p,
            "ordered_52_gt_56_gt_58": competence_ordered,
            "standardized_effect_52_vs_58": competence_std,
            "pass": competence_pass,
            "libraries": competence.to_dict("records"),
        },
        "human_healing": {
            "healer_minus_nonhealer": human_effect,
            "exact_one_sided_p": human_p,
            "standardized_effect": human_std,
            "pass": human_pass,
            "rare_state_fraction_effect": sensitivity_effect,
            "rare_state_fraction_p_sensitivity_only": sensitivity_p,
            "donors": donor.to_dict("records"),
        },
        "all_three_biological_endpoints_pass": bool(identity_pass and competence_pass and human_pass),
        "mean_standardized_effect": mean_std,
    }
    arrays = {
        "direction": fit.direction,
        "source_scores": fit.source_scores,
        "limb_scores": limb_scores,
        "human_scores": human_scores,
    }
    return result, arrays


HOMEOL_SUFFIX = re.compile(r"\.(?:L|S)$", re.IGNORECASE)


def base_symbol(value: str) -> str:
    return HOMEOL_SUFFIX.sub("", str(value)).upper()


def read_counts(path: Path, mask: np.ndarray | None = None) -> tuple[sparse.csr_matrix, pd.DataFrame, np.ndarray]:
    obj = ad.read_h5ad(path)
    source = obj.layers["counts"] if "counts" in obj.layers else obj.X
    counts = source.tocsr()
    obs = obj.obs.copy().reset_index(drop=False)
    genes = obj.var_names.astype(str).to_numpy()
    if mask is not None:
        counts = counts[mask]
        obs = obs.loc[mask].reset_index(drop=True)
    return counts, obs, genes


def collapse_to_shared(
    counts: sparse.csr_matrix,
    genes: np.ndarray,
    shared: np.ndarray,
    xla: bool,
) -> sparse.csr_matrix:
    shared_to_col = {gene: idx for idx, gene in enumerate(shared)}
    rows: list[int] = []
    cols: list[int] = []
    for row, gene in enumerate(genes):
        symbol = base_symbol(gene) if xla else str(gene).upper()
        if symbol in shared_to_col:
            rows.append(row)
            cols.append(shared_to_col[symbol])
    mapping = sparse.csr_matrix(
        (np.ones(len(rows)), (np.asarray(rows), np.asarray(cols))),
        shape=(len(genes), len(shared)),
    )
    return (counts @ mapping).tocsr()


def log_normalize(counts: sparse.csr_matrix) -> sparse.csr_matrix:
    counts = counts.astype(np.float64).tocsr()
    totals = np.asarray(counts.sum(axis=1)).ravel()
    totals[totals == 0] = 1
    normalized = sparse.diags(1e4 / totals) @ counts
    normalized.data = np.log1p(normalized.data)
    return normalized.tocsr()


def build_expression_representations(
    source_obs: pd.DataFrame,
    limb_obs: pd.DataFrame,
    human_obs: pd.DataFrame,
) -> dict[str, tuple[object, object, object]]:
    sparse_paths = [
        RESULTS / "shared_source_lognorm.npz",
        RESULTS / "shared_limb_lognorm.npz",
        RESULTS / "shared_human_epithelial_lognorm.npz",
    ]
    dense_paths = {
        "source_svd": RESULTS / "shared_source_svd.npy",
        "limb_svd": RESULTS / "shared_limb_svd.npy",
        "human_svd": RESULTS / "shared_human_svd.npy",
        "source_harmony": RESULTS / "shared_source_harmony.npy",
        "limb_harmony": RESULTS / "shared_limb_harmony.npy",
        "human_harmony": RESULTS / "shared_human_harmony.npy",
    }
    if all(path.exists() for path in sparse_paths) and all(path.exists() for path in dense_paths.values()):
        source, limb, human = [sparse.load_npz(path) for path in sparse_paths]
        dense = {key: np.load(path, mmap_mode="r") for key, path in dense_paths.items()}
        return {
            "direct_shared_symbol_expression": (source, limb, human),
            "strict_shared_symbol_source_only_SVD": (
                dense["source_svd"], dense["limb_svd"], dense["human_svd"]
            ),
            "target_aware_Harmony_context": (
                dense["source_harmony"], dense["limb_harmony"], dense["human_harmony"]
            ),
        }
    source_counts, _, xla_genes = read_counts(PROCESSED / "tail_roc_epidermis_counts.h5ad")
    limb_counts, _, limb_genes = read_counts(PROCESSED / "limb_tp63_epidermis_counts.h5ad")
    human_obj = ad.read_h5ad(RAW / "gse165816_dfu_outcome_counts.h5ad")
    epithelial_mask = human_obj.obs.marker_lineage.eq("epithelial").to_numpy()
    human_source = human_obj.layers["counts"] if "counts" in human_obj.layers else human_obj.X
    human_counts = human_source[epithelial_mask].tocsr()
    human_genes = human_obj.var_names.astype(str).to_numpy()
    xla_symbols = {base_symbol(gene) for gene in xla_genes}
    human_symbols = {str(gene).upper() for gene in human_genes}
    shared = np.asarray(sorted(xla_symbols & human_symbols), dtype=str)
    if len(shared) < 2000:
        raise RuntimeError(f"Only {len(shared)} shared symbols")
    source = log_normalize(collapse_to_shared(source_counts, xla_genes, shared, xla=True))
    limb = log_normalize(collapse_to_shared(limb_counts, limb_genes, shared, xla=True))
    human = log_normalize(collapse_to_shared(human_counts, human_genes, shared, xla=False))
    sparse.save_npz(RESULTS / "shared_source_lognorm.npz", source)
    sparse.save_npz(RESULTS / "shared_limb_lognorm.npz", limb)
    sparse.save_npz(RESULTS / "shared_human_epithelial_lognorm.npz", human)
    pd.Series(shared).to_csv(RESULTS / "shared_gene_symbols.csv.gz", index=False, header=False, compression="gzip")

    svd = TruncatedSVD(n_components=128, random_state=20260715, n_iter=7)
    source_svd = svd.fit_transform(source)
    limb_svd = svd.transform(limb)
    human_svd = svd.transform(human)
    np.save(dense_paths["source_svd"], source_svd)
    np.save(dense_paths["limb_svd"], limb_svd)
    np.save(dense_paths["human_svd"], human_svd)

    combined = sparse.vstack([source, limb, human], format="csr")
    joint_svd = TruncatedSVD(n_components=50, random_state=20260715, n_iter=7)
    pcs = joint_svd.fit_transform(combined)
    dataset = np.repeat(
        ["tail_source", "limb_target", "human_target"],
        [source.shape[0], limb.shape[0], human.shape[0]],
    )
    meta = pd.DataFrame({"dataset": dataset})
    harmony = hm.run_harmony(pcs, meta, "dataset", random_state=20260715, verbose=False)
    corrected = np.asarray(harmony.Z_corr)
    if corrected.shape[0] == pcs.shape[1] and corrected.shape[1] == pcs.shape[0]:
        corrected = corrected.T
    if corrected.shape != pcs.shape:
        raise ValueError(f"Unexpected Harmony shape {corrected.shape}, expected {pcs.shape}")
    n_source, n_limb = source.shape[0], limb.shape[0]
    source_harmony = corrected[:n_source]
    limb_harmony = corrected[n_source : n_source + n_limb]
    human_harmony = corrected[n_source + n_limb :]
    np.save(dense_paths["source_harmony"], source_harmony)
    np.save(dense_paths["limb_harmony"], limb_harmony)
    np.save(dense_paths["human_harmony"], human_harmony)
    write_json(
        PROVENANCE / "expression_comparators.json",
        {
            "shared_symbols": len(shared),
            "normalization": "counts per 10,000 followed by log1p",
            "direct": "L2-normalized shared-symbol expression",
            "source_only_SVD": {"components": 128, "fit": "tail source only"},
            "Harmony_context": {
                "components": 50,
                "SVD_fit": "all three datasets",
                "Harmony_covariate": "dataset",
                "target_aware": True,
                "target_labels_used": False,
            },
        },
    )
    return {
        "direct_shared_symbol_expression": (source, limb, human),
        "strict_shared_symbol_source_only_SVD": (source_svd, limb_svd, human_svd),
        "target_aware_Harmony_context": (source_harmony, limb_harmony, human_harmony),
    }


def load_obs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    source = ad.read_h5ad(PROCESSED / "tail_roc_epidermis_counts.h5ad", backed="r")
    source_obs = source.obs.copy().reset_index(drop=True)
    source.file.close()
    limb = ad.read_h5ad(PROCESSED / "limb_tp63_epidermis_counts.h5ad", backed="r")
    limb_obs = limb.obs.copy().reset_index(drop=True)
    limb.file.close()
    human = ad.read_h5ad(RAW / "gse165816_dfu_outcome_counts.h5ad", backed="r")
    epithelial_mask = human.obs.marker_lineage.eq("epithelial").to_numpy()
    human_obs = human.obs.loc[epithelial_mask].copy().reset_index(drop=True)
    human.file.close()
    return source_obs, limb_obs, human_obs, epithelial_mask


def main() -> None:
    source_obs, limb_obs, human_obs, epithelial_mask = load_obs()
    representations: dict[str, tuple[object, object, object]] = {}
    for family, stems in {
        "native_full_gene_UCE": ("tail_native", "limb_native"),
        "tropicalis_symbol_collapsed_UCE": ("tail_tropicalis_collapsed", "limb_tropicalis_collapsed"),
    }.items():
        for seed in (42, 43):
            source = np.load(EMBEDDINGS / f"{stems[0]}_uce_seed{seed}.npy", mmap_mode="r")
            limb = np.load(EMBEDDINGS / f"{stems[1]}_uce_seed{seed}.npy", mmap_mode="r")
            human_all = np.load(EMBEDDINGS / f"human_dfu_uce_seed{seed}.npy", mmap_mode="r")
            human = np.asarray(human_all[epithelial_mask])
            representations[f"{family}_seed{seed}"] = (source, limb, human)
    representations.update(build_expression_representations(source_obs, limb_obs, human_obs))

    results: dict[str, dict[str, object]] = {}
    score_frames = {
        "source": source_obs.copy(),
        "limb": limb_obs.copy(),
        "human": human_obs.copy(),
    }
    score_arrays: dict[str, dict[str, np.ndarray]] = {}
    for name, (source, limb, human) in representations.items():
        print(f"Evaluating {name}", flush=True)
        result, arrays = evaluate_representation(
            name, source, limb, human, source_obs, limb_obs, human_obs
        )
        results[name] = result
        score_arrays[name] = arrays
        score_frames["source"][name] = arrays["source_scores"]
        score_frames["limb"][name] = arrays["limb_scores"]
        score_frames["human"][name] = arrays["human_scores"]

    for kind, frame in score_frames.items():
        frame.to_csv(RESULTS / f"{kind}_cell_scores.csv.gz", index=False, compression="gzip")

    seed_robustness: dict[str, dict[str, object]] = {}
    for family in ("native_full_gene_UCE", "tropicalis_symbol_collapsed_UCE"):
        a = score_arrays[f"{family}_seed42"]
        b = score_arrays[f"{family}_seed43"]
        same_cell = {
            key.replace("_scores", ""): float(stats.spearmanr(a[key], b[key]).statistic)
            for key in ("source_scores", "limb_scores", "human_scores")
        }
        name42, name43 = f"{family}_seed42", f"{family}_seed43"
        inferential: dict[str, float] = {}
        for endpoint, field in (
            ("identity_library_differences", "identity_transfer"),
            ("competence_library_medians", "competence_ordering"),
            ("human_donor_medians", "human_healing"),
        ):
            if field == "identity_transfer":
                left = pd.DataFrame(results[name42][field]["libraries"]).sort_values("sample").difference
                right = pd.DataFrame(results[name43][field]["libraries"]).sort_values("sample").difference
            elif field == "competence_ordering":
                left = pd.DataFrame(results[name42][field]["libraries"]).sort_values("sample").median_score
                right = pd.DataFrame(results[name43][field]["libraries"]).sort_values("sample").median_score
            else:
                left = pd.DataFrame(results[name42][field]["donors"]).sort_values("donor").median_score
                right = pd.DataFrame(results[name43][field]["donors"]).sort_values("donor").median_score
            inferential[endpoint] = float(stats.spearmanr(left, right).statistic)
        seed_robustness[family] = {
            "same_cell_descriptive": same_cell,
            "inferential_unit": inferential,
            "inferential_unit_minimum": min(inferential.values()),
            "source_reader_direction_cosine": float(np.dot(a["direction"], b["direction"])),
        }

    native_names = ["native_full_gene_UCE_seed42", "native_full_gene_UCE_seed43"]
    native_biology = all(results[name]["all_three_biological_endpoints_pass"] for name in native_names)
    native_loo = all(
        results[name]["source"]["min_LOO_direction_cosine"] >= 0.80
        and results[name]["source"]["min_LOO_ROC_AUROC_eligible"] >= 0.70
        for name in native_names
    )
    native_seed = bool(
        seed_robustness["native_full_gene_UCE"]["inferential_unit_minimum"] >= 0.75
        and seed_robustness["native_full_gene_UCE"]["source_reader_direction_cosine"] >= 0.80
    )
    robustness_pass = bool(native_loo and native_seed)

    family_summary = {
        "native_full_gene_UCE": {
            "passes_all_endpoints": native_biology,
            "mean_standardized_effect": float(np.mean([results[name]["mean_standardized_effect"] for name in native_names])),
        },
        "tropicalis_symbol_collapsed_UCE": {
            "passes_all_endpoints": all(
                results[f"tropicalis_symbol_collapsed_UCE_seed{seed}"]["all_three_biological_endpoints_pass"]
                for seed in (42, 43)
            ),
            "mean_standardized_effect": float(
                np.mean(
                    [results[f"tropicalis_symbol_collapsed_UCE_seed{seed}"]["mean_standardized_effect"] for seed in (42, 43)]
                )
            ),
        },
    }
    for name in ("direct_shared_symbol_expression", "strict_shared_symbol_source_only_SVD"):
        family_summary[name] = {
            "passes_all_endpoints": results[name]["all_three_biological_endpoints_pass"],
            "mean_standardized_effect": results[name]["mean_standardized_effect"],
        }
    other_source_only = {key: value for key, value in family_summary.items() if key != "native_full_gene_UCE"}
    uniquely_passes = bool(native_biology and not any(value["passes_all_endpoints"] for value in other_source_only.values()))
    largest_effect = bool(
        native_biology
        and family_summary["native_full_gene_UCE"]["mean_standardized_effect"]
        > max(value["mean_standardized_effect"] for value in other_source_only.values())
    )
    foundation_value = bool(uniquely_passes or largest_effect)

    if native_biology and robustness_pass and foundation_value:
        status = "GO_PAPER"
    elif native_biology:
        status = "GO_BIOLOGY_REPORT"
    else:
        status = "NO_GO"
    decision = {
        "status": status,
        "native_UCE_biological_endpoints_pass": native_biology,
        "robustness_pass": robustness_pass,
        "foundation_model_value_pass": foundation_value,
        "foundation_value_uniquely_passes": uniquely_passes,
        "foundation_value_largest_mean_standardized_effect": largest_effect,
        "seed_robustness": seed_robustness,
        "family_summary": family_summary,
        "target_aware_Harmony_context": {
            "passes_all_endpoints": results["target_aware_Harmony_context"]["all_three_biological_endpoints_pass"],
            "mean_standardized_effect": results["target_aware_Harmony_context"]["mean_standardized_effect"],
        },
    }
    write_json(RESULTS / "representation_results.json", results)
    write_json(RESULTS / "final_decision.json", decision)
    print(json.dumps(serializable(decision), indent=2), flush=True)


if __name__ == "__main__":
    main()
