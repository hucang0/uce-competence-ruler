#!/usr/bin/env python3
"""Evaluate the pre-specified GSE153596 hair-regeneration endpoints."""
from __future__ import annotations

import gzip
import itertools
import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("HAIR_BREADTH_ROOT", PACKAGE / "analysis/hair_breadth"))
READER_ROOT = PACKAGE / "reproducibility/frozen_readers"
RESULTS = ROOT / "results"


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).ravel()
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def l2_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def exact_binary(
    values: np.ndarray, labels: np.ndarray, positive: str
) -> tuple[float, float, int]:
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=str)
    n_positive = int((labels == positive).sum())
    observed = float(values[labels == positive].mean() - values[labels != positive].mean())
    null = []
    for chosen in itertools.combinations(range(len(values)), n_positive):
        mask = np.zeros(len(values), dtype=bool)
        mask[list(chosen)] = True
        null.append(float(values[mask].mean() - values[~mask].mean()))
    return observed, float(np.mean(np.asarray(null) >= observed - 1e-12)), len(null)


def exact_interaction(frame: pd.DataFrame) -> tuple[float, float, int]:
    def statistic(age_by_index: dict[int, int]) -> float:
        effects = {}
        for wound, group in frame.groupby("wound", observed=True):
            ages = np.asarray([age_by_index[i] for i in group.index])
            values = group["median_score"].to_numpy(float)
            effects[str(wound)] = float(values[ages == 2].mean() - values[ages == 21].mean())
        return effects["wounded"] - effects["unwounded"]

    observed_ages = {i: int(frame.loc[i, "age"]) for i in frame.index}
    observed = statistic(observed_ages)
    by_wound = []
    for _, group in frame.groupby("wound", sort=True, observed=True):
        indices = list(group.index)
        possibilities = []
        for chosen in itertools.combinations(indices, 3):
            selected = set(chosen)
            possibilities.append({i: (2 if i in selected else 21) for i in indices})
        by_wound.append(possibilities)
    null = []
    for combination in itertools.product(*by_wound):
        allocation: dict[int, int] = {}
        for part in combination:
            allocation.update(part)
        null.append(statistic(allocation))
    return observed, float(np.mean(np.asarray(null) >= observed - 1e-12)), len(null)


def library_table(metadata: pd.DataFrame, score: np.ndarray, seed: int) -> pd.DataFrame:
    frame = metadata[["library", "age", "wound", "phenotype", "biological_replicate"]].copy()
    frame["score"] = score
    table = (
        frame.groupby(["library", "age", "wound", "phenotype", "biological_replicate"], observed=True)
        .agg(median_score=("score", "median"), mean_score=("score", "mean"), n_cells=("score", "size"))
        .reset_index()
    )
    table.insert(0, "seed", seed)
    return table


def evaluate_primary(table: pd.DataFrame) -> dict[str, object]:
    wounded = table.loc[table["wound"].eq("wounded")].copy()
    effect, pvalue, permutations = exact_binary(
        wounded["median_score"].to_numpy(), wounded["phenotype"].to_numpy(), "regenerative"
    )
    reg = wounded.loc[wounded.phenotype.eq("regenerative"), "median_score"].to_numpy(float)
    scar = wounded.loc[wounded.phenotype.eq("scarring"), "median_score"].to_numpy(float)
    return {
        "wounded_P2_minus_P21": effect,
        "exact_one_sided_p": pvalue,
        "permutations": permutations,
        "complete_library_separation": bool(reg.min() > scar.max()),
        "regenerative_library_range": [float(reg.min()), float(reg.max())],
        "scarring_library_range": [float(scar.min()), float(scar.max())],
    }


def lineage_analysis(
    metadata: pd.DataFrame, score: np.ndarray, seed: int
) -> tuple[pd.DataFrame, dict[str, object]]:
    frame = metadata[["library", "age", "wound", "phenotype", "broad_lineage"]].copy()
    frame["score"] = score
    table = (
        frame.groupby(["library", "age", "wound", "phenotype", "broad_lineage"], observed=True)
        .agg(median_score=("score", "median"), mean_score=("score", "mean"), n_cells=("score", "size"))
        .reset_index()
    )
    table.insert(0, "seed", seed)
    wounded = table.loc[table.wound.eq("wounded")].copy()
    eligible = []
    lineage_results = {}
    for lineage, group in wounded.groupby("broad_lineage", observed=True):
        counts = group.set_index("library")["n_cells"]
        if group["library"].nunique() == 6 and int(counts.min()) >= 20:
            eligible.append(str(lineage))
            effect, pvalue, permutations = exact_binary(
                group["median_score"].to_numpy(), group["phenotype"].to_numpy(), "regenerative"
            )
            lineage_results[str(lineage)] = {
                "P2_minus_P21": effect,
                "exact_one_sided_p": pvalue,
                "permutations": permutations,
                "minimum_cells_per_library": int(group["n_cells"].min()),
            }
    eligible_table = wounded.loc[wounded["broad_lineage"].isin(eligible)]
    reweighted = (
        eligible_table.groupby(["library", "age", "phenotype"], observed=True)
        .agg(median_score=("median_score", "mean"), n_lineages=("broad_lineage", "nunique"))
        .reset_index()
    )
    if len(reweighted) == 6 and eligible:
        effect, pvalue, permutations = exact_binary(
            reweighted["median_score"].to_numpy(), reweighted["phenotype"].to_numpy(), "regenerative"
        )
    else:
        effect, pvalue, permutations = float("nan"), float("nan"), 0
    mesenchymal = lineage_results.get("mesenchymal")
    summary = {
        "eligible_equal_weight_lineages": eligible,
        "equal_lineage_reweighted": {
            "P2_minus_P21": effect,
            "exact_one_sided_p": pvalue,
            "permutations": permutations,
            "positive": bool(effect > 0),
        },
        "mesenchymal": mesenchymal,
        "all_eligible_lineages": lineage_results,
        "reweighted_libraries": reweighted.to_dict("records"),
    }
    return table, summary


def resampling(
    metadata: pd.DataFrame, scores: dict[int, np.ndarray], iterations: int = 1000, take: int = 300
) -> tuple[pd.DataFrame, dict[str, object]]:
    wounded_mask = metadata["wound"].eq("wounded").to_numpy()
    wounded = metadata.loc[wounded_mask]
    positions = np.flatnonzero(wounded_mask)
    rng = np.random.default_rng(153596)
    rows = []
    for iteration in range(iterations):
        selected = {}
        for library, frame in wounded.groupby("library", observed=True):
            pool = positions[wounded["library"].to_numpy() == library]
            selected[str(library)] = rng.choice(pool, take, replace=False)
        for seed, score in scores.items():
            library_values = []
            for library, indices in selected.items():
                meta = metadata.loc[metadata.library.eq(library)].iloc[0]
                library_values.append(
                    {
                        "phenotype": str(meta.phenotype),
                        "median_score": float(np.median(score[indices])),
                    }
                )
            frame = pd.DataFrame(library_values)
            effect = float(
                frame.loc[frame.phenotype.eq("regenerative"), "median_score"].mean()
                - frame.loc[frame.phenotype.eq("scarring"), "median_score"].mean()
            )
            rows.append({"iteration": iteration, "seed": seed, "effect": effect, "positive": effect > 0})
    table = pd.DataFrame(rows)
    summary = {}
    for seed, frame in table.groupby("seed", observed=True):
        summary[str(seed)] = {
            "positive_fraction": float(frame["positive"].mean()),
            "effect_median": float(frame["effect"].median()),
            "effect_q025": float(frame["effect"].quantile(0.025)),
            "effect_q975": float(frame["effect"].quantile(0.975)),
        }
    return table, summary


def main() -> None:
    metadata = pd.read_parquet(ROOT / "data/processed/hair_uce_metadata.parquet")
    cell_table = metadata[["library", "age", "wound", "phenotype", "biological_replicate", "blind_cluster", "broad_lineage"]].copy()
    scores = {}
    library_tables = []
    lineage_tables = []
    payload: dict[str, object] = {"primary": {}, "secondary": {}, "technical": {}}

    for seed in (42, 43):
        embedding = np.load(ROOT / f"embeddings/hair_native_uce_seed{seed}.npy", mmap_mode="r")
        with gzip.open(ROOT / f"embeddings/hair_native_uce_seed{seed}_barcodes.txt.gz", "rt") as handle:
            barcodes = [line.rstrip("\n") for line in handle]
        if barcodes != metadata.index.astype(str).tolist() or embedding.shape[0] != len(metadata):
            raise RuntimeError(f"Hair row alignment failed for seed {seed}")
        reader = unit(np.load(READER_ROOT / f"frog_limb_competence_reader_seed{seed}.npy"))
        score = l2_rows(embedding) @ reader
        scores[seed] = score
        cell_table[f"score_seed{seed}"] = score

        libraries = library_table(metadata, score, seed)
        library_tables.append(libraries)
        payload["primary"][str(seed)] = evaluate_primary(libraries)

        lineage_table, lineage_summary = lineage_analysis(metadata, score, seed)
        lineage_tables.append(lineage_table)
        payload["secondary"][str(seed)] = {"lineage": lineage_summary}

        unwounded = libraries.loc[libraries.wound.eq("unwounded")]
        context_effect, context_p, context_n = exact_binary(
            unwounded["median_score"].to_numpy(), unwounded["age"].astype(str).to_numpy(), "2"
        )
        interaction, interaction_p, interaction_n = exact_interaction(libraries)
        payload["secondary"][str(seed)].update(
            {
                "unwounded_P2_minus_P21": context_effect,
                "unwounded_exact_one_sided_p_context_only": context_p,
                "unwounded_permutations": context_n,
                "age_by_wound_interaction": interaction,
                "interaction_exact_one_sided_p_context_only": interaction_p,
                "interaction_permutations": interaction_n,
            }
        )
        payload["technical"][str(seed)] = {
            "cell_score_vs_total_counts_spearman_descriptive": float(
                stats.spearmanr(score, metadata["total_counts"].to_numpy(float)).statistic
            ),
            "cell_score_vs_n_genes_spearman_descriptive": float(
                stats.spearmanr(score, metadata["n_genes_by_counts"].to_numpy(float)).statistic
            ),
            "within_library_score_vs_total_counts_spearman_range": [
                float(
                    min(
                        stats.spearmanr(score[metadata.library.eq(lib)], metadata.loc[metadata.library.eq(lib), "total_counts"]).statistic
                        for lib in metadata.library.unique()
                    )
                ),
                float(
                    max(
                        stats.spearmanr(score[metadata.library.eq(lib)], metadata.loc[metadata.library.eq(lib), "total_counts"]).statistic
                        for lib in metadata.library.unique()
                    )
                ),
            ],
        }

    resampling_table, resampling_summary = resampling(metadata, scores)
    payload["resampling"] = resampling_summary
    payload["seed_robustness"] = {
        "cell_score_spearman": float(stats.spearmanr(scores[42], scores[43]).statistic),
        "primary_effect_same_direction": bool(
            payload["primary"]["42"]["wounded_P2_minus_P21"] > 0
            and payload["primary"]["43"]["wounded_P2_minus_P21"] > 0
        ),
    }

    primary_positive = all(payload["primary"][str(seed)]["wounded_P2_minus_P21"] > 0 for seed in (42, 43))
    p_supportive = all(payload["primary"][str(seed)]["exact_one_sided_p"] <= 0.10 for seed in (42, 43))
    p_strong = all(payload["primary"][str(seed)]["exact_one_sided_p"] <= 0.05 for seed in (42, 43))
    complete = all(payload["primary"][str(seed)]["complete_library_separation"] for seed in (42, 43))
    reweighted = all(
        payload["secondary"][str(seed)]["lineage"]["equal_lineage_reweighted"]["positive"] for seed in (42, 43)
    )
    resampling_stable = all(payload["resampling"][str(seed)]["positive_fraction"] >= 0.95 for seed in (42, 43))
    strong = bool(primary_positive and p_strong and complete and reweighted and resampling_stable)
    supportive = bool(primary_positive and p_supportive and reweighted and resampling_stable)
    composition_dependent = bool(primary_positive and not reweighted)
    classification = (
        "strong" if strong else "supportive_paper_go" if supportive else "composition_dependent" if composition_dependent else "no_support"
    )
    payload["decision"] = {
        "classification": classification,
        "paper_incorporation_gate": bool(strong or supportive),
        "primary_positive_both_seeds": primary_positive,
        "primary_p_le_0.10_both_seeds": p_supportive,
        "equal_lineage_positive_both_seeds": reweighted,
        "resampling_positive_fraction_ge_0.95_both_seeds": resampling_stable,
        "age_regeneration_confound": "P2 versus P21 jointly encodes developmental age and regenerative capacity.",
    }

    cell_table.to_parquet(RESULTS / "hair_cell_scores.parquet")
    pd.concat(library_tables, ignore_index=True).to_csv(RESULTS / "hair_library_scores.tsv", sep="\t", index=False)
    pd.concat(lineage_tables, ignore_index=True).to_csv(RESULTS / "hair_lineage_library_scores.tsv", sep="\t", index=False)
    resampling_table.to_csv(RESULTS / "hair_equal_cell_resampling.tsv", sep="\t", index=False)
    composition = (
        metadata.groupby(["library", "age", "wound", "phenotype", "broad_lineage"], observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    composition["fraction"] = composition["n_cells"] / composition.groupby("library", observed=True)["n_cells"].transform("sum")
    composition.to_csv(RESULTS / "hair_composition.tsv", sep="\t", index=False)
    (RESULTS / "hair_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
