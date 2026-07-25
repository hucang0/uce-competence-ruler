#!/usr/bin/env python3
"""Decompose the transferred competence state into shared gene effects."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats


PACKAGE = Path(__file__).resolve().parents[3]
AMPHIBIAN = Path(os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", PACKAGE))
ROOT = Path(os.environ.get("MOUSE_DIGIT_EXTENSION_ROOT", PACKAGE / "analysis" / "mouse_digit"))
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "scripts"))
import importlib

controls = importlib.import_module("05_expression_controls")


def library_means(matrix, metadata: pd.DataFrame, mask: np.ndarray | None = None) -> pd.DataFrame:
    if mask is None:
        mask = np.ones(len(metadata), dtype=bool)
    rows = []
    index = []
    for library in sorted(metadata.loc[mask, "library"].astype(str).unique()):
        take = mask & metadata["library"].astype(str).eq(library).to_numpy()
        rows.append(np.asarray(matrix[take].mean(axis=0)).ravel())
        index.append(library)
    return pd.DataFrame(np.stack(rows), index=index)


def time_adjusted_effect(means: pd.DataFrame, metadata: pd.DataFrame) -> np.ndarray:
    library_meta = metadata.drop_duplicates("library").set_index("library")
    effects = []
    for day in sorted(library_meta["day"].unique()):
        libs = library_meta.index[library_meta.day.eq(day)]
        regen = [lib for lib in libs if library_meta.at[lib, "outcome"] == "regenerative"]
        non = [lib for lib in libs if library_meta.at[lib, "outcome"] == "nonregenerative"]
        effects.append(means.loc[regen].mean(axis=0).to_numpy() - means.loc[non].mean(axis=0).to_numpy())
    return np.mean(effects, axis=0)


def exact_marker_set_enrichment(
    table: pd.DataFrame,
    requested_genes: list[str],
    quadrant: str,
) -> dict:
    """Test fixed marker-set membership in a concordant sign quadrant.

    The hypergeometric tail is the exact analytic equivalent of uniformly
    permuting gene labels while holding the shared universe, marker-set size
    and quadrant size fixed.
    """
    if quadrant not in {"positive_all_three", "negative_all_three"}:
        raise ValueError(f"Unsupported concordance quadrant: {quadrant}")
    universe_genes = set(table.gene)
    eligible = [gene for gene in requested_genes if gene in universe_genes]
    missing = [gene for gene in requested_genes if gene not in universe_genes]
    hit_mask = table.set_index("gene").loc[eligible, quadrant].astype(bool)
    hits = hit_mask.index[hit_mask].tolist()
    universe_size = int(len(table))
    quadrant_size = int(table[quadrant].sum())
    set_size = int(len(eligible))
    observed = int(len(hits))
    expected = set_size * quadrant_size / universe_size
    exact_p = float(stats.hypergeom.sf(observed - 1, universe_size, quadrant_size, set_size))
    return {
        "quadrant": quadrant,
        "requested_genes": requested_genes,
        "eligible_genes": eligible,
        "missing_genes": missing,
        "hit_genes": hits,
        "universe_size": universe_size,
        "quadrant_size": quadrant_size,
        "set_size": set_size,
        "observed_hits": observed,
        "expected_hits": float(expected),
        "background_fraction": float(quadrant_size / universe_size),
        "fold_enrichment": float(observed / expected) if expected else None,
        "exact_label_permutation_p": exact_p,
    }


def main() -> None:
    shared = pd.read_csv(RESULTS / "mouse_shared_gene_symbols.csv.gz", header=None)[0].astype(str).to_numpy()
    limb_counts, limb_obs, limb_genes = controls.read(AMPHIBIAN / "data" / "processed" / "limb_tp63_epidermis_counts.h5ad")
    primary_counts, primary_obs, primary_genes = controls.read(PROCESSED / "mouse_digit_uce_input.h5ad")
    confirmation_counts, confirmation_obs, confirmation_genes = controls.read(PROCESSED / "mouse_digit_confirmation_uce_input.h5ad")
    primary_meta = pd.read_parquet(PROCESSED / "mouse_digit_metadata.parquet")
    confirmation_meta = pd.read_parquet(PROCESSED / "mouse_digit_confirmation_metadata.parquet")
    if not primary_obs.index.equals(primary_meta.index) or not confirmation_obs.index.equals(confirmation_meta.index):
        raise RuntimeError("Target count matrices and metadata are not aligned")
    limb = controls.lognorm(controls.collapse(limb_counts, limb_genes, shared, True))
    primary = controls.lognorm(controls.collapse(primary_counts, primary_genes, shared, False))
    confirmation = controls.lognorm(controls.collapse(confirmation_counts, confirmation_genes, shared, False))

    frog_meta = limb_obs.loc[limb_obs.condition.eq("B") & limb_obs.stage.isin([52, 58])].copy()
    frog_meta = frog_meta.rename(columns={"sample": "library"})
    frog_matrix = limb[limb_obs.index.isin(frog_meta.index)]
    frog_means = library_means(frog_matrix, frog_meta.reset_index(drop=True))
    early = frog_meta.loc[frog_meta.stage.eq(52), "library"].astype(str).unique()
    late = frog_meta.loc[frog_meta.stage.eq(58), "library"].astype(str).unique()
    frog_effect = frog_means.loc[early].mean(axis=0).to_numpy() - frog_means.loc[late].mean(axis=0).to_numpy()

    primary_immune = primary_meta.broad_lineage.eq("immune").to_numpy()
    confirmation_immune = confirmation_meta.broad_lineage.eq("immune").to_numpy()
    primary_effect = time_adjusted_effect(library_means(primary, primary_meta, primary_immune), primary_meta)
    confirmation_effect = time_adjusted_effect(library_means(confirmation, confirmation_meta, confirmation_immune), confirmation_meta)

    table = pd.DataFrame({
        "gene": shared,
        "frog_stage52_vs58_epidermis": frog_effect,
        "mouse_primary_P3_vsP2_immune": primary_effect,
        "mouse_confirmation_P3_vsP2_immune": confirmation_effect,
    })
    effect_columns = table.columns[1:].tolist()
    for column in effect_columns:
        table[f"rank_{column}"] = table[column].rank(pct=True)
    table["positive_all_three"] = (table[effect_columns] > 0).all(axis=1)
    table["negative_all_three"] = (table[effect_columns] < 0).all(axis=1)
    table["minimum_rank"] = table[[f"rank_{c}" for c in effect_columns]].min(axis=1)
    table["mean_rank"] = table[[f"rank_{c}" for c in effect_columns]].mean(axis=1)
    table = table.sort_values(["positive_all_three", "minimum_rank", "mean_rank"], ascending=False)
    table.to_csv(RESULTS / "cross_species_gene_effects.csv.gz", index=False, compression="gzip")
    top = table.loc[table.positive_all_three].head(100)
    top.to_csv(RESULTS / "cross_species_positive_genes_top100.csv", index=False)
    correlations = {}
    for left in effect_columns:
        correlations[left] = {}
        for right in effect_columns:
            rho = stats.spearmanr(table[left], table[right])
            correlations[left][right] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
    bridge_sets = {
        "repair_lipid_phagocyte": ["APOE", "C1QA", "C1QB", "C1QC", "TREM2", "LPL", "MRC1"],
        "acute_inflammatory": ["IL1B", "S100A8", "S100A9", "CXCL2", "PTGS2"],
    }
    marker_set_enrichment = {
        "repair_lipid_phagocyte_positive_all_three": exact_marker_set_enrichment(
            table, bridge_sets["repair_lipid_phagocyte"], "positive_all_three"
        ),
        "acute_inflammatory_negative_all_three": exact_marker_set_enrichment(
            table, bridge_sets["acute_inflammatory"], "negative_all_three"
        ),
    }
    number_of_tests = len(marker_set_enrichment)
    for result in marker_set_enrichment.values():
        result["bonferroni_p"] = min(1.0, number_of_tests * result["exact_label_permutation_p"])
    pd.DataFrame([
        {
            "marker_set_test": name,
            **{key: value for key, value in result.items() if not isinstance(value, list)},
            "eligible_genes": ";".join(result["eligible_genes"]),
            "missing_genes": ";".join(result["missing_genes"]),
            "hit_genes": ";".join(result["hit_genes"]),
        }
        for name, result in marker_set_enrichment.items()
    ]).to_csv(RESULTS / "cross_species_marker_set_enrichment.csv", index=False)
    bridge_genes = [gene for genes in bridge_sets.values() for gene in genes if gene in set(table.gene)]
    bridge_columns = ["gene", *effect_columns, *[f"rank_{c}" for c in effect_columns], "positive_all_three", "negative_all_three"]
    bridge_rows = table.set_index("gene").loc[bridge_genes].reset_index()[bridge_columns]
    payload = {
        "shared_symbols": int(len(shared)),
        "positive_all_three": int(table.positive_all_three.sum()),
        "negative_all_three": int(table.negative_all_three.sum()),
        "top_30": top.gene.head(30).tolist(),
        "spearman": correlations,
        "bridge_marker_sets": bridge_sets,
        "bridge_marker_effects": bridge_rows.to_dict("records"),
        "marker_set_enrichment": marker_set_enrichment,
        "interpretation": "Descriptive orthology-restricted expression-space decomposition; it is not a linear attribution of the nonlinear UCE reader, and UCE library-level endpoints remain primary.",
    }
    (RESULTS / "cross_species_gene_program_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
