#!/usr/bin/env python3
"""Compute the homeolog-resolved expression statistics used in Supplementary Figure 3."""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr, wilcoxon


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "analysis" / "homeolog" / "results"


def main() -> None:
    data = ad.read_h5ad(ROOT / "data/processed/limb_tp63_epidermis_counts.h5ad")
    counts = sparse.csr_matrix(data.X, dtype=np.float64)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    totals[totals == 0] = 1
    normalized = sparse.diags(1e4 / totals) @ counts
    normalized.data = np.log1p(normalized.data)

    obs = data.obs
    condition_b = obs["condition"].eq("B").to_numpy()
    stages = obs["stage"].to_numpy(dtype=float)
    libraries = obs["sample"].astype(str).to_numpy()
    stage52 = sorted(set(libraries[condition_b & (stages == 52)]))
    stage58 = sorted(set(libraries[condition_b & (stages == 58)]))
    if len(stage52) != 3 or len(stage58) != 2:
        raise RuntimeError("Unexpected limb source-library structure")

    def library_means(names: list[str]) -> np.ndarray:
        return np.vstack(
            [
                np.asarray(normalized[condition_b & (libraries == name)].mean(axis=0)).ravel()
                for name in names
            ]
        )

    def effect(names52: list[str], names58: list[str]) -> np.ndarray:
        return library_means(names52).mean(axis=0) - library_means(names58).mean(axis=0)

    full_effect = effect(stage52, stage58)
    expression = np.asarray(normalized[condition_b].mean(axis=0)).ravel()
    names = pd.Series(data.var_names.astype(str))
    suffix = names.str.extract(r"\.([LS])$", expand=False)
    base = names.str.replace(r"\.[LS]$", "", regex=True)
    threshold = np.quantile(np.abs(full_effect), 0.9)
    genes = pd.DataFrame(
        {
            "gene": names,
            "base": base,
            "suffix": suffix,
            "effect": full_effect,
            "expression": expression,
        }
    )
    left = genes.loc[genes.suffix.eq("L")].set_index("base")
    right = genes.loc[genes.suffix.eq("S")].set_index("base")
    shared = sorted(set(left.index) & set(right.index))
    pairs = pd.DataFrame(
        {
            "base_gene": shared,
            "effect_L": left.loc[shared, "effect"].to_numpy(),
            "effect_S": right.loc[shared, "effect"].to_numpy(),
            "expression_L": left.loc[shared, "expression"].to_numpy(),
            "expression_S": right.loc[shared, "expression"].to_numpy(),
        }
    )
    pairs["same_direction"] = np.sign(pairs.effect_L) == np.sign(pairs.effect_S)
    pairs["abs_effect_L"] = pairs.effect_L.abs()
    pairs["abs_effect_S"] = pairs.effect_S.abs()
    pairs["high_effect_pair"] = (
        (pairs.abs_effect_L > threshold) | (pairs.abs_effect_S > threshold)
    )
    pairs["low_expression_L"] = pairs.expression_L <= 0.1
    pairs["low_expression_S"] = pairs.expression_S <= 0.1
    display_limit = float(
        np.quantile(np.r_[pairs.abs_effect_L, pairs.abs_effect_S], 0.99)
    )
    pairs["shown_in_central_panel_a"] = (
        (pairs.abs_effect_L <= display_limit)
        & (pairs.abs_effect_S <= display_limit)
    )
    shown = int(pairs.shown_in_central_panel_a.sum())
    outside = len(pairs) - shown
    shown_percent = 100 * shown / len(pairs)
    pairs = pairs.round(6)

    rho = float(spearmanr(pairs.effect_L, pairs.effect_S).statistic)
    rng = np.random.default_rng(0)
    permutations = 10_000
    exceedance = sum(
        spearmanr(pairs.effect_L, rng.permutation(pairs.effect_S.to_numpy())).statistic
        >= rho
        for _ in range(permutations)
    )
    leave_one_out = []
    for dropped in stage52 + stage58:
        current = effect(
            [name for name in stage52 if name != dropped],
            [name for name in stage58 if name != dropped],
        )
        current_l = pd.Series(
            current[suffix.eq("L").to_numpy()],
            index=base[suffix.eq("L")].to_numpy(),
        )
        current_s = pd.Series(
            current[suffix.eq("S").to_numpy()],
            index=base[suffix.eq("S")].to_numpy(),
        )
        leave_one_out.append(
            round(
                float(
                    spearmanr(
                        current_l.loc[pairs.base_gene],
                        current_s.loc[pairs.base_gene],
                    ).statistic
                ),
                3,
            )
        )

    same_all = float(pairs.same_direction.mean())
    high = pairs.loc[pairs.high_effect_pair]
    same_high = float(high.same_direction.mean())
    expressed = (pairs.expression_L > 0.1) & (pairs.expression_S > 0.1)
    paired_p = float(
        wilcoxon(
            pairs.loc[expressed, "abs_effect_L"],
            pairs.loc[expressed, "abs_effect_S"],
        ).pvalue
    )
    aggregate = pd.DataFrame(
        [
            ("spearman_rho_full", round(rho, 3)),
            ("permutation_B", permutations),
            ("permutation_exceedance", exceedance),
            (
                "permutation_p_plus_one",
                "<1e-4"
                if exceedance == 0
                else round((exceedance + 1) / (permutations + 1), 5),
            ),
            ("lolo_rho_values", "; ".join(map(str, leave_one_out))),
            ("lolo_rho_min", min(leave_one_out)),
            ("lolo_rho_max", max(leave_one_out)),
            ("same_direction_all_frac", round(same_all, 3)),
            ("same_direction_all_n", len(pairs)),
            ("same_direction_high_frac", round(same_high, 3)),
            ("same_direction_high_n", int(pairs.high_effect_pair.sum())),
            ("central_display_limit", round(display_limit, 4)),
            ("pairs_shown_central", shown),
            ("pairs_outside_central", outside),
            ("percent_shown_central", round(shown_percent, 2)),
            ("jointly_expressed_n", int(expressed.sum())),
            (
                "jointly_expressed_median_absL",
                round(float(pairs.loc[expressed, "abs_effect_L"].median()), 4),
            ),
            (
                "jointly_expressed_median_absS",
                round(float(pairs.loc[expressed, "abs_effect_S"].median()), 4),
            ),
            ("jointly_expressed_wilcoxon_p", round(paired_p, 4)),
        ],
        columns=["statistic", "value"],
    )

    lookup = {gene: index for index, gene in enumerate(names)}

    def classify(effect_l: float, effect_s: float) -> str:
        if np.sign(effect_l) != np.sign(effect_s) and min(abs(effect_l), abs(effect_s)) > 0.03:
            return "antagonistic"
        if abs(effect_l) >= 2 * abs(effect_s):
            return "larger L-copy"
        if abs(effect_s) >= 2 * abs(effect_l):
            return "larger S-copy"
        return "concordant"

    focal_rows = []
    for gene in ("lum", "cst3", "ctsb", "lpl", "psap"):
        left_index, right_index = lookup[f"{gene}.L"], lookup[f"{gene}.S"]
        full_class = classify(full_effect[left_index], full_effect[right_index])
        classes = []
        for dropped in stage52 + stage58:
            current = effect(
                [name for name in stage52 if name != dropped],
                [name for name in stage58 if name != dropped],
            )
            classes.append(classify(current[left_index], current[right_index]))
        focal_rows.append(
            {
                "gene": gene,
                "descriptive_class": full_class,
                "effect_L": round(float(full_effect[left_index]), 3),
                "effect_S": round(float(full_effect[right_index]), 3),
                "expression_L": round(float(expression[left_index]), 3),
                "expression_S": round(float(expression[right_index]), 3),
                "low_expression_L": bool(expression[left_index] <= 0.1),
                "low_expression_S": bool(expression[right_index] <= 0.1),
                "lolo_classes": "; ".join(classes),
                "stable": bool(all(value == full_class for value in classes)),
            }
        )
    focal = pd.DataFrame(focal_rows)

    checks = {
        "pairs": len(pairs) == 7702,
        "same_direction_all": abs(same_all - 0.636) < 0.002,
        "high_effect_pairs": int(pairs.high_effect_pair.sum()) == 1564,
        "same_direction_high": abs(same_high - 0.790) < 0.003,
        "leave_one_library_out": leave_one_out == [0.464, 0.486, 0.495, 0.534, 0.434],
        "focal_stability": bool(focal.stable.all()),
        "central_display": abs(shown_percent - 98.4) < 0.6,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Homeolog checks failed: {checks}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(RESULTS / "supplementary_figure3_pair_effects.tsv", sep="\t", index=False)
    aggregate.to_csv(
        RESULTS / "supplementary_figure3_aggregate_stats.tsv", sep="\t", index=False
    )
    focal.to_csv(
        RESULTS / "supplementary_figure3_focal_genes.tsv", sep="\t", index=False
    )
    print(f"Computed {len(pairs):,} homeolog pairs")


if __name__ == "__main__":
    main()
