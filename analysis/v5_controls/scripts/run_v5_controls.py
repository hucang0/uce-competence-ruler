#!/usr/bin/env python3
"""Run Version 5 selection-aware and source-geometry null controls."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent
PACKAGE = CONTROL.parents[1]
AMPHIBIAN = PACKAGE
LOCKED = PACKAGE / "analysis" / "locked_reanalysis"
MOUSE = PACKAGE / "analysis" / "mouse_digit"
RESULTS = CONTROL / "results"
PROVENANCE = CONTROL / "provenance"
CONFIG = json.loads((CONTROL / "config" / "analysis_config.json").read_text())

COHORTS = ("primary", "second")
COHORT_FILES = {
    "primary": {
        "metadata": MOUSE / "data/processed/mouse_digit_metadata.parquet",
        "embedding": "mouse_digit_primary_rarefied500_uce_seed{seed}.npy",
        "states": "primary_macrophage_state_assignments.csv.gz",
        "label": "GSE135985",
    },
    "second": {
        "metadata": MOUSE / "data/processed/mouse_digit_confirmation_metadata.parquet",
        "embedding": "mouse_digit_confirmation_rarefied500_uce_seed{seed}.npy",
        "states": "confirmation_macrophage_state_assignments.csv.gz",
        "label": "GSE293537_vs_GSE267446",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unit(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(norm) or norm <= 0:
        raise RuntimeError("Cannot normalize a zero or non-finite vector")
    return value / norm


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(value, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0):
        raise RuntimeError("Embedding matrix contains invalid rows")
    return value / norms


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
        try:
            return str(value.resolve().relative_to(PACKAGE))
        except ValueError:
            return value.name
    return value


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serializable(payload), indent=2, sort_keys=True) + "\n")


def load_metadata() -> dict[str, pd.DataFrame]:
    output = {}
    for cohort in COHORTS:
        frame = pd.read_parquet(COHORT_FILES[cohort]["metadata"]).copy()
        frame.index = frame.index.astype(str)
        output[cohort] = frame
    return output


def load_states(metadata: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]]]:
    audit = json.loads((LOCKED / "results/locked_audit_results.json").read_text())
    states = {}
    eligible = {}
    audit_key = {"primary": "primary", "second": "confirmation"}
    for cohort in COHORTS:
        frame = pd.read_csv(
            LOCKED / "results/tables" / COHORT_FILES[cohort]["states"]
        )
        if frame["cell_id"].astype(str).tolist() != metadata[cohort].index.tolist():
            raise RuntimeError(f"{cohort}: state assignments do not align with metadata")
        states[cohort] = frame
        eligible[cohort] = list(
            audit["macrophage_state_definition"][audit_key[cohort]]["eligible_states"]
        )
    return states, eligible


def load_embeddings(seed: int, metadata: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    output = {}
    for cohort in COHORTS:
        path = LOCKED / "embeddings" / COHORT_FILES[cohort]["embedding"].format(seed=seed)
        value = unit_rows(np.load(path, mmap_mode="r"))
        if len(value) != len(metadata[cohort]):
            raise RuntimeError(f"{cohort}: embedding and metadata lengths differ")
        output[cohort] = value
    return output


def day_order(metadata: dict[str, pd.DataFrame]) -> list[tuple[str, int]]:
    return [
        (cohort, int(day))
        for cohort in COHORTS
        for day in sorted(metadata[cohort]["day"].astype(int).unique())
    ]


def library_groups(
    metadata: pd.DataFrame,
    mask: np.ndarray,
    day: int,
) -> dict[str, list[np.ndarray]] | None:
    frame = metadata.loc[mask & metadata["day"].astype(int).eq(day)].copy()
    if set(frame["outcome"].astype(str)) != {"regenerative", "nonregenerative"}:
        return None
    minimum = int(CONFIG["minimum_cells_per_outcome_per_lineage_time"])
    if int(frame.groupby("outcome", observed=True).size().min()) < minimum:
        return None
    output: dict[str, list[np.ndarray]] = {
        "regenerative": [],
        "nonregenerative": [],
    }
    for library, group in frame.groupby("library", sort=True, observed=True):
        del library
        outcome = str(group["outcome"].iloc[0])
        output[outcome].append(metadata.index.get_indexer(group.index).astype(np.int64))
    if not output["regenerative"] or not output["nonregenerative"]:
        return None
    return output


def build_lineage_groups(
    metadata: dict[str, pd.DataFrame],
) -> tuple[dict[str, dict[tuple[str, int], dict[str, list[np.ndarray]]]], list[str], list[str]]:
    lineages = sorted(
        set().union(
            *[set(metadata[cohort]["broad_lineage"].astype(str)) for cohort in COHORTS]
        )
    )
    order = day_order(metadata)
    groups = {}
    complete = []
    for lineage in lineages:
        groups[lineage] = {}
        for cohort, day in order:
            mask = metadata[cohort]["broad_lineage"].astype(str).eq(lineage).to_numpy()
            value = library_groups(metadata[cohort], mask, day)
            if value is not None:
                groups[lineage][(cohort, day)] = value
        if len(groups[lineage]) == len(order):
            complete.append(lineage)
    if "immune" not in complete:
        raise RuntimeError("The immune lineage is not complete under the fixed eligibility rule")
    return groups, lineages, complete


def build_macrophage_groups(
    metadata: dict[str, pd.DataFrame],
    states: dict[str, pd.DataFrame],
    eligible_states: dict[str, list[str]],
) -> dict[tuple[str, int], dict[str, list[list[np.ndarray]]]]:
    output = {}
    for cohort, day in day_order(metadata):
        frame = metadata[cohort]
        state = states[cohort]
        day_mask = frame["day"].astype(int).eq(day).to_numpy()
        outcome_groups: dict[str, list[list[np.ndarray]]] = {
            "regenerative": [],
            "nonregenerative": [],
        }
        for library in sorted(frame.loc[day_mask, "library"].astype(str).unique()):
            library_mask = frame["library"].astype(str).eq(library).to_numpy()
            row_sets = []
            for state_name in eligible_states[cohort]:
                rows = np.flatnonzero(
                    day_mask
                    & library_mask
                    & state["macrophage_like"].to_numpy(bool)
                    & state["macrophage_state"].astype(str).eq(state_name).to_numpy()
                )
                if not len(rows):
                    raise RuntimeError(
                        f"{cohort}/{library}: missing eligible state {state_name}"
                    )
                row_sets.append(rows.astype(np.int64))
            outcome = str(frame.loc[library_mask, "outcome"].iloc[0])
            outcome_groups[outcome].append(row_sets)
        if not outcome_groups["regenerative"] or not outcome_groups["nonregenerative"]:
            raise RuntimeError(f"{cohort}/day {day}: missing macrophage outcome")
        output[(cohort, day)] = outcome_groups
    return output


def group_contrast(
    scores: torch.Tensor,
    groups: dict[str, list[np.ndarray]],
    device: torch.device,
) -> torch.Tensor:
    outcomes = {}
    for outcome in ("regenerative", "nonregenerative"):
        summaries = []
        for rows in groups[outcome]:
            index = torch.as_tensor(rows, dtype=torch.long, device=device)
            summaries.append(exact_median(scores[index]))
        outcomes[outcome] = torch.stack(summaries).mean(dim=0)
    return outcomes["regenerative"] - outcomes["nonregenerative"]


def macrophage_contrast(
    scores: torch.Tensor,
    groups: dict[str, list[list[np.ndarray]]],
    device: torch.device,
) -> torch.Tensor:
    outcomes = {}
    for outcome in ("regenerative", "nonregenerative"):
        library_summaries = []
        for state_rows in groups[outcome]:
            state_medians = []
            for rows in state_rows:
                index = torch.as_tensor(rows, dtype=torch.long, device=device)
                state_medians.append(exact_median(scores[index]))
            library_summaries.append(torch.stack(state_medians).mean(dim=0))
        outcomes[outcome] = torch.stack(library_summaries).mean(dim=0)
    return outcomes["regenerative"] - outcomes["nonregenerative"]


def exact_median(values: torch.Tensor) -> torch.Tensor:
    """Match NumPy/pandas median, including midpoint averaging for even n."""
    ordered = torch.sort(values, dim=0).values
    count = ordered.shape[0]
    midpoint = count // 2
    if count % 2:
        return ordered[midpoint]
    return (ordered[midpoint - 1] + ordered[midpoint]) / 2


def evaluate_directions(
    embeddings: dict[str, np.ndarray],
    directions: np.ndarray,
    lineage_groups: dict[str, dict[tuple[str, int], dict[str, list[np.ndarray]]]],
    complete_lineages: list[str],
    macrophage_groups: dict[tuple[str, int], dict[str, list[list[np.ndarray]]]],
) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 128 if device.type == "cuda" else 8
    x = {
        cohort: torch.as_tensor(embeddings[cohort], dtype=torch.float32, device=device)
        for cohort in COHORTS
    }
    order = [
        ("primary", 10),
        ("primary", 14),
        ("second", 12),
        ("second", 17),
        ("second", 28),
    ]
    lineage_result = np.empty(
        (len(directions), len(complete_lineages), len(order)), dtype=np.float32
    )
    macrophage_result = np.empty((len(directions), len(order)), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(directions), batch_size):
            stop = min(start + batch_size, len(directions))
            d = torch.as_tensor(
                directions[start:stop], dtype=torch.float32, device=device
            )
            scores = {cohort: x[cohort] @ d.T for cohort in COHORTS}
            for lineage_index, lineage in enumerate(complete_lineages):
                for time_index, key in enumerate(order):
                    lineage_result[start:stop, lineage_index, time_index] = (
                        group_contrast(
                            scores[key[0]], lineage_groups[lineage][key], device
                        )
                        .cpu()
                        .numpy()
                    )
            for time_index, key in enumerate(order):
                macrophage_result[start:stop, time_index] = (
                    macrophage_contrast(scores[key[0]], macrophage_groups[key], device)
                    .cpu()
                    .numpy()
                )
            if stop == len(directions) or stop % 1024 < batch_size:
                print(
                    f"{device.type}: projected {stop:,}/{len(directions):,} directions",
                    flush=True,
                )
    del x
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return lineage_result, macrophage_result


def observed_lineage_table(
    embeddings: dict[str, np.ndarray],
    direction: np.ndarray,
    metadata: dict[str, pd.DataFrame],
    lineage_groups,
    lineages: list[str],
) -> pd.DataFrame:
    rows = []
    order = [
        ("primary", 10),
        ("primary", 14),
        ("second", 12),
        ("second", 17),
        ("second", 28),
    ]
    scores = {
        cohort: embeddings[cohort] @ unit(direction).astype(np.float32)
        for cohort in COHORTS
    }
    for lineage in lineages:
        values = []
        for cohort, day in order:
            groups = lineage_groups[lineage].get((cohort, day))
            if groups is None:
                rows.append(
                    {
                        "lineage": lineage,
                        "cohort": cohort,
                        "day": day,
                        "eligible": False,
                        "P3_minus_P2": np.nan,
                    }
                )
                continue
            outcome_values = {}
            for outcome in ("regenerative", "nonregenerative"):
                outcome_values[outcome] = np.mean(
                    [np.median(scores[cohort][indices]) for indices in groups[outcome]]
                )
            contrast = float(
                outcome_values["regenerative"] - outcome_values["nonregenerative"]
            )
            values.append(contrast)
            rows.append(
                {
                    "lineage": lineage,
                    "cohort": cohort,
                    "day": day,
                    "eligible": True,
                    "P3_minus_P2": contrast,
                }
            )
        eligible_rows = [row for row in rows if row["lineage"] == lineage and row["eligible"]]
        for row in eligible_rows:
            row["eligible_matched_contrasts"] = len(values)
            row["positive_matched_contrasts"] = int(np.sum(np.asarray(values) > 0))
            row["mean_P3_minus_P2"] = float(np.mean(values))
    return pd.DataFrame(rows)


def source_covariance_directions(seed: int, n_directions: int) -> tuple[np.ndarray, dict]:
    h5ad = AMPHIBIAN / "data/processed/limb_tp63_epidermis_counts.h5ad"
    obj = ad.read_h5ad(h5ad, backed="r")
    try:
        obs = obj.obs.copy().reset_index(drop=True)
    finally:
        obj.file.close()
    x = unit_rows(
        np.load(AMPHIBIAN / f"embeddings/limb_native_uce_seed{seed}.npy", mmap_mode="r")
    )
    if len(x) != len(obs):
        raise RuntimeError("Frog limb embeddings do not align with observations")
    cluster = obs["cluster"].astype(str)
    family = np.full(len(obs), "", dtype=object)
    family[cluster.str.startswith("Tp63+ Basal").to_numpy()] = "basal"
    family[cluster.str.startswith("Tp63+ Znf750+").to_numpy()] = "znf750"
    obs["family"] = family
    eligible = (
        obs["condition"].astype(str).eq("B")
        & obs["stage"].astype(int).isin([52, 58])
        & obs["cluster"].astype(str).ne("AER")
        & obs["family"].astype(str).isin(["basal", "znf750"])
        & obs["CellCyclePhase"].astype(str).isin(["G1", "S", "G2M"])
    )
    selected = obs.loc[eligible].copy()
    selected["stratum"] = (
        selected["family"].astype(str)
        + "__"
        + selected["CellCyclePhase"].astype(str)
    )
    centroids = []
    labels = []
    for library in sorted(selected["sample"].astype(str).unique()):
        for family_name in ("basal", "znf750"):
            for phase in ("G1", "S", "G2M"):
                stratum = f"{family_name}__{phase}"
                rows = selected.index[
                    selected["sample"].astype(str).eq(library)
                    & selected["stratum"].astype(str).eq(stratum)
                ].to_numpy(int)
                if len(rows) < 5:
                    raise RuntimeError(f"Insufficient source cells in {library}/{stratum}")
                centroids.append(unit(x[rows].mean(axis=0)))
                labels.append(f"{library}|{stratum}")
    matrix = np.vstack(centroids)
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    variance = singular**2
    fraction = variance / variance.sum()
    cumulative = np.cumsum(fraction)
    target = float(CONFIG["source_pca_variance_fraction"])
    retained = int(np.searchsorted(cumulative, target) + 1)
    retained = min(retained, int(np.sum(singular > 1e-10)))
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [int(CONFIG["covariance_direction_seed"]), int(seed)]
        )
    )
    coefficients = rng.standard_normal((n_directions, retained)).astype(np.float32)
    coefficients *= singular[:retained].astype(np.float32)
    directions = coefficients @ vt[:retained].astype(np.float32)
    directions = unit_rows(directions)
    summary = {
        "seed": seed,
        "source_centroids": len(matrix),
        "source_centroid_labels": labels,
        "retained_components": retained,
        "target_variance_fraction": target,
        "retained_variance_fraction": float(cumulative[retained - 1]),
        "singular_values": singular.tolist(),
        "explained_variance_fraction": fraction.tolist(),
        "source_h5ad": "external: data/processed/limb_tp63_epidermis_counts.h5ad",
        "source_embedding": (
            f"external: embeddings/limb_native_uce_seed{seed}.npy"
        ),
    }
    return directions, summary


def uniform_directions(seed: int, dimensions: int, n_directions: int) -> np.ndarray:
    rng = np.random.default_rng(
        np.random.SeedSequence([int(CONFIG["uniform_direction_seed"]), int(seed)])
    )
    directions = rng.standard_normal(
        (n_directions, dimensions), dtype=np.float32
    )
    return unit_rows(directions)


def summarize_null(
    seed: int,
    null_name: str,
    lineage_contrasts: np.ndarray,
    macrophage_contrasts: np.ndarray,
    complete_lineages: list[str],
    observed_lineage: np.ndarray,
    observed_macrophage: np.ndarray,
) -> tuple[dict, pd.DataFrame]:
    lineage_positive = (lineage_contrasts > 0).sum(axis=2)
    lineage_means = lineage_contrasts.mean(axis=2)
    selected_indices = np.empty(len(lineage_contrasts), dtype=int)
    for index in range(len(lineage_contrasts)):
        maximum_positive = lineage_positive[index].max()
        candidates = np.flatnonzero(
            lineage_positive[index] == maximum_positive
        )
        selected_indices[index] = candidates[
            np.argmax(lineage_means[index, candidates])
        ]
    selected_positive = lineage_positive[
        np.arange(len(lineage_contrasts)), selected_indices
    ]
    selected_mean = lineage_means[
        np.arange(len(lineage_contrasts)), selected_indices
    ]
    selected_lineage = np.asarray(complete_lineages, dtype=object)[selected_indices]
    immune_index = complete_lineages.index("immune")
    observed_immune = observed_lineage[immune_index]
    observed_immune_positive = int((observed_immune > 0).sum())
    observed_immune_mean = float(observed_immune.mean())
    selection_extreme = (
        (selected_positive > observed_immune_positive)
        | (
            (selected_positive == observed_immune_positive)
            & (selected_mean >= observed_immune_mean - 1e-12)
        )
    )
    macrophage_mean = macrophage_contrasts.mean(axis=1)
    macrophage_positive = (macrophage_contrasts > 0).sum(axis=1)
    observed_macrophage_mean = float(observed_macrophage.mean())
    n = len(lineage_contrasts)
    summary = {
        "seed": seed,
        "null_family": null_name,
        "directions": n,
        "complete_lineages": complete_lineages,
        "observed_immune_positive_contrasts": observed_immune_positive,
        "observed_immune_mean_contrast": observed_immune_mean,
        "random_selected_all_five_count": int((selected_positive == 5).sum()),
        "random_selected_all_five_fraction": float(
            (selected_positive == 5).mean()
        ),
        "selection_adjusted_extreme_count": int(selection_extreme.sum()),
        "selection_adjusted_empirical_p": float(
            (1 + selection_extreme.sum()) / (n + 1)
        ),
        "observed_macrophage_positive_contrasts": int(
            (observed_macrophage > 0).sum()
        ),
        "observed_macrophage_mean_contrast": observed_macrophage_mean,
        "random_macrophage_all_five_count": int(
            (macrophage_positive == 5).sum()
        ),
        "random_macrophage_all_five_fraction": float(
            (macrophage_positive == 5).mean()
        ),
        "macrophage_mean_extreme_count": int(
            (macrophage_mean >= observed_macrophage_mean - 1e-12).sum()
        ),
        "macrophage_mean_empirical_p": float(
            (
                1
                + (
                    macrophage_mean
                    >= observed_macrophage_mean - 1e-12
                ).sum()
            )
            / (n + 1)
        ),
        "macrophage_null_mean": float(macrophage_mean.mean()),
        "macrophage_null_sd": float(macrophage_mean.std(ddof=1)),
        "macrophage_null_95pct": float(
            np.quantile(macrophage_mean, 0.95)
        ),
        "macrophage_null_99pct": float(
            np.quantile(macrophage_mean, 0.99)
        ),
    }
    table = pd.DataFrame(
        {
            "seed": seed,
            "null_family": null_name,
            "draw": np.arange(1, n + 1),
            "selected_lineage": selected_lineage,
            "selected_positive_contrasts": selected_positive,
            "selected_mean_contrast": selected_mean,
            "selection_adjusted_extreme": selection_extreme,
            "macrophage_positive_contrasts": macrophage_positive,
            "macrophage_mean_contrast": macrophage_mean,
        }
    )
    return summary, table


def main() -> None:
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
    RESULTS.mkdir(parents=True, exist_ok=True)
    PROVENANCE.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata()
    states, eligible_states = load_states(metadata)
    lineage_groups, lineages, complete_lineages = build_lineage_groups(metadata)
    macrophage_groups = build_macrophage_groups(
        metadata, states, eligible_states
    )
    n_random = int(CONFIG["random_directions_per_family_per_seed"])
    all_lineage_tables = []
    all_random_tables = []
    summaries = []
    pca_summaries = []
    for seed in CONFIG["uce_seeds"]:
        seed = int(seed)
        embeddings = load_embeddings(seed, metadata)
        observed_direction = unit(
            np.load(
                LOCKED
                / "results"
                / f"locked_reader_directions_seed{seed}.npz"
            )["competence"]
        ).astype(np.float32)
        lineage_table = observed_lineage_table(
            embeddings,
            observed_direction,
            metadata,
            lineage_groups,
            lineages,
        )
        lineage_table.insert(0, "seed", seed)
        all_lineage_tables.append(lineage_table)
        observed_lineage, observed_macrophage = evaluate_directions(
            embeddings,
            observed_direction[None, :],
            lineage_groups,
            complete_lineages,
            macrophage_groups,
        )
        observed_lineage = observed_lineage[0]
        observed_macrophage = observed_macrophage[0]
        expected = {42: 0.017649816539673728, 43: 0.022167273567126805}[seed]
        if abs(float(observed_macrophage.mean()) - expected) > 1e-6:
            raise RuntimeError(
                f"Seed {seed}: failed to reproduce the state-balanced endpoint"
            )
        direction_families = {
            "uniform_full_space": uniform_directions(
                seed, len(observed_direction), n_random
            )
        }
        covariance, pca_summary = source_covariance_directions(
            seed, n_random
        )
        direction_families["source_covariance_matched"] = covariance
        pca_summaries.append(pca_summary)
        for name, directions in direction_families.items():
            lineage_null, macrophage_null = evaluate_directions(
                embeddings,
                directions,
                lineage_groups,
                complete_lineages,
                macrophage_groups,
            )
            summary, table = summarize_null(
                seed,
                name,
                lineage_null,
                macrophage_null,
                complete_lineages,
                observed_lineage,
                observed_macrophage,
            )
            summaries.append(summary)
            all_random_tables.append(table)
    observed_table = pd.concat(all_lineage_tables, ignore_index=True)
    random_table = pd.concat(all_random_tables, ignore_index=True)
    observed_table.to_csv(
        RESULTS / "depth_matched_lineage_screen.csv", index=False
    )
    random_table.to_csv(
        RESULTS / "v5_random_direction_controls.csv.gz",
        index=False,
        compression="gzip",
    )
    write_json(
        RESULTS / "v5_control_summary.json",
        {
            "analysis_id": CONFIG["analysis_id"],
            "status": CONFIG["status"],
            "complete_lineages": complete_lineages,
            "lineage_screen": observed_table.to_dict("records"),
            "null_summaries": summaries,
            "source_pca": pca_summaries,
        },
    )
    write_json(RESULTS / "source_pca_summary.json", pca_summaries)
    write_json(
        PROVENANCE / "input_and_result_checksums.json",
        {
            "analysis_config": sha256(
                CONTROL / "config/analysis_config.json"
            ),
            "script": sha256(Path(__file__)),
            "locked_results": sha256(
                LOCKED / "results/locked_audit_results.json"
            ),
            "results": {
                path.name: sha256(path)
                for path in sorted(RESULTS.iterdir())
                if path.is_file()
            },
        },
    )
    print(json.dumps(serializable(summaries), indent=2))


if __name__ == "__main__":
    main()
