from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[1]
CONFIG_PATH = ROOT / "config" / "locked_reanalysis.json"
LOCK_PATH = ROOT / "METHODS.sha256"


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def resolve_root(path: str) -> Path:
    return (ROOT / path).resolve()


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
        return str(resolved.relative_to(REPOSITORY))
    except ValueError:
        return path.name


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serializable(payload), indent=2, sort_keys=True) + "\n")


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def verify_lock() -> list[dict[str, str]]:
    if not LOCK_PATH.exists():
        raise RuntimeError(f"Analysis lock is missing: {LOCK_PATH}")
    verified = []
    for line in LOCK_PATH.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        expected, relative = line.split(maxsplit=1)
        path = ROOT / relative.strip()
        if not path.exists():
            raise RuntimeError(f"Locked file is missing: {relative}")
        observed = sha256(path)
        if observed != expected:
            raise RuntimeError(
                f"Lock mismatch for {relative}: expected {expected}, observed {observed}"
            )
        verified.append({"path": relative.strip(), "sha256": observed})
    if not verified:
        raise RuntimeError("Analysis lock contains no files")
    return verified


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


def epidermal_family(cluster: pd.Series) -> pd.Series:
    text = cluster.astype(str)
    family = pd.Series(pd.NA, index=cluster.index, dtype="string")
    family.loc[text.str.startswith("Tp63+ Basal")] = "basal"
    family.loc[text.str.startswith("Tp63+ Znf750+")] = "znf750"
    return family


def load_limb_source(seed: int, config: dict) -> dict:
    path = resolve_root(config["source"]["limb_h5ad"])
    obs = read_obs(path).reset_index(drop=False).rename(columns={"index": "cell_id"})
    embedding_path = Path(
        str(resolve_root(config["source"]["limb_embeddings_pattern"])).format(seed=seed)
    )
    x = unit_rows(np.load(embedding_path, mmap_mode="r"))
    if len(obs) != len(x):
        raise RuntimeError("Limb observations and embeddings are not aligned")
    obs["family"] = epidermal_family(obs["cluster"])
    allowed_stage = obs["stage"].astype(int).isin(config["source"]["limb_stages"])
    eligible = (
        obs["condition"].astype(str).eq(config["source"]["limb_condition"])
        & allowed_stage
        & obs["cluster"].astype(str).ne(config["source"]["exclude_cluster_exact"])
        & obs["family"].notna()
        & obs["CellCyclePhase"].astype(str).isin(config["source"]["cell_cycle_levels"])
    )
    selected = obs.loc[eligible].copy()
    selected["stage"] = selected["stage"].astype(int)
    selected["stratum"] = (
        selected["family"].astype(str) + "__" + selected["CellCyclePhase"].astype(str)
    )
    strata = [
        f"{family}__{phase}"
        for family in ("basal", "znf750")
        for phase in config["source"]["cell_cycle_levels"]
    ]
    libraries = sorted(selected["sample"].astype(str).unique())
    if len(libraries) != 5:
        raise RuntimeError(f"Expected five eligible limb libraries, observed {libraries}")
    counts = (
        selected.groupby(["sample", "stratum"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=libraries, columns=strata, fill_value=0)
    )
    minimum = int(config["source"]["minimum_cells_per_library_stratum"])
    if (counts < minimum).any().any():
        raise RuntimeError(
            "Locked six-stratum source eligibility failed:\n" + counts.to_string()
        )
    proportions = counts.div(counts.sum(axis=1), axis=0)
    reference_weights = proportions.mean(axis=0)
    reference_weights = reference_weights / reference_weights.sum()
    centroids = {}
    for library in libraries:
        weighted = np.zeros(x.shape[1], dtype=np.float64)
        for stratum in strata:
            rows = selected.index[
                selected["sample"].astype(str).eq(library)
                & selected["stratum"].astype(str).eq(stratum)
            ].to_numpy(int)
            weighted += float(reference_weights[stratum]) * x[rows].mean(axis=0)
        centroids[library] = unit(weighted)
    stages = {
        library: int(selected.loc[selected["sample"].astype(str).eq(library), "stage"].iloc[0])
        for library in libraries
    }
    return {
        "x": x,
        "obs": obs,
        "selected": selected,
        "strata": strata,
        "libraries": libraries,
        "stratum_counts": counts,
        "reference_weights": reference_weights,
        "library_centroids": centroids,
        "stages": stages,
        "embedding_path": embedding_path,
    }


def reader_from_library_centroids(
    centroids: dict[str, np.ndarray],
    allocation: dict[str, int],
    omit: str | None = None,
) -> np.ndarray:
    libraries = [library for library in sorted(centroids) if library != omit]
    early = [centroids[library] for library in libraries if allocation[library] == 52]
    late = [centroids[library] for library in libraries if allocation[library] == 58]
    if not early or not late:
        raise RuntimeError("Reader construction requires at least one early and one late library")
    return unit(unit(np.mean(early, axis=0)) - unit(np.mean(late, axis=0)))


def build_cell_cycle_reader(limb: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    selected = limb["selected"]
    x = limb["x"]
    family_weights = {
        family: float(
            sum(
                limb["reference_weights"][f"{family}__{phase}"]
                for phase in ("G1", "S", "G2M")
            )
        )
        for family in ("basal", "znf750")
    }
    library_directions = {}
    for library in limb["libraries"]:
        g1 = np.zeros(x.shape[1], dtype=np.float64)
        cycling = np.zeros(x.shape[1], dtype=np.float64)
        for family, weight in family_weights.items():
            base = selected["sample"].astype(str).eq(library) & selected["family"].astype(str).eq(family)
            g1_rows = selected.index[base & selected["CellCyclePhase"].astype(str).eq("G1")].to_numpy(int)
            cycling_rows = selected.index[
                base & selected["CellCyclePhase"].astype(str).isin(["S", "G2M"])
            ].to_numpy(int)
            if not len(g1_rows) or not len(cycling_rows):
                raise RuntimeError(f"Cell-cycle reader is not estimable in {library}/{family}")
            g1 += weight * x[g1_rows].mean(axis=0)
            cycling += weight * x[cycling_rows].mean(axis=0)
        library_directions[library] = unit(unit(cycling) - unit(g1))
    direction = unit(np.mean(list(library_directions.values()), axis=0))
    return direction, library_directions


def library_score_table(scores: np.ndarray, metadata: pd.DataFrame) -> pd.DataFrame:
    if len(scores) != len(metadata):
        raise RuntimeError("Target scores and metadata are not aligned")
    frame = metadata[["library", "day", "outcome", "amputation_level"]].copy()
    frame["score"] = np.asarray(scores, dtype=float)
    return (
        frame.groupby(["library", "day", "outcome", "amputation_level"], observed=True)
        .agg(median_score=("score", "median"), mean_score=("score", "mean"), n_cells=("score", "size"))
        .reset_index()
        .sort_values(["day", "outcome", "library"])
        .reset_index(drop=True)
    )


def matched_contrasts(library: pd.DataFrame, cohort: str) -> list[dict[str, object]]:
    result = []
    for day, group in library.groupby("day", sort=True, observed=True):
        positive = group.loc[group["outcome"].astype(str).eq("regenerative"), "median_score"]
        negative = group.loc[group["outcome"].astype(str).eq("nonregenerative"), "median_score"]
        if positive.empty or negative.empty:
            raise RuntimeError(f"Missing an outcome at {cohort}, day {day}")
        result.append(
            {
                "cohort": cohort,
                "day": int(day),
                "P3_minus_P2": float(positive.mean() - negative.mean()),
                "P3_libraries": int(len(positive)),
                "P2_libraries": int(len(negative)),
            }
        )
    return result


def exact_within_day_p(library: pd.DataFrame) -> tuple[float, float, int]:
    def statistic(labels: np.ndarray) -> float:
        temp = library.assign(permuted=labels)
        effects = []
        for _, group in temp.groupby("day", sort=True, observed=True):
            effects.append(
                group.loc[group.permuted == "regenerative", "median_score"].mean()
                - group.loc[group.permuted == "nonregenerative", "median_score"].mean()
            )
        return float(np.mean(effects))

    observed_labels = library["outcome"].astype(str).to_numpy()
    observed = statistic(observed_labels)
    allocations = []
    for _, group in library.groupby("day", sort=True, observed=True):
        indices = group.index.to_numpy()
        n_positive = int(group["outcome"].astype(str).eq("regenerative").sum())
        group_allocations = []
        for chosen in itertools.combinations(indices, n_positive):
            labels = {index: "nonregenerative" for index in indices}
            labels.update({index: "regenerative" for index in chosen})
            group_allocations.append(labels)
        allocations.append(group_allocations)
    null = []
    for allocation_tuple in itertools.product(*allocations):
        merged = {}
        for allocation in allocation_tuple:
            merged.update(allocation)
        labels = np.asarray([merged[index] for index in library.index])
        null.append(statistic(labels))
    pvalue = float(np.mean(np.asarray(null) >= observed - 1e-12))
    return observed, pvalue, len(null)


def sign_p(contrasts: Iterable[float]) -> float:
    values = np.asarray(list(contrasts), dtype=float)
    positive = int((values > 0).sum())
    return float(
        sum(math.comb(len(values), k) for k in range(positive, len(values) + 1))
        / (2 ** len(values))
    )


def evaluate_target_reader(
    reader: np.ndarray,
    primary_x: np.ndarray,
    primary_metadata: pd.DataFrame,
    confirmation_x: np.ndarray,
    confirmation_metadata: pd.DataFrame,
) -> dict:
    primary_scores = unit_rows(primary_x) @ unit(reader)
    confirmation_scores = unit_rows(confirmation_x) @ unit(reader)
    primary_library = library_score_table(primary_scores, primary_metadata)
    confirmation_library = library_score_table(confirmation_scores, confirmation_metadata)
    contrasts = matched_contrasts(primary_library, "GSE135985") + matched_contrasts(
        confirmation_library, "GSE293537_vs_GSE267446"
    )
    effect, pvalue, permutations = exact_within_day_p(primary_library)
    values = np.asarray([row["P3_minus_P2"] for row in contrasts], dtype=float)
    return {
        "primary_time_adjusted_effect": effect,
        "primary_exact_one_sided_p": pvalue,
        "primary_exact_allocations": permutations,
        "matched_contrasts": contrasts,
        "positive_matched_contrasts": int((values > 0).sum()),
        "all_five_positive": bool((values > 0).all()),
        "mean_matched_contrast": float(values.mean()),
        "minimum_matched_contrast": float(values.min()),
        "exact_one_sided_sign_p": sign_p(values),
        "primary_libraries": primary_library.to_dict("records"),
        "confirmation_libraries": confirmation_library.to_dict("records"),
        "primary_scores": primary_scores,
        "confirmation_scores": confirmation_scores,
    }


def load_target_metadata(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    primary = pd.read_parquet(resolve_root(config["target"]["primary_metadata"]))
    confirmation = pd.read_parquet(resolve_root(config["target"]["confirmation_metadata"]))
    return primary, confirmation


def load_rarefied_counts(cohort: str) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    path = ROOT / "data" / "processed" / f"mouse_digit_{cohort}_rarefied500.h5ad"
    obj = ad.read_h5ad(path)
    source = obj.layers["counts"] if "counts" in obj.layers else obj.X
    counts = source.tocsr().astype(np.int32)
    cells = obj.obs_names.astype(str).to_numpy()
    genes = obj.var_names.astype(str).to_numpy()
    return counts, cells, genes
