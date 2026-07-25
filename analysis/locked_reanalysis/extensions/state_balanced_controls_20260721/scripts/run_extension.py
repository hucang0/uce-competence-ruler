#!/usr/bin/env python3
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


EXTENSION = Path(__file__).resolve().parents[1]
AUDIT = EXTENSION.parents[1]
sys.path.insert(0, str(AUDIT / "scripts"))

from locked_common import (  # noqa: E402
    build_cell_cycle_reader,
    exact_within_day_p,
    load_config,
    load_limb_source,
    load_target_metadata,
    matched_contrasts,
    reader_from_library_centroids,
    sha256,
    sign_p,
    unit,
    unit_rows,
    write_json,
)

import importlib  # noqa: E402

core_analysis = importlib.import_module("02_run_locked_audit")


def extension_config() -> dict:
    return json.loads((EXTENSION / "config" / "extension.json").read_text())


def verify_extension_lock() -> list[dict[str, str]]:
    path = EXTENSION / "provenance" / "EXTENSION_LOCK.sha256"
    records = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        expected, relative = line.split(maxsplit=1)
        target = EXTENSION / relative
        observed = sha256(target)
        if observed != expected:
            raise RuntimeError(f"Extension lock mismatch: {relative}")
        records.append({"path": relative, "sha256": observed})
    return records


def compact_balanced_evaluation(
    reader: np.ndarray,
    primary_x: np.ndarray,
    confirmation_x: np.ndarray,
    primary_metadata: pd.DataFrame,
    confirmation_metadata: pd.DataFrame,
    primary_states: pd.DataFrame,
    confirmation_states: pd.DataFrame,
    primary_eligible: list[str],
    confirmation_eligible: list[str],
) -> dict:
    primary_scores = unit_rows(primary_x) @ unit(reader)
    confirmation_scores = unit_rows(confirmation_x) @ unit(reader)
    primary_library = core_analysis.balanced_library_table(
        primary_scores, primary_metadata, primary_states, primary_eligible
    )
    confirmation_library = core_analysis.balanced_library_table(
        confirmation_scores,
        confirmation_metadata,
        confirmation_states,
        confirmation_eligible,
    )
    contrasts = matched_contrasts(primary_library, "GSE135985") + matched_contrasts(
        confirmation_library, "GSE293537_vs_GSE267446"
    )
    values = np.asarray([row["P3_minus_P2"] for row in contrasts], dtype=float)
    effect, pvalue, allocations = exact_within_day_p(primary_library)
    return {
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


def balanced_random_contrasts_gpu(
    primary_x: np.ndarray,
    confirmation_x: np.ndarray,
    primary_metadata: pd.DataFrame,
    confirmation_metadata: pd.DataFrame,
    primary_states: pd.DataFrame,
    confirmation_states: pd.DataFrame,
    primary_eligible: list[str],
    confirmation_eligible: list[str],
    directions: np.ndarray,
) -> np.ndarray:
    device = torch.device("cuda")
    xp = torch.as_tensor(unit_rows(primary_x).astype(np.float32), device=device)
    xc = torch.as_tensor(unit_rows(confirmation_x).astype(np.float32), device=device)

    def summaries(
        score_matrix: torch.Tensor,
        metadata: pd.DataFrame,
        states: pd.DataFrame,
        eligible: list[str],
    ) -> list[torch.Tensor]:
        libraries = metadata["library"].astype(str).to_numpy()
        state_values = states["macrophage_state"].astype(str).to_numpy()
        macrophage = states["macrophage_like"].to_numpy(bool)
        output = []
        for day in sorted(metadata["day"].astype(int).unique()):
            outcomes: dict[str, list[torch.Tensor]] = {"regenerative": [], "nonregenerative": []}
            day_libraries = sorted(
                metadata.loc[metadata["day"].astype(int).eq(day), "library"].astype(str).unique()
            )
            for library in day_libraries:
                state_medians = []
                for state in eligible:
                    rows = np.flatnonzero(
                        (libraries == library) & macrophage & (state_values == state)
                    )
                    if not len(rows):
                        raise RuntimeError(f"Missing fixed state {state} in {library}")
                    state_medians.append(
                        torch.median(
                            score_matrix[torch.as_tensor(rows, dtype=torch.long, device=device)],
                            dim=0,
                        ).values
                    )
                balanced = torch.stack(state_medians).mean(dim=0)
                outcome = str(
                    metadata.loc[metadata["library"].astype(str).eq(library), "outcome"].iloc[0]
                )
                outcomes[outcome].append(balanced)
            output.append(
                torch.stack(outcomes["regenerative"]).mean(dim=0)
                - torch.stack(outcomes["nonregenerative"]).mean(dim=0)
            )
        return output

    result = np.empty((len(directions), 5), dtype=np.float32)
    batch_size = 128
    with torch.inference_mode():
        for start in range(0, len(directions), batch_size):
            stop = min(start + batch_size, len(directions))
            d = torch.as_tensor(directions[start:stop], dtype=torch.float32, device=device)
            p = summaries(xp @ d.T, primary_metadata, primary_states, primary_eligible)
            c = summaries(
                xc @ d.T, confirmation_metadata, confirmation_states, confirmation_eligible
            )
            result[start:stop] = torch.stack(p + c, dim=1).cpu().numpy()
            if stop % 1024 < batch_size or stop == len(directions):
                print(f"state-balanced random projection {stop:,}/{len(directions):,}", flush=True)
    del xp, xc
    torch.cuda.empty_cache()
    return result


def main() -> None:
    lock = verify_extension_lock()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    config = extension_config()
    core_config = load_config()
    core = json.loads((AUDIT / "results" / "locked_audit_results.json").read_text())
    primary_metadata, confirmation_metadata = load_target_metadata(core_config)
    primary_states = pd.read_csv(
        AUDIT / "results" / "tables" / "primary_macrophage_state_assignments.csv.gz"
    )
    confirmation_states = pd.read_csv(
        AUDIT / "results" / "tables" / "confirmation_macrophage_state_assignments.csv.gz"
    )
    primary_eligible = core["macrophage_state_definition"]["primary"]["eligible_states"]
    confirmation_eligible = core["macrophage_state_definition"]["confirmation"]["eligible_states"]
    output = {
        "extension_id": config["extension_id"],
        "status": config["status"],
        "extension_lock": lock,
        "fixed_eligible_states": {
            "primary": primary_eligible,
            "confirmation": confirmation_eligible,
        },
        "seeds": {},
    }
    random_tables = []
    for seed in core_config["embedding"]["seeds"]:
        seed = int(seed)
        limb = load_limb_source(seed, core_config)
        primary_x, confirmation_x = core_analysis.target_embeddings(seed)
        full = reader_from_library_centroids(limb["library_centroids"], limb["stages"])
        full_result = compact_balanced_evaluation(
            full,
            primary_x,
            confirmation_x,
            primary_metadata,
            confirmation_metadata,
            primary_states,
            confirmation_states,
            primary_eligible,
            confirmation_eligible,
        )
        core_full = core["seeds"][str(seed)]["macrophage_state_balanced"]
        if abs(full_result["mean_matched_contrast"] - core_full["mean_matched_contrast"]) > 1e-10:
            raise RuntimeError("Extension failed to reproduce the locked macrophage endpoint")
        loo = []
        for heldout in limb["libraries"]:
            direction = reader_from_library_centroids(
                limb["library_centroids"], limb["stages"], omit=heldout
            )
            loo.append(
                {
                    "heldout_library": heldout,
                    "heldout_stage": int(limb["stages"][heldout]),
                    "cosine_to_full": float(np.dot(direction, full)),
                    "target": compact_balanced_evaluation(
                        direction,
                        primary_x,
                        confirmation_x,
                        primary_metadata,
                        confirmation_metadata,
                        primary_states,
                        confirmation_states,
                        primary_eligible,
                        confirmation_eligible,
                    ),
                }
            )
        observed_early = tuple(
            sorted(library for library in limb["libraries"] if limb["stages"][library] == 52)
        )
        stage_allocations = []
        for early_tuple in itertools.combinations(limb["libraries"], 3):
            early = set(early_tuple)
            allocation = {
                library: (52 if library in early else 58) for library in limb["libraries"]
            }
            direction = reader_from_library_centroids(limb["library_centroids"], allocation)
            stage_allocations.append(
                {
                    "early_libraries": sorted(early),
                    "is_observed": tuple(sorted(early_tuple)) == observed_early,
                    "target": compact_balanced_evaluation(
                        direction,
                        primary_x,
                        confirmation_x,
                        primary_metadata,
                        confirmation_metadata,
                        primary_states,
                        confirmation_states,
                        primary_eligible,
                        confirmation_eligible,
                    ),
                }
            )
        observed_mean = next(
            row["target"]["mean_matched_contrast"] for row in stage_allocations if row["is_observed"]
        )
        stage_summary = {
            "allocations": stage_allocations,
            "exact_fraction_mean_at_least_observed": float(
                np.mean(
                    [row["target"]["mean_matched_contrast"] >= observed_mean - 1e-12 for row in stage_allocations]
                )
            ),
            "fraction_all_five_positive": float(
                np.mean([row["target"]["all_five_positive"] for row in stage_allocations])
            ),
        }
        cell_cycle, _ = build_cell_cycle_reader(limb)
        cell_cycle_result = compact_balanced_evaluation(
            cell_cycle,
            primary_x,
            confirmation_x,
            primary_metadata,
            confirmation_metadata,
            primary_states,
            confirmation_states,
            primary_eligible,
            confirmation_eligible,
        )
        n_random = int(config["random_directions_per_seed"])
        rng = np.random.default_rng(
            np.random.SeedSequence([int(config["random_direction_seed"]), seed])
        )
        directions = rng.standard_normal((n_random, len(full)), dtype=np.float32)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        contrasts = balanced_random_contrasts_gpu(
            primary_x,
            confirmation_x,
            primary_metadata,
            confirmation_metadata,
            primary_states,
            confirmation_states,
            primary_eligible,
            confirmation_eligible,
            directions,
        )
        means = contrasts.mean(axis=1)
        positive = (contrasts > 0).sum(axis=1)
        random_summary = {
            "directions": n_random,
            "observed_mean_matched_contrast": observed_mean,
            "observed_all_five_positive": full_result["all_five_positive"],
            "random_all_five_positive_count": int((positive == 5).sum()),
            "random_all_five_positive_fraction": float((positive == 5).mean()),
            "empirical_p_mean_matched_contrast": float(
                (1 + (means >= observed_mean - 1e-12).sum()) / (n_random + 1)
            ),
            "null_mean": float(means.mean()),
            "null_sd": float(means.std(ddof=1)),
            "null_95pct": float(np.quantile(means, 0.95)),
            "null_99pct": float(np.quantile(means, 0.99)),
        }
        random_tables.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "draw": np.arange(1, n_random + 1),
                    "mean_matched_contrast": means,
                    "positive_matched_contrasts": positive,
                    "all_five_positive": positive == 5,
                }
            )
        )
        output["seeds"][str(seed)] = {
            "full_reader_reproduction": full_result,
            "leave_one_source_library_out": loo,
            "source_stage_allocations": stage_summary,
            "source_matched_cell_cycle": cell_cycle_result,
            "random_directions": random_summary,
        }
    output["both_seed_summary"] = {
        "full_reader_all_five_positive": bool(
            all(output["seeds"][str(seed)]["full_reader_reproduction"]["all_five_positive"] for seed in core_config["embedding"]["seeds"])
        ),
        "all_LOLO_all_five_positive": bool(
            all(
                row["target"]["all_five_positive"]
                for seed in core_config["embedding"]["seeds"]
                for row in output["seeds"][str(seed)]["leave_one_source_library_out"]
            )
        ),
    }
    results = EXTENSION / "results"
    results.mkdir(parents=True, exist_ok=True)
    write_json(results / "state_balanced_control_results.json", output)
    pd.concat(random_tables, ignore_index=True).to_csv(
        results / "state_balanced_random_direction_null.csv.gz", index=False, compression="gzip"
    )
    write_json(
        EXTENSION / "provenance" / "result_checksums.json",
        {
            str(path.relative_to(EXTENSION)): sha256(path)
            for path in sorted(results.rglob("*"))
            if path.is_file()
        },
    )
    print(json.dumps(output["both_seed_summary"], indent=2))


if __name__ == "__main__":
    main()
