#!/usr/bin/env python3
"""Prepare exact group-centroid source data for Figure 2.

This script reconstructs the two normalized source centroids and their
projection onto the complete equal-library reader for each deposited tail
library and each prespecified UCE token-sampling seed.  It also joins the
archived leave-one-library-out (LOLO) diagnostics used in panel c.

The compact TSV is the rendering dependency.  The large 1,280-dimensional
embeddings remain external regenerable artifacts documented by provenance and
checksum.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE = Path(__file__).resolve().parents[2]
PROJECT = Path(
    os.environ.get("AMPHIBIAN_COMPETENCE_ROOT", str(PACKAGE))
).expanduser().resolve()
RESULTS = PACKAGE / "analysis" / "core_frog" / "results"
SOURCE = PACKAGE / "figures" / "source_data" / "figure2_source_reader"
SEEDS = (42, 43)
EXPECTED_EMBEDDING_SHA256 = {
    42: "c51e786fd2d5701e1bf6d5ca9e6bdbc868c7363e03ab482c49b2709747cb3db0",
    43: "3dc7cfc2cd284400bfa59790357b4533a7862f55d747b2e8efd83c8962757059",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise RuntimeError("Cannot normalize a zero-length vector")
    return vector / norm


def main() -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(RESULTS / "source_cell_scores.csv.gz")
    archived = json.loads((RESULTS / "representation_results.json").read_text())
    libraries = sorted(metadata["sample"].astype(str).unique())
    records: list[dict[str, object]] = []
    audits: dict[str, object] = {}

    for seed in SEEDS:
        key = f"native_full_gene_UCE_seed{seed}"
        embedding_path = PROJECT / "embeddings" / f"tail_native_uce_seed{seed}.npy"
        embedding_sha256 = sha256(embedding_path)
        if embedding_sha256 != EXPECTED_EMBEDDING_SHA256[seed]:
            raise RuntimeError(
                f"Unexpected checksum for {embedding_path}: {embedding_sha256}"
            )
        x = np.asarray(np.load(embedding_path), dtype=np.float64)
        if x.shape != (len(metadata), 1280):
            raise RuntimeError(f"Unexpected embedding shape for seed {seed}: {x.shape}")
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)

        centroids: dict[str, dict[str, np.ndarray]] = {}
        directions: dict[str, np.ndarray] = {}
        for library in libraries:
            in_library = metadata["sample"].astype(str).eq(library).to_numpy()
            centroids[library] = {}
            for group in ("Epidermis", "ROCs"):
                mask = in_library & metadata["cluster"].astype(str).eq(group).to_numpy()
                if not mask.any():
                    raise RuntimeError(f"{library} has no {group} cells")
                centroids[library][group] = unit(x[mask].mean(axis=0))
            directions[library] = unit(
                centroids[library]["ROCs"] - centroids[library]["Epidermis"]
            )

        reader = unit(np.mean(np.stack(list(directions.values())), axis=0))
        reconstructed = x @ reader
        error = float(np.max(np.abs(reconstructed - metadata[key].to_numpy())))
        if error > 1e-10:
            raise RuntimeError(
                f"Cell-order or reader reconstruction mismatch for seed {seed}: {error}"
            )

        source_result = archived[key]["source"]
        for library in libraries:
            epidermis_coordinate = float(centroids[library]["Epidermis"] @ reader)
            roc_coordinate = float(centroids[library]["ROCs"] @ reader)
            in_library = metadata["sample"].astype(str).eq(library)
            counts = metadata.loc[in_library, "cluster"].value_counts()
            records.append(
                {
                    "library": library,
                    "seed": seed,
                    "n_epidermis": int(counts.get("Epidermis", 0)),
                    "n_roc": int(counts.get("ROCs", 0)),
                    "epidermis_unit_centroid_coordinate": epidermis_coordinate,
                    "roc_unit_centroid_coordinate": roc_coordinate,
                    "roc_minus_epidermis_centroid_coordinate": (
                        roc_coordinate - epidermis_coordinate
                    ),
                    "library_direction_cosine_to_ensemble": float(
                        directions[library] @ reader
                    ),
                    "loo_direction_cosine": float(
                        source_result["LOO_direction_cosines"][library]
                    ),
                    "loo_roc_auroc": float(
                        source_result["LOO_ROC_AUROCs"][library]
                    ),
                    "loo_auroc_eligible": bool(
                        source_result["LOO_AUROC_eligibility"][library]
                    ),
                }
            )

        audits[str(seed)] = {
            "embedding": str(embedding_path),
            "embedding_sha256": embedding_sha256,
            "shape": list(x.shape),
            "max_absolute_reconstructed_cell_coordinate_error": error,
            "reader_norm": float(np.linalg.norm(reader)),
            "minimum_library_direction_cosine_to_ensemble": float(
                min(direction @ reader for direction in directions.values())
            ),
        }

    frame = pd.DataFrame(records).sort_values(["library", "seed"])
    frame.to_csv(
        SOURCE / "source_centroid_and_lolo_diagnostics.tsv",
        sep="\t",
        index=False,
        float_format="%.12g",
    )
    derivation = {
        "description": (
            "Exact per-library normalized ROC and epidermis centroid coordinates "
            "plus archived whole-library holdout diagnostics for Figure 2."
        ),
        "formula": (
            "c_lg=unit(mean_i[x_i]); d_l=unit(c_l,ROC-c_l,Epi); "
            "r=unit(mean_l[d_l]); displayed centroid coordinate=c_lg^T r"
        ),
        "metadata_sha256": sha256(RESULTS / "source_cell_scores.csv.gz"),
        "representation_results_sha256": sha256(
            RESULTS / "representation_results.json"
        ),
        "audits": audits,
    }
    (SOURCE / "derivation_audit.json").write_text(
        json.dumps(derivation, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {len(frame)} rows to "
        f"{(SOURCE / 'source_centroid_and_lolo_diagnostics.tsv').relative_to(PACKAGE)}"
    )


if __name__ == "__main__":
    main()
