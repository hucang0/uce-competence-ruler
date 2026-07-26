#!/usr/bin/env python3
"""Prepare the public human epithelial matrix used only as expression context."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "GSE165816"
PROCESSED = ROOT / "data" / "processed"
PROVENANCE = ROOT / "provenance"

# Foot-skin samples from the two DFU groups. Outcomes are intentionally not
# carried into this pipeline because the paper uses these cells only to define
# a shared feature intersection and unlabelled Harmony context.
SAMPLES = {
    "G2",
    "G4",
    "G6",
    "G7",
    "G8",
    "G9",
    "G15",
    "G23",
    "G33",
    "G34",
    "G39",
    "G42",
    "G45",
    "G49",
}

MARKERS = {
    "fibroblast": ["DCN", "LUM", "COL1A1", "COL1A2", "COL3A1", "CFD", "COL6A1", "COL6A2"],
    "epithelial": ["KRT14", "KRT5", "KRT1", "KRT10", "KRT17", "EPCAM"],
    "immune": ["PTPRC", "LST1", "TYROBP", "CD3D", "NKG7", "MS4A1"],
    "endothelial": ["PECAM1", "VWF", "KDR", "EMCN", "ACKR1"],
    "mural": ["RGS5", "MCAM", "CSPG4", "MYH11", "DES", "TAGLN"],
    "glandular": ["DCD", "KRT7", "KRT8", "KRT18", "KRT19", "SCGB1D2"],
}


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_counts(path: Path) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    frame = pd.read_csv(path, index_col=0)
    genes = frame.index.astype(str).to_numpy()
    cells = frame.columns.astype(str).to_numpy()
    counts = sparse.csr_matrix(frame.to_numpy(dtype=np.float32, copy=False).T)
    return counts, cells, genes


def marker_labels(counts: sparse.csr_matrix, genes: np.ndarray) -> np.ndarray:
    lookup = {str(gene).upper(): index for index, gene in enumerate(genes)}
    totals = np.asarray(counts.sum(axis=1)).ravel()
    scale = 10_000 / np.maximum(totals, 1)
    scores = {}
    for lineage, markers in MARKERS.items():
        columns = [lookup[gene] for gene in markers if gene in lookup]
        if not columns:
            raise RuntimeError(f"No marker genes found for {lineage}")
        values = counts[:, columns].multiply(scale[:, None]).toarray()
        scores[lineage] = np.log1p(values).mean(axis=1)
    table = pd.DataFrame(scores)
    labels = table.idxmax(axis=1).to_numpy(dtype=object)
    labels[table.max(axis=1).to_numpy() < 0.1] = "unresolved"
    return labels.astype(str)


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    PROVENANCE.mkdir(parents=True, exist_ok=True)
    objects: list[ad.AnnData] = []
    records = []
    found: set[str] = set()
    for path in sorted(RAW.glob("GSM*_G*counts.csv.gz")):
        match = re.search(r"_(G\d+)counts", path.name)
        if match is None or match.group(1) not in SAMPLES:
            continue
        sample = match.group(1)
        counts, cells, genes = read_counts(path)
        labels = marker_labels(counts, genes)
        keep = labels == "epithelial"
        accession = path.name.split("_", 1)[0]
        obs = pd.DataFrame(
            {
                "accession": accession,
                "sample": sample,
                "marker_lineage": "epithelial",
            },
            index=pd.Index(
                [f"{sample}:{cell}" for cell in cells[keep]],
                name="cell_id",
            ),
        )
        obj = ad.AnnData(
            X=counts[keep],
            obs=obs,
            var=pd.DataFrame(index=pd.Index(genes, name="gene_symbol")),
        )
        obj.layers["counts"] = obj.X.copy()
        objects.append(obj)
        found.add(sample)
        records.append(
            {
                "file": path.name,
                "sha256": sha256(path),
                "epithelial_cells": int(keep.sum()),
            }
        )
        print(f"Prepared {path.name}: {int(keep.sum()):,} epithelial cells")
    if found != SAMPLES:
        raise RuntimeError(f"Missing GSE165816 samples: {sorted(SAMPLES - found)}")
    combined = ad.concat(objects, join="inner", merge="same", index_unique=None)
    combined.layers["counts"] = combined.X.copy()
    output = PROCESSED / "human_epithelial_context_counts.h5ad"
    combined.write_h5ad(output, compression="gzip")
    payload = {
        "accession": "GSE165816",
        "role": "unlabelled epithelial expression context",
        "samples": len(SAMPLES),
        "cells": int(combined.n_obs),
        "genes": int(combined.n_vars),
        "marker_panels": MARKERS,
        "inputs": records,
        "output": str(output.relative_to(ROOT)),
        "output_sha256": sha256(output),
    }
    (PROVENANCE / "human_context_preparation.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({key: value for key, value in payload.items() if key != "inputs"}, indent=2))


if __name__ == "__main__":
    main()
