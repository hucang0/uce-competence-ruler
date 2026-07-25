#!/usr/bin/env python3
"""Verify the analysis lock and generated artifacts."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import anndata as ad
import numpy as np

from locked_common import ROOT, load_config, resolve_root, sha256, verify_lock, write_json


def verify_rarefied(cohort: str) -> dict:
    path = ROOT / "data" / "processed" / f"mouse_digit_{cohort}_rarefied500.h5ad"
    obj = ad.read_h5ad(path, backed="r")
    try:
        source = obj.layers["counts"] if "counts" in obj.layers else obj.X
        counts = source[:]
        totals = np.asarray(counts.sum(axis=1)).ravel()
        cells = obj.obs_names.astype(str).to_numpy(copy=True)
        shape = obj.shape
    finally:
        obj.file.close()
    if not np.all(totals == 500):
        raise RuntimeError(f"{cohort} rarefied totals are not all 500")
    return {
        "path": str(path),
        "sha256": sha256(path),
        "shape": list(shape),
        "cells": int(len(cells)),
        "total_min": int(totals.min()),
        "total_max": int(totals.max()),
    }


def verify_embedding(cohort: str, seed: int, expected_cells: int) -> dict:
    stem = f"mouse_digit_{cohort}_rarefied500_uce_seed{seed}"
    path = ROOT / "embeddings" / f"{stem}.npy"
    barcode_path = ROOT / "embeddings" / f"{stem}_barcodes.txt.gz"
    x = np.load(path, mmap_mode="r")
    if x.shape != (expected_cells, 1280):
        raise RuntimeError(f"Unexpected embedding shape: {path} {x.shape}")
    norms = np.linalg.norm(np.asarray(x), axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
        raise RuntimeError(f"Embedding contains invalid rows: {path}")
    with gzip.open(barcode_path, "rt") as handle:
        barcodes = [line.rstrip("\n") for line in handle]
    if len(barcodes) != expected_cells or len(set(barcodes)) != expected_cells:
        raise RuntimeError(f"Barcode file is incomplete or nonunique: {barcode_path}")
    return {
        "path": str(path),
        "sha256": sha256(path),
        "shape": list(x.shape),
        "mean_norm": float(norms.mean()),
        "min_norm": float(norms.min()),
        "max_norm": float(norms.max()),
        "barcodes": str(barcode_path),
        "barcodes_sha256": sha256(barcode_path),
    }


def verify_result_checksums() -> dict:
    manifest_path = ROOT / "provenance" / "result_checksums.json"
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest.items():
        path = ROOT / relative
        observed = sha256(path)
        if observed != expected:
            raise RuntimeError(f"Result checksum mismatch: {relative}")
    return {"manifest": str(manifest_path), "files": len(manifest)}


def main() -> None:
    config = load_config()
    lock = verify_lock()
    protected = []
    for relative, expected in config.get("protected_files", {}).items():
        path = resolve_root(relative)
        observed = sha256(path)
        if observed != expected:
            raise RuntimeError(
                f"Protected artifact changed: {path}; expected {expected}, observed {observed}"
            )
        protected.append({"path": str(path), "sha256": observed})
    rarefied = {cohort: verify_rarefied(cohort) for cohort in ("primary", "confirmation")}
    embeddings = {}
    for cohort in ("primary", "confirmation"):
        for seed in config["embedding"]["seeds"]:
            embeddings[f"{cohort}_seed{seed}"] = verify_embedding(
                cohort, int(seed), rarefied[cohort]["cells"]
            )
    result_path = ROOT / "results" / "locked_audit_results.json"
    result = json.loads(result_path.read_text())
    required = {
        "full_AER_free_composition_standardized_reader",
        "macrophage_state_balanced",
        "leave_one_source_library_out",
        "source_stage_allocation_null",
        "source_matched_cell_cycle_control",
        "tail_ROC_label_permutation",
        "random_direction_null",
    }
    for seed in config["embedding"]["seeds"]:
        observed = set(result["seeds"][str(seed)])
        missing = required - observed
        if missing:
            raise RuntimeError(f"Seed {seed} is missing prespecified results: {sorted(missing)}")
        if len(result["seeds"][str(seed)]["leave_one_source_library_out"]) != 5:
            raise RuntimeError(f"Seed {seed} does not contain all five LOLO reconstructions")
        if len(result["seeds"][str(seed)]["source_stage_allocation_null"]["allocations"]) != 10:
            raise RuntimeError(f"Seed {seed} does not contain all ten source-stage allocations")
    report_files = [
        ROOT / "report" / "locked_reanalysis_report.md",
        ROOT / "report" / "locked_reanalysis_report.html",
        ROOT / "figures" / "locked_audit_overview.pdf",
        ROOT / "figures" / "locked_audit_overview.svg",
        ROOT / "figures" / "locked_audit_overview.png",
        ROOT / "figures" / "locked_audit_states_and_controls.pdf",
        ROOT / "figures" / "locked_audit_states_and_controls.svg",
        ROOT / "figures" / "locked_audit_states_and_controls.png",
    ]
    for path in report_files:
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing report artifact: {path}")
    payload = {
        "status": "PASS",
        "analysis_lock": lock,
        "protected_chinese_files": protected,
        "rarefied_inputs": rarefied,
        "embeddings": embeddings,
        "results": {
            "path": str(result_path),
            "sha256": sha256(result_path),
            "prespecified_result_groups_present": True,
            **verify_result_checksums(),
        },
        "report_artifacts": [
            {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
            for path in report_files
        ],
    }
    write_json(ROOT / "provenance" / "verification_report.json", payload)
    print(json.dumps({"status": "PASS", "protected_chinese_files": len(protected)}, indent=2))


if __name__ == "__main__":
    main()
