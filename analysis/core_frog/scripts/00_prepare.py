#!/usr/bin/env python
"""Prepare the blinded source and target matrices and the X. laevis UCE assets."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.io import mmread


PACKAGE = Path(__file__).resolve().parents[3]
ROOT = PACKAGE
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ASSETS = ROOT / "assets"
PROVENANCE = ROOT / "provenance"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_vector(path: Path) -> np.ndarray:
    return pd.read_csv(path, header=None, dtype=str).iloc[:, 0].to_numpy()


def read_subset(accession_dir: Path, mask: np.ndarray) -> tuple[sparse.csr_matrix, pd.DataFrame, np.ndarray]:
    genes = read_vector(accession_dir / "genes.csv")
    cells = read_vector(accession_dir / "cells.csv")
    meta = pd.read_csv(accession_dir / "meta.csv")
    if len(cells) != len(meta) or not np.array_equal(cells, meta["cell"].astype(str).to_numpy()):
        raise ValueError(f"Cell order mismatch in {accession_dir}")
    if mask.shape != (len(cells),):
        raise ValueError("Subset mask has the wrong shape")
    print(f"Reading {accession_dir / 'countsMatrix.mtx'}", flush=True)
    # Deposited matrices are genes x cells.  Convert once, then retain only the
    # pre-specified lineages; this avoids duplicating the 1.6-GiB limb matrix.
    matrix = mmread(accession_dir / "countsMatrix.mtx").tocsr().transpose().tocsr()
    if matrix.shape != (len(cells), len(genes)):
        raise ValueError(f"Matrix shape {matrix.shape}, expected {(len(cells), len(genes))}")
    subset = matrix[np.flatnonzero(mask)].astype(np.int32)
    subset.sort_indices()
    return subset, meta.loc[mask].reset_index(drop=True), genes


def write_counts(path: Path, counts: sparse.csr_matrix, obs: pd.DataFrame, genes: np.ndarray) -> None:
    obs = obs.copy()
    obs.index = obs["cell"].astype(str)
    obs.index.name = None
    var = pd.DataFrame(index=pd.Index(genes.astype(str), name=None))
    obj = ad.AnnData(X=counts, obs=obs, var=var)
    obj.write_h5ad(path, compression="gzip")
    print(
        f"Wrote {path.relative_to(ROOT)}: "
        f"{obj.n_obs:,} cells x {obj.n_vars:,} genes",
        flush=True,
    )


def parse_attributes(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in text.rstrip().split(";"):
        if "=" in item:
            key, value = item.split("=", 1)
            out[key] = value
    return out


def read_proteins(path: Path) -> dict[str, tuple[str, str]]:
    """Return alias -> (canonical FASTA accession, sequence), preferring longest."""
    records: list[tuple[str, str, str]] = []
    accession: str | None = None
    symbol: str | None = None
    chunks: list[str] = []
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if accession is not None:
                    records.append((accession, symbol or accession, "".join(chunks).replace("*", "")))
                header = line[1:].strip()
                left, *right = header.split("|", 1)
                accession = left.strip().split()[0]
                symbol = right[0].strip().split()[0] if right else accession
                chunks = []
            else:
                chunks.append(line.strip())
    if accession is not None:
        records.append((accession, symbol or accession, "".join(chunks).replace("*", "")))

    aliases: dict[str, tuple[str, str]] = {}
    for accession, symbol, sequence in records:
        if not sequence:
            continue
        for alias in (accession, symbol):
            current = aliases.get(alias)
            if current is None or len(sequence) > len(current[1]):
                aliases[alias] = (accession, sequence)
    return aliases


def read_loci(path: Path) -> dict[str, tuple[str, int, int, str]]:
    """Return gene alias -> (chromosome, start, end, canonical ID)."""
    aliases: dict[str, tuple[str, int, int, str]] = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip().split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attrs = parse_attributes(fields[8])
            gene_id = attrs.get("ID")
            if not gene_id:
                continue
            chrom, start, end = fields[0], int(fields[3]), int(fields[4])
            record = (chrom, start, end, gene_id)
            for alias in {gene_id, attrs.get("Name", gene_id)}:
                current = aliases.get(alias)
                if current is None or end - start > current[2] - current[1]:
                    aliases[alias] = record
    return aliases


def build_native_species_assets(genes: np.ndarray) -> dict[str, object]:
    protein_path = ASSETS / "XL_9.1_v1.8.3.2.primaryTranscripts.pep.fa.gz"
    gff_path = ASSETS / "XL_9.1_v1.8.3.2.primaryTranscripts.gff3.gz"
    proteins = read_proteins(protein_path)
    loci = read_loci(gff_path)
    selected: list[dict[str, object]] = []
    seen_upper: set[str] = set()
    for feature in genes.astype(str):
        if feature not in proteins or feature not in loci:
            continue
        upper = feature.upper()
        if upper in seen_upper:
            continue
        seen_upper.add(upper)
        accession, sequence = proteins[feature]
        chrom, start, end, locus_id = loci[feature]
        selected.append(
            {
                "feature": feature,
                "feature_upper": upper,
                "protein_accession": accession,
                "sequence": sequence,
                "sequence_length": len(sequence),
                "chromosome": chrom,
                "start": start,
                "end": end,
                "locus_id": locus_id,
            }
        )
    selected.sort(key=lambda row: str(row["feature_upper"]))
    if not selected:
        raise RuntimeError("No assayed X. laevis features matched both protein and chromosome assets")
    table = pd.DataFrame(selected)
    mapping = table.drop(columns="sequence")
    mapping.to_csv(ASSETS / "xla_assayed_protein_mapping.csv.gz", index=False, compression="gzip")
    fasta = ASSETS / "xla_assayed_proteins.fasta"
    with fasta.open("w") as handle:
        for row in table.itertuples(index=False):
            handle.write(f">{row.feature_upper}\n")
            for left in range(0, len(row.sequence), 80):
                handle.write(row.sequence[left : left + 80] + "\n")
    chrom = table[["feature_upper", "chromosome", "start"]].rename(
        columns={"feature_upper": "gene_symbol"}
    )
    chrom["species"] = "xenopus_laevis"
    chrom.to_csv(ASSETS / "xla_to_chrom_pos.csv", index=False)
    return {
        "n_assayed_features": int(len(genes)),
        "n_native_protein_and_locus_matches": int(len(table)),
        "native_match_fraction": float(len(table) / len(genes)),
        "median_protein_length": float(table.sequence_length.median()),
        "proteins_over_1022_residues": int((table.sequence_length > 1022).sum()),
        "protein_source_sha256": sha256(protein_path),
        "gff_source_sha256": sha256(gff_path),
        "native_fasta_sha256": sha256(fasta),
    }


HOMEOL_SUFFIX = re.compile(r"\.(?:L|S)$", re.IGNORECASE)


def base_symbol(value: str) -> str:
    return HOMEOL_SUFFIX.sub("", value.strip()).upper()


def read_xenbase_mapping(path: Path) -> dict[str, str]:
    frame = pd.read_csv(path, sep="\t", dtype=str)
    mapping: dict[str, str] = {}
    for row in frame.itertuples(index=False):
        model = str(row.JGI_MODEL_ID)
        symbol = str(row.GENE_SYMBOL)
        mapping[model] = symbol
        mapping[model + ".g"] = symbol
    return mapping


def build_tropicalis_map(genes: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    protein_dict = torch.load(
        ASSETS / "Xenopus_tropicalis.Xenopus_tropicalis_v9.1.gene_symbol_to_embedding_ESM2.pt",
        map_location="cpu",
        weights_only=False,
    )
    protein = {str(key).upper() for key in protein_dict}
    del protein_dict
    chrom = pd.read_csv(ASSETS / "species_chrom.csv")
    frog_chrom = set(
        chrom.loc[chrom.species.eq("frog"), "gene_symbol"].astype(str).str.upper()
    )
    vocabulary = protein & frog_chrom
    xmap = read_xenbase_mapping(ASSETS / "XL9.1_v1.8.3.2_mappings.txt")
    source_columns: list[int] = []
    target_symbols: list[str] = []
    route_counts: defaultdict[str, int] = defaultdict(int)
    for column, feature in enumerate(genes.astype(str)):
        candidates: list[tuple[str, str]] = [("direct", base_symbol(feature))]
        if feature in xmap:
            candidates.insert(0, ("xenbase_mapping", base_symbol(xmap[feature])))
        chosen: tuple[str, str] | None = None
        for route, candidate in candidates:
            if candidate in vocabulary:
                chosen = (route, candidate)
                break
        if chosen is None:
            continue
        route_counts[chosen[0]] += 1
        source_columns.append(column)
        target_symbols.append(chosen[1])
    unique = np.asarray(sorted(set(target_symbols)), dtype=str)
    symbol_to_column = {symbol: idx for idx, symbol in enumerate(unique)}
    rows = np.asarray(source_columns, dtype=np.int64)
    cols = np.asarray([symbol_to_column[symbol] for symbol in target_symbols], dtype=np.int64)
    mapping = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(len(genes), len(unique)),
    )
    return unique, mapping, {
        "n_original_features_mapped": int(len(rows)),
        "n_unique_tropicalis_symbols": int(len(unique)),
        "mapping_fraction": float(len(rows) / len(genes)),
        "homeologs_collapsed": int(len(rows) - len(unique)),
        "routes": dict(route_counts),
    }


def collapse_and_write(source_path: Path, output_path: Path, genes: np.ndarray, symbols: np.ndarray, mapping: sparse.csr_matrix) -> None:
    obj = ad.read_h5ad(source_path)
    if not np.array_equal(obj.var_names.astype(str).to_numpy(), genes.astype(str)):
        raise ValueError(f"Gene order mismatch in {source_path}")
    collapsed = (obj.X.tocsr() @ mapping).astype(np.int32).tocsr()
    out = ad.AnnData(X=collapsed, obs=obj.obs.copy(), var=pd.DataFrame(index=symbols))
    out.write_h5ad(output_path, compression="gzip")
    print(
        f"Wrote {output_path.relative_to(ROOT)}: "
        f"{out.n_obs:,} cells x {out.n_vars:,} genes",
        flush=True,
    )


def main() -> None:
    for directory in (PROCESSED, PROVENANCE, ASSETS):
        directory.mkdir(parents=True, exist_ok=True)

    tail_dir = RAW / "E-MTAB-7716" / "ArrayExpress"
    tail_meta = pd.read_csv(tail_dir / "meta.csv")
    tail_mask = tail_meta["cluster"].isin(["ROCs", "Epidermis"]).to_numpy()
    tail_counts, tail_obs, tail_genes = read_subset(tail_dir, tail_mask)
    tail_out = PROCESSED / "tail_roc_epidermis_counts.h5ad"
    write_counts(tail_out, tail_counts, tail_obs, tail_genes)

    limb_dir = RAW / "E-MTAB-9104" / "processed"
    limb_meta = pd.read_csv(limb_dir / "meta.csv")
    limb_mask = limb_meta["group"].eq("Tp63+ epidermal").to_numpy()
    limb_counts, limb_obs, limb_genes = read_subset(limb_dir, limb_mask)
    if not np.array_equal(tail_genes, limb_genes):
        raise ValueError("Tail and limb deposited gene orders differ")
    limb_out = PROCESSED / "limb_tp63_epidermis_counts.h5ad"
    write_counts(limb_out, limb_counts, limb_obs, limb_genes)

    native = build_native_species_assets(tail_genes)
    symbols, mapping, tropicalis = build_tropicalis_map(tail_genes)
    collapse_and_write(
        tail_out,
        PROCESSED / "tail_roc_epidermis_tropicalis_collapsed_counts.h5ad",
        tail_genes,
        symbols,
        mapping,
    )
    collapse_and_write(
        limb_out,
        PROCESSED / "limb_tp63_epidermis_tropicalis_collapsed_counts.h5ad",
        limb_genes,
        symbols,
        mapping,
    )

    source_counts = tail_obs.groupby(["sample", "cluster"], observed=True).size().unstack(fill_value=0)
    limb_counts_by_class = (
        limb_obs.assign(AER=limb_obs.cluster.eq("AER"))
        .groupby(["sample", "stage", "condition"], observed=True)["AER"]
        .agg(["sum", "count"])
    )
    limb_counts_by_class["other"] = limb_counts_by_class["count"] - limb_counts_by_class["sum"]
    manifest = {
        "tail": {
            "cells": int(len(tail_obs)),
            "libraries": int(tail_obs["sample"].nunique()),
            "class_counts": tail_obs["cluster"].value_counts().to_dict(),
            "per_library_counts": source_counts.reset_index().to_dict("records"),
        },
        "limb": {
            "cells": int(len(limb_obs)),
            "libraries": int(limb_obs["sample"].nunique()),
            "AER_cells": int(limb_obs.cluster.eq("AER").sum()),
            "other_Tp63_cells": int(limb_obs.cluster.ne("AER").sum()),
            "per_library_counts": limb_counts_by_class.reset_index().to_dict("records"),
        },
        "native_species_asset": native,
        "tropicalis_symbol_ablation": tropicalis,
        "prepared_files": {
            str(path.relative_to(ROOT)): {"sha256": sha256(path), "bytes": path.stat().st_size}
            for path in sorted(PROCESSED.glob("*.h5ad"))
        },
    }
    write_json(PROVENANCE / "preparation_manifest.json", manifest)
    print(json.dumps(manifest, indent=2)[:12000], flush=True)


if __name__ == "__main__":
    main()
