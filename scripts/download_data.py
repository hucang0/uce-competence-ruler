#!/usr/bin/env python3
"""Download and normalize public inputs used by the competence-ruler analyses.

Only Python's standard library is required. Transfers are resumable through a
``.part`` file. Official expected sizes and deposited checksums are verified
when available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import sys
import tarfile
import time
from typing import BinaryIO
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile
import zlib


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "datasets.json"
CHUNK = 8 * 1024 * 1024
USER_AGENT = "competence-ruler-reviewer/0.1 (public-data reproducibility)"


def human_bytes(value: int | None) -> str:
    if value is None:
        return "unknown"
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    raise AssertionError("unreachable")


def digest(path: Path, algorithm: str) -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            value.update(block)
    return value.hexdigest()


def validate_file(path: Path, spec: dict[str, object], *, checksums: bool = True) -> None:
    if not path.is_file():
        raise RuntimeError(f"Missing downloaded file: {path}")
    expected_size = spec.get("bytes")
    if expected_size is not None and path.stat().st_size != int(expected_size):
        raise RuntimeError(
            f"Size mismatch for {path}: {path.stat().st_size:,} != {int(expected_size):,}"
        )
    if checksums:
        for algorithm in ("md5", "sha256"):
            expected = spec.get(algorithm)
            if expected and digest(path, algorithm) != str(expected).lower():
                raise RuntimeError(f"{algorithm.upper()} mismatch for {path}")


def download_one(
    spec: dict[str, object],
    *,
    force: bool,
    dry_run: bool,
    timeout: int,
) -> dict[str, object]:
    url = str(spec["url"])
    destination = ROOT / str(spec["destination"])
    expected_size = int(spec["bytes"]) if spec.get("bytes") is not None else None
    if destination.exists() and not force:
        try:
            validate_file(destination, spec)
        except RuntimeError as error:
            print(f"Existing file is incomplete: {error}", flush=True)
        else:
            print(f"OK      {destination.relative_to(ROOT)}", flush=True)
            return {
                "path": str(destination.relative_to(ROOT)),
                "status": "already_complete",
                "bytes": destination.stat().st_size,
            }

    print(
        f"{'PLAN' if dry_run else 'GET'}     {url}\n"
        f"        -> {destination.relative_to(ROOT)}"
        + (f" ({human_bytes(expected_size)})" if expected_size else ""),
        flush=True,
    )
    if dry_run:
        return {
            "path": str(destination.relative_to(ROOT)),
            "status": "planned",
            "bytes": expected_size,
        }

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    start = partial.stat().st_size if partial.exists() and not force else 0
    if force and partial.exists():
        partial.unlink()
        start = 0

    headers = {"User-Agent": USER_AGENT}
    if start:
        headers["Range"] = f"bytes={start}-"
    request = Request(url, headers=headers)
    try:
        response = urlopen(request, timeout=timeout)
    except (HTTPError, URLError) as error:
        raise RuntimeError(f"Download failed for {url}: {error}") from error

    status = getattr(response, "status", response.getcode())
    append = start > 0 and status == 206
    if start and not append:
        print("        Server did not honor Range; restarting transfer", flush=True)
        start = 0
    mode = "ab" if append else "wb"
    completed = start
    last_report = time.monotonic()
    started = last_report
    with response, partial.open(mode) as output:
        while True:
            block = response.read(CHUNK)
            if not block:
                break
            output.write(block)
            completed += len(block)
            now = time.monotonic()
            if now - last_report >= 5:
                elapsed = max(now - started, 1e-6)
                transferred = max(completed - start, 0)
                rate = transferred / elapsed
                suffix = (
                    f" / {human_bytes(expected_size)}"
                    if expected_size is not None
                    else ""
                )
                print(
                    f"        {human_bytes(completed)}{suffix} "
                    f"at {human_bytes(int(rate))}/s",
                    flush=True,
                )
                last_report = now

    if expected_size is not None and partial.stat().st_size != expected_size:
        raise RuntimeError(
            f"Incomplete transfer for {destination.name}: "
            f"{partial.stat().st_size:,} of {expected_size:,} bytes"
        )
    validate_file(partial, spec)
    os.replace(partial, destination)
    print(f"DONE    {destination.relative_to(ROOT)}", flush=True)
    return {
        "path": str(destination.relative_to(ROOT)),
        "status": "downloaded",
        "bytes": destination.stat().st_size,
        "sha256": digest(destination, "sha256"),
    }


def safe_tar_members(archive: tarfile.TarFile, destination: Path):
    root = destination.resolve()
    for member in archive.getmembers():
        normalized = PurePosixPath(member.name)
        if normalized.is_absolute() or ".." in normalized.parts:
            raise RuntimeError(f"Unsafe tar member: {member.name}")
        if member.issym() or member.islnk():
            raise RuntimeError(f"Archive links are not accepted: {member.name}")
        target = (destination / Path(*normalized.parts)).resolve()
        if root != target and root not in target.parents:
            raise RuntimeError(f"Tar member escapes destination: {member.name}")
        yield member


def extract_tar(path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:*") as archive:
        archive.extractall(destination, members=safe_tar_members(archive, destination))


def extract_zip(path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            parts = [
                part
                for part in PurePosixPath(member.filename).parts
                if part not in ("/", ".", "")
            ]
            if not parts or ".." in parts:
                continue
            target = destination.joinpath(*parts)
            resolved = target.resolve()
            if root != resolved and root not in resolved.parents:
                raise RuntimeError(f"ZIP member escapes destination: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=CHUNK)


def gzip_member_name(buffer: bytes) -> str:
    if len(buffer) < 10 or buffer[:3] != b"\x1f\x8b\x08":
        raise RuntimeError("Invalid concatenated gzip member")
    flags = buffer[3]
    position = 10
    if flags & 4:
        if len(buffer) < position + 2:
            raise RuntimeError("Truncated gzip extra header")
        extra_length = struct.unpack("<H", buffer[position : position + 2])[0]
        position += 2 + extra_length
    name = ""
    if flags & 8:
        end = buffer.find(b"\0", position)
        if end < 0:
            raise RuntimeError("Gzip filename exceeds header buffer")
        name = buffer[position:end].decode("utf-8", errors="replace")
    return Path(name or "member.bin").name


def extract_concatenated_gzip(path: Path, destination: Path) -> None:
    """Split the E-MTAB-9104 multi-member gzip using each member's FNAME."""
    destination.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as source:
        pending = source.read(CHUNK)
        members = 0
        while pending:
            # A previous compressed member can end at the edge of a read
            # block, leaving only part of the next header in ``unused_data``.
            while len(pending) < 4096:
                continuation = source.read(CHUNK)
                if not continuation:
                    break
                pending += continuation
            filename = gzip_member_name(pending)
            output_path = destination / filename
            temporary = output_path.with_name(output_path.name + ".part")
            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
            with temporary.open("wb") as output:
                while True:
                    output.write(decompressor.decompress(pending))
                    if decompressor.eof:
                        pending = decompressor.unused_data
                        break
                    pending = source.read(CHUNK)
                    if not pending:
                        raise RuntimeError(f"Truncated gzip member: {filename}")
            os.replace(temporary, output_path)
            members += 1
            print(f"EXTRACT {output_path.relative_to(ROOT)}", flush=True)
            if not pending:
                pending = source.read(CHUNK)
    if members < 5:
        raise RuntimeError(f"Expected a multi-member processed archive; found {members}")


def extract_emtab7716(archive: Path) -> None:
    accession = archive.parent
    extract_zip(archive, accession)
    nested = accession / "ArrayExpressV2.zip"
    if not nested.exists():
        candidates = list(accession.rglob("ArrayExpressV2.zip"))
        if len(candidates) != 1:
            raise RuntimeError("Could not locate ArrayExpressV2.zip")
        nested = candidates[0]
    extract_zip(nested, accession)
    expected = accession / "ArrayExpress" / "countsMatrix.mtx"
    if not expected.exists():
        raise RuntimeError(f"Nested E-MTAB-7716 extraction did not create {expected}")


GSE135985_INNER = {
    "GSM4038977_10DPA_processed.tar.gz",
    "GSM4038978_14DPA_processed.tar.gz",
    "GSM4038979_14DPA_set2_processed.tar.gz",
    "GSM4038984_NonRegen_10DPA_processed.tar.gz",
    "GSM4038985_NonRegen_10DPA_set2_processed.tar.gz",
    "GSM4038986_NonRegen_14DPA_processed.tar.gz",
}


def extract_gse135985(archive: Path) -> None:
    accession = archive.parent
    extract_tar(archive, accession)
    processed = accession / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    found = set()
    for inner in sorted(accession.glob("*.tar.gz")):
        if inner.name not in GSE135985_INNER:
            continue
        extract_tar(inner, processed)
        found.add(inner.name)
    missing = GSE135985_INNER - found
    if missing:
        raise RuntimeError(f"GSE135985 is missing required inner archives: {sorted(missing)}")


def extract_hair(archive: Path) -> None:
    loom = archive.parent / "loom"
    extract_tar(archive, loom)
    files = list(loom.rglob("*.loom.gz"))
    if len(files) != 12:
        raise RuntimeError(f"Expected 12 GSE153596 loom files, found {len(files)}")


def extract_uce_proteins(archive: Path) -> None:
    wanted = {
        "Mus_musculus.GRCm39.gene_symbol_to_embedding_ESM2.pt",
        "Xenopus_tropicalis.Xenopus_tropicalis_v9.1.gene_symbol_to_embedding_ESM2.pt",
    }
    found: set[str] = set()
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            name = Path(member.name).name
            if name not in wanted or not member.isfile():
                continue
            source = bundle.extractfile(member)
            if source is None:
                raise RuntimeError(f"Could not read {member.name}")
            destination = ROOT / "assets" / name
            temporary = destination.with_name(destination.name + ".part")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=CHUNK)
            os.replace(temporary, destination)
            found.add(name)
            print(f"EXTRACT {destination.relative_to(ROOT)}", flush=True)
    if found != wanted:
        raise RuntimeError(f"UCE archive missing tokens: {sorted(wanted - found)}")


def extract_dataset(dataset: dict[str, object], *, dry_run: bool) -> None:
    extractor = str(dataset.get("extractor", "none"))
    if extractor == "none":
        return
    files = dataset["files"]
    if not isinstance(files, list) or not files:
        raise RuntimeError(f"No files registered for {dataset['id']}")
    archive = ROOT / str(files[0]["destination"])
    print(
        f"{'PLAN' if dry_run else 'UNPACK'}  {dataset['id']} with {extractor}",
        flush=True,
    )
    if dry_run:
        return
    if not archive.exists():
        raise RuntimeError(f"Cannot extract missing archive: {archive}")
    if extractor == "emtab7716":
        extract_emtab7716(archive)
    elif extractor == "concatenated_gzip":
        extract_concatenated_gzip(archive, archive.parent / "processed")
    elif extractor == "tar":
        extract_tar(archive, archive.parent)
    elif extractor == "gse135985":
        extract_gse135985(archive)
    elif extractor == "hair_tar":
        extract_hair(archive)
    elif extractor == "uce_proteins":
        extract_uce_proteins(archive)
    else:
        raise RuntimeError(f"Unknown extractor: {extractor}")


def load_manifest() -> list[dict[str, object]]:
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    datasets = payload.get("datasets")
    if not isinstance(datasets, list):
        raise RuntimeError("config/datasets.json has no dataset list")
    return datasets


def list_datasets(datasets: list[dict[str, object]]) -> None:
    print("ID               GROUP       DOWNLOAD     ROLE")
    print("-" * 96)
    for dataset in datasets:
        files = dataset.get("files", [])
        sizes = [item.get("bytes") for item in files if isinstance(item, dict)]
        total = sum(int(value) for value in sizes if value is not None)
        size = human_bytes(total) if len(sizes) == len(files) else f">= {human_bytes(total)}"
        print(
            f"{str(dataset['id']):<16} {str(dataset['group']):<11} "
            f"{size:<12} {dataset['role']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download public inputs for the competence-ruler reviewer package"
    )
    parser.add_argument("--list", action="store_true", help="list registered datasets")
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=[],
        metavar="ID",
        help="one or more dataset IDs",
    )
    parser.add_argument(
        "--group",
        nargs="+",
        default=[],
        choices=["core", "optional", "reference", "uce"],
        help="select all datasets in one or more groups",
    )
    parser.add_argument("--extract", action="store_true", help="extract downloaded archives")
    parser.add_argument("--dry-run", action="store_true", help="print actions only")
    parser.add_argument("--force", action="store_true", help="replace complete existing files")
    parser.add_argument(
        "--accept-large-downloads",
        action="store_true",
        help="acknowledge multi-gigabyte UCE downloads",
    )
    parser.add_argument("--timeout", type=int, default=120, help="network timeout in seconds")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    datasets = load_manifest()
    by_id = {str(item["id"]).upper(): item for item in datasets}
    if args.list or (not args.dataset and not args.group):
        list_datasets(datasets)
        return 0

    selected_ids = {value.upper() for value in args.dataset}
    unknown = selected_ids - set(by_id)
    if unknown:
        raise SystemExit(f"Unknown dataset ID(s): {', '.join(sorted(unknown))}")
    selected = [
        item
        for item in datasets
        if str(item["id"]).upper() in selected_ids
        or str(item["group"]) in set(args.group)
    ]
    if any(item.get("requires_acceptance") for item in selected):
        if not args.accept_large_downloads and not args.dry_run:
            raise SystemExit(
                "Selected UCE assets are multi-gigabyte downloads. "
                "Re-run with --accept-large-downloads or inspect with --dry-run."
            )

    known_total = sum(
        int(file["bytes"])
        for dataset in selected
        for file in dataset["files"]
        if file.get("bytes") is not None
    )
    print(
        f"Selected {len(selected)} dataset bundle(s); "
        f"known download size {human_bytes(known_total)}",
        flush=True,
    )
    records: list[dict[str, object]] = []
    for dataset in selected:
        print(f"\n[{dataset['id']}] {dataset['role']}", flush=True)
        dataset_record = {
            "id": dataset["id"],
            "role": dataset["role"],
            "files": [],
        }
        for file_spec in dataset["files"]:
            dataset_record["files"].append(
                download_one(
                    file_spec,
                    force=args.force,
                    dry_run=args.dry_run,
                    timeout=args.timeout,
                )
            )
        if args.extract:
            extract_dataset(dataset, dry_run=args.dry_run)
        records.append(dataset_record)

    if not args.dry_run:
        output = ROOT / "provenance" / "runtime" / "downloads.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "manifest": str(MANIFEST_PATH.relative_to(ROOT)),
                    "created_unix": int(time.time()),
                    "datasets": records,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote {output.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted; partial files were retained for resume.", file=sys.stderr)
        raise SystemExit(130)
