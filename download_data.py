#!/usr/bin/env python3
"""Download and unpack the public inputs used by the manuscript analysis."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import tarfile
from urllib.request import Request, urlopen
import zipfile
import zlib


ROOT = Path(__file__).resolve().parent
BLOCK_SIZE = 8 * 1024 * 1024


@dataclass(frozen=True)
class File:
    url: str
    destination: str
    size: int | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class Dataset:
    description: str
    files: tuple[File, ...]
    extractor: str = "none"
    required: bool = True
    large: bool = False


def geo(accession: str, destination: str, size: int, sha256: str | None = None) -> File:
    return File(
        f"https://www.ncbi.nlm.nih.gov/geo/download/?acc={accession}&format=file",
        destination,
        size,
        sha256,
    )


GSE267446_FILES = {
    "GSE267446_12dpa_BRI074_barcodes.tsv.gz": 14_728,
    "GSE267446_12dpa_BRI074_genes.tsv.gz": 242_275,
    "GSE267446_12dpa_BRI074_matrix.mtx.gz": 22_956_882,
    "GSE267446_17dpa_BRI231_barcodes.tsv.gz": 38_974,
    "GSE267446_17dpa_BRI231_genes.tsv.gz": 250_559,
    "GSE267446_17dpa_BRI231_matrix.mtx.gz": 73_154_198,
    "GSE267446_28dpa_BRI348_barcodes.tsv.gz": 41_790,
    "GSE267446_28dpa_BRI348_features.tsv.gz": 250_562,
    "GSE267446_28dpa_BRI348_matrix.mtx.gz": 74_284_326,
}


DATASETS: dict[str, Dataset] = {
    "E-MTAB-7716": Dataset(
        "Xenopus laevis tail ROC and epidermis source",
        (
            File(
                "https://www.ebi.ac.uk/biostudies/files/E-MTAB-7716/arrayExpressUpload.zip",
                "data/raw/E-MTAB-7716/arrayExpressUpload.zip",
                94_419_121,
                "5b5a253204a7059408c2ebda01cf69b13b2df81af67b8ee1d867d50c8a21edbb",
            ),
        ),
        "emtab7716",
    ),
    "E-MTAB-9104": Dataset(
        "Xenopus laevis limb epidermis atlas",
        (
            File(
                "https://www.ebi.ac.uk/biostudies/files/E-MTAB-9104/processedData.gz",
                "data/raw/E-MTAB-9104/processedData.gz",
                389_482_483,
                "89d5f0171bc729bd1877f9e765a64efbe903df101c1b332f9ee6b567e7dde8d6",
            ),
        ),
        "concatenated_gzip",
    ),
    "GSE135985": Dataset(
        "Primary mouse digit series",
        (
            geo(
                "GSE135985",
                "analysis/mouse_digit/data/raw/GSE135985/GSE135985_RAW.tar",
                331_489_280,
                "5866a5a23ab4f237c7062a73e4ad5226592d5370b6519941429a2ee40e694081",
            ),
        ),
        "gse135985",
    ),
    "GSE293537": Dataset(
        "Second-series P2 mouse digit libraries",
        (
            File(
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE293nnn/GSE293537/suppl/GSE293537_RAW.tar",
                "analysis/mouse_digit/data/raw/GSE293537/GSE293537_RAW.tar",
                530_984_960,
                "6d0f46a2eeda5d6f599371ec4394712b8b9955761e68e94627ccddef6a238b9a",
            ),
        ),
        "tar",
    ),
    "GSE267446": Dataset(
        "Reprocessed P3 libraries originating from GSE143888",
        tuple(
            File(
                f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE267nnn/GSE267446/suppl/{name}",
                f"analysis/mouse_digit/data/raw/GSE267446/{name}",
                size,
            )
            for name, size in GSE267446_FILES.items()
        ),
    ),
    "GSE153596": Dataset(
        "Postnatal developmental-skin series",
        (
            geo(
                "GSE153596",
                "analysis/hair_breadth/data/raw/GSE153596/GSE153596_RAW.tar",
                739_686_400,
                "c8e28853bf62d64364a29a40133237555b8602c3a6bdb5d6ab79730ae1f77f69",
            ),
        ),
        "hair",
    ),
    "GSE165816": Dataset(
        "Human epithelial expression context",
        (
            geo(
                "GSE165816",
                "data/raw/GSE165816/GSE165816_RAW.tar",
                410_255_360,
                "fcad6eacd4d92353c250090e3ecce42c399c321c0777887d28f7b1d90d9d67f4",
            ),
        ),
        "tar",
    ),
    "GSE143888": Dataset(
        "Original source accession reused by GSE267446",
        (
            geo(
                "GSE143888",
                "analysis/mouse_digit/data/raw/GSE143888/GSE143888_RAW.tar",
                279_418_880,
            ),
        ),
        required=False,
    ),
    "XLA-REFERENCE": Dataset(
        "Xenopus laevis v9.1 protein, locus, and symbol references",
        (
            File(
                "https://download.xenbase.org/xenbase/Genomics/JGI/Xenla9.1/1.8.3.2/"
                "XL_9.1_v1.8.3.2.primaryTranscripts.pep.fa.gz",
                "assets/XL_9.1_v1.8.3.2.primaryTranscripts.pep.fa.gz",
                12_574_438,
                "cd618d9cd102a5fac6ff9ff5823bf9a68d6060dee1b88d8300f134a2980ecaf3",
            ),
            File(
                "https://download.xenbase.org/xenbase/Genomics/JGI/Xenla9.1/1.8.3.2/"
                "XL_9.1_v1.8.3.2.primaryTranscripts.gff3.gz",
                "assets/XL_9.1_v1.8.3.2.primaryTranscripts.gff3.gz",
                6_991_223,
                "1abba03c1ffb0148812378b3cad11dcea6c5fd0b8c48599df541d7a2fcfcddc4",
            ),
            File(
                "https://download.xenbase.org/xenbase/Genomics/JGI/Xenla9.1/1.8.3.2/"
                "XL9.1_v1.8.3.2_mappings.txt",
                "assets/XL9.1_v1.8.3.2_mappings.txt",
                748_919,
                "6b05f07561c8ddee355de113912c9e7169dac00aaab90accc6b4b0bc15dc570a",
            ),
        ),
    ),
    "UCE": Dataset(
        "Published UCE checkpoint and mouse/frog token assets",
        (
            File(
                "https://ndownloader.figshare.com/files/43423236",
                "assets/33l_8ep_1024t_1280.torch",
                5_686_283_829,
                "3f458726196308e171611ed28394b55865708749f82af68cfd7771d5dfee661e",
            ),
            File(
                "https://ndownloader.figshare.com/files/42706555",
                "assets/species_offsets.pkl",
                139,
                "abda5b2bc4018187e408623b292686a061912f449daceb4c9c9603caf0d62538",
            ),
            File(
                "https://ndownloader.figshare.com/files/42706558",
                "assets/species_chrom.csv",
                4_097_781,
                "a9e801829ffaf05b5d7e6c6ef12404326cf6796ad561ad62ce701884f07969f5",
            ),
            File(
                "https://ndownloader.figshare.com/files/42715213",
                "assets/downloads/protein_embeddings.tar.gz",
                2_735_410_523,
                "dc0138b50a3238979e32ccb65caab4e3f99d49146b8bc3b975f79683d9ce9ec9",
            ),
        ),
        "uce_tokens",
        large=True,
    ),
    "ESM2": Dataset(
        "ESM2-15B checkpoint used to construct native frog protein tokens",
        (
            File(
                "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t48_15B_UR50D.pt",
                "assets/esm2_t48_15B_UR50D.pt",
                30_258_341_762,
                "0e9901bb97aa9baf396b0ac07cb445844428111e6b90acd2fac33bed74a336b7",
            ),
            File(
                "https://dl.fbaipublicfiles.com/fair-esm/regression/"
                "esm2_t48_15B_UR50D-contact-regression.pt",
                "assets/esm2_t48_15B_UR50D-contact-regression.pt",
                8_679,
                "9a41cef624e16e6ef2753d3fbb13468cfd26a57db91fb3efb5200eeb3157b043",
            ),
        ),
        large=True,
    ),
}


REQUIRED = tuple(name for name, dataset in DATASETS.items() if dataset.required)


def readable(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_SIZE), b""):
            value.update(block)
    return value.hexdigest()


def valid(path: Path, item: File) -> bool:
    if not path.is_file():
        return False
    if item.size is not None and path.stat().st_size != item.size:
        return False
    return item.sha256 is None or digest(path) == item.sha256


def download(item: File, timeout: int) -> None:
    destination = ROOT / item.destination
    if valid(destination, item):
        print(f"OK       {item.destination}", flush=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    start = partial.stat().st_size if partial.exists() else 0
    request = Request(item.url, headers={"Range": f"bytes={start}-"} if start else {})
    print(f"DOWNLOAD {item.destination}", flush=True)
    with urlopen(request, timeout=timeout) as response:
        append = bool(start and response.status == 206)
        copied = start if append else 0
        with partial.open("ab" if append else "wb") as output:
            while block := response.read(BLOCK_SIZE):
                output.write(block)
                copied += len(block)
                if item.size:
                    print(
                        f"\r         {readable(copied)} / {readable(item.size)}",
                        end="",
                        flush=True,
                    )
    if item.size:
        print()
    if not valid(partial, item):
        observed = partial.stat().st_size if partial.exists() else 0
        raise RuntimeError(
            f"Validation failed for {item.destination} "
            f"(downloaded {observed:,} bytes)"
        )
    os.replace(partial, destination)


def safe_tar_members(archive: tarfile.TarFile, destination: Path):
    base = destination.resolve()
    for member in archive:
        parts = PurePosixPath(member.name)
        if parts.is_absolute() or ".." in parts.parts or member.issym() or member.islnk():
            raise RuntimeError(f"Unsafe archive member: {member.name}")
        target = destination.joinpath(*parts.parts).resolve()
        if target != base and base not in target.parents:
            raise RuntimeError(f"Archive member escapes destination: {member.name}")
        yield member


def extract_tar(path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:*") as archive:
        archive.extractall(destination, members=safe_tar_members(archive, destination))


def extract_zip(path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    base = destination.resolve()
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir() and not member.filename.strip("/"):
                continue
            parts = PurePosixPath(member.filename)
            if parts.is_absolute() or ".." in parts.parts:
                raise RuntimeError(f"Unsafe ZIP member: {member.filename}")
            target = destination.joinpath(*parts.parts)
            resolved = target.resolve()
            if resolved != base and base not in resolved.parents:
                raise RuntimeError(f"ZIP member escapes destination: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=BLOCK_SIZE)


def gzip_member_name(buffer: bytes) -> str:
    if len(buffer) < 10 or buffer[:3] != b"\x1f\x8b\x08":
        raise RuntimeError("Invalid concatenated gzip member")
    flags = buffer[3]
    position = 10
    if flags & 4:
        length = struct.unpack("<H", buffer[position : position + 2])[0]
        position += 2 + length
    if flags & 8:
        end = buffer.find(b"\0", position)
        if end < 0:
            raise RuntimeError("Truncated gzip filename")
        return Path(buffer[position:end].decode("utf-8", errors="replace")).name
    return "member.bin"


def extract_concatenated_gzip(path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as source:
        pending = source.read(BLOCK_SIZE)
        count = 0
        while pending:
            while len(pending) < 4096:
                continuation = source.read(BLOCK_SIZE)
                if not continuation:
                    break
                pending += continuation
            name = gzip_member_name(pending)
            output_path = destination / name
            temporary = output_path.with_name(output_path.name + ".part")
            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
            with temporary.open("wb") as output:
                while True:
                    output.write(decompressor.decompress(pending))
                    if decompressor.eof:
                        pending = decompressor.unused_data
                        break
                    pending = source.read(BLOCK_SIZE)
                    if not pending:
                        raise RuntimeError(f"Truncated gzip member: {name}")
            os.replace(temporary, output_path)
            count += 1
            print(f"EXTRACT  {output_path.relative_to(ROOT)}", flush=True)
            if not pending:
                pending = source.read(BLOCK_SIZE)
    if count < 5:
        raise RuntimeError(f"Expected a multi-member archive, found {count} members")


def extract_emtab7716(archive: Path) -> None:
    destination = archive.parent
    extract_zip(archive, destination)
    candidates = list(destination.rglob("ArrayExpressV2.zip"))
    if len(candidates) != 1:
        raise RuntimeError("Could not locate the nested ArrayExpressV2.zip")
    extract_zip(candidates[0], destination)
    if not (destination / "ArrayExpress" / "countsMatrix.mtx").is_file():
        raise RuntimeError("E-MTAB-7716 extraction is incomplete")


GSE135985_INNER = {
    "GSM4038977_10DPA_processed.tar.gz",
    "GSM4038978_14DPA_processed.tar.gz",
    "GSM4038979_14DPA_set2_processed.tar.gz",
    "GSM4038984_NonRegen_10DPA_processed.tar.gz",
    "GSM4038985_NonRegen_10DPA_set2_processed.tar.gz",
    "GSM4038986_NonRegen_14DPA_processed.tar.gz",
}


def extract_gse135985(archive: Path) -> None:
    destination = archive.parent
    extract_tar(archive, destination)
    processed = destination / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    found = set()
    for inner in sorted(destination.glob("*.tar.gz")):
        if inner.name in GSE135985_INNER:
            extract_tar(inner, processed)
            found.add(inner.name)
    if found != GSE135985_INNER:
        raise RuntimeError(
            f"GSE135985 is missing inner archives: {sorted(GSE135985_INNER - found)}"
        )


def extract_hair(archive: Path) -> None:
    destination = archive.parent / "loom"
    extract_tar(archive, destination)
    if len(list(destination.glob("*.loom.gz"))) != 12:
        raise RuntimeError("GSE153596 extraction did not produce 12 loom files")


def extract_uce_tokens(archive: Path) -> None:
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
                shutil.copyfileobj(source, output, length=BLOCK_SIZE)
            os.replace(temporary, destination)
            found.add(name)
            print(f"EXTRACT  {destination.relative_to(ROOT)}", flush=True)
    if found != wanted:
        raise RuntimeError(f"UCE archive is missing: {sorted(wanted - found)}")


def extract(dataset: Dataset) -> None:
    if dataset.extractor == "none":
        return
    archive = ROOT / dataset.files[0].destination
    if dataset.extractor == "tar":
        extract_tar(archive, archive.parent)
    elif dataset.extractor == "emtab7716":
        extract_emtab7716(archive)
    elif dataset.extractor == "concatenated_gzip":
        extract_concatenated_gzip(archive, archive.parent / "processed")
    elif dataset.extractor == "gse135985":
        extract_gse135985(archive)
    elif dataset.extractor == "hair":
        extract_hair(archive)
    elif dataset.extractor == "uce_tokens":
        extract_uce_tokens(archive)
    else:
        raise RuntimeError(f"Unknown extractor: {dataset.extractor}")


def select(values: list[str]) -> list[str]:
    aliases = {
        "all": list(REQUIRED),
        "raw": [name for name in REQUIRED if name not in {"UCE", "ESM2", "XLA-REFERENCE"}],
        "models": ["UCE", "ESM2", "XLA-REFERENCE"],
    }
    selected: list[str] = []
    for value in values:
        names = aliases.get(value.lower(), [value.upper()])
        for name in names:
            if name not in DATASETS:
                raise SystemExit(f"Unknown dataset: {value}")
            if name not in selected:
                selected.append(name)
    return selected


def list_datasets() -> None:
    print("ID               DOWNLOAD       PURPOSE")
    print("-" * 88)
    for name, dataset in DATASETS.items():
        total = sum(item.size or 0 for item in dataset.files)
        optional = " (optional)" if not dataset.required else ""
        print(f"{name:<16} {readable(total):<14} {dataset.description}{optional}")
    required_size = sum(
        item.size or 0 for name in REQUIRED for item in DATASETS[name].files
    )
    print(f"\nRequired total: {readable(required_size)}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and unpack public raw data and released model assets"
    )
    parser.add_argument("dataset", nargs="*", help="dataset ID, raw, models, or all")
    parser.add_argument(
        "--accept-large-downloads",
        action="store_true",
        help="confirm downloads that include multi-gigabyte model files",
    )
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    names = select(args.dataset)
    if not names:
        list_datasets()
        print("\nRun: python download_data.py all --accept-large-downloads")
        return 0
    if any(DATASETS[name].large for name in names) and not args.accept_large_downloads:
        raise SystemExit(
            "The selected model assets are large. Re-run with "
            "--accept-large-downloads after reviewing the list."
        )
    for name in names:
        dataset = DATASETS[name]
        print(f"\n[{name}] {dataset.description}", flush=True)
        for item in dataset.files:
            download(item, args.timeout)
        extract(dataset)
    print("\nAll selected inputs are ready.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted; partial downloads were kept for resume.")
        raise SystemExit(130)
