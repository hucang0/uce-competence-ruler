#!/usr/bin/env python3
"""Enforce a code-only release with no secrets or machine-local identifiers."""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DISALLOWED_DIRECTORIES = {
    "assets",
    "data",
    "embeddings",
    "logs",
    "provenance",
    "reference_figures",
    "report",
    "results",
    "source_data",
}
DISALLOWED_SUFFIXES = {
    ".csv",
    ".gz",
    ".h5ad",
    ".html",
    ".jpeg",
    ".jpg",
    ".loom",
    ".mtx",
    ".npy",
    ".npz",
    ".parquet",
    ".pdf",
    ".png",
    ".svg",
    ".tsv",
}

# Build project-specific markers from fragments so this audit does not contain
# the strings that it is intended to reject.
PRIVATE_MARKERS = {
    b"local account name": b"hu" + b"cang",
    b"workstation volume name": b"Extreme" + b"Pro",
    b"internal scratch directory": b"comments" + b"_test",
    b"internal manuscript suffix": b"_" + b"agy",
    b"internal explanation filename": b"explanation" + b"_cn",
    b"internal AI instruction filename": b"CLAUDE" + b"_FIGURE",
    b"internal agent wording": b"parent" + b" agent",
    b"internal draft directory": b"cross_species_competence" + b"_20260715",
}

PATTERNS = [
    (
        "machine-local Unix path",
        re.compile(
            b"(?<![A-Za-z0-9:])/"
            + b"(?:home|media|mnt|Users|Volumes|scratch|gpfs|lustre)/"
            + b"[^\\s\\\"'<>)}\\],;]+"
        ),
    ),
    (
        "machine-local Windows user path",
        re.compile(
            b"(?<![A-Za-z0-9])[A-Za-z]:\\\\\\\\(?:Users|Documents and Settings)"
            + b"\\\\\\\\[^\\s\\\"'<>)}\\],;]+",
            re.IGNORECASE,
        ),
    ),
    (
        "specific Linux kernel fingerprint",
        re.compile(
            b"Linux-[0-9]+\\.[0-9]+\\.[0-9]+"
            + b"[^\\s\\\"'<>)}\\],;]{0,120}"
        ),
    ),
    (
        "specific GPU fingerprint",
        re.compile(
            b"\\\"(?:gpu|device)\\\"\\s*:\\s*\\\"(?:NVIDIA|AMD|Intel)"
            + b"[^\\\"]*(?:RTX|GeForce|Tesla|Instinct|Arc|A[0-9]{2,3}|H[0-9]{2,3})"
            + b"[^\\\"]*\\\"",
            re.IGNORECASE,
        ),
    ),
    (
        "email address",
        re.compile(
            b"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+"
            + b"@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}(?![A-Za-z0-9.-])"
        ),
    ),
    (
        "private-key header",
        re.compile(
            b"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?"
            + b"PRIVATE"
            + b" KEY-----"
        ),
    ),
    (
        "GitHub access token",
        re.compile(
            b"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"
            + b"|github_pat_[A-Za-z0-9_]{20,}"
        ),
    ),
    (
        "cloud or service access token",
        re.compile(
            b"(?:AKIA|ASIA)[A-Z0-9]{16}"
            + b"|glpat-[A-Za-z0-9_-]{20,}"
            + b"|xox[baprs]-[A-Za-z0-9-]{20,}"
            + b"|AIza[A-Za-z0-9_-]{30,}"
        ),
    ),
]

ALLOWED_EMAILS = {b"git@github.com"}


def line_number(payload: bytes, offset: int) -> int:
    return payload.count(b"\n", 0, offset) + 1


def scan_payload(label: str, payload: bytes, findings: list[str]) -> None:
    for description, marker in PRIVATE_MARKERS.items():
        offset = payload.lower().find(marker.lower())
        if offset >= 0:
            findings.append(
                f"{label}:{line_number(payload, offset)}: "
                f"{description.decode('ascii')}"
            )

    for description, pattern in PATTERNS:
        for match in pattern.finditer(payload):
            if description == "email address" and match.group(0).lower() in ALLOWED_EMAILS:
                continue
            findings.append(
                f"{label}:{line_number(payload, match.start())}: {description}"
            )
            break


def main() -> int:
    findings: list[str] = []
    files_scanned = 0

    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if ".git" in relative.parts:
            continue
        if path.is_symlink():
            findings.append(f"{relative}: symbolic links are not allowed in the release")
            continue
        if not path.is_file():
            continue

        files_scanned += 1
        disallowed_parts = DISALLOWED_DIRECTORIES.intersection(relative.parts)
        if disallowed_parts:
            findings.append(
                f"{relative}: disallowed output directory "
                f"({', '.join(sorted(disallowed_parts))})"
            )
        if path.suffix.lower() in DISALLOWED_SUFFIXES:
            findings.append(
                f"{relative}: disallowed data, report, or image file type"
            )
        payload = path.read_bytes()
        scan_payload(relative.as_posix(), payload, findings)

    if findings:
        print("RELEASE AUDIT FAILED")
        for finding in findings:
            print(f"- {finding}")
        return 1

    print(
        "PASS: code-only release contains no data, images, reports, "
        "machine-local paths, specific hardware fingerprints, private "
        f"markers, email addresses, access tokens, or private keys "
        f"({files_scanned} files)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
