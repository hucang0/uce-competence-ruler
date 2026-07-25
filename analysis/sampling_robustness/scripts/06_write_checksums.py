#!/usr/bin/env python3
"""Write deterministic SHA-256 entries for every finalized local experiment file."""
from __future__ import annotations

import hashlib
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
OUTPUT = HERE / "checksums.sha256"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    paths = sorted(
        path
        for path in HERE.rglob("*")
        if path.is_file()
        and path != OUTPUT
        and "__pycache__" not in path.parts
    )
    lines = [f"{sha256(path)}  {path.relative_to(HERE)}" for path in paths]
    OUTPUT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} SHA-256 entries to {OUTPUT}")


if __name__ == "__main__":
    main()
