#!/usr/bin/env python3
"""Verify frozen inputs and record the pre-run computational environment."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def version(module: str) -> str:
    try:
        imported = __import__(module)
        return str(getattr(imported, "__version__", "unknown"))
    except Exception as exc:  # pragma: no cover - audit should retain failures
        return f"unavailable: {exc}"


def main() -> None:
    guard = json.loads((ROOT / "config" / "isolation_guard.json").read_text())
    checks: dict[str, dict[str, object]] = {}
    for category in ("protected_files", "read_only_input_sha256"):
        for relative, expected in guard[category].items():
            path = PROJECT / relative
            observed = sha256(path) if path.exists() else None
            checks[relative] = {
                "category": category,
                "exists": path.exists(),
                "expected_sha256": expected,
                "observed_sha256": observed,
                "pass": observed == expected,
            }
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception as exc:  # pragma: no cover
        gpu = f"unavailable: {exc}"
    payload = {
        "contract_frozen": True,
        "contract_path": str(ROOT / "config" / "analysis_contract.yaml"),
        "all_frozen_inputs_match": all(item["pass"] for item in checks.values()),
        "checks": checks,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scipy": version("scipy"),
            "anndata": version("anndata"),
            "scanpy": version("scanpy"),
            "torch": version("torch"),
            "gpu": gpu,
        },
    }
    (ROOT / "provenance" / "prerun_audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    if not payload["all_frozen_inputs_match"]:
        raise SystemExit("Frozen input audit failed")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
