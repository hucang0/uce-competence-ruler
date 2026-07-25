#!/usr/bin/env python3
"""Generate one or all manuscript figures from packaged source data."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "config" / "figures.json"
FORMATS = ("svg", "pdf", "png")


def load_registry() -> list[dict[str, object]]:
    payload = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    figures = payload.get("figures")
    if not isinstance(figures, list):
        raise RuntimeError("config/figures.json does not contain a figure list")
    return figures


def expected_outputs(item: dict[str, object]) -> list[Path]:
    directory = ROOT / str(item["output_dir"])
    stem = str(item["stem"])
    return [directory / f"{stem}.{suffix}" for suffix in FORMATS]


def list_figures(figures: list[dict[str, object]]) -> None:
    print("KEY  FIGURE")
    print("-" * 78)
    for item in figures:
        print(f"{str(item['key']):<4} {item['label']}")


def command_for(item: dict[str, object]) -> list[str]:
    command = [sys.executable, str(ROOT / str(item["script"]))]
    command.extend(str(value) for value in item.get("arguments", []))
    return command


def portable_command_for(item: dict[str, object]) -> list[str]:
    command = ["python", str(item["script"])]
    command.extend(str(value) for value in item.get("arguments", []))
    return command


def run_figure(
    item: dict[str, object],
    *,
    dry_run: bool,
) -> dict[str, object]:
    command = command_for(item)
    portable_command = portable_command_for(item)
    key = str(item["key"])
    outputs = expected_outputs(item)
    print(f"\n[{key}] {item['label']}", flush=True)
    print("    " + " ".join(portable_command), flush=True)
    if dry_run:
        return {
            "key": key,
            "status": "planned",
            "command": portable_command,
            "outputs": [str(path.relative_to(ROOT)) for path in outputs],
        }

    for output in outputs:
        output.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "MPLBACKEND": "Agg",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONPATH": os.pathsep.join(
                [
                    str(ROOT / "src"),
                    environment.get("PYTHONPATH", ""),
                ]
            ).rstrip(os.pathsep),
        }
    )
    started = time.monotonic()
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - started
    if completed.returncode:
        raise RuntimeError(
            f"Figure {key} failed with exit code {completed.returncode}"
        )
    missing = [path for path in outputs if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError(
            f"Figure {key} did not create: "
            + ", ".join(str(path.relative_to(ROOT)) for path in missing)
        )
    print(
        f"PASS    {key}: {len(outputs)} formats in {elapsed:.1f} s",
        flush=True,
    )
    return {
        "key": key,
        "status": "complete",
        "seconds": round(elapsed, 3),
        "command": portable_command,
        "outputs": [
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
            }
            for path in outputs
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate main and supplementary manuscript figures"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true", help="generate all figures")
    selection.add_argument(
        "--figure",
        nargs="+",
        metavar="KEY",
        help="generate one or more registered keys, e.g. 2 S3",
    )
    selection.add_argument("--list", action="store_true", help="list figure keys")
    parser.add_argument("--dry-run", action="store_true", help="print commands only")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="attempt remaining figures after a renderer fails",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    figures = load_registry()
    if args.list or (not args.all and not args.figure):
        list_figures(figures)
        return 0
    by_key = {str(item["key"]).upper(): item for item in figures}
    if args.all:
        selected = figures
    else:
        keys = [value.upper() for value in args.figure]
        unknown = [value for value in keys if value not in by_key]
        if unknown:
            raise SystemExit(
                "Unknown figure key(s): "
                + ", ".join(unknown)
                + ". Use --list."
            )
        selected = [by_key[value] for value in keys]

    records = []
    failures = []
    for item in selected:
        try:
            records.append(run_figure(item, dry_run=args.dry_run))
        except Exception as error:
            failures.append({"key": item["key"], "error": str(error)})
            print(f"FAIL    {item['key']}: {error}", file=sys.stderr, flush=True)
            if not args.continue_on_error:
                break

    if not args.dry_run:
        report = ROOT / "figures" / "generation_report.json"
        report.write_text(
            json.dumps(
                {
                    "registry": str(REGISTRY_PATH.relative_to(ROOT)),
                    "python": sys.version,
                    "figures": records,
                    "failures": failures,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"\nReport: {report.relative_to(ROOT)}", flush=True)
    if failures:
        return 1
    print(f"\nGenerated {len(records)} figure(s) successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
