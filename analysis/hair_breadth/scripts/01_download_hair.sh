#!/usr/bin/env bash
set -euo pipefail

PACKAGE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec python "$PACKAGE/scripts/download_data.py" \
  --dataset GSE153596 \
  --extract \
  "$@"
