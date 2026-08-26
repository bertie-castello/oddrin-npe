#!/usr/bin/env bash
set -e
PY=${PY:-.venv/bin/python}
cd "$(dirname "$0")/.."
echo "=== GBI run start $(date) ==="
echo "--- variant plain ---"
$PY legacy/phase2_gbi.py --variant plain
echo "--- variant weighted ---"
$PY legacy/phase2_gbi.py --variant weighted
echo "=== GBI run done $(date) ==="
