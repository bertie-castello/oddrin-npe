#!/usr/bin/env bash
set -e
PY=${PY:-.venv/bin/python}
cd "$(dirname "$0")/.."
echo "=== MMD run start $(date) ==="
echo "--- mmd plain ---"
$PY -W ignore scripts/phase2_gbi.py --loss mmd --variant plain
echo "--- mmd weighted ---"
$PY -W ignore scripts/phase2_gbi.py --loss mmd --variant weighted
echo "=== MMD run done $(date) ==="
