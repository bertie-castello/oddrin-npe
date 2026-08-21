#!/usr/bin/env bash
set -e
PY=${PY:-.venv/bin/python}
cd "$(dirname "$0")/.."
echo "=== SR-flow run start $(date) ==="
$PY -W ignore scripts/phase2_srflow.py
echo "=== SR-flow run done $(date) ==="
