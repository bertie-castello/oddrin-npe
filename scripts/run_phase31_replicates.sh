#!/usr/bin/env bash
set -euo pipefail

# Replicate every Phase31 candidate at seeds 32 and 33.  Running every model,
# rather than only seed-31 winners, avoids a seed-dependent promotion rule.

PY="${PY:-.phase17-venv/bin/python}"
WAIT_PID="${WAIT_PID:-}"

if [[ -n "$WAIT_PID" ]]; then
  if [[ ! "$WAIT_PID" =~ ^[0-9]+$ ]]; then
    echo "WAIT_PID must be numeric" >&2
    exit 2
  fi
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 20
  done
fi

export ODDRIN_SIM_DEVICE=cuda
export ODDRIN_TRAIN_DEVICE=cuda

for seed in 32 33; do
  PY="$PY" SEED="$seed" ./scripts/run_phase31_spatial.sh

  for variant in separate_corr impact_tau vulnerability_scale twofactor_lmc; do
    "$PY" scripts/phase31_multivariate_candidates.py bank --variant "$variant"
    "$PY" scripts/phase31_multivariate_candidates.py train \
      --variant "$variant" --seed "$seed"

    report="outputs/phase31_${variant}_s${seed}_current_split_gate.json"
    if [[ -e "$report" ]]; then
      echo "refusing to overwrite frozen Phase31 evaluation: $report" >&2
      exit 1
    fi
    if ! "$PY" scripts/phase31_multivariate_candidates.py evaluate \
        --variant "$variant" --seed "$seed" --output "$report"; then
      if [[ ! -s "$report" ]]; then
        echo "Phase31 $variant s$seed evaluation failed before report persistence" >&2
        exit 1
      fi
      echo "Phase31 $variant s$seed did not pass; report retained"
    fi
  done
done

echo "Phase31 all-model seed replication complete"
