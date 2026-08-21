#!/usr/bin/env bash
set -euo pipefail

# Run the eight author-approved Phase31 models serially on CUDA.  An optional
# WAIT_PID lets this batch sit behind an already-running GPU queue without
# competing for the device.

PY="${PY:-.phase17-venv/bin/python}"
SEED="${SEED:-31}"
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

PY="$PY" SEED="$SEED" ./scripts/run_phase31_spatial.sh

"$PY" scripts/phase31_multivariate_candidates.py self-test
"$PY" -m unittest -v tests.test_phase31_multivariate

for variant in separate_corr impact_tau vulnerability_scale twofactor_lmc; do
  "$PY" scripts/phase31_multivariate_candidates.py bank --variant "$variant"
  "$PY" scripts/phase31_multivariate_candidates.py train \
    --variant "$variant" --seed "$SEED"

  report="outputs/phase31_${variant}_s${SEED}_current_split_gate.json"
  if [[ -e "$report" ]]; then
    echo "refusing to overwrite frozen Phase31 evaluation: $report" >&2
    exit 1
  fi
  if ! "$PY" scripts/phase31_multivariate_candidates.py evaluate \
      --variant "$variant" --seed "$SEED" --output "$report"; then
    # The frozen evaluator exits nonzero for a scientifically valid NO_GO.
    # Any validation failure before report persistence remains fatal.
    if [[ ! -s "$report" ]]; then
      echo "Phase31 $variant evaluation failed before report persistence" >&2
      exit 1
    fi
    echo "Phase31 $variant did not pass the exploratory shortlist; report retained"
  fi
done

echo "Phase31 eight-model CUDA batch complete"
