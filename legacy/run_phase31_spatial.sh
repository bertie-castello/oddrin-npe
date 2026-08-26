#!/usr/bin/env bash
set -euo pipefail

# Unified production order for the four author-approved Phase31 candidates.
# Usage:
#   PY=python SEED=31 ./legacy/run_phase31_spatial.sh
#   PY=python SEED=31 ./legacy/run_phase31_spatial.sh km_exp km_matern32

PY="${PY:-python}"
SEED="${SEED:-31}"
EPOCHS="${EPOCHS:-300}"
PATIENCE="${PATIENCE:-20}"
SIM_DEVICE="${ODDRIN_SIM_DEVICE:-cuda}"
TRAIN_DEVICE="${ODDRIN_TRAIN_DEVICE:-$SIM_DEVICE}"
OUTPUT_ROOT="${ODDRIN_OUTPUT_DIR:-outputs}"
REFERENCE_OUTPUT_ROOT="${ODDRIN_REFERENCE_OUTPUT_DIR:-$OUTPUT_ROOT}"
CACHE_ROOT="${ODDRIN_CACHE_DIR:-cache}"

if [[ "$#" -gt 0 ]]; then
  variants=("$@")
else
  variants=(km_exp km_matern32 km_matern32_nugget smooth_mmi)
fi

"$PY" legacy/phase31_spatial_models.py self-test
"$PY" -m unittest -v tests.test_spatial31

for variant in "${variants[@]}"; do
  case "$variant" in
    km_exp|km_matern32|km_matern32_nugget|smooth_mmi) ;;
    *) echo "unknown Phase31 variant: $variant" >&2; exit 2 ;;
  esac
  ODDRIN_SIM_DEVICE="$SIM_DEVICE" "$PY" legacy/phase31_spatial_models.py \
    bank --variant "$variant"
  ODDRIN_SIM_DEVICE="$SIM_DEVICE" ODDRIN_TRAIN_DEVICE="$TRAIN_DEVICE" \
    "$PY" legacy/phase31_spatial_models.py train --variant "$variant" \
    --seed "$SEED" --epochs "$EPOCHS" --patience "$PATIENCE"

  report="$OUTPUT_ROOT/phase31_${variant}_s${SEED}_current_split_gate.json"
  if [[ -e "$report" ]]; then
    echo "refusing to overwrite frozen Phase31 evaluation: $report" >&2
    exit 1
  fi
  if ! "$PY" legacy/phase17_evaluate.py \
      --candidate-meta "$OUTPUT_ROOT/phase31_${variant}_s${SEED}_meta.json" \
      --reference-meta "$REFERENCE_OUTPUT_ROOT/phase17_student_reference_s${SEED}_meta.json" \
      --standardization-bank "$CACHE_ROOT/simbank_t" --output "$report"; then
    # phase17_evaluate intentionally exits nonzero after persisting a valid
    # NO_GO report. Any earlier validation/error path leaves no report.
    if [[ ! -s "$report" ]]; then
      echo "Phase31 evaluation failed before a report was persisted" >&2
      exit 1
    fi
    echo "Phase31 $variant did not pass the exploratory shortlist; report retained"
  fi
done
