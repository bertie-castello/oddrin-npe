#!/usr/bin/env bash
set -euo pipefail

# One preregistered production seed.  The trainer writes a hash-bound gate and
# exits non-zero on validation or local-SBC collapse, so finalization cannot run
# unless both gates pass.
NPE_NAME="${1:-npe_student_pnpe25_s0}"
NPE_SEED="${2:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PNPE_BANK_DIR="${PNPE_BANK_DIR:-cache/simbank_t}"

export ODDRIN_TRAIN_DEVICE=cuda
export ODDRIN_SIM_DEVICE=cuda

"${PYTHON_BIN}" scripts/phase12_pnpe_train.py \
  --name "${NPE_NAME}" \
  --seed "${NPE_SEED}" \
  --bank-dir "${PNPE_BANK_DIR}" \
  --device cuda

"${PYTHON_BIN}" scripts/phase12_pnpe_finalize.py \
  --name "${NPE_NAME}" \
  --device cuda
