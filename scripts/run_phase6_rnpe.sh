#!/usr/bin/env bash
# CUDA/RunPod runner for the direct-count RNPE replacement.
#
# Historical warning: outputs/phase6_rnpe6_* were produced by a non-converged
# pCN denoiser and must not be cited.  This runner writes a fresh
# phase6_rnpe_direct_* family and never reuses the historical summary caches.
#
#   tmux new -s rnpe-direct
#   cd <project-root>
#   PY=python ./scripts/run_phase6_rnpe.sh
#
# Individual stages:
#   PY=python ./scripts/run_phase6_rnpe.sh check
#   PY=python ./scripts/run_phase6_rnpe.sh bank
#   PY=python ./scripts/run_phase6_rnpe.sh rnpe
#
# A failed convergence gate is intentionally a failed job: only diagnostics are
# retained, never a z-probability map or posterior that could be mistaken for a
# scientific result.  Re-running reuses both trained neural networks.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
BANK=${BANK:-245760}
CHAINS=${CHAINS:-128}
DRAWS=${DRAWS:-600}
WARMUP=${WARMUP:-800}
NFLIP=${NFLIP:-24}
NAME=${NAME:-rnpe_direct}

export ODDRIN_SIM_DEVICE=${ODDRIN_SIM_DEVICE:-cuda}
export ODDRIN_TRAIN_DEVICE=${ODDRIN_TRAIN_DEVICE:-cuda}

STAGES=("$@")
if [ ${#STAGES[@]} -eq 0 ]; then
  STAGES=(check bank rnpe)
fi

has() {
  local wanted=$1
  local stage
  for stage in "${STAGES[@]}"; do
    [ "$stage" = "$wanted" ] && return 0
  done
  return 1
}

banner() {
  echo
  echo "=============== $* ==============="
  date
  echo
}

mkdir -p outputs

if has check; then
  banner "exact sampler validation on CUDA"
  "$PY" -W ignore scripts/phase6_hmc_check.py 2>&1 \
    | tee outputs/log_phase6_hmc_check.txt
  grep -q "ALL CHECKS PASSED" outputs/log_phase6_hmc_check.txt
fi

if has bank; then
  banner "validate CUDA simulator and grow base bank to $BANK"
  "$PY" scripts/device_check.py --device "$ODDRIN_SIM_DEVICE" --draws 2000
  "$PY" scripts/build_bank.py --variant base --target "$BANK" \
    --device "$ODDRIN_SIM_DEVICE" --batch 1024
fi

if has rnpe; then
  banner "direct-count RNPE: $NAME"
  "$PY" -W ignore scripts/phase6_rnpe_direct.py \
    --max-sims "$BANK" --name "$NAME" --hmc-device cuda \
    --chains "$CHAINS" --draws "$DRAWS" --warmup "$WARMUP" \
    --n-flip "$NFLIP" --stability 2>&1 \
    | tee "outputs/log_phase6_${NAME}.txt"
fi

banner "completed"
cat <<EOF
Read in this order:

1. outputs/log_phase6_hmc_check.txt must end with ALL CHECKS PASSED.
2. outputs/phase6_${NAME}_diagnostics.json must say converged=true for both
   the main and stability runs.
3. outputs/phase6_${NAME}_zprob.csv contains direct event/polygon flags.
   evidence_vs_prior is the RNPE decision P(z=1|y) > rho0; strong_flag is the
   more conservative P(z=1|y) > 0.5 column. Cross-read both with bank_q_* and
   observed_minus_clean.
4. outputs/phase6_${NAME}_event_flags.csv aggregates polygon flags by event and
   is the shortest route to the subnational-underprediction diagnosis.

If the job stops at the convergence gate:
  Do not blindly increase NFLIP, DRAWS, or CHAINS. The 612-dimensional joint
  target failed at both NFLIP=24/DRAWS=600 and NFLIP=96/DRAWS=1200; the latter
  produced 915 divergences and much worse R-hat. See RNPE_HANDOVER.md section
  12 before another sampler run. Neural checkpoints remain reusable.
EOF
