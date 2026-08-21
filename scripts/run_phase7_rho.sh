#!/usr/bin/env bash
# Phase 7b -- GRF range profile, end to end on a GPU pod.
#
#   PY=python ./scripts/run_phase7_rho.sh              # base ladder + summary
#   PY=python ./scripts/run_phase7_rho.sh base t       # both error models
#   PY=python ./scripts/run_phase7_rho.sh base seeds   # + the noise floor
#   PY=python ./scripts/run_phase7_rho.sh summary      # re-collect only
#
# Phase 7 showed the field's spatial scale cannot be inferred WITHIN a posterior
# from mortality counts (slope of E[w|x] on true w: 0.150 +- 0.052 Gaussian,
# 0.003 +- 0.021 Student-t). This asks the answerable version: fix rho, fit the
# ordinary model, and compare rungs on the 57 held-out events.
#
#   rho_h in {0.05, 0.15, 0.40, 1.00} degrees
#
# rho = 1.00 reuses the existing `simbank` and must reproduce npe_subnat. It is
# the CONTROL on the pipeline, not a result -- if it does not land on
# npe_subnat's numbers, the ladder is measuring something other than rho.
#
# Stages:
#   base    the 12-param Gaussian ladder (nested with npe_subnat)
#   t       the 13-param Student-t ladder (nested with npe_student, the champion)
#   seeds   seeds 1 and 2 at every base rho -- the training-noise floor that any
#           rho-to-rho difference has to beat. Run this before believing a gap.
#   summary profile table + figure from whatever is on disk
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
BANK=${BANK:-61440}
BATCH=${BATCH:-1024}
# NOTE: assign first, then loop over the UNQUOTED variable. Writing
# `for R in ${MAGRHOS:-"0.15 0.40 1.00"}` does not word-split -- quotes inside
# the ${var:-word} default are honoured, so the whole string arrives as a single
# argument and argparse rejects it.
RHOS=${RHOS:-"0.05 0.15 0.40 1.00"}
MAGRHOS=${MAGRHOS:-"0.15 0.40 1.00"}
BETA=${BETA:-0.5}
MAGBATCH=${MAGBATCH:-512}
export ODDRIN_SIM_DEVICE=${ODDRIN_SIM_DEVICE:-cuda}
export ODDRIN_TRAIN_DEVICE=${ODDRIN_TRAIN_DEVICE:-cuda}

STAGES=("$@")
if [ ${#STAGES[@]} -eq 0 ]; then
  STAGES=(base summary)
fi
has() { for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
banner() { echo; echo "=============== $* ==============="; date; echo; }

mkdir -p outputs

rung() {   # rung <variant> <rho> <seed>
  local v=$1 r=$2 s=$3
  banner "rho = $r   variant = $v   seed = $s"
  $PY -W ignore scripts/phase7_rhoprofile.py --rho "$r" --variant "$v" \
      --seed "$s" --bank-target "$BANK" --batch "$BATCH" \
      2>&1 | tee "outputs/log_phase7_rho${r}_${v}_s${s}.txt"
}

if has base; then
  for R in $RHOS; do rung base "$R" 0; done
fi

if has t; then
  for R in $RHOS; do rung t "$R" 0; done
fi

if has magrho; then
  # Magnitude-scaled range: rho_e = rho_0 * 10^(beta*(Mw - 6.187)). rho_0 is the
  # range at the MEAN magnitude, so the ladder is over rho_0, not over a flat
  # range. NO new parameters -- rho_e is a fixed function of the event, so these
  # stay nested with npe_subnat (12 par) and npe_student (13 par).
  # --batch 512, not 1024: an M8+ event gets rho_e ~ 4 deg, whose circulant
  # embedding is ~960x960 on the largest grid (3.8 GB at batch 512).
  for R in $MAGRHOS; do
    banner "magnitude-scaled range: rho_0 = $R, beta = $BETA"
    $PY -W ignore scripts/phase7_rhoprofile.py --rho "$R" --variant magrho \
        --beta "$BETA" --bank-target "$BANK" --batch "$MAGBATCH" \
        2>&1 | tee "outputs/log_phase7_magrho${R}.txt"
  done
fi

if has magrho_t; then
  for R in $MAGRHOS; do
    banner "magnitude-scaled range + Student-t: rho_0 = $R, beta = $BETA"
    $PY -W ignore scripts/phase7_rhoprofile.py --rho "$R" --variant magrho_t \
        --beta "$BETA" --bank-target "$BANK" --batch "$MAGBATCH" \
        2>&1 | tee "outputs/log_phase7_magrho${R}_t.txt"
  done
fi

if has seeds; then
  # The noise floor. Two extra seeds at every rho: same bank, different weight
  # init / train-val split / minibatch order, so the spread across them is pure
  # training variability.
  for R in $RHOS; do
    for S in 1 2; do rung base "$R" "$S"; done
  done
fi

if has summary || has base || has t || has seeds || has magrho || has magrho_t; then
  banner "profile"
  $PY -W ignore scripts/phase7_rhoprofile.py --summarise \
      2>&1 | tee outputs/log_phase7_rho_summary.txt
fi

banner "done"
cat <<'EOF'
Banks built (leave them on the pod):
  cache/simbank            rho = 1.00  (pre-existing, reused)
  cache/simbank_rho0050 / _rho0150 / _rho0400
  cache/simbank_t*         same, for the `t` stage

Pull back:
  POD_IP=<ip> POD_PORT=<port> ./scripts/download_pod.sh

Then locally (for the ABC-SMC overlay and the full model table):
  cd NPE
  cp cache_cuda/npe_rho*.pt cache/
  cp outputs_cuda/phase7_npe_rho*_posterior.parquet outputs/
  cp outputs_cuda/phase7_npe_rho*_meta.json outputs/
  .venv/bin/python -W ignore scripts/phase7_rhoprofile.py --summarise
  .venv/bin/python -W ignore scripts/phase5_compare.py

READ THE CONTROL FIRST: the rho = 1.00 rung must land on npe_subnat
(poly_crps 0.0594, poly_resid_big +1.616, tau 1.758). The summary prints this
check. A large gap invalidates every other rung.
EOF
