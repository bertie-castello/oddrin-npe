#!/usr/bin/env bash
# Phase 8 -- widen the tau prior from U(0, 2) to U(0, 4), end to end on a pod.
#
#   PY=python ./scripts/run_phase8_tau.sh              # the U(0,4) Gaussian run
#   PY=python ./scripts/run_phase8_tau.sh base t       # + the Student-t twin
#   PY=python ./scripts/run_phase8_tau.sh control      # the U(0,2) pipeline check
#   PY=python ./scripts/run_phase8_tau.sh summary      # re-collect only
#
# Question: does the tau posterior CHASE the bound (tau is a sponge soaking up
# misspecification) or SETTLE below it (tau ~ 1.8 is a real mode that U(0,2)
# merely clipped)? Read npe_oddrin/tauwide.py before reading the output.
#
# Only tau's upper limit changes -- same simulator, same embedding, same flow,
# same 61,440-sim budget -- so npe_subnat and npe_student are exact nested
# baselines and any difference is attributable to the bound alone.
#
# Stages:
#   base     12-param Gaussian at tau ~ U(0, 4)      -> npe_tauhi40
#   t        13-param Student-t at tau ~ U(0, 4)     -> npe_tauhi40_t
#   control  12-param Gaussian at tau ~ U(0, 2)      -> npe_tauhi20
#            Optional but cheap-ish: it must reproduce npe_subnat (tau 1.758,
#            poly_crps 0.0594). Run it if a U(0,4) result looks surprising --
#            it separates "the bound mattered" from "this bank/seed differs".
#   summary  table + figure from whatever is on disk
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
BANK=${BANK:-61440}
BATCH=${BATCH:-1024}
TAU_HI=${TAU_HI:-4.0}
export ODDRIN_SIM_DEVICE=${ODDRIN_SIM_DEVICE:-cuda}
export ODDRIN_TRAIN_DEVICE=${ODDRIN_TRAIN_DEVICE:-cuda}

STAGES=("$@")
if [ ${#STAGES[@]} -eq 0 ]; then
  STAGES=(base summary)
fi
has() { for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
banner() { echo; echo "=============== $* ==============="; date; echo; }

mkdir -p outputs

run() {   # run <variant> <tau_hi>
  local v=$1 h=$2
  banner "tau ~ U(0, $h)   variant = $v"
  $PY -W ignore scripts/phase8_tauwide.py --tau-hi "$h" --variant "$v" \
      --bank-target "$BANK" --batch "$BATCH" \
      2>&1 | tee "outputs/log_phase8_tau${h}_${v}.txt"
}

has base    && run base "$TAU_HI"
has t       && run t    "$TAU_HI"
has control && run base 2.0

if has summary || has base || has t || has control; then
  banner "summary"
  $PY -W ignore scripts/phase8_tauwide.py --summarise \
      2>&1 | tee outputs/log_phase8_tau_summary.txt
fi

banner "done"
cat <<'EOF'
Pull back:
  POD_IP=<ip> POD_PORT=<port> ./scripts/download_pod.sh

Then locally (for the ABC-SMC overlay, which needs the archive):
  cd NPE
  cp cache_cuda/npe_tauhi*.pt cache/
  cp outputs_cuda/phase8_npe_tauhi*_posterior.parquet outputs/
  cp outputs_cuda/phase8_npe_tauhi*_meta.json outputs/
  .venv/bin/python -W ignore scripts/phase8_tauwide.py --tau-hi 4.0 --skip-train
  .venv/bin/python -W ignore scripts/phase8_tauwide.py --summarise
  .venv/bin/python -W ignore scripts/phase5_compare.py

The figure to look at is outputs/phase8_npe_tauhi40_tau.png. Top-left: does the
tau density pile into the shaded top decile of the NEW prior? Top-right: did
sigma*sqrt(1+tau^2) leave the ~1.0 band that every method has held so far?

  piles up + sd_total grows   -> tau is a sponge; the bound was hiding it
  piles up + sd_total steady  -> movement along the (sigma, tau) ridge, not a
                                 new answer; see the bottom-left panel
  settles below the bound     -> U(0,2) was not binding; "railing" overstated it
EOF
