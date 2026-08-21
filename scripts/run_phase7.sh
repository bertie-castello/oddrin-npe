#!/usr/bin/env bash
# Phase 7 -- two-scale local error field, end to end on a GPU pod.
#
#   PY=python ./scripts/run_phase7.sh              # everything (~1.5-2 h)
#   PY=python ./scripts/run_phase7.sh check bank   # only the named stages
#   PY=python ./scripts/run_phase7.sh sweep        # rho_short sensitivity
#
# Stages, in dependency order:
#   check   validate the two-scale GRF (unit variance, covariance, PSD)
#   bank    two-scale simulation banks, Gaussian and Student-t
#   train   npe_twoscale (13 params) and npe_twoscale_t (14 params)
#   sweep   rho_short in {0.05, 0.40} -- is the answer an artefact of 0.15?
#   compare the full model table (run LOCALLY; needs the ABC-SMC archive)
#
# `compare` is not in the default list for the same reason as Phase 5: the
# 62 MB ABC-SMC archive is deliberately never synced to the pod.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
BANK=${BANK:-61440}
BATCH=${BATCH:-1024}
export ODDRIN_SIM_DEVICE=${ODDRIN_SIM_DEVICE:-cuda}
export ODDRIN_TRAIN_DEVICE=${ODDRIN_TRAIN_DEVICE:-cuda}

STAGES=("$@")
if [ ${#STAGES[@]} -eq 0 ]; then
  STAGES=(check bank train)
fi
has() { for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
banner() { echo; echo "=============== $* ==============="; date; echo; }

mkdir -p outputs

if has check; then
  banner "two-scale GRF validation"
  # Cheap and decisive: if the mixture is not unit-variance for every w then w
  # and tau are confounded and nothing downstream is interpretable. Stop here
  # if this does not pass.
  $PY -W ignore scripts/phase7_grf_check.py --device "$ODDRIN_SIM_DEVICE" \
      --draws 4000 2>&1 | tee outputs/log_phase7_grf_check.txt
fi

if has bank; then
  banner "two-scale banks (Gaussian + Student-t), $BANK sims each"
  # ~1.5x the base variant per sim (two GRF draws, but the short-range
  # embedding is much smaller than the rho=1 one), so ~40 s each on a 4090.
  $PY scripts/build_bank.py --variant twoscale --target "$BANK" \
      --device "$ODDRIN_SIM_DEVICE" --batch "$BATCH"
  $PY scripts/build_bank.py --variant twoscale_t --target "$BANK" \
      --device "$ODDRIN_SIM_DEVICE" --batch "$BATCH"
fi

if has train; then
  banner "npe_twoscale -- Gaussian errors, 13 params (null model: npe_subnat)"
  $PY -W ignore scripts/phase7_twoscale.py --variant twoscale \
      --bank-target "$BANK" --batch "$BATCH" --no-abc \
      2>&1 | tee outputs/log_phase7_twoscale.txt

  banner "npe_twoscale_t -- Student-t errors, 14 params (null: npe_student)"
  $PY -W ignore scripts/phase7_twoscale.py --variant twoscale_t \
      --bank-target "$BANK" --batch "$BATCH" --no-abc \
      2>&1 | tee outputs/log_phase7_twoscale_t.txt

  banner "headline numbers"
  grep -H -E "w posterior mean|half-correlation|P\(tau > 1.8\)|control " \
      outputs/phase7_npe_twoscale*_metrics.txt || true
fi

if has sweep; then
  banner "rho_short sensitivity -- 0.05 and 0.40 deg"
  # Each range needs its own bank (a bank is only valid for the rho it was
  # simulated at) but reuses the same theta draws, so the sweep is controlled.
  for R in 0.05 0.40; do
    $PY scripts/build_bank.py --variant twoscale --target "$BANK" \
        --rho-short "$R" --device "$ODDRIN_SIM_DEVICE" --batch "$BATCH"
    $PY -W ignore scripts/phase7_twoscale.py --variant twoscale \
        --rho-short "$R" --bank-target "$BANK" --batch "$BATCH" --no-abc \
        2>&1 | tee "outputs/log_phase7_twoscale_r${R}.txt"
  done
  banner "sweep summary"
  grep -H -E "w posterior mean|half-correlation" \
      outputs/phase7_npe_twoscale_r*_metrics.txt || true
fi

if has compare; then
  banner "full model table (LOCAL ONLY -- needs the ABC-SMC archive)"
  $PY -W ignore scripts/phase5_compare.py 2>&1 | tee outputs/log_phase7_compare.txt
fi

banner "done"
cat <<'EOF'
Pull back (NOT cache/simbank*):
  POD_IP=<ip> POD_PORT=<port> ./scripts/download_pod.sh

The pod has neither the ABC-SMC archive nor the Phase 2 posteriors, so its
figures carry no overlays. Redraw them locally, where both are present:

  cd NPE
  cp cache_cuda/npe_twoscale*.pt cache/
  cp outputs_cuda/phase7_*_posterior.parquet outputs/
  .venv/bin/python -W ignore scripts/phase7_twoscale.py --variant twoscale   --skip-train
  .venv/bin/python -W ignore scripts/phase7_twoscale.py --variant twoscale_t --skip-train
  .venv/bin/python -W ignore scripts/phase5_compare.py

--skip-train needs no bank: the checkpoint already carries the embedding's
standardisation, so the redraw runs in a couple of minutes on a laptop.

Read outputs/phase7_<name>_control.png FIRST. If the three control posteriors
for w do not separate, w is unidentified and the real-data w means nothing.
EOF
