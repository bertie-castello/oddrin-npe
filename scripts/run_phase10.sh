#!/usr/bin/env bash
# Phase 10 -- additive polygon random effect on latent damage, end to end.
#
#   PY=python ./scripts/run_phase10.sh              # check + bank + train (~40 min)
#   PY=python ./scripts/run_phase10.sh check        # validation only (~2 min)
#   PY=python ./scripts/run_phase10.sh compare      # run LOCALLY, needs ABC-SMC
#
# Stages, in dependency order:
#   check    validate the effect (nesting, structure, assignment, mechanism)
#   bank     latentpoly + latentpoly_t simulation banks
#   train    npe_latentpoly (13 params) and npe_latentpoly_t (14 params)
#   compare  the full cross-model table
#
# `compare` is not in the default list: the 62 MB ABC-SMC archive is
# deliberately never synced to the pod (same reason as Phases 5 and 7).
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
  banner "polygon-effect validation"
  # Cheap and decisive. In particular check 4: if raising s_p does NOT create
  # deaths in polygons the base model leaves empty, this model has no advantage
  # over npe_polyerr and there is no reason to spend a bank. Stop here if it
  # does not pass.
  $PY -W ignore scripts/phase10_check.py --device "$ODDRIN_SIM_DEVICE" \
      --draws 2000 2>&1 | tee outputs/log_phase10_check.txt
fi

if has bank; then
  banner "latentpoly banks (Gaussian + Student-t), $BANK sims each"
  # Same cost as the base variant plus one (B, n_poly) draw and a (B, J)
  # gather -- negligible next to the FFT, so ~25-40 s each on a 4090.
  $PY scripts/build_bank.py --variant latentpoly --target "$BANK" \
      --device "$ODDRIN_SIM_DEVICE" --batch "$BATCH"
  $PY scripts/build_bank.py --variant latentpoly_t --target "$BANK" \
      --device "$ODDRIN_SIM_DEVICE" --batch "$BATCH"
fi

if has train; then
  banner "npe_latentpoly -- Gaussian effect, 13 params (null: npe_subnat)"
  $PY -W ignore scripts/phase10_latentpoly.py --variant latentpoly \
      --bank-target "$BANK" --batch "$BATCH" --no-abc \
      2>&1 | tee outputs/log_phase10_latentpoly.txt

  banner "npe_latentpoly_t -- Student-t effect, 14 params (null: npe_student)"
  $PY -W ignore scripts/phase10_latentpoly.py --variant latentpoly_t \
      --bank-target "$BANK" --batch "$BATCH" --no-abc \
      2>&1 | tee outputs/log_phase10_latentpoly_t.txt

  banner "headline numbers"
  grep -H -E "slope of E\[s_p|negative control|  s_p |  tau |var shares" \
      outputs/phase10_npe_latentpoly*_metrics.txt || true
fi

if has compare; then
  banner "full model table (LOCAL ONLY -- needs the ABC-SMC archive)"
  $PY -W ignore scripts/phase5_compare.py 2>&1 | tee outputs/log_phase10_compare.txt
fi

banner "done"
cat <<'EOF'
Pull back (NOT cache/simbank*):
  POD_IP=<ip> POD_PORT=<port> ./scripts/download_pod.sh

The pod has neither the ABC-SMC archive nor the Phase 2 posteriors, so its
figures carry no overlays. Redraw them locally, where both are present:

  cd NPE
  cp cache_cuda/npe_latentpoly*.pt cache/
  cp outputs_cuda/phase10_*_posterior.parquet outputs/
  .venv/bin/python -W ignore scripts/phase10_latentpoly.py --variant latentpoly   --skip-train
  .venv/bin/python -W ignore scripts/phase10_latentpoly.py --variant latentpoly_t --skip-train
  .venv/bin/python -W ignore scripts/phase5_compare.py

--skip-train needs no bank: the checkpoint carries the embedding's
standardisation, so the redraw runs in a couple of minutes on a laptop.

READ outputs/phase10_<name>_control.png FIRST. s_p is identified only from the
45 multi-polygon TRAINING events, so if the control slope is near 0 the
real-data s_p is prior and means nothing. The negative control (truth s_p = 0)
is asserted inside the script and will abort the run if it fails.
EOF
