#!/usr/bin/env bash
# Sequential Phase 2/3 pipeline. Waits for the simulation bank, then runs
# each stage; everything logs to outputs/pipeline.log.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
LOG=outputs/pipeline.log

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

log "waiting for simulation bank (target 61440)..."
while true; do
  n=$($PY -c "import sys; sys.path.insert(0,'.'); from npe_oddrin import simbank; print(simbank.size())")
  [ "$n" -ge 61440 ] && break
  sleep 60
done
log "bank complete ($n sims)"

log "=== training main subnational NPE ==="
$PY -W ignore scripts/phase2_train.py --target subnat --name npe_subnat \
    --epochs 300 --patience 20 >> "$LOG" 2>&1
log "npe_subnat done (exit $?)"

log "=== SBC calibration (phase 1b) ==="
$PY -W ignore scripts/phase1_sbc.py --name npe_subnat --n-sbc 200 >> "$LOG" 2>&1
log "sbc done (exit $?)"

log "=== contaminated-observation-model NPE (fix iii) ==="
$PY -W ignore scripts/phase2_contaminated.py --name npe_contam >> "$LOG" 2>&1
log "npe_contam done (exit $?)"

log "=== RNPE denoising (fix ii) ==="
$PY -W ignore scripts/phase2_rnpe.py --name rnpe >> "$LOG" 2>&1
log "rnpe done (exit $?)"

log "=== phase 3 evaluation vs ABC-SMC ==="
$PY -W ignore scripts/phase3_eval.py --models npe_subnat npe_contam rnpe \
    >> "$LOG" 2>&1
log "phase3 done (exit $?)"
log "PIPELINE COMPLETE"
