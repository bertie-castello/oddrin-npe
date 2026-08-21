#!/usr/bin/env bash
# Continuation pipeline: subnat model already trained; regenerate its outputs
# then run SBC -> contaminated -> RNPE -> phase3.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
LOG=outputs/pipeline2.log

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

log "=== regenerating npe_subnat outputs ==="
$PY -W ignore scripts/phase2_outputs.py --name npe_subnat >> "$LOG" 2>&1
log "npe_subnat outputs done (exit $?)"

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
log "PIPELINE2 COMPLETE"
