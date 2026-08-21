#!/usr/bin/env bash
# Everything left to run on the pod for Phase 4 RNPE. Launch inside tmux and
# leave it:
#
#   tmux new -s rnpe        # WAIT for the prompt
#   cd <project-root> && PY=python ./scripts/run_phase4_rnpe.sh
#   # Ctrl-b d to detach; `tmux attach -t rnpe` to come back
#
# Stages, each logged to outputs/ and each independently resumable (the summary
# NPE and marginal flow are cached to cache/, so a re-run skips what is done):
#   1. marginal-flow budget ladder, 245,760 rung  (the 30,720 and 61,440 rungs
#      were already measured: -127.6 and -160.2)
#   2. multivariate RNPE on the Gaussian joint bank
#   3. multivariate RNPE on the Student-t joint bank
#
# Any stale marginal flows from before the de-duplication + dequantisation
# fixes are deleted first -- they were fitted to a degenerate density.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
run () { echo; echo "=== $* ==="; date; "$@"; echo "--- exit $?"; }

# Stale flows from before the de-duplication + dequantisation fixes must be
# discarded -- they were fitted to a degenerate density. But a flow trained
# SINCE the fixes is exactly what makes this script resumable after an
# interruption, so only clear them when explicitly asked:
#     FRESH=1 ./scripts/run_phase4_rnpe.sh
if [ "${FRESH:-0}" = "1" ]; then
  echo "FRESH=1: discarding cached marginal flows"
  rm -f cache/marginal_flow_rnpe_multi.pt cache/marginal_flow_rnpe_multi_t.pt
fi

run $PY -W ignore scripts/phase4_rnpe.py --ladder 245760 \
    2>&1 | tee outputs/rnpe_ladder_245k.log

run $PY -W ignore scripts/phase4_rnpe.py --name rnpe_multi \
    2>&1 | tee outputs/rnpe_multi.log

run $PY -W ignore scripts/phase4_rnpe.py --name rnpe_multi_t \
    --bank-dir cache/simbank_multi_t \
    2>&1 | tee outputs/rnpe_multi_t.log

echo; echo "=== all done ==="; date
echo "Pull back:"
echo "  outputs/phase4_rnpe_multi*        (metrics, posteriors, z-probs)"
echo "  outputs/rnpe_*.log                (logs incl. the ladder numbers)"
echo "  cache/npe_rnpe_multi*_summary.pt  (only if re-denoising locally)"
echo "  cache/marginal_flow_rnpe_multi*.pt"
