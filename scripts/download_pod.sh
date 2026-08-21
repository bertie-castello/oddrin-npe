#!/usr/bin/env bash
# Pull Phase 5 results back from the pod (~20-50 MB). Bank chunks are NEVER
# fetched -- they are GB-scale and cheaper to regenerate than to transfer.
#
#   POD_IP=1.2.3.4 POD_PORT=12345 ./scripts/download_pod.sh
#
# Lands in NPE/cache_cuda/ and NPE/outputs_cuda/ so CUDA-derived results stay
# separable from the local CPU numbers (a CUDA bank is statistically equivalent
# but not bit-identical). Copy across deliberately, then run the comparison
# LOCALLY -- it needs the 62 MB ABC-SMC archive, which never goes to the pod.
set -euo pipefail
cd "$(dirname "$0")/../.."

: "${POD_IP:?set POD_IP}"
: "${POD_PORT:?set POD_PORT}"
POD_USER=${POD_USER:-root}
POD_DEST=${POD_DEST:-NPE}

SSH="ssh -p $POD_PORT"
REMOTE="$POD_USER@$POD_IP"
mkdir -p NPE/cache_cuda NPE/outputs_cuda

# trained networks: NPE/cost/ratio/score checkpoints written by the phase5 scripts
rsync -rlptzv --progress --no-o --no-g -e "$SSH" \
  "$REMOTE:$POD_DEST/cache/*.pt" NPE/cache_cuda/

# posteriors, predictives, figures, metrics, logs
rsync -rlptzv --progress --no-o --no-g -e "$SSH" \
  "$REMOTE:$POD_DEST/outputs/" NPE/outputs_cuda/

cat <<'EOF'

==> pulled into NPE/cache_cuda/ and NPE/outputs_cuda/

Nothing here is live yet: every script reads outputs/ and cache/, never the
_cuda copies. That separation is deliberate (a CUDA bank is statistically
equivalent to a CPU one but not bit-identical), so promote deliberately.

  cd NPE
  cp outputs_cuda/phase*_*_posterior.parquet outputs/
  cp cache_cuda/npe_*.pt cache/        # NOT cache_cuda/*.pt -- that would also
                                       # overwrite events.pt / multi_impacts.pt
  .venv/bin/python -W ignore scripts/phase5_compare.py

Keep --n-pred at its default (1000) so rows stay comparable with the published
Phase-3 table.

Phase 7 (two-scale field) needs one extra step: the pod has neither the ABC-SMC
archive nor the Phase 2 posteriors, so its figures have no overlay curves.
Redraw them locally once the checkpoints are in cache/ -- --skip-train needs no
simulation bank, so this is a couple of minutes on the laptop:

  .venv/bin/python -W ignore scripts/phase7_twoscale.py --variant twoscale   --skip-train
  .venv/bin/python -W ignore scripts/phase7_twoscale.py --variant twoscale_t --skip-train

Then read outputs/phase7_<name>_control.png BEFORE the real-data posterior.

Phase 8 (wide tau prior) has the same problem, and there the overlays ARE the
result -- phase8_*_tau.png compares against npe_subnat and ABC-SMC, neither of
which exists on the pod, so the pod's copy is half a figure. Redraw locally:

  .venv/bin/python -W ignore scripts/phase8_tauwide.py --tau-hi 4.0 --skip-train
  .venv/bin/python -W ignore scripts/phase8_tauwide.py --summarise
EOF
