#!/usr/bin/env bash
# Pull CUDA checkpoints and outputs into their canonical preserved locations.
# Simulation-bank chunks stay remote by default because they are GB-scale and
# reproducible from the uploaded inputs.
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$PROJECT_ROOT"

: "${POD_IP:?set POD_IP}"
: "${POD_PORT:?set POD_PORT}"
POD_USER=${POD_USER:-root}
POD_DEST=${POD_DEST:-NPE}

SSH_CMD="ssh -p $POD_PORT"
REMOTE="$POD_USER@$POD_IP"
CUDA_CACHE="$PROJECT_ROOT/artifacts/cache/cuda"
CUDA_OUTPUT="$PROJECT_ROOT/outputs/legacy_cuda"
mkdir -p "$CUDA_CACHE" "$CUDA_OUTPUT"

rsync -rlptzv --progress --no-o --no-g -e "$SSH_CMD" \
  "$REMOTE:$POD_DEST/artifacts/cache/local/*.pt" "$CUDA_CACHE/"
rsync -rlptzv --progress --no-o --no-g -e "$SSH_CMD" \
  "$REMOTE:$POD_DEST/outputs/" "$CUDA_OUTPUT/"

cat <<EOF

==> CUDA artifacts downloaded to:
  $CUDA_CACHE
  $CUDA_OUTPUT

They remain separate from local artifacts because CPU and CUDA RNG streams are
not bit-identical. To catalogue the preserved results without overwriting
anything, run:

  .venv/bin/python scripts/organize_outputs.py
  .venv/bin/python scripts/evaluate_models.py
  .venv/bin/python scripts/plot_models.py

Promote a checkpoint into artifacts/cache/local only after comparing its
metadata and seed; do not bulk-copy the entire CUDA cache.
EOF
