#!/usr/bin/env bash
# Upload the portable code and processed-data subset needed for CUDA runs.
# Run from anywhere; this script derives the project root from its own path.
#
#   POD_IP=1.2.3.4 POD_PORT=12345 ./scripts/upload_pod.sh
#   POD_IP=... POD_PORT=... ./scripts/upload_pod.sh --dry-run
#
# Optional: POD_USER (root), POD_DEST (NPE, relative to remote home).
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$PROJECT_ROOT"

: "${POD_IP:?set POD_IP (from the RunPod Connect panel)}"
: "${POD_PORT:?set POD_PORT (from the RunPod Connect panel)}"
POD_USER=${POD_USER:-root}
POD_DEST=${POD_DEST:-NPE}
DRY_ARGS=()
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_ARGS=(--dry-run)
elif [[ "$#" -gt 0 ]]; then
  echo "usage: $0 [--dry-run]" >&2
  exit 2
fi

SSH_CMD="ssh -p $POD_PORT"
REMOTE="$POD_USER@$POD_IP"

echo "==> $REMOTE:$POD_DEST (port $POD_PORT)${DRY_ARGS[*]:+ [DRY RUN]}"

if [[ "${#DRY_ARGS[@]}" -eq 0 ]]; then
  $SSH_CMD "$REMOTE" \
    "mkdir -p '$POD_DEST/artifacts/cache/local' '$POD_DEST/outputs'"
fi

# --relative preserves the canonical shared/config/data layout. Simulation
# banks, results, virtual environments, and baseline .pt files are excluded;
# they are either rebuilt remotely or flow back through download_pod.sh.
rsync -rlptzvR "${DRY_ARGS[@]}" --progress --no-o --no-g -e "$SSH_CMD" \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '*.pt' \
  --exclude '.DS_Store' \
  ./src ./legacy ./npe_oddrin ./scripts ./configs ./release \
  ./data/processed/oddrin \
  ./requirements.txt ./requirements-dev.txt ./requirements-gpu-cu128.txt \
  ./pyproject.toml ./README.md \
  ./Makefile ./artifacts/README.md ./data/README.md \
  "$REMOTE:$POD_DEST/"

# This cached covariate is not reconstructible from the feather export.
rsync -rlptzvR "${DRY_ARGS[@]}" --no-o --no-g -e "$SSH_CMD" \
  ./artifacts/cache/local/magnitudes.csv "$REMOTE:$POD_DEST/"

if [[ "${#DRY_ARGS[@]}" -gt 0 ]]; then
  echo "dry run only"
  exit 0
fi

$SSH_CMD "$REMOTE" "chmod +x '$POD_DEST'/scripts/*.sh '$POD_DEST'/legacy/*.sh"

cat <<EOF

==> uploaded. On the pod:

  ssh -p $POD_PORT $REMOTE
  cd $POD_DEST
  export ODDRIN_PROJECT_ROOT=\"\$PWD\"
  python -m pip install -e .
  python scripts/device_check.py --device cuda --draws 2000
  python scripts/run_model.py student_t_npe --device cuda --stage all

Pip installs may not survive a stopped pod; the workspace normally does.
Pull results back from the local checkout with ./scripts/download_pod.sh.
EOF
