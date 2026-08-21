#!/usr/bin/env bash
# Push code + data to the RunPod box. ~42 MB, a few seconds on a decent link.
#
#   POD_IP=1.2.3.4 POD_PORT=12345 ./scripts/upload_pod.sh
#   POD_IP=... POD_PORT=... ./scripts/upload_pod.sh --dry-run     # preview only
#
# Optional: POD_USER (default root), POD_DEST (default NPE in the remote home).
#
# What is NOT uploaded, and why:
#   .venv, __pycache__      pod has its own python
#   cache/simbank*          banks are REBUILT on the pod (run_phase5.sh stage
#                           `bank`); they are GB-scale and a CUDA bank is not
#                           bit-identical to a CPU one anyway
#   *.pt                    cache/events.pt is rebuilt from ODDobjects_feather.
#                           NOTE this also skips the parquet-in-disguise .pt
#                           files inside ODDobjects_feather/ -- only
#                           phase0_baselines.py reads those, and it is not part
#                           of the pod workflow
#   outputs/                results flow the other way
#   abcsmc_start_step_*     62 MB, and phase5_compare.py runs LOCALLY
set -euo pipefail
cd "$(dirname "$0")/../.."          # the Dissertation dir: source paths are NPE/...

: "${POD_IP:?set POD_IP (from the RunPod Connect panel)}"
: "${POD_PORT:?set POD_PORT (from the RunPod Connect panel)}"
POD_USER=${POD_USER:-root}
POD_DEST=${POD_DEST:-NPE}
DRY=""
[ "${1:-}" = "--dry-run" ] && DRY="--dry-run"

SSH="ssh -p $POD_PORT"
REMOTE="$POD_USER@$POD_IP"

echo "==> $REMOTE:$POD_DEST  (port $POD_PORT)${DRY:+  [DRY RUN]}"

# cache/ must exist before the second transfer: rsync will not create a missing
# destination directory for a single-file copy.
if [ -z "$DRY" ]; then
  $SSH "$REMOTE" "mkdir -p $POD_DEST/cache $POD_DEST/outputs"
fi

# 1. code + event data.  -rlptzv, NOT -a: chown fails on /workspace.
rsync -rlptzv $DRY --progress --no-o --no-g -e "$SSH" \
  --exclude '.venv' \
  --exclude 'cache/simbank*' \
  --exclude 'outputs' \
  --exclude '__pycache__' \
  --exclude '*.pt' \
  --exclude 'EventObjects 1' \
  --exclude 'abcsmc_start_step_*' \
  --exclude '.DS_Store' \
  NPE/npe_oddrin NPE/scripts NPE/requirements.txt NPE/ODDobjects_feather \
  "$REMOTE:$POD_DEST/"

# 2. the one cache file that is not rebuildable from the feathers
rsync -rlptzv $DRY --no-o --no-g -e "$SSH" \
  NPE/cache/magnitudes.csv "$REMOTE:$POD_DEST/cache/"

[ -n "$DRY" ] && { echo "dry run only"; exit 0; }

$SSH "$REMOTE" "chmod +x $POD_DEST/scripts/*.sh"

cat <<EOF

==> uploaded. On the pod:

  ssh -p $POD_PORT $REMOTE
  pip install numpy pandas pyarrow scipy matplotlib rdata tabulate
  cd $POD_DEST
  python -c "from npe_oddrin import renyi, ace, mmdpb, powerpost, twoscale; print('imports OK')"
  tmux new -s run             # wait for the prompt BEFORE pasting the next line

  PY=python ./scripts/run_phase6_rnpe.sh 2>&1 | tee outputs/run_phase6_rnpe.log # direct-count RNPE
  PY=python ./scripts/run_phase7.sh 2>&1 | tee outputs/run_phase7.log   # two-scale field
  PY=python ./scripts/run_phase5.sh 2>&1 | tee outputs/run_phase5.log   # phase 5 methods

Pip installs do not survive a Stop (container disk); /workspace does.
Pull results back with:  ./scripts/download_pod.sh
EOF
