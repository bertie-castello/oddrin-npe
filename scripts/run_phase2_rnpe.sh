#!/usr/bin/env bash
# Univariate RNPE, re-run at 245,760 simulations on a GPU pod.
#
#   tmux new -s rnpe            # WAIT for the prompt before pasting the next line
#   cd <project-root> && PY=python ./scripts/run_phase2_rnpe.sh
#   # Ctrl-b d to detach; `tmux attach -t rnpe` to come back
#
#   PY=python ./scripts/run_phase2_rnpe.sh bank            # one stage only
#   PY=python ./scripts/run_phase2_rnpe.sh control         # + the 61,440 control
#
# WHY this run exists. The published `rnpe (pCN)` row was produced with two
# defects (PHASE_LOG "BUG (2026-08-10)"):
#   1. 67 of its 226 summary dims were exact duplicates -- for an event whose
#      single polygon covers it, top-polygon == total identically -- so p(s)
#      was supported on a lower-dimensional subspace and the denoiser had no
#      well-defined target;
#   2. the summaries are log(count + 10) of INTEGER counts, so each dim had a
#      large atom at count 0 (median dim: 42% of its mass on one value) and the
#      marginal flow's objective was unbounded above; it stopped on the
#      patience counter rather than on the data.
# Both are fixed in scripts/phase2_rnpe.py (empirical de-duplication -> 159
# dims; dequantisation of bank and observation alike). The budget ladder then
# showed the density estimate is still improving at 4x the original bank
# (-127.6 -> -160.2 -> -205.7 at 30,720 / 61,440 / 245,760), so the row is
# re-run at 245,760 rather than at the original 61,440.
#
# Stages, in dependency order (each independently resumable -- the summary NPE
# and the marginal flow are cached, so an interrupted run picks up where it
# stopped, and a cached stage from a DIFFERENT budget or from before the fixes
# is refused rather than silently reused):
#   purge    delete cached stages that predate the fixes (tagged ones are kept)
#   bank     grow the base simulation bank to 245,760
#   rnpe     the run itself -> outputs/phase2_rnpe_*
#   control  the same thing at 61,440 as `rnpe61k`  [opt-in, not in the default]
#
# Rough cost on an RTX 4090: bank ~2 min (~2,500 sims/s), summary NPE ~30-60
# min, marginal flow ~30-45 min, pCN denoising ~10 min (CPU, gradient-free),
# predictive ~1 min. Call it 1.5-2 h. The bank is ~1.3 GB on disk.
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
BANK=${BANK:-245760}
export ODDRIN_SIM_DEVICE=${ODDRIN_SIM_DEVICE:-cuda}
export ODDRIN_TRAIN_DEVICE=${ODDRIN_TRAIN_DEVICE:-cuda}

STAGES=("$@")
if [ ${#STAGES[@]} -eq 0 ]; then
  STAGES=(purge bank rnpe)
fi
has() { for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
banner() { echo; echo "=============== $* ==============="; date; echo; }
run() { echo; echo "=== $* ==="; date; "$@"; echo "--- exit $?"; }

mkdir -p outputs

if has purge; then
  banner "discard cached stages that predate the fixes"
  # Only untagged (pre-fix) or wrong-budget checkpoints go. A checkpoint
  # written since the fixes is exactly what makes this script resumable, so it
  # is kept -- which is why this is not a blanket `rm`.
  $PY - "$BANK" <<'EOF'
import sys
from pathlib import Path

import torch

FIX, want = "dedup1", int(sys.argv[1])
for p in (Path("cache/npe_rnpe_summary.pt"), Path("cache/marginal_flow_rnpe.pt")):
    if not p.exists():
        print(f"absent  {p.name}")
        continue
    ck = torch.load(p, weights_only=True)
    meta = ck.get("meta", {}) if isinstance(ck, dict) else {}
    if meta.get("fix") == FIX and meta.get("n_sims") == want:
        print(f"keep    {p.name}: post-fix, {meta['n_sims']} sims -- resumable")
    else:
        why = ("pre-fix" if meta.get("fix") != FIX
               else f"fitted on {meta.get('n_sims')} sims, want {want}")
        p.unlink()
        print(f"removed {p.name}: {why}")
EOF
fi

if has bank; then
  banner "base simulation bank -> $BANK"
  run $PY scripts/device_check.py --device "$ODDRIN_SIM_DEVICE" --draws 2000
  run $PY scripts/build_bank.py --variant base --target "$BANK" \
      --device "$ODDRIN_SIM_DEVICE" --batch 1024
fi

if has rnpe; then
  banner "univariate RNPE at $BANK sims"
  run $PY -W ignore scripts/phase2_rnpe.py --max-sims "$BANK" --name rnpe \
      2>&1 | tee outputs/rnpe_245k.log
fi

if has control; then
  # Same corrected code at the ORIGINAL budget. Without it the change against
  # the published row confounds two things -- the fixes and the 4x bank -- and
  # PHASE_LOG's ladder says both matter. ~25 min; the bank is already there.
  banner "control: corrected RNPE at 61,440 sims (fix effect, budget held)"
  run $PY -W ignore scripts/phase2_rnpe.py --max-sims 61440 --name rnpe61k \
      2>&1 | tee outputs/rnpe_61k.log
fi

echo; echo "=== all done ==="; date
cat <<'EOF'

Read first, in the log: the marginal flow's "val -log p(s) by epoch" line. The
diagnostic is bounded-vs-unbounded, NOT the sign -- a converged flow plateaus,
a flow fitted to atoms keeps descending. A negative value is legitimate here
(a dequantised zero count spans log 11 - log 10 = 0.095, so its density is
~10.5 before standardisation).

Pull back, from the laptop:
  POD_IP=... POD_PORT=... ./scripts/download_pod.sh

Then promote deliberately and rebuild the table LOCALLY (phase5_compare needs
the 62 MB ABC-SMC archive, which never goes to the pod):
  cd NPE
  cp outputs_cuda/phase2_rnpe_*.parquet outputs/
  cp outputs_cuda/phase2_rnpe_*.png outputs/
  cp outputs_cuda/phase2_rnpe_metrics.txt outputs/
  cp cache_cuda/npe_rnpe_summary.pt cache_cuda/marginal_flow_rnpe.pt cache/
  .venv/bin/python -W ignore scripts/phase5_compare.py

The budget column reads itself from cache/npe_rnpe_summary.pt, so it says
245,760 only once that checkpoint is copied across -- promote the parquet and
the checkpoint together or the row will misreport its own cost.
EOF
