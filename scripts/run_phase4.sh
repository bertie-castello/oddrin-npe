#!/usr/bin/env bash
# Phase 4 GPU run: per-impact-pooling retrain, then the 245,760-sim banks and
# models for both the Gaussian and Student-t joint models.
#
#   PY=python ./scripts/run_phase4.sh          # on the pod
#
# Stages (each logs to outputs/, each resumable -- banks pick up where they
# left off, so re-running after an interruption is safe):
#   1. npe_multi_v2      retrain on the EXISTING 61,440 bank with the new
#                        per-impact pooling. No new simulations: this isolates
#                        the embedding change from the budget change.
#   2. simbank_multi     grow to 245,760, train npe_multi_245k
#   3. simbank_multi_t   build to 245,760, train npe_multi_t_245k
#
# Budget: 245,760 = 4 x the existing bank, matching the univariate budget
# ladder in REMOTE_GPU.md so the two are comparable. ~5-6 min per bank on a
# 4090 and ~3.4 GB each on disk (6.8 GB for both -- check `df -h /workspace`).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
DEV=${DEV:-cuda}
BATCH=${BATCH:-512}
N=${N:-245760}

run () { echo; echo "=== $* ==="; date; "$@"; }

# 1. embedding change only, existing bank -------------------------------------
run $PY -W ignore scripts/phase4_train.py --name npe_multi_v2 \
    2>&1 | tee outputs/train_multi_v2.log

# 2. Gaussian joint model at the larger budget --------------------------------
run $PY scripts/build_bank.py --variant multi --target "$N" \
    --device "$DEV" --batch "$BATCH"
run $PY -W ignore scripts/phase4_train.py --name npe_multi_245k \
    2>&1 | tee outputs/train_multi_245k.log

# 3. Student-t joint model (t-copula) at the same budget ----------------------
run $PY scripts/build_bank.py --variant multi_t --target "$N" \
    --device "$DEV" --batch "$BATCH"
run $PY -W ignore scripts/phase4_train.py --name npe_multi_t_245k \
    --variant multi_t 2>&1 | tee outputs/train_multi_t_245k.log

echo
echo "=== done ==="; date
echo "Pull outputs/phase4_* back and score locally (the ABC-SMC archive lives"
echo "there, not here):"
echo "    python scripts/phase4_eval.py --name npe_multi_v2"
echo "    python scripts/phase4_eval.py --name npe_multi_245k"
echo "    python scripts/phase4_eval.py --name npe_multi_t_245k"
