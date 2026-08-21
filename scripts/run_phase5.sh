#!/usr/bin/env bash
# Phase 5 -- the four new inference methods, end to end on a GPU pod.
#
#   ./scripts/run_phase5.sh              # everything (~3-4 h on an RTX 4090)
#   ./scripts/run_phase5.sh renyi ace    # only the named stages
#   PY=python ./scripts/run_phase5.sh    # pod python (default: .venv/bin/python)
#
# Stages, in dependency order:
#   bank      base + Student-t simulation banks and the ACE pair bank
#   renyi     Renyi-divergence NPE sweep            (Wang, Zhao & Bonilla)
#   ace       amortised cost estimation v2          (Gao, Deistler & Macke)
#   mmdpb     MMD posterior bootstrap               (Dellaporta et al.)  [needs ace]
#   power     amortised power posterior, routes B+A (Sun, Nicholls & Lee)
#   compare   pull every model and build the comparison table + figures
#
# Everything except `compare` runs on the pod. `compare` needs the 62 MB
# ABC-SMC archive, which is deliberately never synced, so run it locally.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
BANK=${BANK:-61440}
export ODDRIN_SIM_DEVICE=${ODDRIN_SIM_DEVICE:-cuda}
export ODDRIN_TRAIN_DEVICE=${ODDRIN_TRAIN_DEVICE:-cuda}

STAGES=("$@")
if [ ${#STAGES[@]} -eq 0 ]; then
  STAGES=(bank renyi ace mmdpb power)
fi
has() { for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
banner() { echo; echo "=============== $* ==============="; date; echo; }

mkdir -p outputs

if has bank; then
  banner "banks"
  $PY scripts/device_check.py --device "$ODDRIN_SIM_DEVICE" --draws 2000
  $PY scripts/build_bank.py --variant base --target "$BANK" \
      --device "$ODDRIN_SIM_DEVICE" --batch 1024
  $PY scripts/build_bank.py --variant t --target "$BANK" \
      --device "$ODDRIN_SIM_DEVICE" --batch 1024
fi

if has renyi; then
  banner "Renyi NPE sweep (base bank)"
  # alpha = 1 is ordinary NPE and is the control row -- keep it in the sweep.
  $PY -W ignore scripts/phase5_renyi.py \
      --alphas 0.5 0.8 1.0 1.25 1.5 2.0 --variant base \
      2>&1 | tee outputs/log_phase5_renyi_base.txt

  banner "Renyi NPE sweep (Student-t bank = the champion model)"
  $PY -W ignore scripts/phase5_renyi.py \
      --alphas 0.8 1.0 1.25 1.5 --variant t \
      2>&1 | tee outputs/log_phase5_renyi_t.txt
fi

if has ace; then
  banner "ACE v2 -- multi-bandwidth MMD, J=4 draws"
  $PY -W ignore scripts/phase5_ace.py --loss mmd --draws 4 --sim-batch 512 \
      2>&1 | tee outputs/log_phase5_ace_mmd.txt

  banner "ACE v2 ablation -- single bandwidth (isolates the kernel change)"
  $PY -W ignore scripts/phase5_ace.py --loss mmd --draws 4 --bw-scales 1.0 \
      --sim-batch 512 2>&1 | tee outputs/log_phase5_ace_bw1.txt

  banner "ACE v2 -- energy score (the ABC-SMC-equivalent discrepancy)"
  $PY -W ignore scripts/phase5_ace.py --loss energy --draws 4 --sim-batch 512 \
      2>&1 | tee outputs/log_phase5_ace_energy.txt
fi

if has mmdpb; then
  banner "MMD posterior bootstrap (alpha = 0, the paper's default)"
  $PY -W ignore scripts/phase5_mmdpb.py --cost ace_mmd_J4 --reps 4000 \
      2>&1 | tee outputs/log_phase5_mmdpb.txt

  banner "MMD posterior bootstrap with DP centering (alpha = 100)"
  $PY -W ignore scripts/phase5_mmdpb.py --cost ace_mmd_J4 --reps 4000 \
      --alpha-dp 100 --pseudo-pool 64 \
      2>&1 | tee outputs/log_phase5_mmdpb_dp.txt
fi

if has power; then
  banner "Power posterior -- SNIS degeneracy diagnostic first"
  # Cheap, and it decides whether the `global` weighting is worth training at
  # all. Run it before committing GPU hours to a degenerate objective.
  $PY -W ignore scripts/phase5_powerpost.py --ess-only \
      2>&1 | tee outputs/log_phase5_pp_ess.txt

  banner "Power posterior -- Route B, conditional weights (ours)"
  $PY -W ignore scripts/phase5_powerpost.py --route b --weights conditional \
      2>&1 | tee outputs/log_phase5_pp_cond.txt

  banner "Power posterior -- Route B, global weights (the paper's SNIS)"
  $PY -W ignore scripts/phase5_powerpost.py --route b --weights global \
      2>&1 | tee outputs/log_phase5_pp_global.txt

  banner "Power posterior -- Route A, score-based tempered synthesis"
  $PY -W ignore scripts/phase5_powerpost.py --route a \
      2>&1 | tee outputs/log_phase5_pp_routeA.txt
fi

if has compare; then
  banner "comparison across every model (run LOCALLY -- needs the ABC-SMC archive)"
  $PY -W ignore scripts/phase5_compare.py 2>&1 | tee outputs/log_phase5_compare.txt
fi

banner "done"
echo "Pull back:  cache/*.pt  outputs/   (NOT cache/simbank*)"
echo "Then run locally:  $PY scripts/phase5_compare.py"
