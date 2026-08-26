# Phase 16: mask-aware event-cross-fitted Cal-PIT

Phase 16 is isolated from all earlier model, ACE, and PNPE files. The complete
CUDA/LOO/gate/finalization sequence was executed once on 2026-08-15. The code
failed closed at each transition, persisted the joint predictive before test
access, and created a model-global exclusive unlock before the single held-out
evaluation. The train-only gate selected identity, so the final result tests
the mask-aware Student-t NPE rather than an accepted Cal-PIT adjustment.

## Production sequence

Run from `NPE/` on the CUDA pod:

```bash
ODDRIN_TRAIN_DEVICE=cuda ODDRIN_SIM_DEVICE=cuda .venv/bin/python \
  legacy/phase16_eventmask_train.py \
  --name phase16_eventmask_student_s0 --seed 0
```

This opens the existing 61,440-row `simbank_t` read-only, uses the frozen
49,152/12,288 split, trains with an exact 50% full / 50% one-event-masked
schedule, and gates separate full-context and masked-context simulation SBC.
It writes `cache/phase16_eventmask_student_s0.pt`,
`outputs/legacy/phase16_eventmask_student_s0_stage1.json`, and the frozen event folds.
Downstream is blocked unless both SBC regimes pass.

Then generate the 113 LOO forecasts:

```bash
ODDRIN_TRAIN_DEVICE=cuda ODDRIN_SIM_DEVICE=cuda .venv/bin/python \
  legacy/phase16_loo_forecast.py \
  --name phase16_eventmask_student_s0 --seed 16160 --draws 2000
```

On every invocation, including resume, each event's context is rebuilt without
that event's total or polygons. Its context hashes, event mask, design fold,
draw count, independent posterior/simulator/tie seeds, checkpoint hash,
stage-one-report hash, shapes, finiteness, and integer-count dtype are checked.
Only after the unlabeled forecast NPZ is atomically committed and hashed does
the active forecast session directly reference its held-out train label. The
legacy loader necessarily deserializes outcome-bearing objects first; the
guarantee is direct field reference/use within each LOO session, not absence of
the bytes from process memory. Test numeric fields are never referenced.

Finally run the train-only gate (GPU is not needed):

```bash
.venv/bin/python legacy/phase16_calpit_gate.py \
  --name phase16_eventmask_student_s0 \
  --forecast-seed 16160 --draws 2000 \
  --bootstrap-seed 260815 --bootstrap-replicates 10000
```

The candidate has separate global bounded beta-CDF P-P maps for totals and
polygons. Five design-only folds ensure every scored event uses maps fitted on
the other four folds. Polygon fitting and scoring are event-equal and exclude
only structurally empty polygons. PIT ties are randomized on recovered integer
counts with a recorded RNG independent of posterior and simulator streams.

The frozen marginal score is

`CRPS + twCRPS@100 + 0.25 * Brier(Y=0)`.

Each event has an equal-weight total block and within-event mean polygon block;
the paired bootstrap resamples whole events. Beta is selected only if the
one-sided 90% upper delta bound is below zero separately for total and polygon
blocks, total and event-equal polygon CRPS are pointwise non-worse, polygon
zero-Brier is strictly lower, and the mean total/polygon twCRPS is strictly
lower. Otherwise identity is frozen. The gate report records the selected
full-train maps and authorizes exactly one final test evaluation with no
retuning. The reviewed evaluator is `legacy/phase16_finalize.py`; it validates
all upstream/source/reference hashes, writes the full physical joint forecast,
then creates an exclusive unlock before deserializing any test numeric outcome.

## Executed local checks

```bash
.venv/bin/python tests/test_eventmask.py
.venv/bin/python tests/test_calpit.py
.venv/bin/python legacy/phase16_eventmask_train.py --cpu-smoke
.venv/bin/python legacy/phase16_loo_forecast.py --cpu-smoke
```

The final reviewed suites execute 9 mask/model assertions, 12
firewall/calibration/score assertions and 6 finalizer assertions, with all CPU
smokes passing. The frozen five-fold assignment
has counts `23,23,23,22,22` and SHA-256
`3b4b17522bcd133154d680817e54f5f68dc46c88a1c78710cb435f7512d85ee5`.

## Executed production result

Stage one improved frozen validation NLL from 7.60543 to 0.29260. Correct
full/LOO contexts beat deterministic mismatches by 45.39/45.36 NLL units.
Independent-stream simulation SBC passed in both regimes: aggregate
50/80/90/95% coverage was 0.489/0.794/0.888/0.934 for full context and
0.494/0.793/0.885/0.940 for LOO context. The checkpoint SHA-256 is
`1994775c315a8c517abee7a48ad657e8db43b11d4ebca95788f076852549fd42`.

All 113 train events then received genuine 2,000-draw LOO forecasts. The
cross-fitted beta maps were diagnostic total `(a,b)=(1.2303,1.0907)` and
polygon `(0.8257,0.9283)`, but the preregistered gate rejected them. Relative
to identity, the total block worsened by +0.00871 (one-sided 90% upper
+0.01825), total CRPS worsened +0.00862, and polygon zero-Brier worsened
+0.00251. Although the polygon block and polygon CRPS improved, every gate was
required; identity was therefore frozen without inspecting test outcomes.

The one-shot held-out comparison also found no supported predictive gain over
the jointly generated frozen Student-t reference. Mask-aware minus reference
differences (95% paired whole-event bootstrap intervals, 10,000 replicates)
were:

- total CRPS +0.00169 `[-0.02104,+0.02415]`;
- event-equal nonempty-polygon CRPS +0.00396 `[-0.01464,+0.02316]`;
- total twCRPS@100 +0.00296 `[-0.00561,+0.01121]`;
- polygon twCRPS@100 +0.00352 `[-0.00275,+0.01201]`;
- fixed compound score +0.00514 `[-0.01982,+0.03116]`.

For continuity with older dimension-weighted reporting, overall polygon CRPS
is 0.06071 versus 0.05610 for the reference (0.06805 versus 0.06288 after
excluding 70 structurally empty polygons). These derived point summaries are
not the event-equal preregistered selection metric. Central 90% coverage is
0.947 for both totals and event-equal polygons.

The historical outcome-selected eight-event residual decreases from 1.3921
to 1.1350, but this is explicitly descriptive. Selection on the same realised
outcome makes zero the wrong null; the proper tail scores above move in the
opposite direction and their paired intervals contain zero. Phase 16 is
therefore a calibrated, leakage-controlled negative result, not a CRPS or
large-event-bias fix. Final report SHA-256:
`b4ad05e00a42ad7fd9e9bc5c8eae0d83fd85505ca1b9a01b25a53ae07445ada2`.

## Statistical basis and limitations

- Simulation SBC follows [Talts et al.](https://arxiv.org/abs/1804.06788).
- The P-P reshaping follows the Cal-PIT construction of
  [Dey et al.](https://arxiv.org/abs/2205.14568). The two-parameter bounded beta
  CDF is a deliberately low-variance global specialization, not a claim of
  instance-wise calibration from only 113 events.
- Distributional recalibration is motivated by
  [Kuleshov, Fenner and Ermon](https://proceedings.mlr.press/v80/kuleshov18a.html).
  The identity-containing beta family is analogous to
  [Kull, Silva Filho and Flach](https://proceedings.mlr.press/v54/kull17a.html),
  though Phase 16 fits a beta PIT distribution rather than their binary
  classifier calibration likelihood.
- CRPS and Brier propriety follow
  [Gneiting and Raftery](https://doi.org/10.1198/016214506000001437), and proper
  threshold weighting follows
  [Gneiting and Ranjan](https://doi.org/10.1198/jbes.2010.08110).

The compound is proper because all fixed weights are nonnegative and maps are
trained outside each scoring fold. Standard CRPS gives strictness for each
scored marginal distribution, but this event-equal sum does not identify the
joint total/polygon copula. Cross-fitting protects the gate scores; it does not
turn 113 clustered events into evidence for fine conditional calibration.
