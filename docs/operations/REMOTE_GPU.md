# Remote GPU workflow + session status

Status as of 2026-08-07. Companion to `PHASE_LOG.md` (findings) and
`README.md` (layout). This file covers the GPU port and the RunPod workflow.

---

## 1. Measured speedup

Simulation profile (M3, batch 64, all 170 events): `torch.randn` 57%,
`torch.binomial` 13%, `fft2` 13% — 83% in three GPU-friendly primitives.

| | Apple M3 (CPU) | RTX 4090 (CUDA) |
|---|---|---|
| simulation | 25 sims/s | **2,466 sims/s (~99x)** |
| 61,440-sim bank | 41 min | **~25 s** |
| NPE training | 7 min @ 30k sims (MPS) | 6.6 min @ 61k sims (~2x/sample) |

Throughput flattens above `--batch 1024` (2424 -> 2466 at 4096); no reason to
go higher. Training gains little because the flow is small — the GPU runs at
56-71% SM there, versus saturation in the simulator.

**MPS cannot run the simulator**: torch implements neither `aten::binomial`
nor `aten::poisson` on Metal. Local runs are CPU-only for simulation; MPS is
still fine for training.

---

## 2. Code changes made for the port

All verified to leave CPU results **bit-identical** (a rebuilt `chunk_0000.pt`
matches the existing production bank exactly).

- `config.py` — `resolve_sim_device()` (default CPU, env `ODDRIN_SIM_DEVICE`)
  and `resolve_train_device()` (CUDA > MPS > CPU, env `ODDRIN_TRAIN_DEVICE`).
  MPS is rejected for simulation with an explanatory error.
- `grf.py` — `device=` on all samplers. Eigenvalues/Cholesky still computed
  once on CPU in float64, only the float32 result moves.
- `simulator.py` — per-event constants moved to the device once in `__init__`;
  `_simulate_event` reads them from `_prep`. **`simulate()` always returns CPU
  tensors** so the phase scripts' `.numpy()` calls keep working.
- `robust_sim.py` — `mags`/`mag_ev` moved to device; `RobitSimulator._link_cdf`
  now returns on the input's device (was a latent CUDA bug).
- `flows.py` — `ParamTransform._b` indexed a device tensor with a CPU boolean
  mask; MPS tolerates it, CUDA rejects it. Fixed.
- `simbank.py` — `batch` decoupled from `CHUNK` (512). Was `range(CHUNK//batch)`,
  which is 0 for `batch > 512` and crashed with an empty `torch.cat`. Also
  added `size_of(bank_dir)`.
- `scripts/build_bank.py` — **new**. CLI for any variant, `--device`, `--batch`.
- `scripts/device_check.py` — **new**. Validates a GPU against CPU by
  per-dimension two-sample KS at `THETA_REF`, plus a throughput benchmark.
- Shell wrappers — `#!/usr/bin/env bash`, `PY=${PY:-.venv/bin/python}`,
  `cd "$(dirname "$0")/.."` (were zsh + hardcoded Mac paths).
- `phase2_train.py` — added `--seed`; meta now records seed/epochs_run/best_val.

### The metric bug (important)

`phase2_train.py` carried its own stale `metrics_block` predating the
randomised-tie PIT in `_common.py` (files timestamped 09:12 vs 17:24 the same
day). It used `q = P(sim < y)` with no tie handling, so every zero-count
polygon registered as below the 5% quantile.

Effect: reported subnat cov90 of **0.088** for a model whose true coverage is
**0.931**. Demonstrated on synthetic data — a perfectly calibrated predictive
with 500/600 zero dims scores 0.167 naive vs 0.915 randomised.

Fixed by importing from `_common`. **Every other phase script was always
correct**, which is why only `npe_subnat` looked broken.

> Audit `PHASE_LOG.md` for any coverage number sourced from `phase2_train.py`
> output rather than `phase3_eval.py` — those carry the artifact.

---

## 3. Validation status

- CUDA vs CPU equivalence at `THETA_REF`, 400 draws each: KS rejection at
  alpha=1% was **0.000** (event totals) and **0.001** (polygons), against a
  CPU-vs-CPU null of 1.2% / 0.2%. Determinism `True` on both devices.
- A CUDA bank is statistically equivalent to a CPU bank but **not**
  bit-identical (different RNG stream). Keep banks device-homogeneous; do not
  mix CUDA and CPU chunks in one `bank_dir`.
- `npe_subnat` on the CUDA bank reproduces the reference table once the metric
  bug is corrected: cov90 0.903 / 0.860 / 0.920 / **0.931** vs reference 0.877
  (event) and 0.928 (region).

---

## 4. RunPod workflow

Pod: RTX 4090, 25.3 GB, "RunPod PyTorch" template, torch 2.8.0+cu128,
python 3.12. (Local is torch 2.13.0 / python 3.13 — versions differ.)

```bash
# 1. deploy pod, read IP/PORT from Connect panel
POD_IP=<ip>; POD_PORT=<port>

# 2. push code + data (~42 MB). NOTE: run from the Dissertation dir, NOT from
#    NPE/ -- the source paths below are `NPE/...`. From inside NPE/ rsync
#    fails with "(l)stat: No such file or directory" before it transfers.
cd /Users/bertcastello/Desktop/UNI/MSc/Dissertation
rsync -rlptzv --progress --no-o --no-g -e "ssh -p $POD_PORT" \
  --exclude '.venv' --exclude 'cache/simbank*' --exclude 'outputs' \
  --exclude '__pycache__' --exclude '*.pt' --exclude 'EventObjects 1' \
  --exclude 'abcsmc_start_step_*' --exclude '.DS_Store' \
  NPE/npe_oddrin NPE/scripts NPE/requirements.txt NPE/ODDobjects_feather \
  root@$POD_IP:/workspace/NPE/
rsync -rlptzv --no-o --no-g -e "ssh -p $POD_PORT" \
  NPE/cache/magnitudes.csv root@$POD_IP:/workspace/NPE/cache/

# 3. on the pod
pip install numpy pandas pyarrow scipy matplotlib rdata
cd /workspace/NPE
python scripts/device_check.py --device cuda --draws 2000     # validate
python scripts/build_bank.py --variant base --target 61440 --device cuda --batch 1024

# Phase 4 (multivariate, 19 params). Note the smaller batch: three correlated
# GRFs per event make runtime and the FFT working set ~3x the base variant.
python scripts/phase4_sim_validation.py --device cuda --draws 200   # validate
python scripts/build_bank.py --variant multi --target 61440 --device cuda --batch 512
python -W ignore scripts/phase4_train.py --name npe_multi 2>&1 | tee outputs/train_multi.log

# or the whole Phase 4 programme in one go (~2-2.5 h, 6.8 GB of banks):
# per-impact-pooling retrain on the existing bank, then 245,760-sim banks and
# models for both the Gaussian and Student-t joint models
PY=python ./scripts/run_phase4.sh

# 4. pull results back (~20 MB; do NOT download bank chunks)
rsync -rlptzv --progress --no-o --no-g -e "ssh -p $POD_PORT" \
  root@$POD_IP:'/workspace/NPE/cache/*.pt' NPE/cache_cuda/
rsync -rlptzv --progress --no-o --no-g -e "ssh -p $POD_PORT" \
  root@$POD_IP:/workspace/NPE/outputs/ NPE/outputs_cuda/
```

Gotchas:
- The step-2 rsync excludes `*.pt`, so `cache/events.pt` and
  `cache/multi_impacts.pt` are rebuilt on the pod from `ODDobjects_feather/`
  (which does carry the Phase 4 `impactsMV.json` / `nBuildings.feather` —
  they are `.json`/`.feather`, so the exclude does not catch them).
- The multivariate bank is ~0.86 GB for 61,440 sims (2.5x the univariate);
  leave it on the pod, as with every other bank.
- `/workspace` persists across Stop; **pip installs do not** (container disk).
  Reinstall after every restart.
- IP and port change on restart. `ssh-keygen -R "[$IP]:$PORT"` if the host key
  warning fires.
- `rsync -a` throws `chown ... Operation not permitted` on `/workspace` — use
  `-rlptzv --no-o --no-g`.
- Bank chunks are ~1.3 GB at 245,760 sims. Regenerate rather than transfer.
- Start tmux, **wait for the prompt**, then paste commands. Pasting
  `tmux new` together with commands sends them to the wrong shell.
- `phase3_eval.py` needs the 62 MB ABC-SMC archive, deliberately not synced.

---

## 5. Which models need new simulations

| Model | Bank |
|---|---|
| `npe_subnat` | base `simbank` |
| `npe_contam` | base bank, contamination post-hoc — **no new sims** |
| `rnpe` | base bank — **no new sims** |
| `t`, `skt`, `mag`, `magx`, `pool` | own bank each |
| `mrep` | reuses `simbank_t` — **no new sims** |

`phase2_structural.py` seeds banks with `13000 + hash(variant) % 1000`, which
is not reproducible across processes (random `PYTHONHASHSEED`). Prefer
`build_bank.py`, which uses fixed seeds (magx 13100, robit 13200, pool 13300).
The local July `simbank_magx`/`simbank_pool` came from the hash-seeded path.

---

## 6. Where things stand / next steps

**Done:** GPU port validated; base bank (61,440) built on CUDA; `npe_subnat`
trained and reproducing reference numbers; metric bug found and fixed;
`--seed` added.

**Open scientific question.** Coverage is healthy but large events remain
underpredicted: test `[y>100]` resid **+1.322** (total) and **+1.609**
(subnat) — about 5x — with ~85% of large events above the predictive median.
This is the original thesis problem, untouched. Per the Phase 1 diagnosis it
is contamination-driven misspecification, so more simulations should *not*
fix it.

**"Train longer" is answered: no.** `npe_subnat` stopped at epoch 189 of 300
on patience, with train -6.20 vs val -4.07 (a 2.1-nat gap). That is
overfitting, not underfitting. Early stopping restores the best checkpoint, so
the trailing epochs are harmless.

**Budget curve (planned).** Base bank to 245,760, then:

```bash
for n in 30720 61440 245760; do
  for s in 0 1 2; do
    python -W ignore scripts/phase2_train.py --target subnat --max-sims $n --seed $s \
      --name npe_b${n}_s${s} 2>&1 | tee outputs/train_b${n}_s${s}.log
  done
done
grep -H -A4 "subnat / test polygons" outputs/phase2_npe_b*_metrics.txt
```

~2 h. `load(max_sims)` takes nested prefixes, so the ladder is correlated —
state that in the write-up. Interpretation:
- CRPS improves, `resid>100` flat -> evidence the bias is misspecification,
  not budget. Defends the "2.4% of ABC-SMC" claim.
- Both improve -> budget was binding; headline number needs revisiting.
- Nothing moves -> 61k was already past the plateau.

**Variant budget sensitivity (planned).** Hypothesis: 13-14 parameter variants
may need more sims than the 12-param base. Two-stage design — screen all
variants at 61,440 and 245,760 at seed 0 (12 runs, ~2.5 h), then replicate at
3 seeds only where the gap looks real.

**Not done:** parallel-CPU worker support (chunk-stride for multi-process bank
building on a many-core box). Unnecessary now that CUDA gives ~99x.

---

## 7. Phase 5 on the pod (four new inference methods)

`scripts/run_phase5.sh` runs the lot. Stages are selectable and independent
except that `mmdpb` needs `ace` to have written its cost network first.

### Upload / download

Section 4's rsync lines are wrapped in two scripts so the gotchas (run from the
Dissertation dir, `-rlptzv` not `-a`, create `cache/` first) cannot be got
wrong:

```bash
export POD_IP=<ip> POD_PORT=<port>      # from the RunPod Connect panel
./scripts/upload_pod.sh --dry-run       # preview
./scripts/upload_pod.sh                 # ~42 MB, 425 files
# ... run on the pod ...
./scripts/download_pod.sh               # -> NPE/cache_cuda/, NPE/outputs_cuda/
```

The Phase 5 modules and scripts live inside `npe_oddrin/` and `scripts/`, so
they are covered by the existing sync -- no new paths to add. Banks are NOT
uploaded: `run_phase5.sh`'s `bank` stage rebuilds them on the GPU in about a
minute, and the ACE pair bank is built on demand by `phase5_ace.py`.

```bash
# on the pod, after the sync above
cd /workspace/NPE
PY=python ./scripts/run_phase5.sh                 # everything, ~3-4 h
PY=python ./scripts/run_phase5.sh renyi           # or one stage at a time
PY=python ./scripts/run_phase5.sh ace mmdpb
```

Stage costs on an RTX 4090 (61,440-sim banks):

| stage | what it does | new simulations | rough time |
|---|---|---|---|
| `bank` | base + Student-t banks | 2 x 61,440 | ~1 min |
| `renyi` | 10 NPE trainings (6 base + 4 Student-t alphas) | 0 | ~1.5 h |
| `ace` | 3 cost networks (mmd, mmd-bw1, energy) | 2 x 61,440 for J=4 | ~45 min |
| `mmdpb` | 2 x 4,000 bootstrap replicates | **0** | ~5 min |
| `power` | NRE + 3 beta-NPEs (2 x Route B, 1 x Route A) | **0** | ~1 h |

Two of the four methods need no new simulations at all — they reuse the
existing bank — which is the main reason this phase is cheap.

`compare` is deliberately NOT in the default stage list: it needs the 62 MB
ABC-SMC archive, which section 4 never syncs. Pull results back and run it
locally:

```bash
# from the Dissertation dir
rsync -rlptzv --progress --no-o --no-g -e "ssh -p $POD_PORT" \
  root@$POD_IP:'/workspace/NPE/cache/*.pt' NPE/cache_cuda/
rsync -rlptzv --progress --no-o --no-g -e "ssh -p $POD_PORT" \
  root@$POD_IP:/workspace/NPE/outputs/ NPE/outputs_cuda/

# then, locally
.venv/bin/python -W ignore scripts/phase5_compare.py
```

Gotchas specific to Phase 5:

- `--draws 4` in the ACE stage builds `cache/simbank_draws` (~0.6 GB at 61,440
  x 2 extra draws). Leave it on the pod like every other bank. Changing
  `--draws` later invalidates that cache and raises rather than silently
  mixing J values.
- The conditional power-posterior loss evaluates the flow on
  `batch x pool_size` points per step (default 128 x 128 = 16,384), so it is
  far heavier per context than ordinary NPE. `--contexts` caps how many
  contexts an epoch visits; lower it before lowering `--pool`, which is what
  controls the importance-sampling accuracy.
- Run `scripts/phase5_powerpost.py --ess-only` first (it is in the stage
  script). If the conditional ESS is also collapsing, no amount of training
  will fix the objective and the run should be re-planned rather than left
  going.
- **Reproducibility**: pass `seed=` to `sim.simulate(...)`; a bare
  `torch.manual_seed` is not enough because the GRF sampler buffers a spare
  field across calls. See the Phase 5 section of `PHASE_LOG.md`.

---

## 8. Phase 7 on the pod (two-scale local error field)

Tests whether `tau` rails because the GRF's range is pinned at 1 degree — far
longer than the 0.24 deg median polygon scale — so amplitude is the only knob
the field has for within-event heterogeneity. Adds one parameter:

```
xi_j = tau*sigma*( sqrt(w) Z_short,j + sqrt(1-w) Z_long,j ),   w ~ U(0,1)
```

unit-variance for every `w`, and `w = 0` is exactly the current model — so
`npe_subnat` and `npe_student` are the two exact null models.

```bash
# same upload as section 7 -- the new files live in npe_oddrin/ and scripts/
PY=python ./scripts/run_phase7.sh                # check + bank + train, ~1.5 h
PY=python ./scripts/run_phase7.sh check          # GRF validation only, ~1 min
PY=python ./scripts/run_phase7.sh sweep          # rho_short in {0.05, 0.40}
```

| stage | what it does | new simulations | rough time |
|---|---|---|---|
| `check` | two-scale GRF validation (variance / covariance / PSD) | 0 | ~1 min |
| `bank` | Gaussian + Student-t two-scale banks | 2 x 61,440 | ~1.5 min |
| `train` | `npe_twoscale` (13 par) + `npe_twoscale_t` (14 par) | 0 | ~1.5 h |
| `sweep` | two more banks + trainings at rho_short 0.05 / 0.40 | 2 x 61,440 | ~1.5 h |

Notes:

- A two-scale draw costs **1.5x** a single-scale one, not 2x: the short-range
  circulant embedding pads by `5*rho` and floors the torus at `10*rho`, both of
  which shrink with rho. Measured 367 vs 548 fields/s on the largest event
  (CPU). `--batch 1024` is still fine.
- **A bank is only valid for the `rho_short` it was simulated at.** A
  non-default `--rho-short` therefore gets its own directory
  (`simbank_twoscale_r0050`) and its own model name (`npe_twoscale_r0050`),
  and `phase5_compare.py` parses the range back out of the name rather than
  assuming the default. Bank seeds do *not* vary with rho_short, so the
  thetas are identical across the sweep and the comparison is controlled.
- The pod has neither the ABC-SMC archive nor the Phase 2 posteriors, so its
  figures carry no overlay curves. Pull the checkpoints back and re-run with
  `--skip-train` locally — that path skips the bank entirely (the checkpoint
  carries the embedding's standardisation buffers), so it runs on a laptop.
- **Read `outputs/phase7_<name>_control.png` before anything else.** It
  conditions on simulated data at known `w in {0.1, 0.5, 0.9}`. If the three
  posteriors do not separate, `w` is unidentified and the real-data value is
  meaningless — the same trap as the GBI family's sigma/tau marginals, which
  are numerically indistinguishable from their prior.
- `phase5_compare.py` now globs `phase{2,4,5,7}`. Phase 6 is still excluded on
  purpose: `npe_contamx` (16 params) and rnpe's `*_nonrobust` rows have no
  registry entry and would be scored through the wrong error model.

---

## 9. Phase 7b on the pod (GRF range profile)

Phase 7's answer was that the field's spatial scale **cannot be inferred within
a posterior** from mortality counts (slope of E[w|x] on true w: 0.150 ± 0.052
Gaussian, 0.003 ± 0.021 Student-t, against 1.0 for full recovery). This asks the
answerable version: **fix** rho, fit the ordinary model, and compare rungs on the
57 held-out events — a parameter can be unidentified *within* a posterior and
still discriminable *across* separately-fitted models out of sample.

```bash
PY=python ./scripts/run_phase7_rho.sh              # base ladder + summary, ~1.5 h
PY=python ./scripts/run_phase7_rho.sh base t       # both error models, ~3 h
PY=python ./scripts/run_phase7_rho.sh base seeds   # + the training-noise floor
RHOS="0.10 0.20 0.30" PY=python ./scripts/run_phase7_rho.sh base   # custom grid
```

Ladder: `rho_h in {0.05, 0.15, 0.40, 1.00}` degrees, against measured spatial
scales — grid cell 0.042° (4.6 km), median area-equivalent polygon 0.241°
(27 km), median bounding box 0.691° (77 km).

| stage | what it does | new simulations | rough time |
|---|---|---|---|
| `base` | 4 rungs, 12-param Gaussian | 3 × 61,440 | ~1.5 h |
| `t` | 4 rungs, 13-param Student-t | 3 × 61,440 | ~1.5 h |
| `seeds` | seeds 1,2 at every base rho | 0 (banks reused) | ~1.5 h |
| `magrho` | 3 rungs, magnitude-scaled range | 3 × 61,440 | ~1.2 h |
| `magrho_t` | same, Student-t errors | 3 × 61,440 | ~1.2 h |
| `summary` | profile table + 6-panel figure | 0 | seconds |

### The magnitude-scaled range (`magrho`)

The thesis applies ONE rho_h = 1 deg to a M4.5 and a M8.2 alike. Physically the
correlated-error field's scale is set by the rupture (~5 km at M5, ~250 km at
M7.8), so:

    rho_e = rho_0 * 10^(beta * (Mw_e - 6.187)),   beta = 0.5 by default

**No new parameters.** rho_e is a fixed function of the event, not of theta, so
each event keeps exactly one cached GRF sampler and `magrho` / `magrho_t` stay
nested with `npe_subnat` (12 par) and `npe_student` (13 par). beta is FIXED at a
rupture-scaling value rather than inferred, because Phase 7 established the
field's spatial scale is invisible to mortality counts; rho_0 is chosen the same
way the flat ladder chooses rho — by out-of-sample profile.

```bash
PY=python ./scripts/run_phase7_rho.sh magrho              # rho_0 in {0.15,0.40,1.00}
MAGRHOS="0.40" BETA=0.74 PY=python ./scripts/run_phase7_rho.sh magrho
PY=python ./scripts/run_phase7_rho.sh magrho magrho_t summary
```

- **Use `--batch 512`** (the stage default) — an M8+ event gets rho_e ~ 4 deg,
  whose circulant embedding is ~960x960 on the largest grid, 3.8 GB at 512.
  The stage script sets this; override with `MAGBATCH=`.
- Banks cost ~3x the base variant (measured 8.1 vs 25 sims/s on CPU) because a
  handful of large events carry big FFTs. Still ~1-2 min each on a 4090.
- Guard rails: rho_e is floored at 2 cells (0.083 deg, below which the grid
  cannot resolve the field) and capped at half the event's own grid extent
  (beyond which the field is a constant offset, degenerate with sigma). At
  rho_0 = 0.4, beta = 0.5 that binds for 6 of 170 events (3 capped, 3 floored)
  and gives realised rho_e of 0.083 / 0.362 / 4.058 deg (min/median/max).
- beta is part of the bank identity (`simbank_magrho_r0400b050`) and of the
  model name (`npe_magrho0400b050`), because two betas simulate different
  fields for every event and are not interchangeable.

Notes:

- **rho = 1.00 reuses the existing `simbank`/`simbank_t`** — no rebuild — and
  must reproduce `npe_subnat` (poly_crps 0.0594, poly_resid_big +1.616, tau
  1.758). It is the **control on the pipeline, not a result**; `--summarise`
  prints the check. A large gap invalidates every other rung.
- **Bank seeds do not vary with rho** (base 1000, t 7000, matching
  `build_bank.py`), so every rung draws the same thetas and the ladder is a
  paired comparison — only the field differs.
- Short ranges are **cheaper**, not dearer: the circulant embedding pads by
  `5*rho` and floors the torus at `10*rho`. Measured 47 sims/s at rho = 0.15
  against ~25 at rho = 1 on CPU.
- Run the `seeds` stage before believing any rho-to-rho gap. Each rung is one
  training, and training variability is the noise floor a difference has to
  beat.
- `phase5_compare.py` parses the rho back out of the model name
  (`npe_rho0150_t_s1`) so each rung is scored through a simulator at **its own**
  range; prefix matching alone would push every rung through rho = 1.

---

## 10. Univariate RNPE re-run on the pod (245,760 sims)

`scripts/run_phase2_rnpe.sh` — replaces the provisional `rnpe (pCN)` row of the
Phase 3 table. Two things changed since it was produced (PHASE_LOG "BUG
(2026-08-10)"): the summaries are de-duplicated (226 → 159 dims; 67 events
whose single polygon covers them had top-polygon ≡ total) and dequantised
(the raw integer counts put a median 42% of each dim's mass on one value, so
the marginal flow's objective was unbounded). Both verified on the local bank
before this run: 67 duplicates dropped, largest single-value mass 42.9% → 0.04%.

```bash
export POD_IP=<ip> POD_PORT=<port>
./scripts/upload_pod.sh                     # picks the new script up automatically

# on the pod
tmux new -s rnpe                            # WAIT for the prompt
cd /workspace/NPE && PY=python ./scripts/run_phase2_rnpe.sh
# Ctrl-b d to detach
```

Stages: `purge` (drop pre-fix caches), `bank` (base → 245,760), `rnpe`, and an
opt-in `control` that repeats the corrected code at 61,440 as `rnpe61k`.
~1.5–2 h total on a 4090; the bank itself is ~2 min and ~1.3 GB.

Notes:

- **The stale checkpoints must not be reused, and cannot be.** Cached stages
  now carry a `fix: dedup1` tag; `phase2_rnpe.py` refuses any checkpoint
  without it or from a different budget. This matters because the pre-fix
  `npe_rnpe_summary.pt` records `n_sims: 61440` — a legal budget — so bank size
  alone would not have caught it. The marginal flow would have failed on its
  own (226 → 159 dims), the summary NPE would not.
- A tagged checkpoint at the right budget IS reused: that is what makes an
  interrupted run resumable, and why `purge` is not a blanket `rm`.
- **Read the "val -log p(s) by epoch" line in the log before anything else.**
  The diagnostic is bounded-vs-unbounded, not the sign — a converged flow
  plateaus. Negative values are legitimate: a dequantised zero count spans
  log 11 − log 10 = 0.095, so its density is ~10.5 before standardisation.
- Expect the payoff as **more selective flagging**, not better CRPS. SBC showed
  parameter contraction improving markedly from 61k to 245k while poly CRPS did
  not move at all.
- The table's budget column now reads `cache/npe_rnpe_summary.pt` rather than a
  hard-coded 61,440, so **promote the checkpoint and the parquet together** or
  the row will misreport its own simulation cost.
- The run leaves a mild residual near-degeneracy the fix does not target: 46
  events keep both channels, and for one (EQ20170511CHN_60) the top polygon
  carries the whole total in 99.6% of simulations. Dequantisation breaks that
  ridge with independent U(0,1) noise on each channel, so the density stays
  bounded — it wastes a dimension rather than diverging. The Phase 6
  `degeneracy_mask` filter agrees: no surviving pair is a deterministic
  function of another on the raw scale.
