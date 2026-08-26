# RNPE denoiser — session log, 2026-08-14

Handover for a fresh session. Written after a long session that produced a lot
of machinery and **no answer to the actual question**. Read this before
touching `npe_oddrin/rnpe.py` or `legacy/phase6_rnpe.py`.

---

## 0. The objective, restated

Use RNPE (Ward et al. 2022) to **identify where the ODDRIN mortality model is
misspecified against the real data** — i.e. produce a per-summary-dimension
posterior probability that an observed summary is incompatible with anything the
simulator can produce, and use that to explain the subnational underprediction.

**This objective was not met in this session.** What was produced is sampler
infrastructure. No trustworthy `z_prob` map on real data exists yet.

---

## 1. Where things actually stand

| | status |
|---|---|
| The published `phase6_rnpe6` row | **INVALID** — its denoiser never converged |
| Replacement sampler (HMC + mode-jump) | implemented, validated on a tractable problem |
| That validation after the last round of edits | **UNCONFIRMED** — see §5 |
| Sampler validated at the real D = 361 with the trained flow | **NO** |
| A trustworthy `z_prob` map on the real observation | **NO** |
| Any misspecification finding | **NO** |

The last real-data numbers in `outputs_cuda/phase6_rnpe6_metrics.txt` come from
the invalid pCN run. **Do not cite them.** That includes the "most-flagged
summary dimensions" table.

---

## 2. What was wrong at the start (the finding that began this)

The phase 6 run's own chain-agreement block showed the pCN denoiser had not
converged, at 3 chains × 50,000 iterations over D = 361 dims:

- top-45 flagged-set Jaccard **0.27 / 0.29 / 0.25** between chain pairs, against
  a chance level of `45/(2·361−45)` = **0.066**;
- **pooled `P>0.5` = 31 while per-chain counts were 40 / 39 / 43** — pooling
  *destroyed* flags, which only happens when chains are in different modes;
- per-chain `z_prob` near-binary (~40 dims at ≈1.0), i.e. each chain was
  *confident* and they disagreed;
- reported `stability` 0.25, indistinguishable from chain-to-chain noise.

Cause, and it is structural rather than a budget shortfall: pCN perturbs all D
coordinates at once and must not break the ~330 dims sitting inside a spike of
sd 0.05, forcing `beta <~ 0.05·sqrt(2/330) ≈ 0.004`. Observed adapted value
**0.007**. Autocorrelation ~1/beta² ~ 2e4, so 50,000 iterations bought an **ESS
of order 1**. pCN is dimension-robust with respect to the *prior*, not to a
likelihood sharp in nearly every direction. Running it longer would not help.

---

## 3. What was attempted, in order, and what failed

Each numbered item is a thing that had to be undone or corrected. Several were
my own errors, and are marked.

**3.1 — Marginalise `z` analytically.** Correct and kept. Validated exact
against brute-force enumeration over all 2^D indicators (agreement 5e-9).

*My error:* I asserted this made the target "smooth and unimodal in each
coordinate". **Wrong.** It removes the discrete state but each dimension keeps a
mode at `s_d = y_d` and another under the prior, separated by a spike-width
barrier. Cost: one full wrong-headed iteration.

**3.2 — HMC in the flow's base space, identity mass matrix.**
*My error:* I argued the prior's identity Hessian made an identity mass matrix
"already close to right". **Wrong** — the spike (sd 0.05) is ~20× tighter than
prior-dominated dims (sd 1). Result: **13 divergences, ESS 38.**

**3.3 — Add windowed diagonal mass adaptation.** Fixed the divergences. But
then **R-hat 2.84, ESS 3** — because of 3.1: the multimodality was still there.

**3.4 — Add mode-jump Metropolis moves in summary space.** This is what actually
made it mix. R-hat 2.84 → 1.03, ESS 3 → 573.

**3.5 — Validation script built on a false premise.**
*My error:* I assumed an untrained `MarginalFlow` was exactly the identity map.
The first check script failed its own first three assertions. It was rewritten around
the *true* property (the untrained flow is coordinate-wise **separable**, so
`s_d = psi_d(u_d)` and the posterior factorises into 1-D quadrature).

**3.6 — Auto-scaling the mode-jump block size with D.**
*My error:* I made `flip_block` grow with D to hold the flow-evaluation count
fixed. Exactly the wrong direction — a block is accepted only if every
coordinate in it is jointly acceptable. Measured: block 2 vs 4 at equal
coordinate-attempts gave acceptance **0.35 vs 0.15** and ESS_min **573 vs 301**.
Reverted to a fixed block of 2.

**3.7 — R-hat 1.0123 against a 1.01 gate.** I hypothesised this was multiplicity
from taking a max over 80 dims. **Tested it — the hypothesis was wrong**: null
max R-hat over 80 iid dims at the same geometry is 1.0005. It was real residual
non-mixing. Fixed by `n_flip` 12 → 24 (R-hat 1.0058, ESS_min 3030). The null
measurement is now an assertion in the check.

**3.8 — The whole thing ran on CPU, including on the pod.**
*My error:* `run_hmc(device=None)` inherited the flow's device, and
`train_marginal_flow` ends with `flow.cpu()`, so a cached flow loads on CPU and
the denoiser silently ran there with the GPU idle. Now resolves via
`resolve_train_device()`.

**3.9 — GPU path was full of host syncs.** All mine, all introduced in 3.4:
`int(take.sum())` per flip sweep (24 syncs/iteration), `if k_acc:` reading a
device tensor per iteration, every RNG draw made on CPU then copied, and
`torch.randperm` (a sort on CUDA) called 24× per iteration. Fixed, but this is
why the first pod run was "remarkably slow" even after 3.8.

**3.10 — Defaults shaped wrong for a GPU.** `chains=16, draws=2000` is long and
narrow; wall time is set by *iterations*, and chains are nearly free. Changed to
`chains=128, draws=600, warmup=800`. **Untested at that width on CUDA.**

**3.11 — Process failure (called out by the user, now in memory).** Hours of
hyperparameter tuning sweeps were run on laptop CPU for a job that runs far
faster on the pod. If a test costs more than the run it protects, it has no
value. Cheap exactness/shape checks locally; everything else on the GPU.

---

## 4. Pre-existing bugs found in the codebase

Independent of the sampler work.

**4.1 — `_determined_by` was unsound. FIXED in §10.** The degeneracy filter
quantises two channels and asks whether the number of distinct `(a,b)` pairs
equals the number of distinct `a` values. **When `a` has no repeated values that
identity holds automatically**, so a near-continuous conditioning channel
"determines" everything. Demonstrated with two independent arrays → verdict
`True`.

Consequence in the current run: `dropped 22: determined by mmi_w` plus 1 each by
`log_top` and `logpop_w` — **~24 dimensions likely discarded for no reason**,
and they sit on the multi-polygon events, the only ones carrying subnational
signal. The 136 `determined by log_total` drops are genuine (`log_total`
repeats heavily, and for single-polygon events the dependence is exact).

Sketch of the fix — only recurring values of `a` carry evidence, and return
`False` when support is too thin to conclude anything, so the filter fails
towards *keeping* a dimension:

```python
def _determined_by(a, b, tol=1e-6, min_support=100):
    # group by quantised a; only groups with >= 2 members are evidence;
    # b determined iff b is constant within every such group
    # and enough samples lie in those groups
```

**Warning:** fixing this changes `D`, which invalidates both
`cache/npe_rnpe6_summary.pt` and `cache/marginal_flow_rnpe6.pt` — a full
retrain, not just a re-denoise.

**4.2 — Checkpoints were keyed off `--name`.** The pCN control would have
retrained both networks (~1 h) despite only the denoiser differing. Fixed with
`--cache-name`.

**4.3 — `MarginalFlow.sample_s` / `push` built CPU tensors unconditionally**,
which would throw on CUDA. Fixed.

---

## 5. What is validated, and the caveat that matters

`legacy/phase6_hmc_check.py` reported **ALL CHECKS PASSED**:

- `log_lik_marginal` == brute-force enumeration over 2^D indicators (5e-9)
- `z_prob_given_s` == exact conditional (5e-9)
- `to_base_s` inverts `push` (1.9e-6)
- tiny-rho mixture vs quadrature: mean 0.011, sd 0.010, 0 divergences
- mixture target vs quadrature: mean **0.033**, sd 0.037, P(z=1) **0.011**
- **12/12 flagged dims agree with the exact answer**; 11/12 planted recovered
- R-hat 1.0058, ESS_min 3030 of 24,000, 0 divergences
- diagnostics fire correctly: null R-hat 1.0004, stuck chains 35.56, sticky ESS 46

**CAVEAT — this passing run predates the §3.8–3.10 edits.** Device resolution,
device-resident RNG, and the `randperm` restructure all changed the random
stream and the execution path afterwards. A re-run was launched on MPS and
killed part-way, so **`outputs/log_phase6_hmc_check.txt` on disk is a PARTIAL
run that stops after section 3** — it shows only `[ok]` lines and no verdict.
Do not read it as a pass. First job in a fresh session:

```bash
cd NPE && ODDRIN_TRAIN_DEVICE=mps .venv/bin/python -W ignore \
    legacy/phase6_hmc_check.py 2>&1 | tail -30
```

Must end `ALL CHECKS PASSED`. If not, nothing downstream is worth running. Note
this is ~15 min and is the one long local job that earns its keep, because it
gates everything — but run it on MPS, not CPU.

---

## 6. The strategic problem, which no amount of sampler work fixes

From this session's run log:

```
summaries: 113 events x 7 channels = 791 dims -> 361 kept (430 dropped)
    channel log_total   kept 113 / 113
    channel log_top     kept  46 / 113
```

**67 of 113 train events have a single polygon covering the whole event.** For
those, six of seven channels are degenerate by construction (top polygon ≡
total; no second polygon; participation ratio ≡ 1; weighted means over one item
are constants). 402 of the 430 drops — **94%** — are this one fact.

The consequence is the thing to weigh before investing more: **for 59% of
training events the denoiser sees a single number**, so the only misspecification
it can possibly detect there is "the total is implausible". The rich-summary
design buys nothing on those events. This is a property of the data — one
polygon means one observation — not something better inference recovers.

So: RNPE can only speak to subnational misspecification on the **46
multi-polygon events**. If the goal is diagnosing the subnational
underprediction, that is the real sample size, and it is worth deciding whether
it is enough before rebuilding anything.

Also unchanged and worth keeping in view — the underprediction the project
exists to fix is still there in the (invalid-denoiser but
predictive-side-independent) metrics: subnat test `frac obs > predictive median`
0.080, `poly_resid_big` **+1.794**, `ev_resid_big` +1.491.

---

## 7. A cheaper path to the same objective

`phase6_rnpe6_zprob.csv` already carries `bank_q_lo` — a **per-dimension
quantile of the observation within the simulated bank**. It is an independent,
sampler-free, MCMC-free misspecification diagnostic, and it is what the RNPE
flags were being cross-read against anyway. Phase 1 (`legacy/phase1_ood.py`)
does the same thing.

If the objective is "identify where the model is misspecified", that route needs
no denoiser, no flow over summaries, no convergence argument — and it cannot
fail the way this session failed. RNPE's extra value over it is that it accounts
for *joint* structure rather than treating dims marginally. Whether that
increment justifies the machinery is a genuine open question, and given how this
session went it deserves an explicit decision rather than momentum.

---

## 8. Files changed this session

| file | change |
|---|---|
| `npe_oddrin/rnpe.py` | `log_lik_marginal`, `z_prob_given_s`, `run_hmc`, `_mode_flip`, `_flip_logq`, `split_rhat`, `ess`, `to_base_s`, `push_grad`; device + RNG fixes |
| `npe_oddrin/flows.py` | `NSF.to_base` (exact inverse of `push_base`) |
| `legacy/phase6_rnpe.py` | `--sampler`, `--draws/--warmup/--leapfrog/--n-flip`, `--cache-name`, `--hmc-device`; R-hat/ESS reporting + VERDICT line |
| `legacy/phase2_rnpe.py` | same sampler switch and diagnostics |
| `legacy/phase6_hmc_check.py` | **new** — validation against exact quadrature |
| `legacy/run_phase6_rnpe.sh` | **new** — pod runner, `check → bank → rnpe6`, check gates the rest |
| `PHASE_LOG.md` | "BUG (2026-08-14)" entry |
| `README.md` | script listing |

Direct-count defaults remain `chains=128, draws=600, warmup=800, n_flip=24,
flip_block=2, rho0=0.1, spike_sd=0.05`. These settings are retained only as the
documented pilot configuration: §11–12 show that the 612-dimensional joint
target does not currently have a validated sampler configuration.

---

## 9. Suggested order for a fresh session

1. **Re-run `phase6_hmc_check.py` on MPS.** Nothing is trustworthy until it
   passes post-edit (§5).
2. **Decide the strategic question in §6 and §7 before writing code.** Is RNPE
   the right vehicle given 67/113 events reduce to one dimension? A short
   comparison of `bank_q_lo` against the (validated) RNPE flags on the 46
   multi-polygon events would answer it empirically and cheaply.
3. ~~If continuing: fix `_determined_by` (§4.1).~~ Done, then superseded for
   the primary run by the direct-count target in §10.
4. Then a single pod run, reading the **VERDICT line first**. R-hat high →
   raise `--n-flip`; ESS short → retain more `--draws`. More chains are not
   the first remedy for either failure.
5. Do not tune hyperparameters locally on CPU (§3.11).

---

## 10. Addendum — direct-count restart (implemented after this handover)

The rich-summary target had a deeper problem than `_determined_by`. For an
event with `P` non-empty polygons, its seven derived channels are continuous
functions of only `P` polygon dequantisation variables plus one independently
dequantised event total. In particular, most two-polygon events retained six or
seven channels from only three continuous inputs. The joint summary law is
therefore still supported on a lower-dimensional manifold even though every
individual channel is continuous. The atom check could not detect this.

The replacement is `legacy/phase6_rnpe_direct.py`:

- RNPE coordinates are the 113 train-event totals plus all 499 non-empty train
  polygons (612 direct observations in the local data cache).
- Every integer count is independently dequantised. There are no derived
  coordinates and no degeneracy filter in the fitted target.
- `q(theta | x)` uses the polygon-aware NPE (`use_poly=True`) on those same
  dequantised inputs, rather than compressing the subnational data into event
  summaries before inference.
- Checkpoints carry a pipeline tag, bank size, dequantisation seed, dimension,
  and hash of the coordinate order. Historical RNPE caches are refused.
- The run gates R-hat/ESS on both clean coordinates and the Rao-Blackwellised
  slab-responsibility traces. If a gate fails, it writes diagnostics and exits
  without a flag map or posterior.
- Reporting now follows the RNPE decision rule: evidence for misspecification
  is `P(z_j=1 | y) > rho0`, not merely `P > 0.5`. The CSV retains the latter as
  a stronger threshold and includes the implied log Bayes factor, exact
  discrete bank-quantile interval, and observed-minus-denoised count.

`_determined_by` was also fixed for historical rich-summary experiments: only
recurring conditioning values provide evidence of a function, with exact
duplicates handled separately. Independent continuous arrays now correctly
return `False`.

Run only on the CUDA pod:

```bash
cd "${ODDRIN_PROJECT_ROOT:?set ODDRIN_PROJECT_ROOT to the NPE checkout}"
PY=python ./legacy/run_phase6_rnpe.sh
```

This writes `phase6_rnpe_direct_*`; it deliberately does not overwrite or
promote the invalid `phase6_rnpe6_*` family.

---

## 11. Direct-count pilot result and sampler retry (2026-08-14)

The first full direct-count fit itself completed normally:

```
marginal flow trained in 41.0 min; best validation -log p -962.815 after 137 epochs
```

The flow early-stopped rather than exhausting 150 epochs. Its negative joint
NLL is not itself an error: it is a continuous density over 612 strongly
dependent coordinates, and the first printed value followed a complete epoch.

The denoising sampler did **not** converge at `128 chains x 600 draws,
n_flip=24`:

```
clean x: R-hat max 1.9841, ESS min/median 98/470
slab P : R-hat max 2.3959, ESS min 80 over 102/612 active dims
log p  : R-hat 1.1849, ESS 451
HMC/mode-jump accept 0.896/0.078; divergences 0
```

This is a spike/slab mode-switching failure, not a neural-flow failure. With
24 anchors per iteration in 612 dimensions, each coordinate received only
`600 * 24 / 612 = 23.5` retained-phase anchor proposals on average. At 7.8%
proposal acceptance that is fewer than two accepted proposals per coordinate,
and acceptance also includes proposals that do not genuinely change mode.
Adding still more than 128 chains would not repair this within-chain mixing.

The following retry was proposed to increase both mode coverage and trace
length; it has now been run and failed more severely (§12):

```bash
cd "${ODDRIN_PROJECT_ROOT:?set ODDRIN_PROJECT_ROOT to the NPE checkout}"
PY=python NFLIP=96 DRAWS=1200 ./legacy/run_phase6_rnpe.sh rnpe
```

That supplied eight times the retained-phase anchor opportunities per
coordinate. It did not solve the joint-target geometry and must not be repeated
as though it were a validated configuration.

`phase6_rnpe_direct.py` now stores the ten worst clean-coordinate and
slab-responsibility diagnostics, including event/polygon labels, in the JSON
and prints the worst three. This is diagnostic-only and does not change the
target or convergence gate. `train_marginal_flow` also validates in bounded
batches and prints one-based epoch timing for future fits; the completed cached
flow need not be retrained for that change.

---

## 12. The larger flip retry failed: stop scaling this sampler

The `NFLIP=96, DRAWS=1200` cached retry returned:

```
clean x: R-hat max 48.2375, ESS min/median 64/439
slab P : R-hat max 97.3225, ESS min 64 over 189/612 active dims
log p  : R-hat 13.1082, ESS 64
HMC/mode-jump accept 0.885/0.082; divergences 915
```

This is worse than the `24 x 600` pilot, not a near miss. The exact ESS value
64 is the effective lower limit for 128 chains whose traces remain almost
perfectly correlated within-chain; the 915 sampling divergences make the output
invalid independently of R-hat. The stable flip acceptance (0.078 -> 0.082)
shows that extra nominally accepted pair proposals did not create global mode
mixing.

The initial structural hypothesis was that the joint flow, near-duplicate
counts, diagonal HMC metric, and mode jumps interacted badly. Section 13 now
tests and separates those mechanisms; use its measured explanation rather than
treating this paragraph as sufficient evidence.

**Do not try `NFLIP=192`, more draws, more chains, or a weaker convergence
gate.** The full 612-dimensional joint RNPE currently has no validated sampler.
The flow and parameter-NPE caches are intact, but their existence does not make
the denoising posterior usable.

The next step requires a modelling decision, not another tuning run:

1. use event-block RNPE as an explicitly factorised misspecification diagnostic
   (low-dimensional total + polygons per event, retaining interpretable flags
   but giving up cross-event joint dependence); or
2. stop using spike/slab RNPE here and report the already available discrete
   bank-quantile/posterior-predictive residual diagnostics, which directly
   answer where and how the simulator is biased without an unvalidated MCMC
   layer.

Do not implement option 1 silently: factorising by event is a substantive
statistical approximation and needs to be stated in the dissertation.

---

## 13. Mechanism diagnosis on the pod (supersedes the guess in §12)

The earlier advice to try `NFLIP=96, DRAWS=1200` before isolating the failure
mechanism was unjustified. The following tests were run on the RTX 4090 against
the exact production checkpoint and bank. The read-only diagnostic is
`legacy/phase6_rnpe_diagnose.py`; results are in
`outputs_cuda/phase6_rnpe_{mechanism,geometry_heldout,probe96,probe96_c128}.json`.

### 13.1 The diagonal HMC metric fails on an analytic correlated target

The production HMC kernel was run on an 80-dimensional *linear Gaussian* flow
with an effectively pure Gaussian spike. This target is smooth, unimodal, has
an analytic posterior, and contains no learned spline or mode-jump kernel. Only
the correlation in 2x2 blocks changed:

| correlation | max R-hat | min ESS | max posterior-mean error | divergences |
|---:|---:|---:|---:|---:|
| 0 | 1.0020 | 7145 | 0.0018 | 0 |
| 0.95 | 1.0009 | 9716 | 0.0013 | 0 |
| 0.999 | **20.09** | **8** | **0.619** | 0 |

Therefore the non-mixing is not an RNPE algebra error, a spline bug, or
multimodality in this control. The current per-chain **diagonal** mass
adaptation cannot represent the rotated narrow directions created by
near-perfect correlations.

The production bank has exactly that geometry:

- 66 polygon columns equal their event-total column in every raw simulation;
- 132 polygon/total correlations exceed 0.95;
- 97 exceed 0.99;
- **79 exceed 0.999**.

Independently dequantising two copies makes their continuous density formally
full-dimensional, but it does not turn them into independent observations or
remove the near-singular direction. It also lets two RNPE indicators disagree
about what is often the same reported count, so this is a modelling issue as
well as a numerical one.

### 13.2 The original HMC validation did not test this case

`phase6_hmc_check.py` uses an untrained separable flow so exact one-dimensional
quadrature is possible. Its Jacobian is diagonal. The learned direct flow is
not: at the observation, 35 selected Jacobian rows had condition number 640,
up to 99.9% of a row's gradient energy outside its same-index base coordinate,
row cosines up to 0.9985, and several single-polygon total/polygon Jacobian
cosines around 0.99. `ALL CHECKS PASSED` was valid for the separable test but
did not validate the production geometry.

### 13.3 Raw flip acceptance was not mode-switching acceptance

In the exact 128-chain trajectory with `n_flip=96`, the first 100 retained
iterations accepted 112,209 pair proposals. Only 2,858 net
`P(z=1|s,y)>0.5` classifications changed after a sweep: **2.55% as many as the
nominal accepted proposals**. Only 18.8% of chain-iterations changed any such
classification. Most accepted proposals are within-mode refreshes, so scaling
`n_flip` from the printed 8% acceptance rate had no evidential basis.

A separate 16-chain probe had zero divergences but max R-hat 4.04 and min ESS
9 after 100 draws. Thus mode non-mixing exists independently of the rare
divergent-chain failure.

### 13.4 The divergences are rare pathological chains hidden by the mean

The 128-chain/100-draw diagnostic exactly reproduced every warmup checkpoint
from the failed run. All 63 divergences came from only two chains:

| chain | divergences | final step | HMC accept | mean log p | mass min/max |
|---:|---:|---:|---:|---:|---:|
| 82 | 21 | 6.14e-6 | 0.369 | -1402 | 3.62e-5 / 3.07 |
| 115 | 42 | 6.14e-6 | 0.0003 | -1071 | 3.62e-5 / 17.34 |

Healthy chains had mean log p roughly 715--775 and steps around 0.01--0.02.
`6.14e-6 = exp(-12)` is the code's hard lower step clamp. `3.62e-5` is the
regularisation floor for a coordinate with essentially zero variance in the
final mass window. The worst chain therefore adapted a diagonal variance range
of almost 480,000x from a non-stationary, mode-changing trace and still had
catastrophic energy errors at the minimum permitted step. Mean acceptance
0.885 concealed this completely.

The trained splines exacerbate those rare states: at the observation, later
layers contain bin slopes from 3.8e-4 to 199 and knot derivatives up to 119.
The spline implementation imposes no minimum bin width/height and does not
force endpoint derivatives to one before switching to identity tails. These
are numerical-stability defects to fix, although the analytic 0.999 control
proves that fixing splines alone cannot cure the diagonal-metric non-mixing.

### 13.5 The learned marginal flow itself fails a held-out calibration check

For 512 rows from the exact seed-17 validation split, a calibrated flow should
map data to approximately iid `N(0,I)` base coordinates. Instead:

- max absolute base value: 19.0;
- absolute coordinate means: up to 0.89;
- coordinate SD range: 0.75--1.80;
- residual absolute correlation among the first 128 base dims: up to 0.38.

The negative validation NLL therefore did not establish that `q(x)` was an
adequate prior-predictive density. Even a perfect sampler would currently be
sampling a materially mis-fitted learned approximation.

### 13.6 Reasoned conclusion and order of repair

The spike/slab likelihood and MH correction passed their exact algebra checks;
no detailed-balance error was found. The demonstrated failure is the
combination of:

1. a representation that duplicates or nearly duplicates many observations;
2. an under-calibrated 612-dimensional coupling flow with extreme spline
   geometry;
3. diagonal per-chain mass adaptation on a posterior with dense, rotated
   narrow directions; and
4. pair proposals whose printed acceptance mostly measures within-mode refresh,
   not actual spike/slab switching.

This explains why RNPE can work elsewhere: typical uses have low-dimensional,
non-redundant summaries and a sampler validation representative of the fitted
flow. The direct-count run violated all three conditions; it is not evidence
that the RNPE construction itself cannot work.

Do not tune the current run further. Repair in this order:

1. define a non-duplicating observation basis or a grouped reporting-error
   model for total/polygon copies (a scientific modelling choice);
2. stabilise/retrain the marginal flow and require held-out base calibration,
   not NLL alone;
3. replace the diagonal empirical metric with a shared dense or structured
   metric and add the correlation-0.999 analytic control to the mandatory
   sampler check; and
4. redesign/measure mode proposals using genuine responsibility switches,
   probably in coherent event blocks or through tempering.

Only after steps 1--3 pass controlled checks is another full RNPE run
justified.

---

## 14. Correction to §13.1 and validated v2 repair (2026-08-14)

### 14.1 The earlier "pure-spike" geometry control was not pure

Section 13.1 set `rho0=1e-9` and described the target as Gaussian. That is
wrong in the tails. With spike SD 0.05, a residual near 0.5 is roughly ten
spike standard deviations; the Gaussian density there is so small that even a
`1e-9`-weighted Cauchy dominates. The correlation-0.999 target therefore still
contained separated spike/slab basins. It was not a valid test of HMC geometry
alone, and the claim that it proved diagonal-metric failure is withdrawn.

The corrected control removes the Cauchy term algebraically, making the target
one known multivariate Gaussian everywhere. At correlation 0.999 the existing
diagonal metric gives max R-hat 1.0021, min ESS 6671, posterior-mean max error
0.0010, and zero divergences. The pooled dense implementation also passes
(R-hat 1.0028, ESS 6617, error 0.0011, zero divergences). Thus ordinary rotated
Gaussian geometry is not the fundamental production failure. The two
pathological per-chain mass estimates in §13.4 remain real, but they are a
secondary adaptation failure produced by non-stationary multimodal chains.

### 14.2 Mode switching now has an exact correlated reference

The replacement mode kernel is conditional importance resampling (i-SIR).
For each selected block it includes the current state and seven iid candidates
from the spike/slab proposal, weights all eight by the exact full-target
`pi/q`, and samples an index. This is an invariant Markov kernel, not a relaxed
acceptance rule. It gives the learned joint prior several chances to find a
slab value compatible with all untouched coordinates.

The acceptance test uses a 20-D linear flow made of correlation-0.999 pairs.
Because the target factorises into 2-D blocks, posterior means and indicator
probabilities are available by dense quadrature even though each block is
multimodal. With eight candidates the production HMC+i-SIR code gives:

- max R-hat 1.0028 and min ESS 4296;
- zero divergences;
- posterior-mean max error 0.0056;
- indicator-probability max error 0.0064.

This is now the representative mandatory mode-switching control. The sampler
also reports the rate of actual `P(z=1|s,y)>0.5` changes separately from the
rate at which a non-current candidate was selected.

### 14.3 Direct-count v2 target

The v2 basis drops an event total only when it is exactly the same raw
simulation column as that event's sole retained polygon. All 68 corresponding
real observations have equal total and polygon counts; 66 are structurally
identical in the simulator and are dropped, while the two whose simulator
totals can differ are retained. The basis is therefore 47 event totals plus
499 polygons = 546 coordinates. This removes duplicated evidence without
silently discarding an observed total/polygon discrepancy.

The v2 spline reserves positive bin widths/heights, fixes endpoint derivatives
to one at identity tails, and smoothly bounds all spline parameters. An
extreme-logit CUDA stress test now round-trips with max error `4.34e-5` (the
unbounded v1 form reached errors of order 39 in the same test). The v2 flow is
required to pass held-out base-space mean, SD, correlation, tail, and numerical
round-trip gates before any production denoising run is allowed.

### 14.4 The repaired marginal flow passes a held-out gate

The first stable-spline v2 fit was numerically reversible but still left base
means up to 0.50 and residual correlation 0.40.  Adding a fixed empirical
normal-score marginal transform repaired its tails but not that joint
calibration.  The final fit therefore adds an exact full-covariance whitening
map after the learned flow; this changes neither the learned density nor its
sampling direction and includes the exact Jacobian determinant.

Checkpoint `cache/marginal_flow_rnpe_direct_v2_cdf_white.pt` maps 4096 rows
from the untouched seed-17 validation split to base space with:

- maximum round-trip error `4.83e-4`;
- maximum absolute coordinate mean `0.055`;
- coordinate SD range `0.992--1.073`;
- maximum residual absolute correlation `0.0749`;
- `P(|u|>3)=0.00408`, `P(|u|>5)=4.02e-5`, and maximum `|u|=7.17`.

Every predeclared gate passes.  This is the first direct-count marginal flow
that is valid for a production denoising attempt; validation NLL alone was not
used as evidence of calibration.

### 14.5 Production sampler diagnosis continues from matched probes

With the calibrated v2 flow, 32 chains, 800 warmup iterations and 600 retained
draws, the shared-diagonal metric had zero divergences but max clean R-hat
2.48, max responsibility R-hat 2.76 and log-posterior R-hat 1.18.  Its final
mean step size was only 0.00427.  The worst clean coordinates clustered within
the large `EQ20180906JPN_94` polygon block, while genuine responsibility
changes occurred on only 0.8% of attempted coordinates.  Thus numerical
pathology has been removed, but local event geometry and rare-mode switching
remain distinct measured bottlenecks.

A matched dense-metric probe increased the final mean step from 0.00427 to
0.0129 and improved log-posterior R-hat/ESS from 1.180/88 to 1.082/402.  It
also improved median clean ESS from 275 to 336, with zero divergences.  But max
clean R-hat remained 2.479 and genuine responsibility changes remained only
0.7%.  Dense geometry is therefore useful for local exploration but does not
solve the separated modes.

Coordinate-resolved traces identify the missing proposal scale.  For the
worst `EQ20130924PAK_14` state, its retained total and polygon had chain-wise
slab probabilities either about 0.006 or exactly 1, and neither changed mode
despite hundreds of exact corrected coordinate proposals.  The same coherent
event pattern recurred for CHN, AFG, NPL, MAR and PAK events.  Proposing one
coordinate—or a total with only one polygon—holds the remaining event pattern
at an incompatible value, so its exact importance weight is negligible.

The new proposal stack therefore has three independently exact kernels:

1. dense base-space HMC for local continuous movement;
2. one-coordinate i-SIR whose slab is proposed from a regularised Gaussian
   approximation to `p(s_i | s_-i)`, with the learned flow supplying the exact
   `target/proposal` correction; and
3. event-block i-SIR whose candidates are an equal mixture of an all-faithful
   spike block and the Gaussian full conditional of the total plus every
   polygon in that event.  Coordinate moves retain support for mixed patterns.

Both new state-dependent kernels recover an independently quadrature-computed
correlated 2-D posterior.  The coordinate control has R-hat 0.99999, ESS
10,247, mean/probability errors 0.0027/0.0049 and zero divergences.  The
event-block control has R-hat 1.0017, ESS 6609, errors 0.0065/0.0080 and zero
divergences.  Raw candidate selection and actual HMC/coordinate/event
responsibility changes are reported separately per coordinate.

An initial production microprobe randomly selected event subsets and thereby
attempted the worst event only once while others received fourteen updates.
This was replaced by a systematic scan through one random event permutation.
Because each fixed-block i-SIR kernel leaves the same target invariant, the
scan is exact and guarantees equal coverage.  The matched 32-chain, 600-draw
dense run then attempted every coordinate about 5,400 times.  It improved the
median clean ESS to 574, but max clean/responsibility R-hat remained
1.89/2.17.  Coordinate-level counts explained why: the worst MEX and JPN
total/polygon modes made zero whole-event switches.  Moving every polygon in a
large event was too broad; uniform coverage was not the missing ingredient.

The next kernel updates a retained event total together with one of its
polygons, again by exactly corrected conditional i-SIR.  Its first independent
2-D quadrature control passed, and a 32-chain production microprobe showed that
these moves genuinely crossed ambiguous direct-count modes.  However, the
first full 64-chain x 1,200-draw run still failed clean/responsibility R-hat at
1.0780/1.0933 (minimum ESS 559/753, log-posterior R-hat 1.0149, zero
divergences).  This was a useful failure rather than a tuning invitation:
`EQ20210213JPN_155` had zero pair responsibility changes and a minimum
within-chain SD of only `7.7e-5`, while `EQ20210410IDN_159` remained the worst
responsibility coordinate.

Inspection then found a concrete proposal mismatch.  The pair kernel's
``all-spike`` component drew the total and polygon independently from
`N(y, 0.05^2 I)`.  Their learned prior conditional can be nearly collinear, so
almost every independent spike draw had negligible exact target/proposal
weight.  The proposal also omitted the two mixed spike/slab assignments.  The
i-SIR correction preserved the target, but could only preserve correctness;
it could not rescue a proposal whose importance weights almost always selected
the current state.

The v3 pair proposal enumerates all four spike/slab assignments.  For each
assignment it analytically multiplies the Gaussian prior full conditional by
the selected narrow spike likelihoods, samples from that conjugate normal, and
evaluates the full four-component proposal density in the exact learned-flow
target/proposal weight.  The one-coordinate kernel now uses the same
conditional-prior-times-spike construction.  Exact known-answer controls pass:

- one-coordinate: max R-hat 1.00048, ESS 10,262, mean/probability errors
  0.00305/0.00422, zero divergences;
- total/polygon pair: max R-hat 1.00011, ESS 13,111, mean/probability errors
  0.00415/0.00284, zero divergences.

A matched production microprobe measured the effect rather than inferring it:
the previously frozen JPN pair selected a non-current candidate on 21.9% of
attempts, and the IDN responsibility-switch rate increased by 68% over the old
pair kernel.  Its short 100-draw R-hat was deliberately not used as convergence
evidence.

The justified production stack at that point was dense base-space HMC,
one-coordinate conditional i-SIR, and assignment-enumerating
total/polygon-pair i-SIR.  Its 64-chain x 2,400-draw CUDA run remained
numerically healthy (HMC acceptance 0.920, coordinate/pair candidate selection
0.860/0.542, zero divergences), and ESS was no longer the limiting diagnostic:
clean minimum/median ESS was 1,305/11,060 and responsibility minimum ESS was
1,585.  Nevertheless it correctly failed closed at max clean/responsibility
R-hat 1.0398/1.0421; log-posterior R-hat was 1.0092.  No flag or posterior
artefact was written.  The complete record is
`outputs/legacy/phase6_rnpe_direct_v3_full_c64_d2400_diagnostics.json`.

### 14.6 What remains after v3, and the measured next repair

The v3 failure is not the original catastrophic multimodality.  Only 11 of 546
clean coordinates exceed R-hat 1.02, but 135 exceed the 1.01 gate.  Most of
those are unpaired single-polygon observations.  Several chains also move
their mean log posterior by 8--10 units between sampling halves.  The HMC
trajectory is only about `step x L = 0.011 x 9 = 0.10` in the adapted metric,
so slow continuous exploration is now widespread enough to dominate the max
gate.  A matched `L=48` production probe is testing this diagnosis; longer
trajectories will not be adopted unless they improve the saved raw traces
without step collapse or divergences.

There is one separate mode-switch problem.  The `EQ20210410IDN_159` total has
responsibility R-hat 1.042 even after about 227,000 pair-coordinate attempts;
its chain-average slab probability ranges from 0.075 to 0.354.  Pair moves can
change the total with one polygon, but not the mixed assignment of the whole
11-coordinate event.  The replacement small-event kernel enumerates every
assignment with zero, one or two slabs plus an all-slab escape component.  For
each assignment it uses the conjugate Gaussian conditional-prior-times-spike
proposal and an exact learned-target/proposal i-SIR weight.  Events wider than
12 coordinates are excluded from this kernel, avoiding the failed broad moves
on the 100-polygon JPN event.

The sparse catalogue does not restrict the posterior: every normal component
has full support and the exact importance correction targets the full marginal
spike/slab posterior.  A deliberately stricter 4-D known-answer control omits
the three-slab proposal components and still recovers independent dense
quadrature: max R-hat 1.00057, ESS 13,316, mean/probability errors
0.00293/0.00286 and zero divergences.

The matched 32-chain x 300-draw probes then separated the effects.  Raising the
leapfrog ceiling from 12 to 48 was stable (mean realised 36.6 steps, adapted
trajectory length 0.339, HMC acceptance 0.927, zero divergences) and improved
the 100-draw worst clean R-hat from 2.574 to 1.967.  At 300 draws it reached
clean/responsibility/log-posterior R-hat 1.281/1.280/1.051.  The raw traces
nevertheless showed median zero hard responsibility switches for several worst
coordinates, proving that longer gradient trajectories improve continuous
movement but cannot replace discrete mode proposals.

Adding 16 systematic sparse-event sweeps with 12 candidates cost only 6% more
wall time and improved the 300-draw clean/log-posterior R-hat to 1.156/1.033;
median clean ESS rose 868 to 1,017, with zero divergences.  But the diagnostic
which matters for the motivating event was unambiguous: `EQ20210410IDN_159`
received 1,440 event-coordinate attempts and selected **zero** non-current
event candidates.  Uniformly spending 11 proposals across its 68 enumerated
assignments left the current importance weight dominant.

The current v5 proposal changes efficiency, not target.  For each event block
it evaluates approximate responsibilities at the Gaussian conditional mean
(a function only of the untouched `s_-B`), mixes them with a 10% Bernoulli(0.5)
exploration floor, and uses the resulting product probabilities to weight the
assignment catalogue.  The same explicit weighted mixture density enters the
exact learned-target/proposal i-SIR weight for current and candidate states.
The deliberately incomplete 4-D quadrature control still passes on CUDA
(R-hat 1.0063, ESS 1,852, mean/probability errors 0.00486/0.00297, zero
divergences).  The matched 32-candidate v5 probe showed why weighting alone is
not the repair: global event selection rose from 0.483 to 0.627, but IDN
selected only 2 of 1,440 event candidates, made zero event-level responsibility
switches, and retained clean/responsibility R-hat 1.148/1.231.  Overall
clean/responsibility/log-posterior R-hat 1.150/1.231/1.038 was essentially the
same failure as v4, with zero divergences.  As before, no scientific output is
valid until both main and independent-dequantisation stability gates pass.

A complete exact fallback is now prepared rather than treating a failed v5
probe as an invitation to add draws.  The eligible event-size distribution
makes exhaustive assignment coverage practical: after removing the 66
one-coordinate events already served by the coordinate kernel, there are only
40 genuinely coupled blocks of size 2--12 and 3,976 assignment components in
total.  The largest actual catalogue is 2,048 components for the 11-D IDN
event.  `--event-all-assignments` enumerates every `2^k` assignment, retains
the same explicit weighted-mixture density in the i-SIR correction, and caps
the user-selectable block width at 16 to prevent accidental exponential memory
growth.  Its 4-D quadrature control passes with max R-hat 1.00515, minimum ESS
2,464, mean/probability errors 0.00635/0.00898 and zero divergences.  The final
spike-scale component Cholesky factors are cached; the control and the pair
control both still pass after that performance-only change.  The matched v6
microprobe that was then running scanned only the genuinely coupled event
blocks, which gives IDN 2.65 times as many attempts at the same 16-sweep budget.

There is now a validated proposal-weight fallback if complete support and
denser visits are still insufficient.  `--event-assignment-weighting
gaussian_evidence` analytically integrates each assignment's selected Gaussian
spikes against the correlated Gaussian full conditional and evaluates the
broad Cauchy terms at that component's conditional mean.  A 10% uniform
catalogue floor is then added.  These weights are functions only of the
untouched block complement and enter the explicitly evaluated proposal density;
the exact learned-flow target/proposal correction is unchanged.  On the same
4-D quadrature target, evidence weighting raises candidate selection from
0.056 to 0.908 and minimum ESS from 2,464 to 14,475, while retaining max R-hat
1.00022, mean/probability errors 0.00262/0.00326 and zero divergences.  A matched
v7 production probe was then queued behind v6, conditional on responsibility
switches and chain agreement in the real IDN event.

After v6 began, it was stopped during early warmup rather than spending another
full probe on a dominated ablation.  The v5 posterior placed essentially all
IDN mass in one- and two-slab patterns already present in the sparse catalogue,
and the evidence-weighted exact control had already isolated the larger
proposal-weight failure.  v7 was then run directly; it retained v6's complete
support and focused scan, so stopping v6 removed no candidate repair from the
test.

### Final v7 outcome (2026-08-15; supersedes “now running”)

The evidence-weighted exhaustive-event v7 probe finished and failed the
production release gate.  Clean-state maximum/median split-Rhat are
`1.2623/1.0311` with minimum/median ESS `100.9/962.1`; responsibility-state
maximum split-Rhat is `1.2360` with minimum ESS `78.35`; log-probability Rhat is
`1.0509`.  Responsibility switches do occur, but they do not produce agreement
between chains.  The serialized diagnostic explicitly records
`main.converged=false`; no RNPE posterior or predictive result is valid.

Authoritative pod artifact:
`outputs/legacy/phase6_rnpe_direct_v7_l48_evidence_event_micro_diagnostics.json`
(SHA-256 `a3fb2a9fc165740bfd46e06bb4343d7cde6fea6796cf8c658fa024d64b9c9534`).
All earlier scientific RNPE rows and the v2--v7
failed traces remain “do not cite” results.  Further RNPE tuning is closed
unless a materially different denoising formulation and sampler pass the same
split-Rhat/ESS gates.
