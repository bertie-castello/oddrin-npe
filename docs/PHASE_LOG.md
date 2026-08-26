# Robust NPE — working log

Environment: `NPE/.venv` (Python 3.13, torch 2.13, sbi 0.26.1). All new code in
`NPE/npe_oddrin/` (package) + `NPE/scripts/` (runnable phases); figures/metrics
in `NPE/outputs/`. Original scripts and ODDRIN untouched.

## Phase 0 — reproduce & verify  ✅

### Data audit (data.py)
- 170 events: **113 Train / 57 Test** (CLAUDE.md said ≈111; actual folders have 113).
  1225 polygons total (576 train / 649 test).
- `subnatImpacts.json` / `exposed_cells.json`: 171 entries indexed by 1-based
  event id; entry 126 is an empty placeholder (event excluded).
- **Bug #4 audit (empty polygons)**: 147 polygons have empty `polygon_indexes` —
  **all have observed = 0**, so nothing is irreconcilable; they are simply
  uninformative (simulator always emits 0 = log(10)). They are kept but a
  `poly_empty_mask` lets downstream code drop them.
- **NEW BUG (not in CLAUDE.md list): grid lookup misalignment.**
  `grid_metadata.feather` has 170 rows aligned with `impact_all` **row order**
  (the R export's file order), NOT with `event_id − 1` as the original scripts
  assume. Verified: max exposed-cell index ≤ ncol·nrow holds for all 170 events
  under the impact_all-order mapping and fails for ~80 events under
  `grids[event_id − 1]`. (The author's own copy of grid_metadata was probably
  ordered differently; with *this* export the original scripts would crash or
  use wrong grids.) `data.py` encodes the verified mapping.
- **Bug #5 verified**: `torch.distributions.Binomial` silently **floors**
  fractional `total_count` (tested: n=2.7 behaves as n=2). WorldPop populations
  are 99.9% fractional ⇒ original code systematically truncated population.
  Fixed simulator rounds to nearest once per event.
- The `.pt` files inside `ODDobjects_feather/` are actually **parquet** (the
  original script reused the filename); loaded with `pd.read_parquet`.
- `event_summaries` (Pop4–Pop9) is not on this machine; summaries are computed
  directly from the event feathers instead (see summaries.py, Phase 2).

### Baselines re-plotted from saved runs (phase0_baselines.py)
- Subnational failure reproduced & quantified: 90% CI empirical coverage
  **0.18 (train) / 0.09 (test)** vs nominal 0.90; polygons with >100 deaths are
  underpredicted by **+1.7 / +2.3** mean log-residual (≈5–10×), observation
  above predictive median for 87–100% of them; meanwhile 80–90% of small
  polygons fall *below* the 5% predictive quantile (overprediction) — exactly
  the σ↑/κ↓ compensation mechanism described in the project brief.
- Total baseline is better but not clean either: coverage ~0.58–0.59 and
  large events still underpredicted (+1.3–1.5 mean log-resid for y>100).
- Posterior shift subnat vs total run: σ 0.92→1.19, κ 1.52→1.17 (κ shrinks,
  σ inflates — as diagnosed).

### GRF fix (grf.py, phase0_grf_validation.py)  — bugs #1–#3
- New sampler: **circulant embedding** (exact for stationary GRFs), ρ_h = 1°,
  padded to ≥10ρ torus per dimension (empirically the minimal PSD embedding for
  the exponential kernel at 2.5′ resolution; verified eigenvalues ≥ 0), no
  re-standardisation. Validation PASS: empirical covariance sits on exp(−h/1),
  matches exact Cholesky reference; marginal variance 1.003.
- Legacy sampler for contrast: covariance collapses within ~2 cells (its local
  field was ≈white noise), and per-realisation standardisation distorts the
  marginal law.
- Hybrid backend: exact Cholesky for events with ≤1500 exposed cells
  (125/170 events), FFT embedding for the 45 larger ones.

### Fixed simulator (simulator.py, phase0_sim_validation.py)
- Batched over θ; ~**24 ms per full 113-event train simulation** (CPU).
- Also fixes: MMI ≥ 4.3 damage indicator (6 events have cells below it);
  interaction uses the pre-standardised `first_haz_night` column (the original
  multiplied the two standardised main effects, which is not the standardised
  interaction).
- **θ_ref provenance (corrected 2026-07-31)**: `config.THETA_REF` was copied
  verbatim from `theta_true` in the original scripts
  (sbi_subnational_approx.py:274 and both totalImpact scripts). It is *not* an
  ABC-SMC posterior summary, despite the inherited comment. Checked against the
  `abcsmc_..._range1` archive under the verified mortality mapping: σ z=−1.27,
  τ −1.38, μ −2.40, κ −1.42, **b_Vs30 +5.17**, b_EQFreq −2.32 — five posterior
  sd's off on Vs30. Not the `mcmc_2025-04-10` archive either (σ/μ/κ land close
  under that run's re-indexing, betas do not), nor `Omega_v2_20210828`
  (pre-covariate parameterisation). Each script also carries a commented-out
  variant differing only in the vulnerability block, with three coefficients
  zeroed and others nudged — i.e. hand-edited, not exported from a posterior.
  Best guess: an intermediate run of the thesis author's, from the same era as
  the `length_scale=0.5` GRF setting (pre-`range1` model). Treat θ_ref as "a
  plausible fixed θ", nothing more.
- Predictive check at θ_ref: large train events essentially unbiased (mean
  log-resid +0.01), tracks diagonal. This is *weak* evidence that the simulator
  is healthy — if θ_ref was hand-tuned to fit the observations, the
  unbiasedness is partly circular and cannot be cited as independent support.
  The load-bearing evidence for simulator health is the R↔Python
  cross-validation below, which only requires θ_ref to be a fixed plausible θ
  used identically on both sides. TODO: re-run the predictive check at the
  actual ABC-SMC posterior mean to make the claim clean.
- Fixed vs legacy at same θ: moderate distribution shifts (see
  outputs/legacy/phase0_sim_metrics.txt).
- **R↔Python cross-validation: PASS** (done later, once R was located at
  /usr/local/bin/R; legacy/phase0_r_crossval.R + _compare.py). The original
  ODDRIN sampler (`DispX`, sourced unmodified from ODDobj.R with function-only
  imports from Model.R) was run at θ_ref on 8 events spanning 44→28k cells and
  1→17 hazards (incl. Turkey 2023). Per-event mortality-total distributions
  are statistically indistinguishable from the fixed Python simulator:
  KS 0.035–0.115, all p ≥ 0.14 (200 draws/side); log-means within 0.02–0.19.
  (Beware: KS must be computed on raw counts or float64 logs — float32 log
  offsets the discrete atoms and fabricates KS≈0.6.)
  Known implementation differences that turn out immaterial at aggregate
  level: R zeroes only the intensity term below I0=4.3 (V+errors still added)
  while Python zeroes all of D; R floors population, Python rounds; R depletes
  the susceptible pool by deaths+displacement between hazards; R's field uses
  gstat sequential simulation with nmax=3 (an approximation — our circulant
  embedding is the more faithful sampler of the stated exponential GRF); R
  standardises covariates with log(x+0.1)/log(x+0.001) offsets, the feather
  export used plain log. Also confirmed: the ABC-SMC path uses split_GNI=F
  (no income-octile split).

## Phase 1 — diagnose  ✅ (SBC deferred until after Phase 2 training)

- Simulation bank built (`cache/simbank/`, 512-sim chunks over ALL 170 events,
  θ ~ prior; reusable for diagnostics + NPE training).
- **Marginal prior-predictive quantiles: NO observation is OOD** (0/1225
  polygons, 0/170 totals beyond the 99.5% band of 4096 prior sims). The prior
  predictive is extremely wide — misspecification is *conditional*, not
  marginal: no single θ matches all dimensions at once.
- **Conditional (θ_ref) predictive quantiles nail the mechanism**: among
  nonzero-observed polygons, the OOD-high rate falls monotonically with
  intensity — **67% for max MMI < 5, 19% for 5–6, 2% for 6–7, 0% above 7**.
  The contaminated dims are small counts (2–9 deaths) at low intensity /
  exposure (e.g. EQ20160814PER_42: 9 deaths, max MMI 5.9, 7.9k exposed;
  full table in outputs/legacy/phase1_ood_table.csv). Exactly the "misattributed
  deaths" contamination hypothesised in the brief.
  (θ_ref is not the ABC-SMC mean — see Phase 0. The absolute OOD rates are
  therefore θ-dependent, but the monotone gradient across MMI bins is the
  finding and does not rest on θ_ref being any particular value.)
- SBC/TARP of the inference machinery requires the trained flow → run as
  Phase 1b via legacy/phase1_sbc.py after phase2_train.py.

## Phase 2 — custom robust NPE  (in progress)

Components (all from scratch in PyTorch, `npe_oddrin/`):
- `flows.py` — conditional **neural spline flow** (RQ splines, Durkan et al.).
  θ is first mapped through logit transforms on the 4 uniform dims, so the
  posterior has zero leakage outside the prior box *by construction* (kills
  the SNPE-C leakage/MCMC workaround). Unit tests: spline invertibility
  ~4e-4 (fp32), samples always in-support, ladj antisymmetry OK.
- `embedding.py` — hierarchical DeepSet: polygon-level MLP (log-mort +
  11 static features) → mean/max-pool per event → event-level MLP (+ totals
  and 13 event features) → pool over events → context vector. Empty polygons
  dropped. Supports multi-channel event summaries.
- `npe.py` — single-round NPE trained by max likelihood on the bank (MPS).
- `robust_sim.py` — **(iii) reporting-error observation model**: with prob
  π_c per polygon add 1+Poisson(λ_c) spurious deaths; π_c~U(0,.15),
  λ_c~U(0,20) inferred as extra params (14-dim flow). Contamination applies
  post-hoc to the bank (no re-simulation needed).
- `rnpe.py` — **(ii) RNPE (Ward et al. 2022)**: summaries s = per-train-event
  [log total, log top-polygon] (226 dims); marginal NSF p(s); spike-and-slab
  denoiser (Gibbs indicators + MALA, spike sd annealed from 0.5→0.05 std
  units, init from flow — init at y provably locks the chain). Synthetic
  test: corrupted dims flagged at z=1.0, recovered to truth.

### Totals-only NPE (sanity replication) — done
Trained on 30k bank sims (7 min, MPS). Reproduces the author's totals
behaviour within our stack: posterior μ≈12.5+/κ≈1.5 (author: 12.6/1.5),
train 90% coverage 0.53 (author 0.59), large events underpredicted +1.4
(author +1.35). Conclusion: pipeline sound; totals conditioning is weakly
informative (τ posterior ≈ prior) and already carries the contamination
signature at the large-event end.

### Main subnational NPE (npe_subnat) — done
61k sims, single round, ~2h MPS (best val −3.79 vs totals-only −1.64: the
polygon conditioning is far more informative).
- **SBC (Phase 1b): PASS.** M=200, S=250: empirical coverage 0.503/0.792/
  0.886/0.937 at nominal 50/80/90/95%; rank histograms flat within the 99%
  binomial band; contraction κ 0.25, σ 0.45, τ 0.60, μ 0.62 of prior sd.
  ⇒ inference machinery calibrated under correct specification.
- **Real data: failure REPRODUCED within the fixed stack** — subnat test
  coverage 0.089, large test polygons underpredicted +1.60 (baseline: +2.29,
  coverage 0.09). New signature with the *corrected* GRF: σ no longer
  inflates (0.49, below ref); instead **τ slams into its prior bound 2.0**
  — the model now uses the spatially-correlated *local* error channel to
  absorb polygon-local contamination. Confirms: simulator fixes alone don't
  cure the data-side misspecification.

### Fix (iii) contaminated observation model (npe_contam) — done
14-dim NPE (π_c, λ_c inferred; contamination applied post-hoc to the bank, no
re-simulation). Posterior: π_c = 0.021 ± 0.018, λ_c ≈ 4.6 — the model
*detects* the contamination (≈12 polygons, matching the Phase-1 OOD count)
and τ comes off its prior bound (1.76 → 1.51). Large-polygon underprediction
only partially relieved (+1.60 → +1.55): small additive spurious counts are
not the whole story for the biggest events.

### Fix (ii) RNPE denoising — MALA failed, pCN fix
First run (MALA denoiser): step size collapsed to ~5e-4 in 226 dims, chains
froze at their inits and flagged 80–200 dims each ⇒ posterior degenerated
toward the prior (predictive much worse). **Sampler failure, not a scientific
conclusion.** Fix: pCN in the flow's base space (s = T(u), u ~ N(0,I) exact
under the marginal flow ⇒ prior-reversible gradient-free global moves; M-H on
the spike/slab likelihood only). Synthetic validation: corrupted dims flagged
at 1.0 (others ≤ .07), denoised to truth, faithful dims pinned to y.

### Metric fix: randomized-PIT coverage
`q = P(sim<y)` treats obs=0 ties as "below the 5% quantile", so the ~85%
zero-count polygons could never be covered — the catastrophic-looking 0.09
coverages were mostly this artifact. All coverage numbers now use
q = P(sim<y) + U·P(sim=y) on the count scale (scripts/_common.py).

## Phase 3 — ABC-SMC comparison  ✅ (final, pCN RNPE included)

Test set (57 events / 649 polygons), all predictives via the fixed simulator,
randomized-PIT coverage:

| model | ev CRPS | ev cov90 | ev resid(y>100) | poly CRPS | poly cov90 | poly resid(y>100) |
|---|---|---|---|---|---|---|
| ABC-SMC (~2.5e6 sims) | 0.315 | 0.860 | +1.62 | 0.0585 | 0.934 | +1.86 |
| npe_subnat (61k sims) | 0.340 | 0.877 | +1.20 | 0.0594 | 0.928 | +1.62 |
| npe_contam (61k sims) | 0.323 | 0.860 | +1.34 | **0.0537** | 0.915 | +1.56 |
| rnpe / pCN (61k sims) | 0.330 | 0.877 | +1.80 | 0.0544 | 0.926 | +1.96 |
| **npe_student (61k sims)** | **0.312** | 0.877 | **+1.15** | 0.0562 | 0.920 | **+1.40** |

npe_student (Student-t latent errors, nu inferred ≈ 18.6) is the overall
winner: best event CRPS (beating ABC-SMC), smallest large-event and
large-polygon bias, near-nominal coverage — at 2.4% of ABC-SMC's budget.

- **Success criterion met**: all NPE variants match ABC-SMC CRPS/coverage at
  **2.4% of the simulation budget**; npe_subnat/npe_contam *beat* it on
  large-event bias; npe_contam has the best polygon CRPS.
- ABC-SMC itself underpredicts large events/polygons (+1.6/+1.9): the
  contamination is a data property, not an inference artifact.
- pCN-RNPE: chains agree (13–24/226 flags ≈ ρ0); flags concentrate on
  plausible reporting-discrepancy events (EQ20170808CHN_66, EQ20170511CHN_60
  at P=1.0; then IDN/JPN/IRN events). It relieves the κ inflation of the
  summary-conditioned posterior (κ 1.65→1.39, toward ABC-SMC's 1.51) but by
  design *shrinks* extreme observations toward simulator-typical values, so
  its big-event residual matches ABC-SMC rather than beating it. RNPE is the
  right tool for parameter robustness; the contamination observation model
  is the better tool for predictive robustness here.
- Caveat: ABC-SMC conditioned on all three impacts jointly (R simulator);
  NPE on mortality only.

### Fix (iii-b) Student-t latent errors (npe_student) — done
13-param model (nu ~ U(2,30) shared by the event error and a per-event scale
mixture on the GRF; nu→30 ≈ Gaussian). Fresh 61k bank (cache/simbank_t).
Posterior nu = 18.6 ± 7.4 (moderately heavy tails). **Best large-event tail
of all methods**: test big-event resid +1.02, test big-polygon resid +1.30
(vs +1.62/+1.86 ABC-SMC), coverage 0.86/0.93. Heavy latent tails let single
extreme events be explained without inflating sigma/tau globally.

### Fix (iii-c) skewed (fat-right-tail) Student-t errors — NEGATIVE result
Two-piece t event error eps = sigma·t_nu·exp(s·sign(t)), s ~ U(−1.1, 1.1)
inferred (s>0 = fat right tail); fresh 61k bank (cache/simbank_skt); also a
combined 16-param variant with the contamination channel (post-hoc, same
bank). **The data rejects a global right skew twice over**: plain skew-t
posterior s = −0.17 ± 0.47; with contamination freeing the small-count end,
s went *more* negative (−0.41 ± 0.42). Predictives worsen vs plain Student-t
(big test events +1.34/+1.38 vs +1.02; big test polygons +1.73/+1.77 vs
+1.29). Mechanism: a global right skew fattens the upside for *every* event
and the many small/zero events veto it; the bulk actually prefers a slightly
compressed upside. ⇒ The residual large-event bias is event-specific
heterogeneity, not error-distribution shape; the structural fixes are
event-level random effects (partial pooling) or covariate-dependent
asymmetry — thesis-chapter-sized changes.

### Fix (iii-d) multiplicative reporting error (npe_mrep) — NEGATIVE result
Per-event lognormal reporting channel reported = round(true·e^η), η ~
N(m_r, s_r²), stacked post-hoc on the Student-t bank (15 params, no new
sims). Posterior: **m_r = −0.015 ± 0.281 ≈ its prior** (U(−0.5,.5) has sd
.289) — no systematic reporting bias found, and the parameter is only weakly
identified anyway: a global count multiplier is largely confounded with the
fragility level μ; the only identification comes from zeros/small counts
(unaffected by a multiplier) vs large ones. s_r = 0.41 ± 0.26 (also weakly
identified). Predictive: big test events +1.33 / big test polygons +1.69 —
worse than plain Student-t (+1.02/+1.29): with m_r ≈ 0 the channel is just
symmetric multiplicative noise, which widens but cannot shift medians, and
the extra observation noise blurs the conditioning signal.

**Cumulative conclusion of the error-channel ablation**: symmetric heavy
tails ✓ (best), latent right-skew ✗, additive small-count contamination ✓
(small end only), multiplicative reporting error ✗ (unidentified). The
residual large-event bias survives every global error-distribution channel
⇒ it is event-specific heterogeneity / mean-function misspecification
(missing magnitude covariate, ShakeMap saturation at high MMI,
intensity×vulnerability interactions, or partial pooling).

### Mean-function fix: magnitude covariate (npe_mag) — NEGATIVE, informative
Reinstated the Mag term ODDRIN's GetLP comments out: hazard-level
b_Mag·std(Mw_h) on the latent damage, Student-t base (14 params; magnitudes
extracted from the ODD objects into cache/magnitudes.csv; thesis centering
6.19/0.75; one event needed padding — EventObjects RDS slightly older than
the feather export). Fresh bank cache/simbank_mag.
**Posterior b_Mag = −0.240 ± 0.135 — decisively negative**, and big-event
predictive worsens (+1.63/+1.99 vs Student-t's +1.02/+1.29). Interpretation:
a uniform event-level magnitude shift is identified by the whole footprint;
big events have huge moderate-MMI far-field footprints (GMPE-extrapolated)
that are evidently *less* lethal per cell at given nominal intensity than
compact events' near-field cells — so the coefficient goes negative, while
the underprediction lives in the extreme cores a uniform shift cannot reach.
The thesis's choice to drop the uniform Mag term is empirically vindicated.
Remaining structural candidates: magnitude×intensity interaction (boost only
high-MMI cells of large events), heavier-tailed fragility link (robit), or
event-level partial pooling.

### Structural fixes (post-ablation candidates) — all three NEGATIVE
All on the Student-t base, one extra parameter each, own banks:
- **npe_magx** (b_MagX·std(Mw_h)·max(I−7,0), lifts only high-MMI cores):
  posterior b_MagX = +0.111 ± 0.191 — leans positive as hypothesised but
  overlaps zero; predictive +1.20/+1.44, no gain over Student-t.
- **npe_robit** (Student-t fragility link, df inferred): nu_link = 23.0 ±
  4.7, pushed to the thin-tailed end of U(2,30) — a heavy-tailed tolerance
  distribution is actively rejected (κ compensates down to 0.91);
  predictive +1.43/+1.74, worse.
- **npe_pool** (event-effect scale σ·exp(γ·std(max Mw)), the practical form
  of partial pooling in SBI): γ_mag = −0.195 ± 0.214 — negative lean,
  echoing the uniform-Mag result; predictive +1.21/+1.54, no gain.

With these, every cheap-to-moderate structural hypothesis is tested. The
Student-t model remains the champion; the residual big-event bias (~+1.0/
+1.3 log units) appears to be genuinely event-idiosyncratic — not capturable
by any global error law, link shape, or magnitude-indexed term. The honest
statement for the dissertation: robust NPE recovers everything ABC-SMC
recovers, with better large-event behaviour, at 2.4% of the budget, and the
remaining bias is a data/model limitation shared by all methods, most likely
requiring per-event input corrections (ShakeMap fields, exposure data) or
genuinely hierarchical event effects fitted to more events.

### Final 7-model comparison (test set; each posterior scored with its OWN
### error model — registry in phase3_eval.py)

| model | ev CRPS | ev cov90 | ev resid(y>100) | poly CRPS | poly cov90 | poly resid(y>100) |
|---|---|---|---|---|---|---|
| ABC-SMC (~2.5e6 sims) | 0.3153 | 0.860 | +1.62 | 0.0585 | 0.934 | +1.86 |
| npe_subnat | 0.3404 | 0.877 | +1.20 | 0.0594 | 0.928 | +1.62 |
| npe_contam | 0.3275 | 0.877 | +1.32 | **0.0540** | 0.932 | +1.56 |
| rnpe (pCN) | 0.3298 | 0.877 | +1.80 | 0.0544 | 0.926 | +1.96 |
| **npe_student** | **0.3153** | 0.860 | **+1.02** | 0.0573 | 0.931 | **+1.29** |
| npe_skewt | 0.3322 | 0.877 | +1.34 | 0.0577 | 0.932 | +1.73 |
| npe_skewt_contam | 0.3349 | 0.877 | +1.38 | 0.0573 | 0.945 | +1.77 |
| npe_mrep | 0.3214 | 0.860 | +1.25 | 0.0608 | 0.934 | +1.65 |
| npe_mag | 0.3426 | 0.877 | +1.66 | 0.0573 | 0.929 | +1.99 |
| npe_magx | 0.3293 | 0.860 | +1.20 | 0.0584 | 0.937 | +1.47 |
| npe_robit | 0.3289 | 0.860 | +1.43 | 0.0577 | 0.937 | +1.74 |
| npe_pool | 0.3310 | 0.877 | +1.23 | 0.0595 | 0.926 | +1.55 |
| npe_gbi (GBI, plain ES) | 0.4497 | 0.877 | +2.87 | 0.0727 | 0.951 | +3.40 |
| npe_gbiw (GBI, size-wtd ES) | 0.5795 | 0.912 | +0.64 | 0.1357 | 0.946 | +1.47 |
| npe_mmd (GBI, plain RBF-MMD) | 0.6495 | 0.912 | +0.88 | 0.1592 | 0.948 | +1.68 |
| npe_mmdw (GBI, size-wtd RBF-MMD) | 0.7487 | 0.912 | **−0.04** | 0.2052 | 0.941 | **+0.79** |
| npe_srflow (VI-GBI flow, mmd-wtd) | 0.4868 | 0.877 | +1.25 | 0.0965 | 0.951 | +2.03 |

npe_student remains the champion for calibrated sharpness: ties ABC-SMC on
event CRPS, best large-event/large-polygon bias among the sharp models,
near-nominal coverage, 2.4% of the budget. The four GBI rows are NOT sharper
(diffuse, coverage-calibrated posteriors → high CRPS) but they trace a clean
**bias ↔ sharpness frontier** (below): npe_mmdw has the best large-event
calibration of ANY method in the study (ev resid_big −0.04, poly +0.79 — vs
npe_student +1.02/+1.29 and ABC-SMC +1.62/+1.86) but the worst CRPS.
(Note: the caveat line inside outputs/legacy/phase3_summary.txt still says "all
predictives use the fixed Python simulator" — as of the registry change each
model uses its own error model; ABC-SMC/subnat/rnpe use the Gaussian one.)

### Phase 2 fix (iv) — Generalized Bayesian Inference via amortised cost estimation

The one branch of the CLAUDE.md plan never tried by the model-side / denoising
ablations, and the direct GBI/scoring-rule counterpart of the thesis's
energy-score ABC-SMC. Target the *generalized* posterior
π(θ | x_o) ∝ π(θ) exp(−β C(θ, x_o)) with the per-event energy-score cost
C(θ, x_o) = Σ_e [ E‖x_e − x_{o,e}‖ − ½ E‖x_e − x'_e‖ ] on log(y+10) — exactly
the discrepancy ABC-SMC minimises. Amortised (Gao et al. 2023): with a SECOND
simulator draw per bank θ (cache/simbank_pair, +61 440 sims), the two-draw
plug-in ½(‖x−x_o‖+‖x'−x_o‖) − ½‖x−x'‖ is an unbiased label for C; regressing a
network c_ψ(θ, x_o) on these (targets x_o from the prior predictive, encoded by
the same hierarchical embedding) gives the cost surface for ANY observation at
zero further simulation. Generalized posterior sampled by adaptive RWM in the
unconstrained space; β calibrated for ~nominal coverage on simulated obs.
Code: `npe_oddrin/gbi.py`, `legacy/phase2_gbi.py`.

Two cost variants, one lever apart:
- **npe_gbi (plain)** — Σ_e ES_e, all events equal (the ABC-SMC-equivalent).
- **npe_gbiw (weighted)** — Σ_e w(x_{o,e}) ES_e, large-observed events
  upweighted (w = 0.2 + relu(max-log-poly_e − log 60)); the bias-targeting
  version that can, by construction, trade small-event fit for big-event fit.

What happened (all four claims verified against the numbers):

1. **The amortisation is exact enough.** Cost-net vs a 40-sim Monte-Carlo
   energy score: Pearson **r = 0.999 (plain), 0.983 (weighted)**. β calibrated
   cleanly — plain cov90 hits 0.901 at β=0.01, weighted 0.889. So the method is
   technically sound; the results below are about the *target*, not the fit.

2. **Plain GBI reproduces AND amplifies the big-event underprediction**
   (poly resid_big **+3.40**, the worst in the whole study; ev +2.87). This is
   the sharpest possible statement of the "bulk-veto" diagnosis: the unweighted
   energy score is dominated by the hundreds of small/zero polygons, so it
   pushes μ high (11.9) and ignores the tail — the failure lives in the
   *inference target itself*, not merely the Gaussian error law. β chosen for
   coverage (0.01) is near-prior, confirming the cost is nearly flat in these
   params at calibrated temperature.

3. **Weighted GBI is the only method that centres the large events.** At the
   event/total level: ev resid_mean **−0.003**, ev resid_big **+0.64**, ev
   frac-above **0.625** — every other model (incl. ABC-SMC, npe_student) leaves
   big events at frac-above 0.875–1.00 and resid ≥ +1.0. Re-weighting the cost
   halves-to-thirds the bias (plain→weighted: poly +3.40→+1.47, ev +2.87→+0.64;
   κ rises, μ falls). This proves the residual bias is a property of the cost
   *weighting* (which events you choose to fit), adjustable at will — a lever no
   likelihood-based error model or link/structure change ever had.

4. **But GBI does not dethrone the likelihood NPE on sharpness.** Both GBI
   posteriors are diffuse (coverage-calibrated β is small because the
   energy-score cost surface is shallow), so CRPS is much worse
   (ev 0.45/0.58, poly 0.073/0.136 vs npe_student 0.315/0.057). Weighted GBI in
   particular over-disperses the many small polygons it de-weighted (poly CRPS
   0.136). Coverage stays good/over-nominal throughout (poly cov90 0.95).

Bottom line: fix (iv) closes the plan. It does not beat npe_student on
calibrated sharpness, but it delivers the one thing the entire model-side
ablation could not — an explicit, validated demonstration that the large-event
bias is a consequence of *how the discrepancy weights events*, and that
re-weighting removes it (at a sharpness cost). This is the strongest evidence
yet that the bias is not a simulator defect but an inference-target choice; a
principled follow-up is a coverage-calibrated GBI whose weighting is set to
match the decision problem (mortality-weighted scoring), or a scoring-rule-
trained *flow* (sharp + re-weightable) rather than an MCMC'd cost surface.

#### Is the energy score necessary? — bounded RBF-MMD cost (npe_mmd/npe_mmdw)

Follow-up to the question "do we need the energy score, or would another loss
work?". The GBI machinery is agnostic to the cost — only `cost_labels` changes
(dispatch via `kind=`; bandwidth by the per-event median heuristic,
`median_bandwidth`). Swapped the unbounded energy distance ‖x−x_o‖ for a
bounded, saturating **RBF-kernel score** (MMD² to δ_{x_o}), the standard route
to misspecification-robustness (MMD-Bayes; Chérief-Abdellatif & Alquier).
`legacy/phase2_gbi.py --loss mmd`. Amortisation again exact (cost-net vs MC
r = 0.999 plain / 0.989 weighted).

Result — a clean bias↔sharpness frontier, and the loss is the dial:

- **Big-event bias keeps improving** as the cost gets more robust + weighted:
  energy-plain poly resid_big +3.40 → energy-wtd +1.47 → mmd-plain +1.68 →
  **mmd-wtd +0.79** (ev resid_big −0.04). npe_mmdw is the best large-event
  calibration in the entire 16-model study — better than ABC-SMC and
  npe_student — because the bounded kernel refuses to let the hundreds of
  small-polygon misses dominate, so μ/κ settle where the tail is predicted.
- **CRPS keeps getting WORSE along the same axis**: 0.073/0.136 (energy) →
  0.159/0.205 (mmd) poly CRPS. The bounded posteriors are the most diffuse of
  all — because the *same saturation* that buys robustness also flattens the
  cost surface in the tails (bad and mediocre θ get the same capped cost), so
  the calibrated-β posterior carries less information and over-disperses. In
  fact mmd-wtd OVER-predicts on average (ev resid_mean −0.30): it pushes
  mortality up to fit the big events and overshoots the many small ones, which
  dominate CRPS.

So the answer to "is the energy score necessary" is: no — and swapping it is
informative rather than a free win. Loss choice is a **dial on a frontier**,
not a lever that dominates: a bounded/robust kernel trades sharpness for
large-event calibration; the unbounded energy score trades the reverse; the
likelihood NPE (npe_student) sits at the sharp-but-slightly-biased end and wins
CRPS. Robustness and sharpness are in genuine tension here because the
information that sharpens the posterior lives in exactly the large-deviation
tails a robust loss discards. The way to get BOTH — a sharp density AND a
re-weightable/robust training objective — is a scoring-rule-trained *flow*
(the posterior is a density estimator, so sharp by construction, while the
scoring-rule loss keeps the robustness/weighting knobs); tested next.

#### Scoring-rule-trained flow — amortised variational GBI (npe_srflow)

The "best-of-both" test, and a direct implementation of *amortised generalized
Bayes via NPE* (Articles/). Train a conditional flow q_phi(theta|x) by
reparameterised **reverse-KL VI** against pi(theta) exp(-beta c_psi(theta,x)),
with c_psi the frozen bounded **RBF-MMD size-weighted** cost (best-bias one).
The flow is a density (sharp by construction) + O(1) amortised inference; the
robustness/weighting live in c_psi. `npe_oddrin/srflow.py` (+ differentiable
`NSF.push_base_grad`), `legacy/phase2_srflow.py`. beta swept {0.1, 0.5, 2.0},
selected by **held-out predictive CRPS** (not coverage) — the metric we report:

    beta   ho-CRPS  cov50  cov90       (higher beta = sharper target)
    0.1    0.6325   0.470  0.861   <- chosen (min CRPS, best coverage)
    0.5    0.6413   0.411  0.791
    2.0    0.6488   0.254  0.584

Every larger beta made BOTH CRPS and coverage worse — sharpening the target
just concentrates on the wrong theta (the amortised cost minimum is off the
true theta under misspecification). Test-set result: **best-of-both did NOT
materialise, but the frontier picture sharpened.** Three findings:

1. **The flow IS sharper than the MCMC'd GBI** — same mmd-weighted cost, poly
   CRPS 0.097 (flow) vs 0.205 (npe_mmdw MCMC); ev 0.49 vs 0.75. Reverse-KL
   mode-seeking + a density parametrisation genuinely recover sharpness that
   sampling the flat cost surface threw away. So the *inference method* (flow
   vs MCMC) moves you along the frontier, as hoped.
2. **...but it re-pays in big-event bias.** poly resid_big +2.03 (flow) vs
   +0.79 (mmd-weighted MCMC) — sharpening reintroduced the tail
   underprediction. The flow does NOT dominate the MCMC; it is just a
   sharper-but-more-biased point on the SAME sharpness↔bias frontier. Nothing
   escaped it.
3. **Amortisation degrades at the OOD real data — the important caveat.** The
   per-observation MCMC optimises the weighted-cost minimum for THIS x and
   captures the full tail correction (mu pulled down, resid_big +0.79); the
   amortised flow regresses across prior-predictive contexts and, at the
   *misspecified/OOD* real observation, reverts toward a more generic posterior
   (mu 11.77, higher → less mortality → resid_big +2.03). I.e. the amortisation
   gap bites hardest exactly where robustness is needed (OOD data). O(1)
   inference is not free here.

Verdict on the whole GBI arc: **npe_student (likelihood-trained flow) remains
champion** — sharpest, near-nominal coverage, moderate bias — because its
likelihood target is genuinely more informative than any energy/MMD cost. GBI
(any cost; MCMC or amortised flow) traces a sharpness↔bias frontier that sits
*below* npe_student on both axes jointly; you can buy best-in-study large-event
calibration (npe_mmdw, +0.79) only by paying the worst CRPS, and the flow's
attempt to have both lands strictly inside the frontier. The residual
large-event bias is therefore not removable by the choice of loss, link,
error model, or inference target within this simulator — it is an
event-idiosyncratic / input-error limitation, as concluded before.

## Phase 4 — multivariate extension (mortality + displacement + buildDam)

Goal: match ODDRIN's full 19-parameter joint model, removing the last caveat
on the ABC-SMC comparison ("ABC conditioned on all three impacts, NPE on
mortality only").

### The ODDRIN joint model (Model.R / ODDobj.R, read 2026-08-07)
One shared latent damage D = I + V_ij + V_haz; three *nested* thresholds:
- `p_mort = Phi(D + eps_mort | Lambda2)`, Lambda2.nu ~ U(9.5, 13.5)
- `p_affected = Phi(D + eps_disp | Lambda1)`, Lambda1.nu ~ U(6.5, 10.5)
- `p_disp = max(p_affected - p_mort, 0)` — displacement is the GAP between two
  curves, not a separate fragility curve — then a **trinomial** draw
  (dead / displaced / remaining); population depletes by both between hazards.
- buildings: independent binomial on `nBuildings` with Lambda3 ~ U(6.5, 10).

Error structure (this is what "preserve the correlation" means):
- event level `eps_ev ~ MVN_3(0, D R D)`, D = diag(sigma_mort, sigma_disp,
  sigma_bd), R = equicorrelation with a single rho = `eps$hazard_cor` ~ U(0,1);
- local level: three exponential GRFs (same rho_h = 1) cross-correlated with
  the same R. ODDobj.R:440-442 writes this as a hand-rolled mixing of three
  iid fields; checked algebraically — unit variance, all pairwise correlations
  exactly rho, i.e. a (non-lower-triangular) square root of R. A standard
  Cholesky is distributionally identical.

ABC-SMC posterior over all 19 (weighted, step 252), for reference:
mu_disp 8.57+-0.73, kappa_disp 1.39+-0.27, mu_mort 12.46+-0.64, kappa_mort
1.52+-0.17, mu_bd 8.23+-0.99, kappa_bd 1.53+-0.48, tau 0.93+-0.44, sigma_mort
0.77+-0.17, sigma_disp 1.10+-0.26, sigma_bd 0.94+-0.31, **rho 0.64+-0.18**.
Contraction vs prior sd: rho 0.64 (well identified), displacement 0.5-0.7,
**mu_bd 0.98 — ABC-SMC learned essentially nothing about it from ~2.5e6 sims.**

### Step 1 — multivariate re-export  ✅ (scripts/export_multivariate.R)
The original export filtered `ODD@impact` to mortality (PythonSetup.R:591), so
none of the joint data was on the Python side. New script re-derives the
identical cell filter + polygon index mapping and writes NEW files only
(PythonSetup.R and the ODDRIN repo untouched):
`impactsMV.json`, `impact_totals_mv.feather`, `nBuildings.feather`,
`event_meta_mv.feather` (all in ODDobjects_feather/).

- Source objects: `ODDRIN/IIDIPUS_Input_Alternatives/Sept25/ODDobjects/`
  (identical to `NPE/EventObjects 1/ODDobjects/`). Read via readRDS + terra
  unwrap — no ODDRIN R code sourced at all except `retrieveTotalImpact`,
  copied and de-S4'd. PythonSetup.R's special cases for events 32 and 89 and
  the 2011-02-22 polygon override are reproduced.
- **Alignment: 169/170 events match the existing feather export exactly** (row
  count, hazard count, per-cell Population, hazMean1). Only EQ20130409IRN_6
  drifts (RDS has 1 hazard / 1255 cells vs the export's 2 / 1438) — its single
  polygon covers the whole event in the verified mortality export, so
  whole-event coverage is the faithful mapping and is special-cased.
- **Correctness check (outputs/export_mv_check.txt): the regenerated mortality
  polygons reproduce subnatImpacts.json for all 170 events.** The
  displacement/buildDam polygons come off the identical code path, so they
  inherit that verification. Python side: the mortality slice of
  `multi_observed_vectors()` is bit-identical to `observed_vectors()`.
- Loader added to data.py (purely additive — `Event`, cache/events.pt and
  every existing script are untouched): `ImpactObs`, `MultiImpact`,
  `load_multi_impacts_cached`, `multi_observed_vectors`, `multi_event_totals`.

### Data availability — the buildings channel is much weaker than expected

| impact | events (Tr/Te) | polygons | usable | nonzero | observed total |
|---|---|---|---|---|---|
| mortality | 170 (113/57) | 1225 | 1078 | 172 | 81,780 |
| displacement | 157 (106/51) | 200 | 193 | 174 | 14.1e6 |
| buildDam | 139 (90/49) | 1531 | 1017 | 334 | 5.38e6 |

("usable" = has cells AND, for buildDam, the event has an nBuildings layer.)

- **Displacement is effectively event-total data**: 142 of 157 events have
  exactly one polygon.
- **Only 70/170 events carry an `nBuildings` layer**, and only **57** (39
  train / 18 test) have both the layer and buildDam observations. Worse:
  **4.84e6 of the 5.38e6 observed damaged buildings (90%) sit on the 82 events
  with observations but no exposure layer** (incl. Nepal 2015 755k, Turkey
  2023 747k, CHN 2013 703k). The simulator structurally cannot produce
  buildDam there (R's DispX returns NA), so the usable buildings signal is
  ~0.54e6 buildings on 57 events. Consistent with ABC-SMC's near-prior mu_bd.
- Empty-index polygons: mortality 147 and displacement 7 all have observed = 0
  (as in Phase 0); **buildDam has 2 nonzero ones** (1 building each, both in
  EQ20131015PHL_16) — unreachable by the simulator, mask them.
- `nBuildings` is integer-valued (no fractional-count issue as with WorldPop).
- ODDRIN weights impact types by hand in the ABC score (`impact_weights`:
  mortality 7, displacement 1, buildDam 0.8). A likelihood-trained NPE needs
  no such weights — worth contrasting, given the Phase 2 (iv) finding that
  cost weighting is exactly what moves large-event bias.

### Step 2 — multivariate simulator (Gaussian errors)  ✅
`npe_oddrin/multisim.py::MultiImpactSimulator`, 19-param theta
(`config.MULTI_PARAM_NAMES` = the 12 mortality params UNCHANGED in place, then
sigma_disp, sigma_bd, rho, mu_disp, kappa_disp, mu_bd, kappa_bd;
`priors.MultiPrior`). Subclasses MortalitySimulator, so the vulnerability /
MMI-threshold / device machinery is shared and the `_extra_vuln_*` hooks still
work. Implementation notes:
- trinomial (deaths / displaced / remaining) as two conditional binomials, with
  R's renormalisation when p_mort + p_disp > 1 (rmultinom normalises; it does
  not truncate);
- 3 cross-correlated GRFs via `chol(R(rho))` mixed across the impact axis
  (einsum), i.e. one draw of `grf.draw(3B)` per event;
- probabilities computed one (B, J) channel at a time -- stacking (B, 3, J)
  triples the peak footprint on the 28k-cell events at GPU batch sizes;
- events without an nBuildings layer emit 0 damaged buildings; mask with
  `poly_usable_mask()` / the loader's `usable` flag.
- `poly` column order == `data.multi_observed_vectors()` (event -> impact ->
  polygon); `total` is (B, E, 3).

**Validation (legacy/phase4_sim_validation.py, outputs/legacy/phase4_sim_validation.txt)
— all five checks PASS:**
1. *Alignment*: simulator columns match `multi_observed_vectors()` on event,
   impact, empty and usable indices, for All/Train/Test; the mortality
   aggregation matrices equal the univariate simulator's for all 170 events.
2. *Correlation*: at rho = 0.644, recovered event-error correlations
   0.636/0.640/0.646 and local-field 0.657/0.648/0.647 (max error 0.013);
   per-channel sds match tau*sigma_k; each field still has exp(-h/rho_h)
   covariance (0.606 vs 0.607 at h=0.5, 0.370 vs 0.368 at h=1.0).
3. *Mortality invariance*: vs MortalitySimulator at theta_ref, 200 draws/side,
   median KS 0.060 (single-hazard) / 0.073 (multi-hazard), **0/170 rejected at
   1%**, mean log-mortality shift −0.0027. So adding displacement (which now
   also depletes the pool between hazards) leaves the mortality marginal
   intact — the univariate results carry over.
4. *R cross-validation of the NEW channel*: `outputs/legacy/r_crossval/*.csv` were
   produced by the original ODDRIN `DispX` at exactly `THETA_REF_MULTI` and
   also hold displacement totals. Python vs R displacement totals on the 8
   events: KS 0.080-0.130, **0/8 rejected at 1%**, log-means within 0.02-0.51
   (the wider spread than Phase 0's mortality check, 0.02-0.19, is on small
   events where the mean is tail-sensitive; the distributions themselves are
   indistinguishable).
5. *Predictive sanity* at THETA_REF_MULTI (randomised-PIT coverage):
   mortality resid −0.11 / cov90 0.87, displacement −0.11 / 0.83, buildDam
   −1.01 / 0.56. The buildings channel **over-predicts** at ABC's mu_bd = 8.23
   overall while under-predicting the large ones (y>100 resid +0.54) — the
   familiar small-vs-large split, and unsurprising given mu_bd is essentially
   unidentified in ABC-SMC.

Bank: `scripts/build_bank.py --variant multi` (dir `cache/simbank_multi`, seed
21000). Measured 7.8 sims/s on CPU vs 25 for base = **3.2x**, as predicted from
3 GRFs per event; on the RTX 4090 that scales to ~770 sims/s, i.e. ~80 s for
61 440 sims. Chunks are 7.1 MB per 512 sims -> **~0.86 GB** for a 61 440 bank
(2.5x the univariate). Use `--batch 256-512` on the GPU, not 1024: the FFT
working set is 3x per draw.

### Step 3 — multivariate NPE (conditioning + training)  — code ready
- `summaries.py`: `multi_polygon_features` (the 11 mortality features computed
  for EVERY impact's polygons, + `log_buildings` — building exposure sets the
  scale of a buildDam observation the way population sets a mortality one) and
  `multi_event_features` (13 + availability/exposure flags = 20).
- `embedding.py::MultiEmbedding`: polygon tokens carry an **impact-type
  one-hot**, so all three impact types live in one permutation-invariant set
  rather than three parallel networks; event_x has 3 masked totals channels.
  Kept a separate class from HierarchicalEmbedding because the latter's
  parameter names are baked into every saved univariate checkpoint.
- `npe.py`: `NPEModel(embedding=...)` override + `multi` flag through
  save/load. Verified npe_student / npe_subnat checkpoints still load
  unchanged (`multi` is absent in pre-Phase-4 files, so it defaults to False).
- `legacy/phase4_train.py`: 19-dim `ParamTransform(MULTI_UNIFORM_BOUNDS)`
  (11 bounded dims, not 4), metrics per impact type x {polygons, event totals}
  x {train, test}.

**Conditioning set** (Train events): 1756 columns, of which **1308 usable
tokens** — 499 mortality, 128 displacement, 681 buildDam — plus 113 events x 3
totals channels.

**Bug found by running it**: the totals channel was masked only by *existence*
of an observed total, not by whether the simulator can produce one. **73 of the
126 observed buildDam totals sit on events with no nBuildings layer**, where
the simulator emits a constant log(10) — feeding the flow an observation
unreachable at any theta, the same degenerate case the polygon `usable` mask
already excluded. It showed up as a nonsensical +5.0 mean residual on buildDam
event totals. Fixed at source: `multi_event_totals(events, multi)` now ANDs
availability with simulatability (126 -> 53 usable buildDam totals, 36 train /
17 test). Every consumer passes `multi`.

### Step 4 — first multivariate NPE (Gaussian, npe_multi, 61 440 sims)

Mortality on phase3 masks (directly comparable to the univariate table):

| model | ev CRPS | poly CRPS | poly cov90 | poly resid(y>100) |
|---|---|---|---|---|
| npe_subnat (control: Gaussian, mortality-only) | 0.3404 | 0.0594 | 0.928 | +1.62 |
| **npe_multi** (Gaussian, joint) | 0.3337 | 0.0582 | 0.93 | **+2.04** |
| npe_student | 0.3153 | 0.0573 | 0.931 | +1.29 |
| ABC-SMC | 0.3153 | 0.0585 | 0.934 | +1.86 |

CRPS ~2% better than the like-for-like control (plausibly seed noise; not yet
replicated), but **large-event bias got worse, +1.62 -> +2.04** — the worst of
any sharp model in the study. Joint conditioning bought nothing and cost the
tail.

**rho is inflated, and it is an inference artifact, not a data property.**
- posterior on REAL data: rho = **0.906 +- 0.064**, hard against its prior
  bound of 1 and 1.4 ABC-sds above ABC-SMC's 0.644 +- 0.184;
- posterior on the SIMULATED control (true rho = 0.644): **0.676 +- 0.167** —
  recovered correctly, and note the real-data sd is 2.6x TIGHTER, i.e. the
  flow is confidently wrong;
- **model-free check** (this is the load-bearing evidence). Simulate a
  pseudo-observation + 150 draws at the posterior-mean theta, vary only rho,
  and measure the cross-impact correlation of per-event residuals:

  | rho | mort-disp | mort-bd | disp-bd |
  |---|---|---|---|
  | 0.300 | +0.148 | +0.169 | +0.259 |
  | **0.644** | **+0.351** | **+0.338** | **+0.537** |
  | 0.906 | +0.507 | +0.524 | +0.858 |
  | **REAL DATA** | **+0.340** | **+0.332** | **+0.587** |

  The real data matches rho ~ 0.644 on all three pairs within 1 MC sd, and
  rejects 0.906 by 4-12 sd. ABC-SMC and the thesis are right; the NPE is not.

Notes that fall out of this:
- Residual correlation != rho: a residual is the latent error PLUS
  multinomial sampling noise, which attenuates it. Mortality (median event
  total = 2 deaths) attenuates hardest, displacement/buildings least — which
  is why disp-bd (0.59) sits well above mort-disp (0.34) in the real data
  *and* in the simulator at a SINGLE rho. The thesis's use of one rho is
  vindicated; three separate correlations are not needed.
- The thesis's quoted 0.57/0.61/0.67 are correlations of OBSERVED impacts
  (reproduced here as 0.69/0.55/0.73), generated mostly by the shared damage
  D = I + V. They are not rho and should not be compared to it directly.
- Mechanism for the mortality regression: buildDam contributes the most
  conditioning tokens (681 train vs mortality's 499) and fits worst
  (+1.10 mean residual at event-total level). Driving rho -> 1 makes the
  event error a single shared scalar that can lift all three channels
  together to cover that deficit — spending mortality's error budget on the
  buildings misfit. ODDRIN's ABC weights impacts 7 : 1 : 0.8 by hand, so the
  same misfit has ~9x less influence there.
- Structural reason ABC is more robust HERE: its acceptance criterion is a
  goodness-of-fit measure (simulated data must resemble observed under the
  energy score), so inflated rho/tau are rejected for over-dispersing the
  simulations. NPE never compares simulated to observed; at an OOD x_o the
  amortised flow simply extrapolates. Same amortisation gap the npe_srflow
  experiment found.
- buildDam by build_type: 'Buildings' observations resid +1.00 (n=42 nonzero)
  vs 'Houses' +0.34 (n=128) — consistent with houses being a subset of the
  nBuildings exposure count, but too small a subset to be the main story.

### Step 5 — fixes under test (keeping all three impacts)
Constraint set by the project: do NOT drop buildDam. Parity with ABC-SMC's
conditioning is the point of the phase, so the misfit gets fixed, not excised.

- **Per-impact pooling** (`MultiEmbedding`, done): polygon tokens are now
  pooled WITHIN each impact type and the three pooled vectors concatenated,
  instead of pooled over the mixed set. Previously an event's summary was
  dominated by whichever channel had the most polygons (EQ20131015PHL_16: 346
  buildDam vs 2 mortality). This is *structural balance*, not a reweighting —
  the target is still the posterior. Note the distinction from ODDRIN's ABC,
  which weights impacts 7 : 1 : 0.8 inside the energy score, and from the GBI
  variants, which change the target deliberately. A likelihood-trained NPE
  cannot take those weights without ceasing to approximate the posterior.
- **Student-t joint model** (`MultiStudentTSimulator`, done): 20 params
  (19 + nu ~ U(2,30)). One chi^2 mixing variable per event SHARED across the
  three impacts in each error block => elliptical => exactly the **t-copula**
  with correlation matrix R, so rho is preserved and tail dependence is
  gained. W_ev and W_loc are separate draws, matching the univariate
  StudentTSimulator so npe_multi_t stays comparable to npe_student.
  Motivation beyond the copula: a per-event scale gives the model a way to
  explain an event that surprises it across the board WITHOUT driving rho to
  1, which is the pathology diagnosed above.
- Bank variant `multi_t` (`cache/simbank_multi_t`, seed 23000).
  `legacy/run_phase4.sh` runs the whole programme.

### Step 6 — results at 245,760 sims, and SBC

Mortality on phase3 masks (comparable to the univariate table):

| model | ev CRPS | ev big | poly CRPS | poly big |
|---|---|---|---|---|
| ABC-SMC | 0.3153 | +1.62 | 0.0585 | +1.86 |
| npe_subnat (61k, mort-only) | 0.3404 | +1.20 | 0.0594 | +1.62 |
| npe_student (61k, mort-only) | 0.3153 | +1.02 | 0.0573 | +1.29 |
| npe_multi (61k, pooled-mixed) | 0.3337 | +1.62 | 0.0582 | +2.04 |
| npe_multi_v2 (61k, per-impact pooling) | 0.3682 | +1.67 | 0.0674 | +2.35 |
| npe_multi_245k | 0.3409 | **+0.81** | 0.0663 | +1.36 |
| npe_multi_t_245k | 0.3407 | +1.10 | 0.0622 | +1.55 |

- **Per-impact pooling cost sharpness.** Clean test (same 61k bank, embedding
  the only difference): poly CRPS 0.0582 -> 0.0674, poly big +2.04 -> +2.35.
  It did move rho the right way (0.91 -> 0.82), the only fix that did. Likely
  mechanism: pooling per impact triples the event net's input width, so 61k no
  longer suffices.
- **The 4x budget bought bias, not sharpness.** At fixed embedding (v2 ->
  245k): ev big +1.67 -> +0.81 (best large-event calibration of any model in
  the study, beating ABC-SMC and npe_student), poly big +2.35 -> +1.36, while
  poly CRPS barely moved (0.0674 -> 0.0663). The bias<->sharpness frontier
  again, reached by a third route.
- rho stays wrong everywhere: 0.91 / 0.82 / 0.90 / 0.86 vs the 0.644 that both
  ABC-SMC and the model-free residual diagnostic support.
- New pathology: in npe_multi_245k, mu_bd = 6.79 +- 0.27 sits on its LOWER
  prior bound (6.5) and sigma_bd = 0.37 +- 0.07 near its lower bound (0.2).
  With tau still ~1.9 (bound 2.0), three of nineteen parameters are railing.

**SBC (legacy/phase4_sbc.py, M=200, S=250) — all three models PASS.**
Aggregate coverage 0.495/0.791/0.884/0.934 (Gaussian 245k),
0.505/0.798/0.897/0.937 (Student-t), 0.493/0.791/0.890/0.939 (v2), against
nominal 50/80/90/95 — matching the univariate npe_subnat (0.503/0.792/0.886/
0.937). The 2-4 "borderline" flags per model are all p in 0.02-0.05 with none
below 0.01; across ~117 tests that is exactly what chance produces.

Consequences:
- **rho is learnable**: contraction 0.43-0.49, rmse 0.12-0.15 vs prior sd
  0.289, cov90 0.90-0.93, ranks uniform. So **rho = 0.9 on the real data is
  misspecification, not an inference failure** — which settles the fork and
  points at RNPE rather than a reparameterisation.
- Same for the railing parameters: tau (contraction 0.37), mu_bd (0.42),
  sigma_bd (0.42) all recover cleanly on simulated data.
- **nu is essentially unidentified**: contraction 0.889, rmse 7.04 vs prior sd
  8.08. Even well-specified, the data barely constrains the tail weight — so
  the t model's nu = 20.6 +- 6.2 is mostly prior, explaining why the t-copula
  behaved much like the Gaussian. TODO: check whether the univariate
  npe_student has the same problem (its nu = 18.6 +- 7.4 is also ~ prior sd);
  if so, its advantage came from prior-averaged heavy tails, not a learned
  tail weight, and the Phase 2 claim needs qualifying.
- More sims genuinely improved identification (contraction v2 -> 245k: b_SHDI
  0.82 -> 0.65, b_EQFreq 0.86 -> 0.62, mu 0.64 -> 0.49) while poly CRPS did
  not move — direct evidence that the predictive bias is misspecification-
  bound, not budget-bound, even for the plain NPE.

### Step 7 — multivariate RNPE (legacy/phase4_rnpe.py)
Summaries per train event: [log total x 3, log top-polygon x 3] = (E, 6),
zeroed where unusable, and the marginal flow fitted over the **510 usable dims
of 678** (mortality 113 totals + 113 top-polys, displacement 103 + 106,
buildDam 36 + 39) — structurally-constant columns would waste flow capacity
and give the denoiser nothing to flag. Stages are cached independently
(summary NPE and marginal flow need the bank, so they run on the pod; the pCN
denoising and evaluation need only the caches, so they run locally).

Also answers the budget question directly: `--ladder 30720,61440,245760`
trains ONLY the marginal flow at each size and reports held-out -log p(s).
Rationale for expecting a difference between methods: GBI's bottleneck is the
*target* (its cost net already hit r = 0.999 against Monte-Carlo at 61k, so
more sims cannot sharpen a flat cost surface), whereas RNPE's is a 500-dim
*density estimate*, which genuinely can be simulation-starved.

### BUG (2026-08-10): degenerate RNPE summaries — affects the published rnpe row

Caught by the marginal-flow ladder returning **val = −568** at 30 720 sims. A
negative −log p over 500-odd dims means average log-density ≈ +1.1 per dim
where a standardised Gaussian gives −1.42; the flow was not fitting well, it
was diverging.

Cause: **the top-polygon summary is identically equal to the total whenever an
event has a single polygon covering it** — max-polygon ≡ total by construction,
in every simulation and in the observation. Measured:
- multivariate: **186 of 252** (event, impact) pairs with a total, i.e. ~186 of
  510 summary dims were exact duplicates (68/113 mortality, 96/103
  displacement, 30/36 buildDam train events have exactly one usable polygon);
- **univariate `rnpe`: 67 of 113 events, i.e. 67 of 226 dims (30%)**.

A duplicated coordinate makes p(s) degenerate (supported on a lower-dimensional
subspace), so the flow's log-likelihood is unbounded above and the
spike-and-slab denoiser has no well-defined target — flagging one twin and not
the other is incoherent. **The `rnpe (pCN)` row in the 17-model table was
produced this way and should be regarded as provisional until re-run.**

Fix (both scripts): drop the redundant top-polygon copies, detected
*empirically* from the bank rather than structurally — the ">= 2 polygons"
rule misses nested polygons, where an event has two polygons one of which still
covers the whole event (1 such case in the multivariate summaries). After the
fix the multivariate summaries are **315 usable dims of 678** and the ladder
behaves properly (256 sims 282.2 -> 512 sims 162.7, decreasing and positive).
`phase2_rnpe.py` reconstructs the dropped dims from their twin when feeding the
summary NPE, so the conditioning vector it sees is unchanged.

Re-running the univariate RNPE is a decision, not just a rebuild: it changes a
reported number in the Phase 3 table.

**Second cause, found after the de-duplication did NOT fix the ladder:** the
summaries are log(count + 10) of INTEGER counts, i.e. discrete, with a large
atom at count = 0. Measured on the univariate bank (20 000 sims, 159
de-duplicated dims): median dimension puts **42%** of its mass on a single
value and **50 of 159** dimensions put more than 50% there. A continuous
density fitted to atoms is unbounded above, so the flow spikes on them.

Fixed by **dequantisation** (Theis et al. 2016), `rnpe.dequantise`: model
count + u with u ~ U(0,1), whose expected log-density lower-bounds the true
discrete log-likelihood. Applied to bank and observation alike in both
phase2_rnpe.py and phase4_rnpe.py.

Convergence check (same seed/data, 80 epochs, val at 20/40/60/80):

| | 20 | 40 | 60 | 80 |
|---|---|---|---|---|
| raw (discrete) | −160.3 | −209.0 | −223.6 | −240.7 |
| dequantised | −139.6 | −147.9 | −150.7 | −146.0 |

Raw keeps descending with no plateau — unbounded, and where training stops is
set by the patience counter, not the data. Dequantised converges by epoch ~40
then mildly overfits (what early stopping is for).

**Note on reading the ladder: a NEGATIVE −log p is not itself pathological.**
For a zero count the dequantised summary spans log 11 − log 10 = 0.095, so its
density is ~10.5 (log ≈ +2.35), and standardising by the per-dim sd (median
2.96) adds a further +1.09 — a converged flow can legitimately reach ~+3.4 per
dim. The diagnostic is bounded-vs-unbounded (does it plateau?), not the sign.

Consequence for the published row: the univariate rnpe marginal flow was early-
stopped on a divergent objective, so its stopping point was arbitrary. Combined
with the 30% duplicate dims, `rnpe (pCN)` needs re-running before use.

### Answered: are GBI / RNPE handicapped by the simulation budget?

Marginal-flow budget ladder (multivariate summaries, 316 usable dims, after
the de-duplication + dequantisation fixes; held-out -log p(s), lower better):

| bank | val | gain |
|---|---|---|
| 30,720 | −127.6 | — |
| 61,440 | −160.2 | +32.6 over one doubling |
| 245,760 | −205.7 | +45.5 over two doublings (~22.8 each) |

**RNPE: yes, budget-limited.** The density estimate is still improving at 4x
the original budget — decelerating (32.6 -> ~22.8 per doubling) but far from
flat; another doubling would still buy ~20 nats. So the published `rnpe` row
was handicapped twice: degenerate summaries AND a starved p(s).

**GBI: no.** Its cost network already reached r = 0.999 against a 40-sim Monte
Carlo energy score at 61k. The bottleneck is the *target* (a shallow cost
surface gives a diffuse generalized posterior at coverage-calibrated beta),
not the estimate, and no amount of simulation sharpens a flat surface.

The general rule this instantiates: methods bottlenecked by a density or
regression *estimate* are budget-sensitive; methods bottlenecked by the
*definition of the target* are not.

Caveat on interpretation: a better p(s) need not mean better predictions. SBC
showed parameter contraction improving markedly from 61k to 245k while poly
CRPS did not move at all. Expect the payoff as *more selective flagging*
(a small interpretable set of incompatible dimensions) rather than better
CRPS. Minor confounds: each rung uses its own held-out split, and larger rungs
take more gradient steps per epoch.

### Copula design note (for the Student-t multivariate model)
`npe_student` already uses a scale mixture (`eps = sigma * t_nu`,
`xi = tau*sigma*Z*sqrt(nu/W)`). Extending with **one shared W per event**
across all three impacts gives a multivariate-t: t_nu marginals and exactly
the **t-copula** with correlation matrix R — Pearson correlation preserved at
rho for nu > 2, plus upper-tail dependence (joint extremes). Drawing an
*independent* W per impact attenuates the correlation to rho*r:

| nu | 3 | 5 | 10 | 18.6 | 30 |
|---|---|---|---|---|---|
| attenuation r | 0.64 | 0.85 | 0.94 | 0.97 | 0.98 |
| t-copula tail dep. at rho=.64 | 0.41 | 0.30 | 0.15 | 0.05 | 0.01 |

So shared-W is the right default (same cost, exact rho, correct tails), but at
the mortality-only fitted nu ~ 18.6 the constructions differ by ~3% — report
the joint nu posterior before claiming the copula does heavy lifting. Full
generality (per-impact nu via a grouped t-copula) is cheap at event level but
should be avoided on the *fields*: a scipy inverse-CDF round-trip per draw
kills the CUDA path (cf. npe_robit) and a non-elliptical per-cell copula
distorts the field's Pearson covariance away from exp(-h/rho_h).

## Overall conclusions / next steps

1. Failure fully diagnosed: low-MMI small-count contamination (Phase 1
   table names the polygons) + machinery confirmed calibrated (SBC).
2. Success criterion (match ABC-SMC calibration at ≤10% of simulations) met
   at 2.4% budget with the plain fixed-stack NPE already; the contamination
   observation model adds interpretable detection (π_c ≈ 2%, λ_c ≈ 4.6) and
   the best polygon-level scores.
3. Remaining gap shrunk by Student-t errors (+1.15/+1.40 vs ABC-SMC's
   +1.62/+1.86) but not closed. Candidate follow-ups: combine Student-t
   latent errors WITH the contamination channel (they fix different ends:
   t-tails the large events, contamination the small spurious counts);
   multiplicative reporting error for large counts; per-polygon
   contamination probability tied to intensity/exposure covariates.
4. R↔Python simulator cross-validation now DONE and passing (see Phase 0),
   which also removes the "different simulator" caveat from the Phase 3
   ABC-SMC comparison: the two implementations produce statistically
   indistinguishable mortality predictives at θ_ref. Remaining caveats on
   the ABC-SMC comparison: joint-impact conditioning and checkpoint step.

- `abcsmc_start_step_...` parsed with the `rdata` package: 1034 particles ×
  19 params × 300 steps; last filled step 252, ESS 621.
- **Mortality mapping verified** against ODDRIN Model.R (mortality=Lambda2;
  `D_Mort <- pnorm(..., Omega$Lambda2$loc ...)`): ours [σ,τ,μ,κ,PDens,SHDI,
  GNIc,Vs30,EQFreq,night,first,n×f] = ABC indices [7,6,2,3,11,12,13,14,15,
  17,16,18]. Fingerprint check: all bounded params inside their priors under
  this mapping only.
- Caveat for the comparison: ABC-SMC conditioned on all three impact types
  jointly (and the R simulator); NPE on mortality only. All predictives are
  generated through the fixed Python simulator (legacy/phase3_eval.py).

## Phase 5 — four new inference methods (2026-08-13)

Four papers, assessed against this project's specific diagnosed failure (large
events underpredicted at the tail; amortisation degrades at the OOD real
observation) and then implemented. Nothing here has been *run* at full budget
yet — this entry records the design, the honest applicability assessment, and
the verification that the code is correct. Run with `legacy/run_phase5.sh`.

### Reproducibility bug found and fixed (affects earlier phases too)

`CirculantEmbeddingGRF.sample()` draws fields two at a time (real and imaginary
parts of one complex FFT) and carries the spare over in `self._pending`. That
makes the sampler **stateful across calls**, so `torch.manual_seed(k)` alone
does NOT pin `sim.simulate()`: whether a call starts from the buffer or from a
fresh FFT depends on how many odd-sized draws happened earlier in the process.

Demonstrated: same seed, same theta, two calls separated by unrelated
simulations → `max abs diff 12.16` on log(y+10). Nothing is biased (a buffered
field is a perfectly good independent draw) and the marginal law is unchanged
(mean 3.180 vs 3.091 on that check), but "same seed ⇒ same numbers" silently
fails. Every script that seeds with a bare `torch.manual_seed` before
`sim.simulate(...)` — `phase2_*`, `phase3_eval.py`, `phase4_*` — is affected in
the sense that its numbers are not exactly reproducible on re-run.

Fix: `reset()` on all three GRF samplers, `MortalitySimulator.reset_rng_buffers()`,
and `simulate(..., seed=)` now clears the buffers as well as seeding. **Passing
`seed=` is now the only reproducible route**; a bare `manual_seed` is not.
Phase 5 code passes `seed=` everywhere. Verified: with the fix, reproducible;
without it, not.

### (a) Rényi Neural Processes (Wang, Zhao & Bonilla, ICML 2025) — ADAPTED

Assessment: the literal method does **not** apply. RNP's mechanism is
decoupling a neural process's conditional prior q(z|context) from its posterior
q(z|context,target); our NPE has no latent z, no context/target split and no
coupled prior. What transfers exactly is their ML-side objective (Eq. 9–12):
replace the forward KL by the Rényi divergence of order α. For NPE this is a
log-sum-exp over the minibatch whose gradient is ordinary NPE **reweighted**:

    s_i = softmax_i((1 - alpha) * log q_phi(theta_i | x_i)),   grad = -sum_i s_i grad l_i

α = 1 is exactly ordinary NPE (so the sweep contains its own control); α < 1
upweights pairs the flow already fits (robust end); α > 1 upweights the ones it
fits worst.

**Why α > 1 is the interesting direction here, and α < 1 probably is not**: the
bank is simulator-generated, so it contains no outliers to be robust against —
α < 1 addresses a problem this project does not have. What the project does
have (see "Scoring-rule-trained flow", finding 3) is amortisation degrading at
the OOD real x_o because the flow spends capacity on the bulk of the prior
predictive. α > 1 puts weight on exactly the contexts it currently fits worst,
which are the tail contexts nearest the real data. That is the testable
mechanism.

Implementation note: the naive form of the objective divides two nearly-equal
quantities by a small number and loses every float32 digit as α → 1 (the error
in `log B` alone becomes O(0.2) after dividing by 1e-6). `renyi.renyi_loss`
uses the algebraically identical **centred** form; the gradient is provably
unchanged, so it is a pure conditioning fix. Watch the reported weight ESS: at
α = 1.5 on a smoke run it was ~10/256, i.e. the gradient is carried by a
handful of pairs.

Code: `npe_oddrin/renyi.py`, `legacy/phase5_renyi.py`.

### (b) Amortised cost estimation v2 (Gao, Deistler & Macke 2023)

What v1 did and found is in "Phase 2 fix (iv)" above; in one line, the
amortisation is excellent (r = 0.983–0.999) but the *target* is shallow, so the
coverage-calibrated posterior is diffuse, and more simulations do not help.
v2 (`npe_oddrin/ace.py`, `legacy/phase5_ace.py`) makes four changes, each
aimed at a specific one of those findings:

1. **Per-event cost head.** v1 emitted one already-weighted scalar, so "plain"
   and "size-weighted" needed two separate trainings and no other weighting was
   reachable. `PerEventCostNet` emits c_psi(θ, x_o)_e from the event-level
   tokens of the embedding, so any weighting is a dot product at inference
   time — and it is what makes the MMD posterior bootstrap possible at all.
   It also gives the regression E targets instead of 1 per simulation.
2. **Multi-bandwidth kernel.** The diagnosis for the MMD variants' poor CRPS was
   saturation. A mixture k = (1/L) Σ_l exp(−d²/2h_l²) with h_l = median ×
   (1/8, 1/4, 1/2, 1, 2) stays bounded — so the robustness argument survives —
   but the short bandwidths restore curvature near the data. `--bw-scales 1.0`
   reproduces v1's kernel, which is the ablation that isolates this change.
3. **J-draw U-statistic labels.** v1 used the minimal J = 2. J draws average
   J(J−1)/2 cross terms, cutting label variance ~J²/4 for (J−2) extra sims per
   theta — ~25 s per extra draw of a 61k bank on the 4090.
4. **β by held-out CRPS** rather than coverage (v1's criterion picked a
   near-prior β = 0.01 for the plain energy cost). Coverage is still reported.

Verified: at J = 2 the new per-event energy label reproduces `gbi.py`'s
two-draw form **bit-for-bit** (max abs diff 0.00e+00), and both scoring rules
return exactly the right degenerate value when one draw equals the observation
(energy 0, kernel −1).

### (c) MMD Posterior Bootstrap (Dellaporta, Knoblauch, Damoulas & Briol, 2022)

**This is the one that most directly attacks the documented weakness.** The GBI
arc's problem is not the cost estimate but Gibbs-tempering a shallow surface: at
a coverage-calibrated β the posterior is diffuse, so the best large-event
calibration in the study (npe_mmdw) came with the worst CRPS. The posterior
bootstrap has **no temperature** — each replicate contributes an argmin and the
spread comes from randomising the data weights, so the posterior is only as wide
as the M-estimator's sampling variability. If our frontier is an artefact of
tempering, MMD-PB should sit above it; if it is intrinsic to the MMD, MMD-PB
lands on it. Either answer is informative and it costs no new simulations.

Two deliberate departures from the paper, both to be stated in the write-up:

1. **Non-iid data.** Their Standing Assumption 2 is x_1:n iid, which is what
   gives DP conjugacy. Our "data points" are the 113 training EVENTS, each with
   its own exposure grid and polygon partition, so P_theta differs per event —
   independent but not identically distributed. What survives is the weighting
   construction: randomising the empirical weights on a sum-of-losses is the
   loss-likelihood bootstrap of Lyddon, Walker & Holmes (2019), valid for
   independent non-identically-distributed contributions. So this is
   DP-flavoured but justified as a weighted M-estimator bootstrap.
2. **Non-differentiable simulator.** The paper minimises the MMD by SGD through
   a reparameterised G_theta(u); ours samples Binomial counts, so there is no
   pathwise gradient. The fix is to reuse the ACE network as a smooth
   differentiable surrogate — **which is why (b) had to come first**. All B
   replicates are optimised as one batched tensor: measured 54–131 draws/s even
   on CPU, i.e. the bootstrap is essentially free.

Θ is taken to be the effective prior support (uniform dims by the logit
transform; Laplace betas boxed at |b| ≤ 1.5, which excludes 5e-4 of the prior)
because NPL replaces the prior with the centering measure and nothing else
constrains them. α = 0 (the paper's own default) is the Bayesian bootstrap;
α > 0 mixes in T prior-predictive pseudo-events. `validate_against_simulator`
checks the argmin against a Monte-Carlo score.

Code: `npe_oddrin/mmdpb.py`, `legacy/phase5_mmdpb.py`.

### (d) Amortised generalized Bayes via NPE (Sun, Nicholls & Lee, ICML 2026)

Targets the **power posterior** π(θ)p(x|θ)^β — likelihood tempering, fitted by
forward KL. That is a genuinely new axis here: `gbi.py`/`ace.py` temper a
*scoring rule*, `srflow.py` fits that Gibbs target by *reverse* KL. Since the
study's champion (npe_student) is a likelihood-trained flow, β < 1 is the
robustness dial for that family and the project had no way to turn it.

**Route B (SNIS-weighted NPE) is the right route here; Route A is not, and the
reason is worth recording.** Route A synthesises tempered (θ,x) pairs by
annealed Langevin on a learned joint score. Our x is a ~1200-dimensional vector
of *discrete* log-counts with a large atom at zero, so Langevin in x-space
produces points nowhere near the simulator manifold. It is implemented, but on
the per-event SUMMARY space (log total, log largest polygon; 226 dims), which is
well posed — so its rows are comparable to the `rnpe` summary-conditioned rows,
not to the fully-conditioned ones. The identity that makes one learned score
serve every β is
`grad log[pi(z) p(s|z)^beta] = (1-beta) grad log pi(z) + beta grad log p(z,s)`;
the analytic prior score is verified against autograd to 1.2e-07.

Route B needs p(x|θ), so the paper offers NLE (m(x)=1) or NRE
(m(x)=p(x)^{1−β}, weights ∝ r(θ,x)^{β−1}) instantiations. An NLE over 1200
discrete dims is hopeless, so this uses NRE. Two weightings are provided:

- `--weights global` — faithful to the paper: weight the DIAGONAL bank pairs by
  r(θ_i,x_i)^{β−1}, normalised globally per β.
- `--weights conditional` (default, **ours**) — for a fixed context x_j the
  target is π(θ)p(x_j|θ)^β and the bank's thetas are exactly prior draws, so
  with proposal π the weight is r(θ,x_j)^β, normalised *within* that context.
  This cancels the x-specific log p(x) term that makes the global weights
  degenerate in high dimension. Both estimate the same forward KL.

`--ess-only` prints both ESS curves before committing GPU time, which turns
"the global weights will collapse in 1200 dimensions" from an assumption into a
measurement. Ionides (2008) truncation is applied by default.

Code: `npe_oddrin/powerpost.py`, `legacy/phase5_powerpost.py`.

### Comparison harness

`legacy/phase5_compare.py` discovers every `phase{2,4,5}_*_posterior.parquet`,
adds ABC-SMC, pushes each posterior through **its own** error model (including
the 19/20-param multivariate ones, scored on the univariate mortality masks)
and recomputes every metric with one code path, seed and predictive size — so
no number is copied from an earlier run. Emits `phase5_comparison.{csv,md,txt}`
plus the bias↔sharpness frontier, PIT histograms, parameter marginals and a
CRPS-vs-budget plot.

**Validated against ground truth**: at `--n-pred 1000` it reproduces the
published Phase-3 table exactly — npe_student 0.3153 / 0.0573 / cov90 0.931 /
resid_big +1.29, npe_subnat 0.3404 / 0.0594 / 0.928 / +1.62. A full-discovery
run scored 26 models without error.

Note when reading its output: CRPS from a small ensemble is biased upward, so
`--n-pred` must be held fixed across rows (1000 is the published setting).

## Phase 7 — two-scale local error field (2026-08-13)

### The diagnostic that motivated it (verified this session)

Recomputed sigma/tau over every saved posterior plus ABC-SMC
(`load_abcsmc_posterior`, 4000 draws). The railing is in **tau, not sigma** —
sigma goes DOWN — and the right way to read it is the variance decomposition:

| model | sigma | tau | sigma*sqrt(1+tau^2) | tau^2/(1+tau^2) |
|---|---|---|---|---|
| ABC-SMC | 0.772 | 0.921 | **1.041** | **0.43** |
| npe_subnat | 0.492 | 1.758 | **0.990** | **0.75** |
| npe_student | 0.468 | 1.676 | 0.904 | 0.73 |
| npe_multi_245k | 0.514 | 1.861 | 1.081 | 0.77 |
| npe_multi_t_245k | 0.499 | 1.925 | 1.081 | 0.79 |
| npe_total (totals only) | 0.642 | 0.911 | 0.868 | 0.41 |
| rnpe (summaries only) | 0.696 | 0.866 | 0.920 | 0.39 |
| PRIOR | 0.853 | 1.000 | 1.261 | 0.447 |

- **The total latent sd is conserved at ~1.0 across every method.** What differs
  is the SPLIT: the polygon-conditioned NPEs put 73-79% of the latent variance
  in the local field against ABC-SMC's 43%. Not more noise — the same noise at
  a smaller spatial scale.
- The split tracks the **conditioning set**, not the error model: the two
  models that never see within-event polygon structure (`npe_total`, `rnpe`)
  sit at 0.41/0.39, i.e. ABC-SMC's value. Caveat: `rnpe` differs from
  `npe_subnat` in both conditioning set AND error model, so its relaxation
  cannot be credited to the denoising without a controlled run.
- **ABC-SMC does not "get tau right" — it barely learns tau.** Posterior sd
  0.431 against a prior sd of 0.577 (contraction 0.75), centred at the prior
  mean 1.0. Its sigma IS informed (sd 0.167 vs 0.375). The NPEs' tau sd of
  0.14-0.28 is a confident answer that happens to be a corner.
- **Trap for the write-up:** the prior mean (sigma 0.853, tau 1.000, share
  0.447) sits essentially on top of ABC-SMC (0.772, 0.921, 0.425). The whole
  GBI/MMD/srflow family and `pilot` reproduce the prior to two decimals in
  both mean and sd, so their apparent agreement with ABC-SMC on sigma/tau
  carries no information. Check distance-from-prior before claiming agreement.

Mechanism, with the Phase 1 output as evidence: at theta_ref, 66.7% of
nonzero-mortality polygons with max MMI < 5 and 18.8% at MMI in [5,6) sit above
the conditional predictive, against 0% above MMI 7. Covering an isolated
low-MMI polygon inside an otherwise well-fitting event needs a LOCALISED
positive excursion; sigma (event-wide) cannot supply one without wrecking the
event total, so only tau can — and with rho_h pinned at 1 degree the field is
too smooth to localise, so amplitude runs to the bound while sigma drops to
keep sigma*sqrt(1+tau^2) at ~1. Classic amplitude-range confounding.

Measured polygon scales (1078 non-empty polygons): sqrt(n_cells)*CELL_RES
median **0.241 deg**, sqrt(bbox area) median **0.691 deg**. At rho = 1 deg two
points 0.241 deg apart correlate **0.786**; at rho = 0.15 they correlate 0.201.

### The model under test

`npe_oddrin/twoscale.py`: xi_j = tau*sigma*(sqrt(w) Z_short,j +
sqrt(1-w) Z_long,j), w ~ U(0,1), rho_short = 0.15 deg (default), rho_long =
RHO_H = 1 deg. Unit-variance for every w, so w is a pure SHAPE parameter and
w = 0 recovers the current model exactly — `npe_subnat` and `npe_student` are
exact null models. Two variants: `npe_twoscale` (13 par) and `npe_twoscale_t`
(14 par, nu at 12, w at 13).

GRF validated (`legacy/phase7_grf_check.py`, 1500 draws on EQ20230206TUR_169,
28,221 exposed cells): mean marginal variance 0.995-0.999 for w in
{0, .25, .5, .75, 1}; max |empirical - target covariance| 0.003-0.005 against
Monte-Carlo noise 0.052; both circulant embeddings PSD. Cost 1.5x a
single-scale draw (367 vs 548 fields/s), because the short-range embedding is
smaller than the rho=1 one.

Read `phase7_<name>_control.png` FIRST — it conditions on simulated data at
known w in {0.1, 0.5, 0.9}. If those do not separate, w is unidentified and the
real-data w means nothing. Historical launch command:
`PY=python ./legacy/run_phase7.sh` (see REMOTE_GPU.md section 8).  Completed
negative results follow immediately below.

### Bug found in passing
`phase5_compare.py` globbed `phase{2,4,5}` while `_phase5.finalize`'s docstring
claimed `phase{2,4,5,6}` — so every Phase 6 model was silently missing from the
comparison table. Added "7" (registered properly); left "6" out with a comment,
because `npe_contamx` (16 par) and rnpe's `*_nonrobust` rows have no registry
entry and would be scored through the plain 12-param Gaussian simulator.

### Phase 7 results — w is not identified from mortality data (NEGATIVE)

Trained at 61,440 sims each on the pod. **The headline is a null result, and the
control had to be fixed before it could be read.**

**The control was vacuous as first written.** It generated its simulated data at
`THETA_REF`, whose tau = 0.3325 — a local variance share of only
tau^2/(1+tau^2) = **0.10**. w reshapes the local field, so asking whether the
data pins w at a theta where that field is 10% of the latent variance answers
nothing. Fixed: `--control-theta posterior` (now the default) uses the model's
own posterior mean, where tau = 1.42-1.63 and the local share is 0.67-0.73.
Also fixed: `--control-reps` (3 was too few — two runs of the same command
disagreed on whether the Student-t model showed any signal, ratio 0.4 vs 2.8),
the unseeded `model.sample` that made those runs differ at all, and a
contraction figure computed from replicate-POOLED draws, which mixes posteriors
centred at different places and so overstated the spread.

With 10 replicates per w, seeded, at a posterior-realistic theta:

| model | slope of E[w\|x] on true w | r | w contraction | verdict |
|---|---|---|---|---|
| npe_twoscale (Gaussian) | **0.150 ± 0.052** | 0.48 | 0.90 | weak but nonzero (~3 sd) |
| npe_twoscale_t (Student-t) | **0.003 ± 0.021** | 0.03 | 0.98 | **no information at all** |

(slope 1.0 = w fully recovered, 0.0 = none). Every other parameter recovers
normally in the same runs — contraction 0.27-0.88, all blue on the control
panel — so this is specific to w, not a broken flow. In `npe_twoscale_t` both
`nu` and `w_short` are uninformed, consistent with the Phase 4 finding that nu
is essentially unidentified.

**Real-data posteriors (both are therefore ~ prior in w):**

| model | sigma | tau | sd_total | local share | w | half-range |
|---|---|---|---|---|---|---|
| npe_subnat | 0.492 | 1.758 | 0.990 | 0.750 | — | 0.693 |
| **npe_twoscale** | 0.571 | **1.626** | 1.074 | 0.715 | 0.713 ± 0.234 | 0.185 |
| npe_student | 0.468 | 1.676 | 0.904 | 0.725 | — | 0.693 |
| **npe_twoscale_t** | 0.626 | **1.420** | 1.065 | 0.645 | 0.558 ± 0.274 | 0.261 |
| ABC-SMC | 0.772 | 0.921 | 1.041 | 0.425 | — | 0.693 |

P(tau > 1.8): npe_subnat 0.509 -> **npe_twoscale 0.305**; npe_student 0.429 ->
**npe_twoscale_t 0.163**. sigma rises toward ABC-SMC's 0.772 in both.

**But that tau movement is not evidence for the diagnosis.** With w sitting on
its prior, the model is marginalising over w ~ U(0,1), i.e. running a field that
is much bumpier *in prior expectation* than rho = 1 (E[half-range] at w = 0.5 is
0.235 deg against 0.693). Less amplitude is then needed to produce the same
within-event heterogeneity. So tau comes off the bound because of the PRIOR on
w, not because the data chose a short range. The experiment is **inconclusive
about the original question**, not confirmatory.

Test-set predictive, unchanged within noise:

| model | ev CRPS | poly CRPS | poly resid_big |
|---|---|---|---|
| npe_subnat | 0.3404 | 0.0594 | +1.62 |
| npe_twoscale | 0.3374 | 0.0599 | **+1.37** |
| npe_student | 0.3153 | 0.0573 | +1.29 |
| npe_twoscale_t | 0.3208 | 0.0599 | +1.50 |

Another point on the same bias<->sharpness frontier: the Gaussian variant buys
big-polygon bias (+1.62 -> +1.37) at no CRPS cost, the t variant loses it
(+1.29 -> +1.50). Neither is a breakthrough.

**Why w is unobservable, and it was predictable.** Phase 4 already established
that a residual is the latent error PLUS binomial sampling noise, and that
**mortality attenuates hardest** because the counts are tiny (median event total
= 2 deaths) — which is why disp-bd residual correlation (0.59) sits far above
mort-disp (0.34) at a single rho. The same attenuation destroys the field's
spatial SIGNATURE while leaving its AMPLITUDE visible: tau contracts to
0.69-0.73 in these very control runs, w does not contract at all.
**Amplitude is identified, shape is not.**

**The amplitude<->range trade-off is real but an order of magnitude too shallow
to explain the railing** (measured from the saved posterior draws, 2026-08-13):

| model | corr(tau, w) | E[tau \| w low quartile] | E[tau \| w high quartile] | corr(sigma, tau) |
|---|---|---|---|---|
| npe_twoscale | -0.170 | 1.672 (half-range 0.334 deg) | 1.564 (0.109 deg) | **-0.687** |
| npe_twoscale_t | -0.245 | 1.522 (0.499 deg) | 1.309 (0.119 deg) | **-0.683** |

Tripling the field's bumpiness buys dtau = -0.11 (Gaussian) / -0.21 (t).
Reaching ABC-SMC's 0.921 needs -0.71, i.e. a half-range change of ~1.5 deg --
wider than the parameter's whole range. Meanwhile the sigma<->tau ridge is 4x
stronger. Caveat: w is ~ prior, so this is the fitted joint's implied
trade-off, not a data-driven one; it is still the right first-order read.

**Why the two effects cancel, which is the structural reason.** You never
observe the field, only its average over each polygon:
Var(xi_bar) = tau^2 sigma^2 n^-2 SumSum C(h_ij). So rho enters ONLY through a
size-dependent shrinkage factor multiplying tau -- hence the confounding -- and
the two consequences of shortening rho pull opposite ways: it decorrelates
neighbouring polygons (the wanted localisation) but also crushes the
within-polygon average variance (aggregation kills short-range noise), forcing
tau UP at fixed heterogeneity. Prediction worth checking against the ladder:
at rho = 0.05, below every polygon scale, tau should rail HARDER. The only
channel separating rho from tau is the size-DEPENDENCE of polygon variance;
mortality polygons span 20x (q05 0.072, q95 1.466 deg), which is why the Phase 7
slope was 0.150 and not 0.000.

Consequences:
- "Free the GRF range" is **not a viable fix for the mortality channel**. The
  data cannot see it, so any fitted range would be prior.
- Therefore tau's railing cannot be attributed to the fixed rho_h = 1 deg on
  this evidence. The amplitude-range confounding story remains plausible but
  untestable from mortality alone.
- Two routes remain. (i) **Multivariate**: displacement counts are 1-2 orders
  of magnitude larger, ODDRIN shares tau across all three impacts, and the
  Phase 4 residual diagnostic shows displacement/buildings retain far more
  correlation signal — so w may be identifiable jointly where it is not in
  mortality. Cheapest real test of the spatial-scale hypothesis. (ii) A
  **polygon-level random effect**, identified by between-polygon contrasts
  rather than by field geometry, which is the alternative the Phase 7 framing
  named for exactly this outcome.

## Phase 8 — widen the tau prior (2026-08-13)

### Why this before any more structural work

Every polygon-conditioned model puts tau against the top of U(0, 2), and the
**KDE mode is exactly 2.000 for both `npe_subnat` and `npe_student`** — the
posterior means (1.758 / 1.676) understate it, because truncation drags a mean
inward. `npe_multi_t_245k` is at 1.925 with sd 0.104, which is truncation, not
a preference. **Nobody has ever refitted with the bound moved.** Until that is
done, two states of the world are observationally equivalent:

- **(a) tau is a SPONGE** absorbing per-cell misspecification (link-tail shape,
  reporting error, exposure error — none of which has anywhere else to go, the
  local field being the only per-cell random term). Then tau follows the bound
  and `sigma*sqrt(1+tau^2)` leaves its conserved ~1.0.
- **(b) tau ~ 1.8 is a GENUINE mode** that U(0, 2) merely clips. Then it settles
  below the new bound, sd_total stays ~1.0, and "railing" is a misdiagnosis —
  the polygon data really does want a local share ~0.75, and ABC-SMC (tau
  contraction only 0.253, prior-centred) simply cannot see it.

Cost is one bank + one training run, less than any structural alternative, and
it gates them: under (a) the interesting question becomes *which*
misspecification, under (b) the whole tau-railing framing is retired.

### Implementation
- `npe_oddrin/tauwide.py` — bounds/prior/naming/`kde_mode` (reflected KDE; a
  plain KDE understates a mode sitting on a boundary).
- `legacy/phase8_tauwide.py` — `--tau-hi 4.0 [--variant base|t]`, `--summarise`.
- `legacy/run_phase8_tau.sh` — pod runner; `control` stage refits at
  tau_hi = 2.0, which must reproduce `npe_subnat`.
- `phase5_compare.py`: `tauwide_sim` resolver + phase "8" in `discover`. The
  simulator is unaffected by tau's bound, but the Student-t rungs are 13-param
  and must not fall through to the 12-param Gaussian entry.

ONLY the tau bound changes — same simulator, embedding, flow and 61,440-sim
budget — so `npe_subnat` / `npe_student` are exact nested baselines.

**Guard, added after the smoke test printed a confident verdict on an untrained
flow:** no verdict is reported unless tau contracts >= 0.25 against its OWN
prior. A near-prior tau under U(0, 4) has mean ~2 with mass on both sides,
which reads exactly like "settled below the bound" — the same trap the Phase 7
notes flag for the GBI family. `npe_subnat` reaches 0.657; even ABC-SMC reaches
0.253.

Read `outputs/legacy/phase8_npe_tauhi40_tau.png` first: top-left is whether tau piles
into the top decile of the new prior, top-right is whether sd_total left the
~1.0 band. Piling + inflation = sponge; piling without inflation = movement
along the (sigma, tau) ridge, not a new answer; settling = (b).

### Phase 8 results — (a), tau IS a sponge (from `outputs/legacy/phase8_npe_tauhi40_*`)

Piling AND inflation, i.e. the first branch, unambiguously:

| | npe_subnat, U(0,2) | npe_tauhi40, U(0,4) | ABC-SMC |
|---|---|---|---|
| tau mode / mean | 2.000 / 1.758 | **4.000** / 3.148 ± 0.683 | 0.921 |
| P(tau > 1.8) | 0.509 | **0.954** | 0.062 |
| sigma | 0.492 | 0.369 | 0.772 |
| sd_total = sigma·sqrt(1+tau²) | 0.990 | **1.163** | 1.041 |
| local variance share | 0.75 | **0.892** | 0.43 |
| poly CRPS | 0.0594 | 0.0588 | — |
| poly resid_big | +1.616 | **+1.930** | — |

The guard passed, so this is not a near-prior artefact: tau contracts 0.41
against U(0, 4) (posterior sd 0.683 vs prior sd 1.155), above the 0.25
threshold and comfortably above ABC-SMC's own 0.253. tau followed the bound
wherever it was put, dragged sd_total off its conserved ~1.0 for the first time
in the study, pulled mu toward its bound too (P(mu > 13.3): 0.043 → 0.224), and
bought **nothing** predictively — poly CRPS improved by 0.0006 while big-event
bias got materially *worse* (+1.616 → +1.930).

**Conclusion: state (a).** Extra local-field amplitude is absorbing
misspecification, not describing the data. The tau-railing framing is not
retired; the question becomes *which* misspecification, which is what Phases 9
and 10 test. Note the cost warning was borne out in the wrong direction — the
model got *better*-looking error structure and *worse* predictions, which is the
caveat to carry into every later phase.

### Phase 9 status — historical run incomplete; successor completed

`outputs/log_phase9_polyerr.txt` stops at epoch 5 of training; there is no
`phase9_*_posterior.parquet`. The per-polygon multiplicative reporting-error
result from that run is **not available**, and Phase 10 below does not depend
on it — the two
test different channels (counts vs latent damage) and `polyerr.py` states up
front why the multiplicative one cannot address the Phase 1 finding.

Phase 28 closes the idea with a new count-safe Student-t implementation and an
outcome-blind recovery screen.  The parameter is recoverable, but almost all
signal comes from creating polygon/event-total incompatibility; the intended
positive-count dispersion statistic moves only 0.0072 null SD and nesting
violations reach 3.62% at the top ladder.  No bank/NPE is authorized.  See
`RESEARCH_LOG.md` and `outputs/legacy/phase28_polyreport_identifiability.json`; do not
rerun the obsolete Phase-9 trainer.

### Cost note
tau is only a scale on the local field, so a wider prior costs nothing per
simulation and needs no GRF change. It does waste bank — draws at tau ~ 4,
sigma ~ 1.5 saturate the fragility curve and kill the whole exposed population
— so watch `best_val` against npe_subnat's for signs of strain.

## Phase 10 — additive polygon random effect on latent damage (2026-08-14)

### The model

    D_ehj = D^base_ehj + u_ep(j),      u_ep ~ N(0, s_p^2)  or  s_p * t_nu

One draw per (simulation, event, polygon), shared across hazards and across the
cells of a polygon, entering **before** the fragility link. `s_p ~ U(0, 2)`;
`s_p = 0` reduces the model exactly to npe_subnat (Gaussian) / npe_student
(Student-t), so both have an exact nested null already in the comparison table.

### Why the latent scale, and why now

Phase 8 settled that tau is a sponge. The open question is what it is absorbing.
Every competitor offered so far acts on **reported counts**, downstream of the
link, and each is structurally incapable of the one thing Phase 1 says the data
needs:

| channel | per-polygon? | two-sided? | can create deaths at p≈0? | moved tau |
|---|---|---|---|---|
| `npe_mrep` (lognormal, per EVENT) | no | yes | no | 1.660 (none) |
| `npe_polyerr` (lognormal, per polygon) | yes | yes | **no** (`0·x = 0`) | not run |
| `npe_contam` (Poisson spike) | yes | **no** (adds only) | yes | 1.758 → 1.508 |
| **`npe_latentpoly`** | yes | yes | **yes** | to be measured |

Phase 1 located the incompatibility precisely: **66.7% of nonzero-mortality
polygons with max MMI < 5 sit above the conditional predictive, against 0% above
MMI 7**. There the model gives p ≈ 0, so the deaths must be *created*, not
rescaled. That `npe_contam` — the only channel that can create them — is also
the only one that moved tau is the hint this phase follows. Acting before the
probit does both of tau's jobs at once: `u > 0` lifts D bodily, raising p from
≈0 *and* rescaling polygons that already have deaths.

### Two data facts that shaped the design (measured, not assumed)

1. **103 of 170 events have exactly one polygon** (Train: 68 of 113). There `u`
   is a uniform shift, perfectly confounded with the event error — only
   `sigma² + s_p²` is identified. **s_p is identified from the 45 multi-polygon
   training events** (508 of 576 training polygons; 117 of the 172
   nonzero-mortality polygons). Thin, and the same slice tau's between-polygon
   signal comes from, which is what makes it a genuine head-to-head competitor.
   Consequence for reading results: **sigma is not comparable to other models'
   sigma here** — compare `sd_event_eff = sqrt(sigma² + s_p²)`.
2. **Polygons do not partition an event**: 99.3% of cells lie in ≥1 polygon but
   3.4% lie in ≥2 (nested admin levels, 19 events), and EQ20110222NZL_2 has only
   19% coverage. Default assignment is `rule="finest"` (smallest containing
   polygon wins — the finest admin unit is the one the cell's deaths are scored
   against); uncovered cells get u = 0, since they enter the event total but no
   polygon. `--rest-effect` gives them a shared per-event draw instead.

### Implementation

- `npe_oddrin/latentpoly.py` — `cell_polygon_index`, `LatentPolySimulator` (13
  params), `LatentPolyStudentTSimulator` (14: nu at 12, s_p at 13), priors,
  `latent_shares` (the three-way event/polygon/local variance split).
- `legacy/phase10_check.py` — validation, ~2 min, **run before spending a
  bank**.
- `legacy/phase10_latentpoly.py` — control-first fit, mirroring Phase 7.
- `legacy/run_phase10.sh` — pod runner (check → bank → train).
- Registered in `build_bank.py`, `_phase5.py` VARIANTS, and `phase5_compare.py`
  (registry + family + phase "10" in `discover`).

The Student-t rung reuses the event error's nu rather than adding nu_p, so it is
a **one-parameter** extension of the champion. The polygon effects are drawn
independently per polygon — unlike the local field, whose Student-t version
shares one chi² per event — because the mechanism under test is one polygon
taking a large shift while its neighbours do not.

Nesting at s_p = 0 is in **distribution, not bit-for-bit**: the polygon draw
consumes from the RNG stream even when multiplied by zero. `phase10_check.py`
therefore tests it with a per-event two-sample KS (Bonferroni over 170 events),
not an equality.

### Validation, all passing (`outputs/log_phase10_check.txt`)

- Nesting: 0/170 events differ at s_p = 0, both Gaussian and Student-t.
- Structure: u constant within polygon (max sd 0.0), independent across
  polygons (mean |r| 0.033 vs 0.143 chance), marginal sd 0.701 at s_p = 0.7,
  Student-t kurtosis 17.1 vs Gaussian 2.8.
- **Mechanism**: raising s_p creates deaths in previously empty polygons —
  fraction of polygons with deaths 0.219 → 0.337 over s_p ∈ [0, 1.5],
  monotone, with 17.4% of polygons newly nonzero at s_p = 1.5. This is the
  property `npe_polyerr` cannot have, measured rather than argued.
- Prior calibration: overshoot of the observed maximum rises only 0.167 → 0.220
  across the whole s_p range, and the 6.8% of draws that overshoot >50% of
  events have s_p spread over all of U(0, 2) (q05 = 0.081) — so the overshoot is
  driven by sigma/mu as it already was in the base bank, not by the new
  parameter. `S_P_MAX = 2.0` does not waste bank.

### How to read the result (the Phase 7/8 discipline)

1. `phase10_<name>_control.png` **first**. Posteriors at simulated data with
   known s_p ∈ {0.0, 0.4, 1.2}, 10 replicates each; the number to trust is the
   slope of E[s_p|x] on the truth (1 = recovered, 0 = no information). s_p comes
   from 45 events, so this is a real risk.
2. The negative control (truth s_p = 0) is rung 0 of that same ladder and is
   **asserted, not eyeballed** — the run aborts if s_p does not come back near 0.
   No verdict is printed at all unless the control ran and its slope ≥ 0.3;
   an untrained flow returns the prior (mean 1.0, 90% CI covering most of the
   support), which reads exactly like a discovery. This is the trap the Phase 8
   smoke test fell into.
3. Then `phase10_<name>_errorstructure.png`: the result being looked for is
   `poly_share` clearly > 0 **with** `local_share` falling toward ABC-SMC's 0.43.
4. Then the predictive metrics — and Phase 8's lesson applies: better-looking
   error structure can still predict worse. `poly_resid_big` is the number that
   has resisted every intervention so far.

**Completed result (supersedes the original launch note).**  Both Gaussian and
Student-t latent-polygon banks/NPEs completed.  Synthetic recovery is strong:
posterior-mean slopes for `s_p` are 0.868/0.831 with correlations 0.97/0.94,
and the exact-null controls contract far below the prior mean.  On the real
observation `s_p` is about 0.84/0.78 and `tau` contracts to about 0.79/0.84,
which is evidence that the original local scale absorbs omitted between-polygon
heterogeneity.  Prediction is worse, however: Gaussian/Student-t event CRPS is
0.3394/0.3644 and polygon CRPS 0.0691/0.0724; paired polygon-CRPS differences
against the canonical Student-t model are positive with intervals excluding
zero.  Phase 10 is retained as a misspecification detector, not a selected
predictive model.  Full corrected interpretation is in `RESEARCH_LOG.md`.

---

## BUG (2026-08-14): the RNPE denoiser never converged — invalidates `phase6_rnpe6` and `phase2_rnpe`

Found by reading the chain-agreement block that the phase 6 run prints, not by
a failing assertion. `outputs_cuda/phase6_rnpe6_metrics.txt` is the affected
row; `phase2_rnpe` used the same sampler and shows the same signature.

### The evidence

Three pCN chains, 50,000 iterations each, on the 361 kept summary dims:

- top-45 flagged-set Jaccard **0.27 / 0.29 / 0.25** between chain pairs. The
  chance level for two random 45-subsets of 361 dims is `45/(2*361-45)` =
  **0.066**, so there is real shared signal but nothing like agreement.
- **pooled `P>0.5` = 31 while the per-chain counts were 40 / 39 / 43.** Pooling
  DESTROYED flags. That can only happen when chains are confidently flagging
  *different* dims — averaging pushes each chain's private flags below the
  threshold.
- reported `stability` (Jaccard across two dequantisation draws of the
  observation) **0.25**, i.e. the same as chain-to-chain noise on a FIXED
  observation, so none of the flag variation could be attributed to the data.
- per-chain `z_prob` was near-binary (~40 dims at ≈1.0, sum 44.8). A converged
  sampler facing a genuinely ambiguous posterior returns intermediate
  probabilities. Confident disagreement is only explicable as different modes.

### Why running longer would not have helped

pCN is dimension-robust with respect to the PRIOR, not to the likelihood. Its
proposal perturbs all 361 coordinates at once, and each dim sitting inside a
spike of sd 0.05 costs `(beta/0.05)^2/2` in log-likelihood when it moves, so
holding a 25% acceptance rate over ~330 such dims forces

    beta <~ 0.05 * sqrt(2/330) ~ 0.004

The observed adapted value was **beta = 0.007**. Autocorrelation time for pCN
is ~1/beta^2 ~ 2e4, so 50,000 iterations bought an **ESS of order 1**. The
step-size adaptation was working correctly; the proposal was wrong for the
target.

### Fix — three changes in `npe_oddrin/rnpe.py`

1. **z marginalised analytically** (`log_lik_marginal`). The spike-and-slab is a
   per-dim two-component mixture, so the indicators sum out in a logsumexp.
   Conditioning on a hard z made the target piecewise and forced any global
   proposal to break many spike-matched dims at once.
2. **HMC in the flow's base space** (`run_hmc`). `s = T(u)` with `u ~ N(0,I)`
   pushes forward to exactly p(s), so the base-space target is
   `N(u;0,I) * p(y|T(u))` with no Jacobian — the same cancellation pCN used,
   but now with gradients. Dual-averaged step size plus a **diagonal mass
   matrix adapted in windows**: this is not optional, because a dim the data
   pins down (sd 0.05) is ~20x tighter than one the slab leaves to the prior
   (sd 1), and with an identity mass the tractable check problem gave **13
   divergences and ESS 38**.
3. **Mode-jump Metropolis moves in summary space** (`_mode_flip`). Marginalising
   z smooths the target but does NOT remove the multimodality it encoded:
   `p(s_d|y)` keeps a mode at `s_d = y_d` and another out under the prior,
   separated by a barrier of width `spike_sd` that no gradient method crosses.
   An even-mixture independence proposal, `0.5 N(y_d, spike^2) + 0.5 N(0,1)`
   (the second is right because the summaries are standardised), jumps it
   directly. Measured on the check problem: **R-hat 2.84 and ESS_min 3 with the
   flips off, R-hat 1.03 and ESS_min 573 with them on** at the same budget.

**Two tuning facts, both measured on the check problem, both counter-intuitive:**

- **Chains are nearly free.** They are pushed through the flow as one batch, so
  4 -> 32 chains cost 139s -> 185s for 8x the draws. The whole sampler is
  kernel-launch bound at these widths, not FLOP bound. Buy ESS with chains
  (`--chains 16` is the new default) before buying it with draws.
- **Mode-jump blocks must stay SMALL.** A block is accepted only if every
  coordinate in it is jointly acceptable, so acceptance decays fast with block
  size: at a fixed 24 coordinate-attempts per iteration, blocks of 2 vs 4 gave
  acceptance 0.35 vs 0.15 and ESS_min 573 vs 301. Bundling coordinates to save
  flow evaluations loses more in acceptance than it saves in cost, so
  `flip_block` is fixed at 2 and coverage is bought with `n_flip` instead.
- **`n_flip`, not `--draws`, is what fixes a marginal R-hat.** The first full
  check run came back with everything passing except R-hat_max = 1.0123 against
  the 1.01 gate. The tempting reading — that a max over 80 dims is bound to
  poke above a per-quantity threshold — was **tested and is wrong**: max R-hat
  over 80 *iid* dims at the same 16x1500 geometry is 1.0005, so 1.0123 was real
  residual non-mixing. It is a *between-chain* discrepancy, which comes from
  chains occupying the two modes in different proportions, so the fix is a
  faster mode-switching rate rather than more samples: `n_flip` 12 -> 24 gave
  R-hat_max 1.0058 and ESS_min 3030 (from 1738) for ~25% more wall time.
  That null-R-hat measurement is now check 6's last assertion, so the 1.01 gate
  is justified at this geometry rather than taken on convention.

### Validation — `legacy/phase6_hmc_check.py`

The sampler is checked against **exact answers**, not against itself. An
untrained `MarginalFlow` is coordinate-wise separable (zero-initialised spline
conditioners emit the same constant parameters whatever the conditioning half
holds, so `s_d = psi_d(u_d)`), which makes the denoising posterior factorise and
computable by 1-D quadrature — while still exercising the real flow, the real
autograd and the real adaptation. The current spline initialisation is close
to, but not exactly, the identity, so `psi` is read off the flow numerically.
The script also checks `log_lik_marginal` and
`z_prob_given_s` against brute-force enumeration over all 2^D indicators, and
checks that `split_rhat` / `ess` themselves behave on iid, stuck and sticky
chains.

### Reporting change

Convergence is now reported as **split-R-hat and ESS** on the summary
coordinates and on the log-likelihood, with an explicit VERDICT line
(R-hat < 1.01, ESS > 400, 0 divergences). Flagged-set Jaccard is kept as a
secondary check, now printed next to its chance level. Set overlap cannot
separate "the chains disagree" from "the posterior is genuinely ambiguous",
because ranking near-tied probabilities is unstable either way — it should
never have been the primary diagnostic.

### Direct-count restart (2026-08-14; code complete, CUDA run pending)

The rich-summary target had another invalid-density failure not caught by the
atom check. For an event with `P` non-empty polygons, all seven channels are
functions of only `P` independently dequantised polygon counts plus one event
total. In the local bank, 24 events have two polygons and 21 of those retained
six channels (two retained all seven): a 6/7-dimensional vector derived from
only three continuous variables. Its law remains on a manifold even though
every marginal has no atom. The empirical `_determined_by` filter also could
not detect multivariate constraints of this kind.

Resolution: `legacy/phase6_rnpe_direct.py` fits RNPE to the direct vector of
113 train-event totals + 499 non-empty train-polygon counts (`D=612`). Each
integer coordinate is independently dequantised, and the parameter NPE uses
the same polygon-aware input rather than the lossy seven-channel event
embedding. The old `rnpe6` outputs/caches are never reused; checkpoints are
fingerprinted by pipeline, bank size, dequantisation seed, dimension and
coordinate-order hash.

The new run fails closed on split-R-hat/ESS for both the clean coordinates and
the Rao-Blackwellised slab responsibilities, plus the complete log posterior
and divergences. Model-criticism output follows Ward et al.'s evidence rule
`P(z_j=1 | y) > rho0`, with `P>0.5` retained as a stronger secondary flag,
alongside log Bayes factors, discrete bank-quantile intervals and the inferred
observed-minus-clean count. A second observation-dequantisation run is also
convergence-gated. Local dry-run validation passed at `D=612`; neural training
and the full sampler remain CUDA/RunPod-only.

## Phase 16 — honest event-cross-fitted recalibration (2026-08-15)

A mask-aware Student-t NPE was trained on the existing 61,440-row CUDA bank
with an exact 50/50 full/one-event-masked schedule. Full and LOO simulation SBC
passed (90% coverage 0.888/0.885), correct contexts beat deterministic
mismatches by >45 NLL units, and all 113 real-train LOO forecasts were frozen
before their held-out labels were referenced. Five-fold event-cross-fitted
bounded beta Cal-PIT improved the polygon block but worsened totals and polygon
zero-Brier, so the preregistered all-or-nothing gate selected identity.

The one-shot final comparison was then executed with a global exclusive test
unlock. Relative to the frozen jointly generated Student-t reference,
mask-aware differences were total CRPS +0.00169
[-0.02104,+0.02415], event-equal polygon CRPS +0.00396
[-0.01464,+0.02316], total twCRPS@100 +0.00296
[-0.00561,+0.01121], polygon twCRPS@100 +0.00352
[-0.00275,+0.01201], and compound +0.00514
[-0.01982,+0.03116]. All are 95% paired whole-event bootstrap intervals and
all contain zero. The historical eight-event outcome-selected residual falls
1.3921 -> 1.1350, but is not a bias estimate; proper tail scores do not
improve. Verdict: calibrated negative result, supporting observation-model
misspecification rather than an amortization or global-recalibration failure.
