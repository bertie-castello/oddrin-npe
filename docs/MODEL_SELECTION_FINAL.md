# Final model-selection and simulator-misspecification assessment

Date: 2026-08-17

## Decision

Retain the ordinary **Student-t NPE** as the primary mortality model.  It is
the least-refuted scientifically coherent model, not a model proven correct.
No simulator extension or generalized/post-hoc inference method passed the
frozen proper-score and stability protocol.  In particular, no candidate has
shown a marked, reproducible improvement in event-equal CRPS, the compound
proper score and proper `twCRPS@100` while preserving calibration and its
mechanistic target.

Do not select a favourable Student-t seed or the old fixed-range run.  Report
training-seed variation and use paired, joint polygon/total forecast rows.  The
existing 57-event split is exploratory because it has been reused extensively;
the only candidate taken to repeated design-stratified cross-validation was
the small development-split winner, covariate contamination (17B), and it did
not replicate stably.

## What is actually identified

### 1. Heavy-tailed latent errors are supported

Replacing Gaussian latent error with Student-t error remains the clearest
useful model change.  In the historical common comparison it reduced event
CRPS to `0.3153` and gave the best defensible event/tail balance among the
original NPE family.  Independent simulation SBC passes, so the remaining
real-data discrepancies are not explained by a grossly collapsed conditional
flow.  Skew-t, robit, magnitude, pooled-scale and fixed-range alternatives do
not reproduce a further proper-score improvement.

The data do **not** separately identify an event-wide tail index and a local
spatial tail index.  Phase 27 gives recovery correlations/slopes
`-0.234/-0.048` and `0.092/0.0148`; the shared degrees of freedom should
therefore be described as a pragmatic unidentified constraint, not evidence
that the two physical mechanisms truly have identical tails.

### 2. There is a localized zero-event occurrence discrepancy

Under both Gaussian and Student-t posterior predictives, the corrected
train-event `dead_event_share` is the only pooled summary outside the frozen
1--99% envelope: observed logit `-1.128`, Student-t predictive median about
`-0.405`, rank about `0.006`.  The simulator produces too many no-death events;
this is **zero deflation / missing occurrence or rescue**, not empirical zero
inflation.  Polygon zero share and upper-tail share are ordinary.

An explicit-summary zero-hurdle model identifies its new parameter across
three seeds and repairs this PPC, proving that the signal is real enough for a
targeted encoder.  It is not a predictive champion: mean polygon CRPS worsens
from `0.05642` to `0.06002`, polygon-tail degradation replicates, and the event
gain does not.  Conservation-correct cell-reporting, design-linked one-death
rescue, a fixed `p0` grid and a rescue/reporting composite all fail recovery or
honest train-LOO proper-score gates.  Thus occurrence is misspecified, but the
current aggregates do not identify a correction that dominates Student-t.

### 3. Omitted between-polygon heterogeneity is detectable

The latent-polygon model recovers its scale strongly in synthetic controls
(posterior-mean recovery slopes `0.831--0.868`, correlations `0.94--0.97`) and
infers a nonzero real scale while `tau` contracts.  This is evidence that the
original local GRF scale absorbs omitted between-polygon heterogeneity.
However, Gaussian and Student-t versions materially worsen polygon CRPS
(`0.0691` and `0.0724`) and are rejected as predictive replacements.

### 4. A small generic covariate/reporting signal is unresolved

Covariate-dependent contamination (17B) was the only development-split model
with broad proper-score point gains, but it did not repair the reporting-zero
target and its inferred MMI direction contradicted the motivating story.  In
two repeated three-fold partitions of all 170 events, pooled CRPS changed by
`-0.00399` (about `-1.15%`, 95% event-bootstrap interval
`[-0.01711,+0.00880]`) and compound score by `-0.00903` (about `-1.79%`,
`[-0.02873,+0.00989]`).  One repeat and seed 31 worsened while the other repeat
and seeds 32--33 improved.  It is an exploratory weak signal, not a stable
mechanism or selected model.

### 5. The active R code conflicts with the thesis, and is worse here

Revised-thesis page 55, equation 3.2, multiplies the complete mortality linear
predictor by the intensity-threshold indicator.  The active R implementation
thresholds intensity first and then adds vulnerability/event/local terms.  The
Python simulator follows the thesis equation.  Phase 22 tested the R ordering
as an explicit alternative, with exact formula and boundary controls.  It
worsened CRPS by `+0.00776`, compound score by `+0.01233`, `twCRPS@100` by
`+0.00375` and zero Brier by `+0.00328`.  The disagreement is real, but adopting
the active-R ordering does not improve prediction on this benchmark.

## What the data do not identify

The following mechanisms are scientifically plausible but fail controlled
recovery before, or predictive gates after, fitting:

| Candidate | Strongest evidence | Decision |
|---|---|---|
| Fixed short spatial range | three retrains average event/poly CRPS `0.3173/0.0581`; proper-score CIs include zero | reject |
| Variance-preserving GRF nugget, mortality | eta recovery `r=0.213`, slope `0.0345` | no bank |
| Variance-preserving GRF nugget, three impacts | eta `r=0.205`, slope `0.0417`; cross-impact rho remains recoverable | no bank |
| Partial hazard-field sharing, mortality | delta `r=0.060`, slope `0.0069` | no bank |
| Partial hazard-field sharing, three impacts | delta `r=0.073`, slope `0.0064`; direct effect `0.0095` null SD | no bank |
| Joint-impact short/long range mixture | w `r=0.231`, slope `0.0258`; direct effect `0.0958` null SD; deterministic rerun agrees | no bank |
| Nonlinear MMI response | recovery `r=0.123`, slope `0.033` | no bank |
| MMI-linked nonstationary local variance | recovery `r=0.451`, slope `0.175`; motivating discrepancy ordinary | no bank |
| ShakeMap `hazSD` propagation | two covariance sensitivities give `r=0.320--0.330`, slopes `0.071--0.075` | no bank |
| Separate event/local tail indices | recovery `r=-0.234/0.092`; strong cross-talk | no bank |
| Global skew-t / skew-t contamination | worse original CRPS and tail behaviour | reject |
| Latent polygon random effect | identifiable but polygon CRPS materially worse | diagnostic only |
| Constant Student-t reporting contamination | point gains but fails CRPS/compound/zero/dependence gates; large-event cases worsen | reject |
| Positive-count multiplicative polygon reporting | parameter recoverable, but intended dispersion shifts only `0.0072` null SD and recovery is driven by polygon/total incompatibility | no bank |
| Covariate contamination | small cross-split mean gain, unstable across repeats/seeds | do not select |
| Zero-hurdle / cell reporting / coherent rescue | repairs or targets zero PPC but loses polygon/tail score, or null is unidentifiable | diagnostic/identity |
| Active-R threshold ordering | all primary point scores worse | reject |

### Author-requested full-training override (Phase 30)

The `no bank` decisions above were recovery-based resource gates, not proofs
that an enlarged prior-predictive simulator could not improve prediction.  A
subsequent author-requested CUDA override trained every plausible stopped
model.  On the repeatedly used current split, three-seed mean C/S deltas are
favorable for mortality nugget (`-.00524/-.00805`), hazard sharing
(`-.00928/-.01462`), nonlinear MMI (`-.00234/-.00552`), separate tail indices
(`-.00456/-.00675`), and positive-count polygon reporting
(`-.01062/-.01544`).  Hazard sharing and polygon reporting improve C/S/tail in
all three seeds.  Nonstationary variance is null on average; ShakeMap and all
three joint-impact covariance variants are adverse.

These are exploratory shortlist signals, not revised selections.  Weak
recovery still means the extra scientific parameter cannot be claimed as
identified: the gain may come from integrating over a useful simulator
mixture.  Repeated two-plan, three-fold, three-seed confirmations are queued
for the five favorable arms; the table above remains the final decision until
those cross-split results are complete and reviewed.  Full details and exact
metric deltas are recorded in `RESEARCH_LOG.md` under Phase 30.

The recurring limitation is aggregation and sparsity: only 45/113 train events
have at least two nonempty mortality polygons, only 36/113 contain multiple
hazards, and most observed polygons are zero.  Covariance-shape, hazard-sharing
and channel-specific tail parameters leave changes smaller than ordinary
predictive variation.  Adding them to a full NPE would mostly infer their
priors or let `tau`, `sigma` and related nuisance parameters absorb them.

## Inference and amortisation methods

| Method | Controlled result | Decision |
|---|---|---|
| Ordinary Student-t NPE | simulation-calibrated; strongest defensible base family | retain |
| Joint mortality/displacement/building NPE | synthetic calibration passes, but Student-t mortality event/polygon CRPS `0.3407/0.0622` is worse than mortality-only | diagnostic only |
| Clean three-seed ensemble | reduces mean seed risk but is worse than frozen Student reference | control only |
| Proper marginal-CRPS/tail ACE | MCMC eventually converges, but posterior-region surrogate validation fails; active high-J round has NRMSE `0.462--0.543` | no GBI posterior |
| Historical energy/MMD GBI | tail weighting worsens ordinary CRPS severely; outcome weighting not proper | reject |
| Likelihood-power NRE/SNIS | AUC about `.99`, but ratio-normalization fails, replica scale differs by `3.5--4.9` nats and conditional beta=1 weights collapse | no beta-NPE |
| Renyi/power variants | weight collapse or calibration/sharpness trade-off | reject |
| RF/PNPE preconditioning | localization and local SBC succeed, but all seeds worsen CRPS/compound/tail scores | reject |
| RNPE/pCN/HMC | production denoising never passes convergence/release gates | invalid; do not cite |
| Mask-aware cross-fitted Cal-PIT | honest train gate selects identity; final identity unresolved/slightly worse | no recalibration |
| Summary-only detection | useful for localization/recovery screens, not used to reconstruct counts | retain diagnostically |

The PNPE experiment directly answers the summary-statistic concern: summaries
were used only to weight simulation rows near the observation.  The final
hierarchical flow still conditioned on the full event/polygon counts and
generated the full joint count field.  Its failure shows that a missing
summary-to-count decoder is not the bottleneck.

The older learned-summary MMD prototype was not promoted to another GPU sweep.
It adapts a method requiring a sample of real datasets by treating 113
heterogeneous event tokens from one observation as if they formed the real
distribution; its existing implementation also uses a collapse-prone
representation-matching penalty.  More importantly, the targeted explicit
summary experiment already shows that exposing and fitting the real zero-event
discrepancy repairs that diagnostic but worsens proper polygon/tail prediction,
while the validated PNPE experiment shows that reallocating capacity near the
same observed summary regime also worsens prediction.  Penalizing the encoder
to hide that direction would not constitute a scientific simulator correction.
It remains a possible representation-sensitivity study, not an outstanding
model-selection candidate.  The complete disposition is in
`ROBUST_SUMMARY_DISPOSITION.md`.

## Metric and validation conclusions

- The historical mean residual among units whose **observed** count exceeds
  100 is outcome-selected and is positive even under a well-specified model.
  It is descriptive, not an unbiased large-event bias estimate.
- Proper `twCRPS@100`, evaluated over all units, is the tail selection score.
  No candidate establishes a reproducible improvement in it jointly with
  ordinary CRPS.
- Structurally empty polygons contribute exactly zero score and polygons are
  clustered/nested within events.  Primary comparisons exclude empty polygons
  where appropriate, average polygons within event, and bootstrap whole events.
- The original 57-event test split is no longer pristine.  Current-split
  comparisons are rejection/shortlisting evidence only.  Phase 21's repeated
  cross-split result is internal robustness evidence, not external validation.
- Earlier SBC/held-out runs that reused a random seed for theta and simulator
  noise are invalid; corrected work uses independent streams.  Old RNPE rows
  and nonconserving ZIPoly results are explicitly excluded.

## Final scientific interpretation

The evidence does not support a single simple spatial-error correction.  It
supports this narrower account:

1. heavy-tailed latent variability is necessary;
2. the model under-represents the probability of escaping a zero-death event;
3. the local GRF scale also absorbs between-polygon heterogeneity;
4. aggregate mortality observations contain too little information to assign
   the residual variation to spatial nugget, range, hazard sharing, ShakeMap
   uncertainty, separate local/event tails, or flexible MMI response; and
5. correcting one diagnostic in isolation trades against another part of the
   predictive distribution.

Accordingly, the appropriate dissertation result is not to claim a discovered
spatial nugget or reporting process.  It is to retain Student-t NPE, report the
two localized misspecification diagnostics, document the predictive trade-off,
and state the identifiability boundary imposed by sparse aggregated counts.

## What would materially change the conclusion

Further flexible simulator parameters on the same mortality aggregates are
not a good use of computation.  The next informative data, rather than another
NPE architecture, would be:

- hazard-attributed or cell-level outcomes to identify hazard sharing and
  spatial covariance;
- an external, frozen regional-vulnerability score;
- full ShakeMap covariance metadata rather than marginal `hazSD` alone;
- displacement/building observations retained jointly in final inference,
  with new banks that save the latent channels required by the proposed
  mechanism; or
- genuinely new held-out events for external validation.

## Evidence index

- Frozen selection protocol: `PHASE17_EXPERIMENT_REGISTRY.md`
- Full chronological evidence: `RESEARCH_LOG.md`
- Core historical comparison: `outputs/legacy/phase3_metrics.csv`
- Corrected tail/risk audit: `outputs/legacy/phase11_metric_audit_initial.{json,md,csv}`
- Cal-PIT identity result: `outputs_cuda/phase16_final/phase16_eventmask_student_s0_pseed16360_predseed16460_draws2000/final_test_report.json`
- Covariate-contamination cross-split: `outputs/legacy/phase21_crosssplit_aggregate_v3.json`
- Active-R ablation: `outputs/legacy/phase22_active_r_threshold_s31_gate`
- Fixed rescue train-LOO gate: `outputs/legacy/phase24_fixed_rescue_loo/phase24_fixed_rescue_student_s0_forecastseed24160_draws2000/fixed_p0_train_gate.json`
- Joint nugget: `outputs/legacy/phase24_joint_nugget_identifiability.json`
- ShakeMap uncertainty: `outputs/legacy/phase25_shakemap_uncertainty_identifiability.json`
- Joint hazard sharing: `outputs/legacy/phase26_joint_hazardshare_identifiability.json`
- PNPE: `outputs/legacy/phase26_pnpe25_pod_s{31,32,33}_current_split_gate.json`
- Separate tail indices: `outputs/legacy/phase27_separate_nu_cpu_screen.json`
- Joint two-scale range: `outputs/legacy/phase28_joint_range_identifiability.json`
- Positive-count polygon reporting: `outputs/legacy/phase28_polyreport_identifiability.json`
- Likelihood-power feasibility: `outputs/legacy/phase29_student_powerpost_nre_feasibility.json`
- Robust-summary disposition: `ROBUST_SUMMARY_DISPOSITION.md`
- Phase-31 audited comparison: `outputs/legacy/phase31_results_audit.{json,md,csv}`
- Phase-31 posterior and predictive-check figures:
  `outputs/legacy/phase31_figures/README.md`
- Pod-only raw-artifact archives: `../artifacts/archives/pod/README.md`

All negative gates are retained.  A failed recovery screen means “not
identifiable from this design and representation,” not “the physical mechanism
is false.”

## Phase 31 final spatial and multivariate sweep

At the author's request, the remaining scientifically plausible spatial and
multivariate alternatives were trained rather than rejected solely by a cheap
recovery screen. Eight candidates each used a 61,440-row CUDA bank and three
independent NPE training seeds (31--33). Every run passed its learning,
context-dependence, fresh simulation-SBC and joint same-law PPC gates. Each
candidate was compared with the seed-matched Student-t reference using two
independent 2,048-row joint raw-count forecast replicates. Thus all 24 runs are
valid experiments; none passed the complete frozen shortlist gate.

The primary scores are defined event-wise. `C` is the equally weighted mean of
total-count CRPS and the within-event mean CRPS over structurally nonempty
polygons. `T` is the analogous proper threshold-weighted CRPS at 100 deaths,
evaluated over every unit rather than selecting realised large events. `Z` is
the analogous zero-event/zero-polygon Brier score. The compound score is
`S = C + T + 0.25 Z`. Negative differences below favor the candidate.

| Candidate | Mean delta C [95% event CI] | Mean delta S [95% event CI] | Mean delta T [95% event CI] | C/S favorable seeds | Decision |
|---|---:|---:|---:|:---:|---|
| physical-km exponential | `-.0108 [-.0356,+.0144]` | `-.0167 [-.0545,+.0226]` | `-.0036 [-.0176,+.0113]` | `3/3; 3/3` | directional near-signal only |
| physical-km Matérn 3/2 | `-.0010 [-.0171,+.0163]` | `-.0030 [-.0273,+.0223]` | `-.0020 [-.0106,+.0072]` | `1/3; 1/3` | unstable |
| Matérn 3/2 plus nugget | `-.0040 [-.0195,+.0122]` | `-.0073 [-.0313,+.0190]` | `-.0024 [-.0117,+.0087]` | `2/3; 2/3` | unstable; nugget unidentified |
| smooth MMI threshold | `-.0002 [-.0160,+.0170]` | `-.0013 [-.0268,+.0290]` | `-.0006 [-.0112,+.0137]` | `1/3; 1/3` | effectively null |
| separate event/local impact correlation | `+.0209 [-.0119,+.0610]` | `+.0291 [-.0253,+.1017]` | `+.0027 [-.0227,+.0368]` | `0/3; 0/3` | adverse |
| impact-specific local scale | `+.0350 [+.0116,+.0606]` | `+.0480 [+.0125,+.0887]` | `+.0078 [-.0052,+.0242]` | `0/3; 0/3` | clearly adverse |
| impact-specific vulnerability scale | `+.0063 [-.0163,+.0381]` | `+.0104 [-.0321,+.0714]` | `+.0017 [-.0198,+.0323]` | `0/3; 0/3` | adverse |
| two-factor short/long LMC | `+.0054 [-.0181,+.0333]` | `+.0075 [-.0324,+.0585]` | `-.0012 [-.0195,+.0231]` | `1/3; 1/3` | adverse/mixed |

The kilometre exponential model is the only consistent descriptive near-win:
`C`, `S`, `T`, zero Brier and zero-fraction CRPS improve at all three seeds.
Its pooled reductions are about 3.6% for `C` and 3.7% for `S`. Nevertheless,
every event-bootstrap interval includes zero and the stringent Monte Carlo
precision gate passes only seed 32. It can be carried as the sole secondary
candidate for a future new-data or alternate-split comparison, but it is not a
replacement for Student-t on the current evidence.

The extra-parameter posteriors explain the other negative results. Nugget
`eta`, smooth-threshold width, vulnerability multipliers and two-factor LMC
weights remain essentially as broad as their priors. Separate event/local
correlations both concentrate high, but their difference remains broad around
zero. Impact-specific `tau` values move high without identifying convincing
contrasts and produce the worst predictive scores. Consequently Phase 31 does
not identify a Matérn kernel, nugget, smooth threshold or multivariate error
decomposition as the missing scientific mechanism.

The pooled intervals average each event over the three fitted seeds and then
bootstrap 57 held-out events 20,000 times. They quantify event-sampling
uncertainty conditional on these forecasts; they are descriptive because this
split has been repeatedly reused and no multiplicity-adjusted pooled selection
test was preregistered. The primary decision therefore remains the ordinary
Student-t NPE, with physical-km exponential covariance retained only as a
promising sensitivity analysis.
