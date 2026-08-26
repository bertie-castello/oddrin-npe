# Research and experiment log

This log records literature-driven decisions made after the original Phase 0--10
programme. Numerical claims remain exploratory until the metric and validation
repairs below have been rerun. `PHASE_LOG.md` is the historical experiment log;
this file records the current validity audit and the next research arc.

## 2026-08-15 -- validity audit before further modelling

### Large-event metric

The historical `resid_big` first selects dimensions with the realised
observation `y > 100` and then averages `y - predictive_median`. That selection
makes the statistic positive under a perfectly specified simulator. A
fixed-theta null check gave approximately +0.70 for test-event totals and +0.77
for test polygons, so zero is not its null. Only 8 test events and 11 test
polygons exceed 100, making the unqualified point estimates especially noisy.

Action:

- retain `resid_big` only as an explicitly outcome-selected descriptive number;
- add proper threshold-weighted CRPS at 100 deaths using the chaining transform
  `v(z) = max(z - log(110), 0)` on the project's `z=log(y+10)` scale;
- add randomized PIT and residuals in an ex-ante top-10% risk stratum selected
  from the predictive median, never from realised `y`;
- report structurally non-empty and equal-event polygon CRPS;
- use paired event-cluster bootstrap intervals and a simulated selected-null.

This follows the weighted/proper scoring-rule framework of Gneiting & Ranjan
(2011), <https://doi.org/10.1198/jbes.2010.08110>, and avoids the forecaster's
dilemma described by Lerch et al. (2017), <https://arxiv.org/abs/1512.09244>.
Recent extreme-forecast experiments using threshold-weighted CRPS are in Wessel
et al. (2025), <https://arxiv.org/abs/2407.15900>.

### Validation bugs found

- SBC and Phase-5 held-out simulations reset Torch to the same seed used to
  draw the prior parameters. This creates material parameter/noise dependence;
  separate RNG streams are required and the reported SBC/temperature-selection
  rows must be rerun.
- `--seed` was applied inside `train_npe` after model construction, so it did
  not control neural initialisation. Seed before construction.
- embedding/flow standardisation used the validation bank. Fit it on the
  training split only.
- weighted ACE captured weights computed from the real observation and reused
  them for simulated SBC/held-out contexts. Recompute weights per context.
- old RNPE/pCN outputs remain invalid because the denoiser did not converge.
- simulation/draw-bank caches lack theta/config fingerprints; add manifests
  before trusting reused paired-draw GBI labels.

## 2026-08-15 -- ranked methods from the literature

### 1. Proper tail-sensitive amortised GBI (completed; rejected)

Replace the outcome-size-weighted energy/MMD objective with a proper compound
score

`C_lambda = CRPS + lambda * twCRPS_100`,

where `lambda` is interpreted on the shared `log(y+10)` score scale and the
grid includes the observed CRPS/twCRPS scale ratio. ACE averages polygons
within each event and retains a per-event cost head, so this stays amortised
without allowing large polygon sets to dominate, and reuses the existing
J-draw simulator banks.
The amortised-cost construction follows Gao, Deistler & Macke (NeurIPS 2023),
<https://arxiv.org/abs/2305.15208>.
The positive fixed-weight sum remains strictly proper for the collection of
polygon marginal distributions because ordinary CRPS has positive weight; the
threshold component alone is only proper, not strictly proper below the
threshold.  This is a marginal/composite score, not a strictly proper score for
the joint spatial copula.  Heterogeneous/non-iid events do not break propriety,
but dependence changes generalized-posterior information scaling and makes
temperature calibration necessary.  See Gneiting & Raftery (2007),
<https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf>,
and Allen, Ginsbourger & Ziegel (2023), <https://arxiv.org/abs/2202.12732>.
Sweep a small `lambda` grid, select using held-out whole-event-block ordinary
CRPS plus `twCRPS`, and reject settings that materially degrade ordinary CRPS.
Do not select on observed extreme cases.

Status: implemented in `npe_oddrin/ace.py` / `legacy/phase5_ace.py`.  The run
uses theta- and
simulator-source/config-fingerprinted repeated-draw caches, train-only
normalisation, separate RNG streams, slope/intercept/NRMSE plus low-cost
surrogate validation, exact sample counts, and hard split-Rhat/ESS/finiteness
gates.  The final high-J observation-local active-design attempt failed before
posterior release: local affine NRMSE was `0.462` (limit `0.35`), and the
adaptive round had `r=0.774`, slope `0.665` and affine NRMSE `0.543`.  Direct
labels were reliable, but the scalar surrogate did not preserve the low-cost
geometry.  No additional GPU run is warranted and no GBI posterior is selected.
Well-specified simulated held-out data can calibrate concentration/coverage,
but cannot choose robustness to the real misspecification because that
discrepancy is absent.  Robust beta claims require preregistered contaminated
scenarios or honest held-out real event blocks (Pacchiardi, Khoo & Dutta,
<https://arxiv.org/abs/2104.03889>; Syring & Martin,
<https://arxiv.org/abs/1509.00922>).

### 2. Preconditioned Student-t NPE (completed; rejected)

Precondition/fine-tune the current Student-t NPE around the observed pilot
region using tempered forest-proximity or short SMC-ABC weights, with an ESS
floor and local SBC. This reallocates amortisation capacity near an OOD
observation without changing the conditional posterior at fixed `x`.

Sources: Kelly et al. (2026), <https://arxiv.org/abs/2602.18004>, and PNPE,
<https://arxiv.org/abs/2404.13557>.

Status: completed with the pod-native 61,440-row Student-t bank, a strictly
positive 25%-ESS random-forest localization, and matched neural seeds 31--33.
All strengthened weighted validation, context-dependence and local calibration
gates passed.  Nevertheless, every seed worsened event-equal CRPS, the compound
proper score and proper twCRPS@100 relative to its seed-matched Student control;
both independent predictive replicates agreed in direction.  Preconditioning
therefore reallocates amortisation successfully but does not repair the
scientific misspecification.  Do not attach RNPE until its denoising sampler has
passed convergence gates.

Focused source check: use per-parameter regression forests from a compact fixed
pilot summary and average their observation-leaf proximity weights.  Mix them
with uniform weights, `W_i(rho)=(1-rho)/N + rho W_i_RF`, and target ESS
fractions 1, 1/2, 1/4 and 1/8, initially refusing ESS below roughly 7,500 of
61,440.  Because this weight depends only on `x`, `p_w(theta|x)=p(theta|x)`
wherever it is positive, so NPE needs no posterior correction.  Split before
weighting/resampling; use weighted train-only preprocessing, weighted local
validation NLL, local SBC, and at least three neural seeds.  If the nearest
weighted bank simulations remain far from the observation, preconditioning
cannot manufacture support and proposal simulations are required.

### 3. Local predictive recalibration and misspecification map (completed; identity)

Fit a low-capacity monotone Cal-PIT map to randomized count PITs using only
pre-outcome event/polygon features (MMI, exposure, area, predictive median and
spread), with event-block cross-validation. This is a predictive calibration
layer and localization diagnostic, not a corrected scientific parameter
posterior.

Source: Dey et al., <https://arxiv.org/abs/2205.14568>.

Status: Phase 16 built the required mask-aware Student-t NPE and generated all
113 honest leave-one-event-out train forecasts before exposing their labels.
The preregistered cross-fitted beta Cal-PIT gate did not pass, so the identity
transport was selected and persisted.  On the exploratory 57-event comparison
the identity result was statistically unresolved and slightly worse in point
proper scores than the frozen Student reference.  Recalibration is not a fix.

### 4. Variance-standardized local sinh--arcsinh field (screening)

For latent GRF `Z`, test

`U = tau * (sinh(asinh(Z)+epsilon) - m_epsilon) / s_epsilon`.

Unlike the failed global skew-​`t` event error, positive local skew can create a
large polygon-level excursion without moving all polygons in the event. Hold
marginal mean/variance fixed, use common random numbers, and measure the
transformed empirical correlation curve because nonlinear marginal
transformation does not preserve the original covariance/range. Select a fixed
`epsilon` only with held-out training-event blocks, or include it as a
conditioning/parameter input for coherent uncertainty.

Sources: Jones & Pewsey (2009), <https://doi.org/10.1093/biomet/asp053>;
Yan, Jeong & Genton on sinh--arcsinh transformed spatial fields,
<https://marcgenton.github.io/2020.YJG.JJSDS.pdf>; Xu & Genton on transformed
random fields, <https://doi.org/10.1080/01621459.2016.1205501>.

Status: fixed-theta mechanism sweep completed; stopped before a simulation bank.

Update after regenerating the current screen: the earlier concentration signal
was stale.  With 4,096 base posterior-predictive datasets, `top_share` has
q=0.876 and lies well inside the 1--99% band; `within_sd` and all variograms are
also inside.  Signed sinh--arcsinh, convex-MMI/density and nugget sweeps do not
justify a bank.  In particular, negative epsilon improves several medians but
is solving a statistic that is not an outlier.  This route is stopped.

The sole corrected 1--99% failure among 23 pooled statistics is
`dead_event_share`: observed logit -1.128 versus posterior-predictive median
-0.405, q=0.0046.  The base simulator creates too many zero-death events.  A
minimal zero-deflation/hurdle reporting channel, nested at zero effect, is the
next structural test; unlike the old large-outcome residual it is motivated by
an outcome statistic calibrated against the full posterior predictive.  Since
the same train outcomes formed the posterior, this PPC is a conservative,
exploratory localization diagnostic rather than a held-out model test.

This signal is not an artefact of choosing the Gaussian baseline.  A separate
4,096-dataset CUDA posterior-predictive screen under `npe_student` gives the
same median -0.405 and q=0.0059 for `dead_event_share`; polygon `zero_share`
remains ordinary (q=0.441) and `top_share` remains inside the band (q=0.842).
The structural experiment therefore modifies only base-zero multi-polygon
events, the exact population used by `dead_event_share`, and leaves single-
polygon events and every positive simulated event unchanged.

### 5. Robust learned summaries / explicit detector (not promoted)

An MMD penalty on learned summaries may prevent misspecified low-MMI polygons
from dominating the encoder while retaining parameter information. Source:
Huang et al. (NeurIPS 2023), <https://arxiv.org/abs/2305.15871>.

For detection alone, regularize the embedding toward a reference Gaussian and
bootstrap an MMD null with leave-one-event-out witness contributions. Source:
Schmitt et al., <https://arxiv.org/abs/2406.03154>.

Risks: one real dataset makes representation alignment noisy; strong penalties
can collapse information and return the prior. These are lower priority than
proper scoring and preconditioning.

Final disposition: no additional MMD-regularised GPU sweep was authorized.
The proposed adaptation treats heterogeneous event tokens from one observation
as the real sample required by the original method and can reduce discrepancy
by deleting an informative direction.  The explicit dead-event summary already
demonstrated the stronger targeted result—repairing that PPC worsens proper
polygon/tail scores—and the fully validated PNPE experiment showed that
summary-localized capacity allocation also worsens prediction.  Learned-summary
MMD is therefore retained as a representation-sensitivity idea, not an
unresolved simulator/model-selection candidate.  The implementation audit and
formal reconsideration conditions are recorded in
`ROBUST_SUMMARY_DISPOSITION.md`.

## Negative/low-priority conclusions carried forward

- Global posterior mixtures of Student-t NPE and weighted ACE only interpolate
  the existing CRPS/tail trade-off; they do not dominate it.
- More ACE simulations are unlikely to fix a target-definition problem; cost
  calibration needs slope/intercept/RMSE and low-cost-region checks, not only
  Pearson correlation.
- Further RNPE tuning is paused until a production sampler passes split-R-hat,
  ESS, divergence, and independent-dequantisation gates.
- Test-set numbers are exploratory because the same 57 events have guided many
  model choices. Final claims need grouped cross-validation or a newly frozen
  event split.

## 2026-08-15 -- first corrected evaluations

### Phase 10 latent polygon effect: detector, not predictive fix

The Gaussian and Student-t latent-polygon models completed on the RTX 4090.
They were already running when the initialisation/validation-standardisation
repairs landed, so their numerical values are exploratory; the strong negative
predictive result does not justify spending another full bank/training run.
The identifiability controls were strong: the regression slopes of posterior
mean `s_p` on true `s_p` were 0.868 (Gaussian) and 0.831 (Student-t), with
correlations 0.97 and 0.94; the `s_p=0` negative controls returned posterior
means 0.179 and 0.170 versus prior mean 1.0.  On the real observation,
`s_p=0.838 +/- 0.148` and `0.777 +/- 0.161`, while `tau` fell from the null's
roughly 1.7 to 0.790 and 0.842.  This is direct evidence that the original
local GRF scale was absorbing omitted between-polygon heterogeneity.

It did not improve prediction.  Gaussian latent-polygon test event/polygon
CRPS was 0.3394/0.0691 and Student-t was 0.3644/0.0724.  Against the canonical
Student-t NPE, paired event-cluster bootstrap differences in overall polygon
CRPS were +0.0116 [0.0014, 0.0229] and +0.0149 [0.0050, 0.0305].  The model is
therefore retained as a misspecification diagnostic and rejected as the next
predictive model.

### Proper tail audit of the existing fixed-range candidate

`legacy/phase11_metric_audit.py` re-evaluated the saved fixed `rho=0.05`
Student-t candidate against the canonical Student-t NPE with 10,000 paired
event-cluster bootstrap replicates.  Overall polygon CRPS difference was
+0.00003 [-0.00616, 0.00300], equal-event CRPS difference -0.01488
[-0.03607, 0.00681], and proper polygon `twCRPS@100` difference -0.00015
[-0.00254, 0.00238].  Thus the apparent historical `y>100` residual gain is
not yet a demonstrated proper-score gain.  Same-law selection calibration is
even more revealing: the canonical Student-t model's historical residual
1.295 has a predictive selection-null mean 2.032 (excess -0.737, two-sided
predictive p=0.228), and the old fixed-range model's 1.009 has null mean 1.517
(excess -0.507, p=0.388).  Neither is evidence of upward tail bias.
Three corrected, seeded `rho=0.05` Student-t retrains gave event CRPS
0.3271/0.3127/0.3120 and polygon CRPS 0.0594/0.0566/0.0584.  Their mean
0.3173/0.0581 does not improve the canonical Student-t 0.3153/0.0575, and no
seed's paired cluster interval established an overall, equal-event, or proper
tail-CRPS gain.  The old single-seed 0.3004 event score was a training-noise
outlier.  Fixed short range is therefore not retained as the fix.
The best retrain (`s1`) nevertheless passes the corrected independent-stream
SBC with 200 observations: mean 50/80/90/95% coverage
0.487/0.792/0.897/0.942, all 13 rank-uniformity chi-square p-values above
0.11.  Its lack of real predictive gain is therefore not an amortisation or
calibration failure; range shortening simply does not solve the real mismatch.

### Pure marginal-CRPS ACE: first sampler attempt rejected

A J=4 Student-t ACE cost used 245,760 matched simulator draws.  The global
real-context surrogate check was strong (Pearson 0.9995, Spearman 0.9926,
slope 1.0078, raw NRMSE 0.0338), but the lowest-cost prior quartile was weaker
(Pearson 0.8015), motivating a direct posterior-region check.  Corrected
synthetic validation selected `beta=1.0` (held-out CRPS 0.3922), while 3.16
degraded sharply to 0.7111.  The first final sampler attempt was rejected
before prediction: 128 chains x 32 retained draws had acceptance 0.241 but
split-Rhat 1.65--2.25 and minimum ESS 96.6.  No posterior predictive row was
written.  Retry only with longer within-chain trajectories, NPE-informed
initialisation, the same hard convergence gate, and direct simulator validation
at posterior draws.

### Pure marginal-CRPS ACE: converged target, invalid local amortisation

Two fixed-`beta=1` retries reused the same J=4 Student-t CRPS cost network and
started dispersed chains from the real-observation `npe_student` posterior.
The 64-chain, 1,024-draw-per-chain run still failed the release gate at
split-Rhat 1.0722 for `kappa` despite minimum ESS 744.5.  Increasing warm-up to
20,000 proposals and retention to 4,096 draws per chain resolved sampling:
acceptance was 0.231, maximum split-Rhat 1.0125 and minimum ESS 4,733.3.

The converged generalized posterior was nevertheless rejected.  At 48 draws
spanning its surrogate-cost quantiles, each rescored with 64 fresh matched
simulator replicates, the amortised/direct costs had Pearson correlation
0.8112, Spearman correlation 0.7503, slope 0.7626 and affine NRMSE 0.5439.
These miss the preregistered release gates of Pearson >=0.90 and affine NRMSE
<=0.35.  No predictive files or comparison row were written.  This shows that
excellent prior-wide correlation (0.9991 in the retry) does not protect ACE
against local surrogate exploitation around a misspecified real observation.
Relaxing the gate would reproduce the central failure of the earlier MMD-PB
attempt.  The next controlled experiment is an observation-local,
independently validated semi-amortised cost refinement; it must still pass the
same posterior-region direct-simulator gate before any predictive score is
reported.

### Observation-local ACE refinement: label reliability and staged gates

The first observation-local semi-amortised CRPS surrogate used a fixed 75/25
mixture of `npe_student` posterior draws and prior draws, with independent
J=16 training and J=32 validation ensembles.  It reproduced the cost well
prior-wide (r=0.9958, affine NRMSE 0.0906), but failed in the narrow NPE-local
stratum (r=0.8564, affine NRMSE 0.5235).  No posterior was released.

A common-theta simulator reliability experiment showed that the validation
target itself was noisy locally: J=32 versus independent J=256 gave r=0.9334
and affine NRMSE 0.3958; J=64 gave 0.9519/0.3224; J=128 gave
0.9791/0.2087; and two independent J=256 estimates gave 0.9855/0.1707.
Consequently the release experiment now uses J=64 training, J=128 validation,
and J=256 independent/final truth.  Its first round reached local
r=0.8972/NMRSE=0.4552: adequate only as a proposal, not a release target.
The code therefore distinguishes a finite proposal-stage gate
(r>=0.80, NMRSE<=0.60) from the unchanged final gates (r>=0.90,
NMRSE<=0.35, slope in [0.8,1.2], plus posterior-region checks).  Round 1 can
only generate support for fresh round-2 simulator labels; it cannot write a
predictive result.

### Multi-polygon zero-event extension: first encoder fails identifiability

The first 14-parameter Student-t zero-deflation NPE trained on 61,440 post-hoc
augmented bank rows after exact nesting, count-conservation and independent-RNG
checks.  Its fail-closed synthetic ladder rejected it before real-data
evaluation: recovery slope 0.0167, Pearson 0.0815, posterior-mean separation
between true pi_z=0.5 and 0 only 0.0090, and the pi_z=0 negative control mean
0.4015 (essentially the U(0,0.8) prior mean).  Additional neural seeds are not
justified for a failure this large.

The likely bottleneck is the generic mean/max hierarchy: the intervention
changes only a small number of log(10) values to log(11), while its sufficient
diagnostic is an event-level zero fraction.  A controlled follow-up appends the
exact corrected train-standardized `dead_event_share` logit to the unchanged
128-D hierarchy (129-D flow context).  Exact tests reproduce -1.1284652518 on
the real training observation and show strict monotonicity as eligible zero
events are converted to one; the no-summary architecture remains available as
an explicit ablation.  This tests representation sufficiency, not a new
simulator mechanism.

Important provenance correction: the pod's file named `npe_student` is an
August-7 retrain, not the July-12 local canonical checkpoint.  Their SHA-256
hashes and posterior means differ (pod/local posterior hashes begin
`075f870e`/`fa68e6be`; pod/local `mu` means 11.802/12.310).  All local-ACE and
zero-hurdle proposal work on the pod used the pod retrain.  It is now archived
locally with a `_remote` suffix, and no cross-machine comparison should pair
one checkpoint's posterior with the other's predictive ensemble.

The explicit-summary seed-17 run passes the synthetic ladder: recovery slope
0.576, true-0.5 minus true-0 posterior-mean separation 0.292, and true-zero
negative-control mean 0.200.  On the real training observation the posterior
predictive `dead_event_share` moves from the saved Student-t reference median
-0.405/q=0.010 to median -1.012/q=0.365, so the sole corrected screen failure
is resolved.  This is direct evidence that the earlier inability to learn the
new parameter was a conditioning-representation failure.

Prediction is a trade-off rather than a global win.  Against the correctly
matched August-7 pod Student-t retrain, ten common-seed CUDA replicates with
2,000 posterior draws give mean zero-hurdle minus Student-t
differences: event CRPS -0.01181 (MC SD 0.00077), dimension-weighted polygon
CRPS +0.00215 (0.00017), equal-event polygon CRPS -0.00652 (0.00087), event
twCRPS@100 -0.00128 (0.00031), and polygon twCRPS@100 +0.000995 (0.000067).
Event-cluster uncertainty remains much larger: the one saved paired forecast's
event CRPS difference is -0.01258 with 95% cluster interval
[-0.03719, 0.01018], while no polygon/tail interval establishes a gain.
Forecast mixtures interpolate the trade-off (zero-hurdle weights 0, .25, .5,
.75, 1 give event CRPS 0.3280, .3239, .3207, .3181, .3162 but polygon CRPS
.05670, .05711, .05752, .05808, .05886).  Do not tune this mixture on the
already exploratory test set.  Retain the model as a successful
misspecification/representation diagnosis, not a uniformly better champion.

Two preregistered neural replicates confirm that conclusion.  Seeds 18 and 19
both pass the same fail-closed synthetic controls: recovery slopes are 0.579
and 0.601, high-minus-zero posterior-mean separations 0.293 and 0.303, and
negative-control means 0.202 and 0.205.  Together with seed 17, real-data
`pi_z` posterior means are 0.317, 0.323 and 0.345, and the corrected PPC lower-
tail ranks are 0.365, 0.360 and 0.368.  This is unusually stable evidence for
the localized zero-event misspecification and for the need to expose its exact
summary to the amortised encoder.

The predictive scores do not replicate as a dominance result.  Seeds 17/18/19
have event CRPS 0.3124/0.3332/0.3260 (mean 0.3239) and polygon CRPS
0.05887/0.05953/0.06166 (mean 0.06002), versus 0.32497/0.05642 for the matched
pod Student-t reference.  Seed 18's paired cluster differences are +0.00826
[-0.00837,+0.02462] event, +0.00312 [-0.00083,+0.00636] polygon and +0.00073
[+0.00016,+0.00266] proper polygon twCRPS.  Seed 19 gives +0.00107
[-0.02987,+0.03015], +0.00525 [-0.00048,+0.01071], and +0.00190
[+0.00001,+0.00765], respectively.  The seed-17 event gain was therefore
training variability, while the polygon-tail degradation is reproducible.

### Outcome-blind Student-t deep-ensemble pilot

An equal-weight mixture of the pod Student-t retrain and the historical
`alpha=1` Renyi control (mathematically ordinary NPE, but trained before the
validation-normalisation repair) reduces the pod reference's exploratory
event/polygon CRPS from 0.32497/0.05642 to 0.32123/0.05579 and proper
event/polygon twCRPS from 0.10250/0.01521 to 0.10091/0.01469.  Paired event-
cluster intervals for the differences still include zero: event CRPS -0.00374
[-0.01028,+0.00261], polygon CRPS -0.00063 [-0.00436,+0.00115], and polygon
twCRPS -0.00052 [-0.00224,+0.00008].  Against the lucky Renyi member itself,
the mixture does not improve.  This is only motivation for a clean, seeded
deep-ensemble experiment; the pilot is not a candidate result.

`legacy/phase2_student.py` now seeds weight initialization before model
construction, passes the same seed to the split/minibatch trainer, fixes all
posterior/predictive RNG streams, saves total forecasts, and records training
provenance.  `legacy/phase11_forecast_ensemble.py` builds only equal-weight,
outcome-blind forecast mixtures and hashes every member.  No test score is
used to select its weights.

Code review then found that the first clean driver reset the identical Torch
stream for weight initialization and for the train/validation split.  Although
reproducible, this needlessly couples weights to split indices.  The completed
seed-31 result (event/polygon CRPS 0.33544/0.06482) is therefore a superseded
pilot, and the in-flight seed-32 process was stopped.  The confirmation uses
`init_seed=seed` and `train_seed=seed+1,000,003`, records every RNG stream,
train-only normalization, layout and output hash, and writes new `cleanv2`
artifacts.  The ensemble builder now also rejects duplicate forecast content
or replicate seeds and round-robin interleaves rows, so every complete
K-row prefix has exact 1/K member weight with polygon/total draws still paired.

### Observation-local ACE: deterministic-mixture importance replacement

The high-J local surrogate's random-walk sampler was not repairable by a long
run: 32 chains, 20,000 burn-in steps and 4,096 retained draws per chain still
gave median/max split-Rhat 2.08/6.51 and minimum ESS 16.4 despite acceptance
0.241.  It is rejected, not thinned or flattened into a posterior.

The replacement samples a fixed stratified 80/20 mixture of the real-context
Student-t NPE and the exact prior, and evaluates the balance-heuristic target
weights `p(theta) exp(-beta c_hat(theta)) / m(theta)` in CUDA batches.  Two
independent proposal replicates and their pool must each pass finite
normalization, ESS >=1000, relative ESS >=2%, maximum normalized weight <=1%,
and Hill upper-tail index <=0.70; replicate means and q10/q50/q90 must agree
within 0.15/0.25 pooled posterior standard deviations.  Adaptive round-two
training points use Gumbel-top-k PPS without replacement and the final saved
draws use exact-count systematic resampling.  Raw proposals, density/cost
terms, weights, hashes and seeds are serialized.  Hill is explicitly a tail
diagnostic, not PSIS.  Independent high-J global/local and posterior-region
direct-simulator gates remain unchanged.  A production J=64/128/256 CUDA run
was attempted; no prediction was released.

Both 32,768-row interim proposal replicates failed maximally: ESS 1.001/1.000
(relative ESS about 0.003%), maximum normalized weight 0.99948/1.00000, and
Hill indices 2.501/2.524.  Their posterior summaries disagreed by more than
1,100 pooled standard deviations.  The dominating rows were independent prior
draws near `sigma`'s upper and `tau`'s lower bounds.  This is not a candidate-
count problem.  One surrogate even predicted cost -0.050 although CRPS is
nonnegative.  Independent J=512 rescoring gives true costs 44.11/41.14 for
the two weight-dominating rows versus surrogate 7.73/-0.05.  The importance
failure therefore exposes a new boundary-extrapolation basin rather than a
usable generalized posterior.

The next refinement uses the round-one network only as an active-learning
acquisition function: select diverse low-predicted-cost quantiles from two
independent NPE/prior candidate pools, label all selected rows directly, and
retrain.  Failed round-one weights are never called a posterior.  The final
importance and direct-simulator gates remain mandatory and cannot be bypassed.
This follows the simulation-efficient discrepancy-emulation principle of
Gutmann & Corander's BOLFI, while using a deterministic neural-surrogate
design rather than their Gaussian-process acquisition (JMLR 17(125), 2016,
<https://www.jmlr.org/papers/v17/15-017.html>).

### RF observation-local NPE preconditioning pilot

The existing-bank variant of Kelly et al.'s preconditioning method was run on
all 61,440 Student-t prior-predictive pairs with a frozen 49,152/12,288 split,
40 deterministic train-only summaries and 128 trees for each of 13
parameters.  The summary contains no test outcome and includes the exact
corrected `dead_event_share=-1.1284652518`.  Per-tree observation-leaf weights
are normalized by leaf size, then averaged across trees and parameters.  Unit
tests pass the exact leaf formula, normalization, support-preserving ESS solve,
split coverage and the invariant that duplicate summaries receive equal
weights regardless of theta once forests are frozen.

The raw fit weights have ESS 2,643.5/49,152, maximum 0.00319 and 44.8% zeros;
the independently propagated validation proximity has ESS 680.0/12,288.  This
concentration is not merely a forest training artefact: weighted standardized-
summary distance has median 0.212 on fit and 0.205 on validation, versus
unweighted medians 0.864/0.865.  A uniform mixture preserves support and hits
ESS targets exactly.  At the selected 25% setting, rho=0.41294, ESS=12,288,
maximum weight=0.00133, weighted distance median=0.462, and the largest prior-
scale theta-mean shift is only 0.229 SD (`mu`).  The 12.5% setting falls below
the preregistered roughly 7,500-pair floor and is not the first training run.

Artifacts: `outputs/legacy/pnpe_rf/phase12_pnpe_rf_audit.json` and
`phase12_pnpe_rf_weights.npz`, including split/bank/source hashes.  This is
evidence that the existing bank contains local support near the observation,
so one ESS-25% weighted Student-t NPE is justified.  It remains
observation-local preconditioning rather than a reusable global amortiser, but
because the frozen positive weight is a function of x only, the conditional
posterior identity is preserved wherever support is positive.  Source:
<https://arxiv.org/abs/2602.18004>; the proposal/new-simulation PNPE precursor
is <https://arxiv.org/abs/2404.13557>.

### Clean three-seed Student-t ensemble

The corrected Student-t training script was then run from scratch at seeds
31--33 with separate weight-initialisation and split/minibatch streams,
train-only normalization, fixed predictive streams, and hash sidecars.  The
three exploratory test polygon CRPS values were 0.06178, 0.05588 and 0.06013;
event-total CRPS was 0.34263, 0.33151 and 0.35598.  This confirms substantial
training-seed variability even after the RNG and preprocessing repairs.

An outcome-blind equal-weight mixture of the three paired predictive
ensembles improves on the *mean* member: polygon CRPS 0.05926 to 0.05868,
equal-event polygon CRPS 0.26054 to 0.25831, polygon twCRPS@100 0.01630 to
0.01615, event CRPS 0.34337 to 0.34016, and event twCRPS@100 0.11259 to
0.11149.  It does not beat the matched archived pod Student-t forecast
(polygon/event CRPS 0.05642/0.32497; twCRPS 0.01521/0.10250).  Paired
event-cluster differences for ensemble minus archive are polygon CRPS
+0.00226 [-0.00281,+0.00683], event CRPS +0.01518
[-0.01209,+0.04218], polygon twCRPS +0.00094 [-0.00104,+0.00448], and event
twCRPS +0.00899 [-0.00649,+0.02333].  Thus ensembling reduces expected
seed risk but is not the requested predictive improvement.  It is retained as
a reproducibility/control result, not selected as a champion.

Artifacts: `outputs/legacy/phase11_npe_student_cleanv2_ensemble_*` and
`outputs/legacy/phase11_npe_student_cleanv2_ensemble_audit.{csv,md,json}`.  All
reported intervals resample events, and the historical observed-`y>100`
residual remains descriptive only.

Independent-stream CUDA SBC on 200 fresh observations (600 posterior draws
per member, equal 200-draw member contributions to the mixture) finds no
multiplicity-adjusted rank-uniformity failure.  The ensemble's aggregate
50/80/90/95% coverages are 0.530/0.820/0.918/0.963; Bonferroni-adjusted worst
chi-square/Cramer--von Mises p-values are 0.183/0.651.  This supports a mildly
conservative but calibrated synthetic posterior and reinforces that the
remaining real-data failures are simulator misspecification/model-selection
issues, not a grossly broken conditional density estimator.  Artifact:
`outputs/legacy/phase11_npe_student_cleanv2_ensemble_sbc_cuda.json`.

### Rejected polygon zero-inflation experiment

A concurrently developed `npe_zipoly_lam642` run reported exploratory
event/polygon CRPS 0.2983/0.0585 and twCRPS@100 0.0906/0.0147.  It is not a
valid candidate.  An exact count-space audit of all 61,440 x 170 simulated
event outputs found `total != sum(polygons)` in 805,958/10,444,800 rows
(7.716%; gap range -11,112,192 to +5,403,928), whereas the observed vectors
conserve exactly.  The implementation independently drops polygon counts and
subtracts every drop from the event total, double-counting overlapping/nested
polygon contributions before clamping.  Its apparently strong event score is
therefore for a non-nested simulator.

The family and fixed-lambda refinement were also informed by the repeatedly
used test split, lambda provenance is not serialized, predictive draws were
not saved for independent event-cluster rescoring, and the common comparison
registry would route its 13-dimensional posterior through the wrong base
simulator.  This result is retained only as a warning that reporting-error
extensions must enforce count conservation/nesting and carry simulator/code/
bank/seed metadata.  It must not be cited as a CRPS improvement.

### RF preconditioner tree-count confirmation

The complete RF localization was repeated independently with 400 rather than
128 trees per parameter.  The ESS-25% fit weights are stable: Pearson 0.99664,
Spearman 0.98776, total-variation distance 0.02155, cosine similarity 0.99748,
and 95.5% overlap among the top 5% rows.  Validation-weight Pearson is
0.99703.  The weighted summary-distance median changes only 0.4618 to 0.4667;
uniform-mixture rho is 0.41294 versus 0.40707, and every weighted theta mean
changes negligibly.  Raw fit ESS is 2,643.5 versus 2,572.8.  This rules out the
128-tree proximity as a materially unstable forest realization and supports
the already reviewed, hash-locked 128-tree artifact for the preregistered
weighted-NPE run.  Confirmation artifacts are
`outputs/legacy/pnpe_rf/phase12_pnpe_rf400_{audit.json,weights.npz}`.

### ESS-25% RF-preconditioned Student-t NPE

The hash-locked 128-tree ESS-25% artifact was trained once at preregistered
seed 0.  Exact raw train-event and train-polygon bank tensors were locked by
SHA-256 before training; derived compact summaries differed across macOS/Linux
only by at most 1.85e-7 and were accepted under a declared 5e-7 tolerance.
The 12,288 frozen RF-validation rows were split outcome-blind into disjoint
6,144-row early-stop and calibration halves.  Weighted validation NLL improved
7.3570 to 2.9453.  On 200 independently selected weighted calibration pairs,
aggregate 50/80/90/95% posterior coverage was 0.505/0.813/0.903/0.951, all
parameters occupied all ten rank bins, and the preregistered collapse gate
passed.  Only then were real outcomes loaded for finalization.

The localized amortiser does **not** improve exploratory real predictive
scores.  Against the matched pod Student-t forecast, polygon CRPS is
0.06131 versus 0.05642 (paired difference +0.00489
[-0.00365,+0.01620]), nonempty polygon CRPS 0.06872 versus 0.06324,
equal-event polygon CRPS 0.26374 versus 0.24934, and polygon twCRPS@100
0.01709 versus 0.01521 (difference +0.00188 [-0.00231,+0.01346]).
Event CRPS is 0.34137 versus 0.32497 (difference +0.01640
[-0.02177,+0.05630]) and event twCRPS 0.11052 versus 0.10250.  On the common
reference-defined top-six event-risk stratum, expected PIT increases by
+0.0729 [+0.0076,+0.1413], so localization is not a tail-calibration fix.

This is a scientifically useful negative result: x-only RF weighting can
concentrate amortisation without changing the exact conditional posterior,
and it passes local synthetic calibration, yet it cannot repair the real
simulator misspecification.  Artifacts:
`outputs_cuda/phase12_npe_student_pnpe25_s0_{gate,final}.json`, the final NPZ,
and `outputs/legacy/phase12_npe_student_pnpe25_s0_audit.{csv,md,json}`.

### Active local ACE refinement: rejected

The fail-safe active design was run with Student-t simulation and direct
J=64/128 train/validation labels.  Round one looked excellent globally
(Pearson 0.996, affine NRMSE 0.090) but remained inaccurate in the NPE-local
region (Pearson 0.897, NRMSE 0.455).  The round-one ensemble then selected
diverse low-predicted-cost and transformed-theta strata from independent
NPE/prior candidate pools; 2,048 train and 512 validation rows were labeled
directly and the ensemble was retrained.

Round two still failed before any posterior was sampled: local Pearson 0.905
with affine NRMSE 0.462, and the active/adaptive validation stratum exposed
Pearson 0.774, slope 0.665 and NRMSE 0.543.  This is a fail-closed result, not
a GBI posterior.  Together with the previous deterministic-mixture ESS~1
boundary failure, it shows that high global correlation is insufficient: the
current scalar neural cost surrogate does not resolve the low-cost geometry
that controls generalized-Bayes inference, even after targeted high-J active
labels.  Artifacts:
`outputs_cuda/phase11_npe_ace_local_t_active_hij_meta.json`, its log, and the
two hashed active-candidate tensors in `cache_cuda/`.

### Conservation-correct cell-reporting dropout: scale-one rejected

The polygon-level ZIPoly failure motivated a valid common-field successor.
Every exposed cell is assigned to one design-only disjoint finest-polygon/rest
reporting group; a group with latent count K is suppressed with probability
`pi_drop/(1+K/1 death)`, and both event totals and every original overlapping
or nested polygon are reaggregated from the same reported cell field.  The
mapping covers 99.3078% of 348,582 cells, includes 3.3608% overlap and 0.6922%
uncovered cells, 63 strict nesting pairs and 147 true-partition events.
Exact float64 count identities, removal balance, nesting, partition
conservation, separate reporting RNG and bit-exact `pi_drop=0` all pass.

A 61,440-row CUDA bank and 14-dimensional Student-t NPE were trained using
final reviewed source hashes and independent initialization/training streams.
The run then failed closed on fresh simulated `pi_drop=0` observations before
accessing test outcomes: mean inferred `pi_drop=0.395`, essentially the
Uniform(0,0.8) prior mean 0.4, versus the preregistered <0.25 gate.  Bank-only
diagnostics explain why.  The scale-one mechanism has only weak marginal
signal: Pearson correlation of `pi_drop` with event/polygon one-count shares
is -0.132/-0.126 and with zero shares only +0.020.  Thus the construction is
mathematically correct but its scale-one reporting parameter is not identified
by the current observations/encoder.  No real posterior or test predictive
was released.  Log: `outputs_cuda/log_phase14_npe_cellreport_t_scale1.txt`.

### Predictive recalibration audit: current artifacts are ineligible

Cal-PIT, distributional conformal prediction and SafeBayes were considered as
post-hoc fixes.  They cannot be fitted honestly from the saved forecasts.
Every saved "train" predictive was conditioned on all 113 train outcomes,
including the outcome it would calibrate; leaving an event out only while
fitting a recalibration map does not undo that base-forecast leakage.  Nested
polygons are not independent substitute calibration cases.  This is the same
double-use problem addressed by holdout/split predictive checks.  Relevant
primary sources are Cal-PIT (<https://arxiv.org/abs/2205.14568>),
distributional conformal prediction (<https://arxiv.org/abs/1909.07889>),
holdout predictive checks
(<https://academic.oup.com/jrsssb/article/86/1/194/7274627>), hierarchical
conformal calibration (<https://arxiv.org/abs/1809.07441>) and SafeBayes
(<https://arxiv.org/abs/1412.3730>).  No leaky calibrator was implemented.

A defensible future experiment is preregistered as follows: train a
simulation-only mask-aware Student-t NPE with explicit event missingness;
generate 113 genuine leave-one-event-out forecasts; fit one global
cross-fitted two-parameter beta P-P map on five design-only event folds; and
gate it with event-equal `CRPS + twCRPS@100 + 0.25 Brier(Y=0)` using a paired
event bootstrap.  Only after a train-OOF improvement gate may the map be
refitted on all 113 pairs and test outcomes unlocked.  The required mask-aware
base artifact does not yet exist, so current full-data predictives are
ineligible.

### Phase 14b explicit-summary identifiability pilot: no-go

The conservation-correct common-cell reporting model was given six explicit,
interpretable train-design summaries of event and structurally nonempty
polygon zero/exactly-one/one-to-five shares.  Its implementation and structural
preflight pass: the null is bit-exact with unchanged reporting RNG, common-field
aggregation and removal balance are exact, nested pairs remain monotone, and
true partitions conserve.  All recorded source hashes still match the reviewed
files.

The preregistered simulation-only information screen nevertheless fails closed
at both candidate count scales.  At scale 5, the ExtraTrees summary screen has
null mean 0.3582, high-minus-null 0.0943, recovery slope 0.1185 and sample
Pearson 0.3990.  At scale 10 these are 0.3289, 0.1321, 0.1664 and 0.4905.  Both
scales therefore fail every gate (required null mean <0.25, separation >0.20,
slope >0.25 and Pearson >0.60).  This screen is a cheap identifiability test,
not posterior validation, but failure is sufficient for the preregistered
no-go.  No real train or test outcomes were accessed, no production GPU NPE was
launched, and no test score was computed.  Do not train or evaluate Phase 14b
without a materially different identifiable observation channel.  Artifact:
`outputs/legacy/phase14b_cellreport_identifiability_pilot.json`.

### Phase 15 equal-family Student-t/rho=0.05 forecast: exploratory tie

An audit first found that the old remote polygon file and separately rebuilt
total file were not joint rows.  They were replaced by polygon and total arrays
returned together by one `StudentTSimulator` call (seed 11) from a saved
posterior whose float32 tensor matches the original exactly.  A new sidecar
locks the posterior, predictive hashes, shapes, layout and row-alignment
statement.  The family builder now rejects split/nonstandard input prefixes by
default and records strong versus legacy pairing provenance rather than
unconditionally claiming pairing.

The reviewed mixture gives exactly 1,000/2,000 draws to the standard Student-t
family and 1,000/2,000 to fixed rho=0.05.  The rho family uses deterministic
even-grid subsamples of 334, 333 and 333 draws from seeds 0, 1 and 2, giving
whole-mixture weights 0.1670, 0.1665 and 0.1665.  In-memory reconstruction from
the four hash-locked inputs is bit-exact for both output Parquets, including
round-robin family rows and identical polygon/total source indices.  A
design-only joint-row diagnostic has median per-event polygon-aggregate/total
correlation 1.000 for every member (means 0.9996--0.9998), versus approximately
zero after reversing total rows.

Against the jointly regenerated standard reference, the 20,000-replicate
paired event-cluster audit finds no supported proper-score improvement.  The
mixture-minus-reference differences are polygon CRPS +0.00023
[-0.00428,+0.00262], equal-event polygon CRPS -0.00388
[-0.01686,+0.00973], structurally nonempty polygon CRPS +0.00026
[-0.00460,+0.00286], nonempty equal-event CRPS -0.00390
[-0.01690,+0.00970], polygon twCRPS@100 +0.00003
[-0.00140,+0.00187], event CRPS -0.00981 [-0.02762,+0.00810], and event
twCRPS@100 -0.00527 [-0.01674,+0.00613].  Every proper-score interval contains
zero.  Some common reference-defined top-risk residual/PIT diagnostics move,
but they do not overturn the proper-score tie.

The cluster intervals describe sampling variation across the same 57 test
events conditional on the saved forecasts.  They do not correct the repeated,
adaptive use of this test split to choose rho=0.05, the contributing models or
the ensemble, and the candidate contains the reference itself at 50% weight.
Thus Phase 15 is a valid fixed-forecast paired comparison but remains
exploratory, not independent confirmation and not evidence of a CRPS fix.
Artifacts: `outputs_cuda/phase11_npe_student_remote_paired_meta.json` and
`outputs/legacy/phase15_student_rho0050_equal_family_paired_meta.json` plus
`outputs/legacy/phase15_student_rho0050_equal_family_paired_audit.{json,csv,md}`
(with the predictive Parquets under the Phase 15 prefix).

### Phase 16 mask-aware, event-cross-fitted Cal-PIT: identity selected; no final gain

Saved full-data posterior predictives were first ruled ineligible for honest
recalibration because every apparent train forecast had already conditioned on
its own outcome. Phase 16 therefore trained a new Student-t NPE with an exact
50/50 full-context/one-event-masked simulation schedule. Masked event and
polygon values, including NaN/Inf sentinels, provably cannot affect its
context. Separate initialization, split, minibatch, posterior, simulator and
PIT streams and the complete pod bank/source manifest are hash-locked.

The CUDA fit passed its preregistered simulation controls. Frozen validation
NLL improved 7.60543 to 0.29260; correct-context NLL beat deterministic
mismatches by 45.39/45.36 for full/LOO contexts. Aggregate SBC
50/80/90/95% coverage was 0.489/0.794/0.888/0.934 (full) and
0.494/0.793/0.885/0.940 (LOO). This demonstrates that the mask-aware
amortiser learned both conditioning regimes and is not a context-ignorant
prior sampler.

Each of the 113 train events then received a genuine 2,000-draw LOO forecast,
persisted before its label was referenced. Five fixed design-only folds fit
separate bounded beta-CDF P-P maps for totals and polygons. The diagnostic
maps were total `(a,b)=(1.2303,1.0907)` and polygon
`(0.8257,0.9283)`. The all-or-nothing proper-score gate rejected them:
total-block delta was +0.00871 (one-sided 90% upper +0.01825), total CRPS
+0.00862 and polygon zero-Brier +0.00251. Polygon-block CRPS improved, but
every preregistered condition was mandatory, so identity was frozen before
test access. This is evidence that one global monotone P-P map cannot jointly
repair total calibration and the polygon sparsity defect.

The reviewed finalizer persisted and verified a 2,000-row physical joint
forecast, created a model-global exclusive unlock, and accessed the 57 test
events once. Against the hash-locked jointly generated Student-t reference,
mask-aware-minus-reference paired whole-event differences were total CRPS
+0.00169 `[-0.02104,+0.02415]`, event-equal nonempty-polygon CRPS +0.00396
`[-0.01464,+0.02316]`, total twCRPS@100 +0.00296
`[-0.00561,+0.01121]`, polygon twCRPS@100 +0.00352
`[-0.00275,+0.01201]`, and the fixed compound +0.00514
`[-0.01982,+0.03116]` (10,000 paired event bootstraps). Overall
dimension-weighted polygon CRPS was 0.06071 versus 0.05610; total CRPS was
0.33136 versus 0.32967. Every proper-score interval contains zero.

The old outcome-selected residual over eight observed events >=100 deaths is
1.1350 versus 1.3921 for the reference. It remains descriptive only: selecting
on the realised outcome produces an intrinsically positive residual even
under a correct model, while Phase 16's proper tail scores move slightly in
the worse direction. It is not evidence of an unbiased tail. The full report
is `outputs_cuda/phase16_final/phase16_eventmask_student_s0_pseed16360_predseed16460_draws2000/final_test_report.json`
(SHA-256 `b4ad05e00a42ad7fd9e9bc5c8eae0d83fd85505ca1b9a01b25a53ae07445ada2`);
the joint predictive SHA-256 is
`310db1877c8e7063f9db2b1708de91353952c048b0f6a7587f3bd1d9d4455c06`.

Phase 16 is a leakage-controlled, synthetically calibrated negative result.
Together with the RF-PNPE and local/generalized-Bayes failures, it localizes
the remaining limitation to the scientific observation model rather than
ordinary amortization or a correctable global forecast calibration map.

### Phase 17 Student-t reporting contamination: broad score gains, zero-dependence failure

A new count-safe reporting channel was composed with the established
Student-t simulator.  It adds independent Poisson reports only to
structurally nonempty polygons and propagates their integer increments to the
corresponding event total.  The exact null, untouched coordinates, structural
empties, event/polygon increment identity, independent Bernoulli/Poisson RNG
streams and the float32 `2^24+1` boundary are tested.  The reviewed 61,440-row
Student bank, layout and source hashes are fail-closed.  This is a reporting
attribution model, not a common-cell physical mechanism for overlapping
polygons.

The constant model, `pi_c~U(0,.15)` and `lambda_c~U(0,20)`, passed synthetic
recovery for seeds 0 and 31 but failed the fixed current-split shortlist both
times.  In the matched seed-31 comparison, candidate-minus-Student differences
were the equal total/polygon CRPS block -0.00539 (95% event-bootstrap interval
[-0.01678,+0.00691]), fixed compound score -0.00799
[-0.02639,+0.01297], and twCRPS@100 -0.00221
[-0.01019,+0.00732].  The within-event zero-fraction CRPS worsened by +0.00226
[-0.00404,+0.00894], and no required uncertainty gate passed.  Its train-only
dead-event PPC remained discrepant: observed 0.244 versus predictive median
0.400, lower-tail probability 0.023.  Additional precision or seeds cannot
repair the event-sampling and zero-dependence failures.

The covariate model lets reporting probability depend on maximum MMI and
polygon population.  It passed its simulation recovery gate and yielded the
first resolved broad performance changes on the exploratory split:
candidate-minus-reference CRPS -0.01275 (one-sided 95% upper -0.00345),
compound score -0.01891 (upper -0.00652), twCRPS@100 -0.00640 (upper
-0.00201), and standardized dependence variogram -0.00574 (upper -0.00142).
Both independent 2,048-draw replicates had the same sign.  It nevertheless
failed the preregistered reporting-zero conjunction: zero Brier worsened by
+0.00097 and zero-fraction CRPS by +0.00469, while finite-ensemble MCSE was
slightly above its deliberately stringent precision limit.  It is retained as
an exploratory performance near-candidate, not as a demonstrated zero-process
repair or a confirmed champion.  Test-split reuse also precludes confirmatory
language.  Artifacts are the `outputs/legacy/phase17_tcontam_*_meta.json` files and
their corresponding `_gate` JSON reports on the GPU pod.

Two additional matched model/reference seeds qualify the performance signal
but do not stabilize it.  Across seeds 31/32/33, `C` differences were
-0.01275/+0.00066/-0.01947 and `S` differences
-0.01891/-0.00244/-0.02737; all three tail-score differences were negative.
Only seed 31 had `C` and `S` event-bootstrap upper 95% bounds below zero.
Zero-Brier, zero-fraction and variogram directions changed across seeds.  The
pre-fold registry therefore admits 17B to a separate cross-split lane solely
as a generic proper-score candidate, with three paired seeds and no
reporting-zero or large-event claim.

### Phase 17 variance-preserving nugget and hazard sharing: unidentifiable

The Student-t GRF was extended as
`sqrt(1-eta) Z_rho + sqrt(eta) epsilon`, preserving marginal variance and the
shared event-level Student-t scale.  Exact eta-zero, public seed repeatability,
seedless minibatch advancement and the `Beta(1,4)` shrink prior pass.  A frozen
2,048-row CUDA recovery screen with engineered polygon-size, nesting,
zero-discordance and covariance summaries rejected the parameter before a
full bank: eta recovery correlation 0.213, slope 0.0345, null prediction 0.483
and eta=.5-minus-null separation 0.0181.  Sigma remained partly recoverable,
showing the screen was not globally uninformative.  Artifact:
`outputs/legacy/phase17_nugget_identifiability.json` on the pod.

Partial hazard sharing used
`Z_h=sqrt(phi)Z_shared+sqrt(1-phi)Z_ind,h`, with phi=1 and all single-hazard
events bit-exact to the Student-t baseline.  Only 36/113 training events have
multiple hazards.  Its CUDA screen was flatter still: delta=1-phi recovery
correlation 0.0598, slope 0.00694, while the fixed ladder prediction moved
only 0.4998 to 0.5062 from fully shared to fully independent.  It was rejected
without a bank or real-outcome fit.  Artifact:
`outputs/legacy/phase17_hazardshare_identifiability.json` on the pod.  Together these
screens show that aggregated mortality counts contain too little covariance
information to infer either cell-scale nugget mixing or hazard-specific field
sharing; these parameters need a richer impact channel or external physics.

### Phase 18 design-linked occurrence rescue: coherent but null not identified

A narrow occurrence/severity hurdle was tested without changing positive
severity.  For a base-zero event, rescue probability is
`1-(1-p0)^s_e`, where `s_e` is a capped, design-only fatality-opportunity
index normalized to one at its training median.  A rescued event receives
exactly one death in an atomic cell sampled proportional to that opportunity;
the event total and every overlapping/nested polygon are then reaggregated
from the same cell.  Positive events are bit-exact, the exact `p0=0` null
consumes neither private RNG stream, increments are in `{0,1}`, nesting and
true partitions conserve, and all six invariant tests pass.

This construction is substantially more identifiable than cell-reporting.
On the frozen outcome-blind 2,048-row screen, held-out p0 recovery correlation
was 0.784 and slope 0.564; five-split minima were 0.714/0.492.  The fixed
truth ladder `{0,.1,.25,.5,.75}` mapped monotonically to
`{.196,.237,.318,.457,.584}`, with .5-minus-null separation 0.261.  However,
the exact-null estimate 0.196 failed the preregistered <=0.15 contraction gate
and is essentially the proposed `Beta(1,4)` prior mean 0.2.  The simulator can
learn large interventions but cannot confidently distinguish no rescue from a
small rescue channel.  The no-go was not relaxed after seeing the result; no
NPE, real-outcome fit or test score was run.  Artifact:
`outputs/legacy/phase18_rescue_identifiability.json`.

### Phase 19 bounded nonlinear MMI response: unidentifiable

The nonlinear-MMI candidate used one design-fixed, saturating softplus ramp
from MMI 7 to 8.5.  It was globally projected off the affine span of `[1,I]`
under event-equal training-design exposure weights, so its coefficient cannot
merely re-express the intercept or linear MMI term, and was normalized over
MMI `[4.3,12]`.  `gamma=0` is bit-exact Student-t; `gamma in [-.5,.5]` keeps
the response monotone (minimum analytic derivative 0.760), with a proposed
truncated `N(0,.25^2)` prior.  Orthogonality, bounded deformation, seed replay
and all five invariant tests pass.

The frozen outcome-blind 2,048-row recovery screen is a decisive no-go.
Gamma recovery correlation was 0.123 and slope 0.033; across five splits they
were only 0.123--0.196 and 0.032--0.046.  The fixed ladder's recovered range
was 0.0856 versus the required 0.40.  Sigma and tau correlations were
0.697/0.426, so the failure is specific to nonlinear MMI rather than wholly
uninformative summaries.  No bank or real-outcome NPE was run.  Artifact:
`outputs/legacy/phase19_nonlinear_mmi_identifiability.json`.

### Phase 20 constrained nonstationary local variance: no discrepancy and weak recovery

Rather than a confounded free spatially varying coefficient or range GP, the
screen allowed one signed coefficient multiplying the Student-t local GRF by
`exp(eta_mmi z_cell)`, where `z_cell` is a fixed within-event,
population-standardized maximum-MMI design covariate.  Population-weighted RMS
normalization preserves each event's average local variance; rho, field mean,
event-wide error and the common Student-t scale mixture are unchanged.
`eta_mmi=0` uses the bit-exact Student-t path.  Seven tests verify normalization,
direction, seed replay, raw-count summaries and common-cell aggregation.

Although the fixed intervention moves its target statistic by 0.774 null SD,
the 2,048-row screen cannot recover eta reliably: primary correlation/slope
were 0.451/0.175 and five-split ranges 0.411--0.492/0.147--0.194.  Fixed truths
`{-0.4,-0.2,0,.2,.4}` map only to
`{-0.070,-0.044,-0.009,.033,.068}`.  Moreover the independently hash-locked
Student train-only MMI-linked variance discrepancy is ordinary (randomized
same-law q=0.671, within its 1--99% interval).  The candidate therefore has
neither adequate identifiability nor an observed misspecification target, and
no bank or NPE is authorized.  Artifact:
`outputs/legacy/phase20_nonstationary_identifiability.json`.

### Phase 23 common-cell rescue plus reporting composite: still confounded

The two most promising partial mechanisms were combined without sacrificing
physical aggregation.  Rescue acts only on eligible base-zero events;
covariate reporting acts only on base-positive events.  Each addition is
assigned to a deterministic outcome-blind atomic cell, counted once in the
event and in every containing polygon.  This makes the channels disjoint at
the base-simulation stratum, while retaining nested/overlap coherence and true
partition conservation.  A predeclared 25% spike at `pi_z=0` was added to ask
whether explicit model absence could solve the continuous-prior null problem.
All six exact-null, RNG, float-safe log-update and aggregation tests pass.

The outcome-blind CPU pilot is nevertheless a no-go.  Reporting-probability
recovery correlation/slope were 0.335/0.118, MMI-slope recovery 0.360/0.133,
and the report intervention separation only 0.020 versus the required 0.040.
At the joint null, inferred rescue mean was 0.179 (required <=0.15), null-spike
probability 0.397 (required >=0.50), and reporting mean 0.062 (required
<=0.035).  Rescue recovery only barely passed the primary split and failed
the repeated-split minima.  Cross-talk controls passed, showing that the
failure is low information rather than an implementation collision.  No GPU
bank or NPE is authorized.  Artifact:
`outputs/legacy/phase23_composite_identifiability.json`.

### Phase 22 active-R threshold ordering: valid ablation, worse proper scores

The author's active R implementation was checked directly rather than inferred
from the old cross-validation notes.  Its `h_0` uses the strict threshold
`I>I0` first and adds covariate, event and local terms afterwards, whereas the
thesis equation and the production Python simulator threshold the complete
linear predictor.  Phase 22 therefore tests below-threshold leakage as an
explicit alternative ablation; it is not presented as a correction to the
thesis or as full R/Python bit identity.  Exact formula, boundary, RNG,
resumable-bank, context and fresh simulation-SBC controls passed.  The CUDA
bank contained 61,440 rows and the NPE trained for 5.84 minutes before saving
two independent 2,048-draw joint raw-count forecasts without accessing test
outcomes.

On the frozen exploratory 57-event evaluation, every primary point score was
worse than the seed-matched Student-t reference: event-equal CRPS `C` increased
by 0.00776 (95% event-bootstrap interval -0.00687 to 0.02585), compound proper
score `S` by 0.01233 (-0.00856 to 0.03775), proper twCRPS@100 `T` by 0.00375,
and zero Brier `Z` by 0.00328.  The within-event zero-fraction CRPS worsened by
0.00400.  Both independent predictive replicates had positive C/S differences,
so this is not a marginal Monte-Carlo failure worth rescuing with more draws.
The variogram point estimate improved, but it is neither sufficient nor a
primary selection endpoint.  The same-law joint PPC passed, while every
shortlist condition except that PPC and the variogram direction failed.
Artifacts: `outputs/legacy/phase22_active_r_threshold_s31_meta.json`,
`outputs/legacy/phase22_active_r_threshold_s31_predictive_counts.pt`, and
`outputs/legacy/phase22_active_r_threshold_s31_gate`.

### Phase 25 ShakeMap uncertainty propagation: available but unidentifiable

The initial Phase-23 availability audit inspected the wrong raw-object tree
and is superseded.  The separate
`IIDIPUS_Input_Alternatives/Sept25/ODDobjects/{Train,Test}` archive contains
paired cellwise `hazMean*`/`hazSD*` layers for all 170 events.  Exact
event/grid/hazard alignment succeeds for 169; one stale Iran object and one
Italian event with non-finite relevant SD are kept on the exact nominal path,
leaving 168 usable events and 1,287,445 unique aligned cell-hazard rows.

Uncertainty fields use the current USGS ShakeMap MMI proxy: normalized
Loth--Baker SA(1s) spatial correlation with 20/70-km components and a nugget.
The older Jayaram--Baker SA(1s) exponential model is a fixed sensitivity.
Distances are physical kilometres, hazards have independent fields, MMI is
clipped to `[1,10]` before the existing threshold, and `c=0` is the exact
Student-t simulator.  All covariance spectra used by the large-grid
circulant embedding were positive; sampled approximation error was at most
0.0042.  The archive contains only marginal total SD, not a phi/tau
decomposition or covariance, so these are explicitly working sensitivity
models rather than a reconstruction of the original ShakeMap joint field.

The frozen 2,048-row CUDA recovery screen rejects both families.  Under
Loth--Baker, recovery correlation/slope for the uncertainty multiplier are
0.320/0.0708; under Jayaram--Baker they are 0.330/0.0749.  Recovered means for
truth `{0,.1,.25,.5,1}` span only `{.475,.476,.481,.491,.531}` and
`{.474,.475,.480,.492,.533}`, respectively.  Nuisance scales remain
recoverable and raw interventions move selected summaries, so this is
specific confounding/low information rather than a broken screen.  No bank,
NPE or outcome access is authorized.  Artifact:
`outputs/legacy/phase25_shakemap_uncertainty_identifiability.json`.  The obsolete
Phase-23 availability no-go must not be cited.

### Phase 24 fixed spatial rescue: honest train-LOO selects the identity

Phase 18 showed that the design-linked one-death rescue mechanism was
recoverable away from the boundary but could not distinguish an exact null
from a modest positive rescue probability.  Phase 24 therefore does not infer
that probability.  It treats `p0` as a known simulator setting on the frozen
grid `{0,.05,.10,.20}`, keeps the Student-t parameter vector 13-dimensional,
and trains one mask-aware conditional NPE after splitting base simulation rows
before grid expansion.  The rescue is base-zero-only, adds at most one death
to an outcome-blind atomic cell, and reaggregates every overlapping/nested
polygon from that cell.  Exact-null stored logs remain bit-identical and fresh
forecasts use integer counts.  Learning, context-dependence and full/LOO SBC
gross-collapse gates passed before any real outcome was referenced.

All four forecasts for each of the 113 training events were then generated
leave-one-event-out and persisted under a global lock before the corresponding
labels were exposed.  Selection used equal-event total and structurally
nonempty-polygon blocks, each scored by
`CRPS + twCRPS@100 + 0.25 Brier(Y=0)`, with a paired 10,000-replicate
studentized max-T bootstrap over all candidates, both blocks and two frozen
references.  Positive `p0` values slightly improved CRPS and zero Brier against
the newly trained internal `p0=0` control, but their simultaneous compound
upper bounds all crossed zero and total twCRPS worsened.  More importantly,
the entire Phase-24 model was materially worse than the established Phase-16
Student reference: depending on `p0`, mean compound excess was about
`0.0447--0.0466` for totals and `0.0573--0.0590` for polygons, with every
component condition failing.  The preregistered result is therefore `p0=0`
identity fallback; no test access is authorized.  Artifacts:
`outputs/legacy/phase24_fixed_rescue_student_s0_stage1.json` and
`outputs/legacy/phase24_fixed_rescue_loo/phase24_fixed_rescue_student_s0_forecastseed24160_draws2000/fixed_p0_train_gate.json`.

### Joint-impact nugget screen: extra impact channels do not identify it

Because mortality aggregates may erase covariance shape, the
variance-preserving nugget was screened again in the established joint
mortality/displacement/building Student-t simulator.  The local field is
`sqrt(1-eta) L Z_rho + sqrt(eta) L E`, preserving unit marginal variance and
same-cell cross-impact correlation while multiplying distinct-cell spatial
covariance by `1-eta`.  `eta=0` is the bit-exact joint Student-t path.  The one
known cell-unaligned event is excluded from polygon summaries while its valid
impact totals remain.  All 2,956 multivariate observed values are byte-redacted
before JSON decoding; the outcome-bearing event cache is never loaded.

The frozen 2,048-row CUDA screen is a decisive no-go.  Eta recovery
correlation/slope are only `0.205/0.0417`, with five-split ranges
`0.205--0.315/0.0417--0.0580`.  Fixed truths `{0,.1,.25,.5,.75}` map to
predicted means `{.479,.485,.495,.511,.525}`.  The predeclared joint-impact
dependence statistic shifts only `0.077` null predictive SD at `eta=.5`, versus
the required `0.5`.  Cross-impact rho remains recoverable (`r=0.524`), showing
that the multichannel simulator/summaries contain dependence information but
not this within-impact nugget fraction.  No new joint bank or NPE is
authorized.  Artifact:
`outputs/legacy/phase24_joint_nugget_identifiability.json`.

### Phase 21 repeated cross-split confirmation: 17B does not replicate stably

The covariate-dependent contamination model was the only development-split
candidate with a broad generic proper-score improvement, despite failing its
reporting-zero mechanistic target.  It was therefore frozen as a performance
candidate and compared with the Student-t reference in two outcome-blind,
design-stratified three-fold partitions of all 170 events.  Each of the six
folds was trained at seeds 31, 32 and 33.  All 18 paired forecast cells passed
learning, context and fresh simulation-SBC gates and were persisted before a
single held-out-fold label was unlocked.  A global audit validated every
forecast/hash/time ordering with zero score artifacts present; a separate
process then scored the folds, and an independent audit exactly recomputed all
18 reports from raw integer forecasts.

After averaging model seeds and retaining each event's two repeated-fold
values together, point estimates favour 17B but uncertainty and fold stability
do not.  Event-equal CRPS `C` changes from `0.34732` to `0.34333`
(`-0.00399`, about `-1.15%`; 95% event-bootstrap interval
`[-0.01711,+0.00880]`).  Compound proper score `S` changes from `0.50523` to
`0.49620` (`-0.00903`, about `-1.79%`; interval
`[-0.02873,+0.00989]`).  Proper tail score and zero Brier also improve in
point estimate, but their upper bounds do not provide a general rescue.  In
repeat 0 only one of three folds improves both C and S; in repeat 1 all three
do.  Training-seed effects are large: seed 31 worsens C/S by
`+0.01150/+0.01525`, whereas seeds 32 and 33 improve both.  Consequently the
predeclared pooled upper-bound, repeated-fold and stability conjunction fails.

This is a small, genuinely cross-validated signal worth reporting as
exploratory, but not a marked or mechanism-specific simulator improvement.
The result cannot support the original low-MMI reporting-contamination story,
and no new champion is selected.  Artifact:
`outputs/legacy/phase21_crosssplit_aggregate_v3.json`.

### Phase 26 joint-impact hazard sharing: aggregated data do not identify it

Partial sharing of the local Gaussian field across hazards was screened in the
joint mortality/displacement/building Student-t simulator.  With
`delta = 1 - phi`, each hazard receives a mixture of a common and a
hazard-specific GRF while retaining the same marginal variance, spatial
covariance within a hazard, cross-impact structure and common event/Student-t
scale.  `phi=1` is the bit-exact established joint Student-t simulator, and
single-hazard events are bit-exact for every `phi`.  All outcome inputs were
redacted or projected to identifiers before decoding; the screen used only
fresh simulated counts.

The frozen 2,048-row CUDA screen is a decisive no-go.  Delta recovery
correlation/slope are `0.0734/0.00640`; across five splits they range from
`-0.0014--0.0866/-0.00016--0.00865`.  Fixed truths
`{0,.10,.25,.50,.75}` all map to essentially the prior mean,
`{.5109,.5106,.5111,.5117,.5127}`.  The predeclared joint dependence
summary shifts only `0.0095` null predictive SD at `delta=.5`.  Channel-only
recovery also fails.  In contrast, the same 254 summaries recover tau
(`r=.524`), cross-impact rho (`r=.563`) and all three impact-specific sigma
parameters (`r=.527--.632`), so the failure is specific rather than a broken
screen.

Only 36 training events contain multiple hazards, and events with both multiple
hazards and multiple usable polygons number 14 for mortality and four each for
displacement and building damage.  The present aggregated observations therefore
cannot distinguish this narrow cross-hazard covariance component.  This does not
prove that physical hazards are fully shared; it rules out learning the extension
from the current data representation.  No 21-dimensional bank or NPE is
authorized.  Artifact:
`outputs/legacy/phase26_joint_hazardshare_identifiability.json`.

### Phase 26 summary-localized PNPE: calibrated amortisation, worse forecasts

To test whether ordinary prior-predictive NPE spends too little capacity near
the observed mortality regime, a random-forest PNPE preconditioner was rebuilt
against the exact canonical pod Student-t bank.  Forty train-only summaries
localize a strictly positive 25%-ESS training distribution (effective size
12,288 of 49,152 fit rows); summaries affect only the simulation-row weights.
The final hierarchical NPE still conditions on all event/polygon counts and
produces the original joint mortality count field, so no summary-to-count
reconstruction is required.  The fit and independent validation partitions
show similar localization, with no marginal summary extrapolation.

Seeds 31, 32 and 33 were trained to match the three frozen Student references.
All passed disjoint weighted validation, a correct-versus-mismatched-context
test and a strengthened 200-pair/600-draw local calibration gate.  Aggregate
90% coverage is 0.877--0.895 across the matched seeds (0.900 at the additional
seed-0 audit); every parameter occupies all ten rank bins and the context NLL
margins are 19.5--24.7.  Thus the negative predictive result is not explained
by a collapsed conditional flow.

All three seeds worsen the exploratory current-split primary scores relative
to their seed-matched Student controls.  Event-equal CRPS `C` differences are
`+0.02793`, `+0.00683` and `+0.01135`; compound proper-score `S` differences
are `+0.04090`, `+0.00859` and `+0.01600`.  Proper twCRPS@100 also worsens in
all three (`+0.00884`, `+0.00212`, `+0.00553`), and both independent forecast
replicates point in the same adverse direction for C/S within every seed.
Two seeds modestly improve zero Brier and within-event zero-fraction CRPS, but
the three-seed means of those differences are still adverse (`+0.00384` and
`+0.00330`).  Averaging eventwise over seeds gives C/S differences
`+0.01537/+0.02183`; clustered intervals include zero but there is no
directional case for a rescue run or cross-split confirmation.

This is evidence that reallocating amortisation effort toward the observed
summary regime is not the missing fix.  It does not repair scientific simulator
misspecification, and the standard Student-t NPE remains preferred.  Artifacts:
`outputs/legacy/phase26_phase26_pnpe25_pod_s{31,32,33}_gate.json` and
`outputs/legacy/phase26_pnpe25_pod_s{31,32,33}_current_split_gate.json`.

### Phase 27 separate event-wide and local tail indices: not identifiable

The established Student-t simulator uses one degrees-of-freedom parameter for
both the event-wide vulnerability error and the spatial local-error scale.
Phase 27 tested whether these scientifically distinct latent mechanisms can
support separate tail indices.  The 14-dimensional alternative uses
`sigma * t(nu_event)` for the event error and
`tau * sigma * GRF * sqrt(nu_local / ChiSquare(nu_local))` for the local field.
The exact diagonal `nu_event=nu_local` delegates to the frozen Student-t
simulator and is bit-identical through the public API.  The screen used only a
redacted 113-event design (576 polygons, 499 structurally nonempty), no real
outcomes, and summaries aimed separately at event-tail and within-event-tail
behaviour.

The bounded CPU precursor is a decisive no-go, so a CUDA bank was not built.
Event-index recovery has correlation/slope `-0.234/-0.048`; local-index
recovery is `0.092/0.0148`.  Across five splits, event correlations range from
`-0.234` to `0.138` and local correlations from `-0.032` to `0.260`.  Fixed
heavy-to-light ladders change their own recovered coordinates by only
`0.00378` and `0.00374`, while cross-talk exceeds the own-coordinate movement
by factors `2.48` and `2.27`.  Direct predeclared effects are only `0.206` and
`0.0775` null predictive SD.  In contrast, sigma recovery remains strong
(`r=0.698`) and tau retains some signal (`r=0.393`), so this is not a generally
broken summary learner.  The data representation cannot distinguish which
Student-t channel generated the tails; this does not establish that the two
physical mechanisms truly have the same tail index.  Artifact:
`outputs/legacy/phase27_separate_nu_cpu_screen.json` (SHA-256
`d61ce02c027dddf960f968dace724db6baecfc20432590a18272b1a32320da12`).

### Phase 28 joint-impact two-scale spatial range: not identifiable

The final spatial-information gap was tested by carrying the established
short/long range mixture into the joint mortality/displacement/building
Student-t simulator.  A shared weight `w` mixes range 0.15 and 1 degree while
preserving marginal variance and all cross-impact structure; `w=0` is the
bit-exact 20-parameter joint Student-t path.  The screen used equal-event
within- and cross-impact spatial summaries, a fully redacted design, repeated
splits and common-random-number ladders.

The frozen 2,048/256 CUDA screen is a decisive no-go and was reproduced in a
second deterministic full run.  Recovery correlation/slope for `w` are
`0.231/0.0258`; five-split ranges are `0.192--0.256/0.0207--0.0294`.  Fixed
truths `{0,.1,.25,.5,.75}` map to predicted means
`{.497,.499,.503,.509,.515}`.  The predeclared joint spatial count contrast
moves only `0.0958` null predictive SD.  Tau and impact scales remain
recoverable (`r=.357--.536`), so this is a specific information failure rather
than a broken simulator or learner.  No bank/NPE is authorized.  Artifact:
`outputs/legacy/phase28_joint_range_identifiability.json` (SHA-256
`b49e6c27fb732b60da6176e50e7086fee54919e98eb641a70c36352e058e4d24`).

### Phase 28 positive-count polygon reporting dispersion: identifiable for the wrong reason

The unfinished Phase-9 idea was closed with a count-safe Student-t successor.
Every structurally nonempty positive polygon count is multiplied by a
mean-one lognormal reporting factor and rounded with a lower bound of one;
zeros and structurally empty polygons remain zero, event totals remain their
independently reported value, and `s=0` is bit-exact.  This is explicitly an
administrative reporting-product model, not a common-cell conservation model;
overlapping/nested polygon relations are audited rather than assumed.

The outcome-blind 512-row screen recovers `s` strongly (`r=.891`, slope
`.704`; repeated-split minima `.873/.683`) and its ladder separates by `.678`.
It nevertheless fails the scientific gates.  The null prediction mean is
`.1565` against a frozen `<=.15` ceiling, and the intended positive-count
log-dispersion statistic moves only `.0072` null SD against a required `.75`.
Recovery is instead dominated by the incompatibility between independently
perturbed polygon products and the unchanged event total: the three leading
features are polygon-sum/total log-ratio summaries, and the `s=1` ladder has a
mean nesting-violation rate of 3.62%.  Thus a flow could infer the parameter by
learning a reporting inconsistency that is not the target discrepancy.  No GPU
bank/NPE is authorized.  Artifact:
`outputs/legacy/phase28_polyreport_identifiability.json` (SHA-256
`0d8c9df6642a0a7935ae4f4bb99e688724b1003dbbd2ecba488c7f8881c846dd`).

### Phase 29 likelihood-power NRE/SNIS: ratio scale and weights fail

The remaining amortised likelihood-power route was closed with an isolated
outcome-blind feasibility screen before training a beta-conditioned posterior.
Two independently initialized neural ratio estimators used the exact 61,440-row
Student-t bank, a fit-only normalization set and disjoint 4,096-row early-stop,
affine-calibration and final-audit roles.  The screen never loaded real
outcomes.  It evaluated untruncated global and context-conditional SNIS weights
on a frozen beta grid.

Classification is excellent rather than underfit: audit AUC is `.9909/.9903`,
BCE `.0929/.0950`, ECE `.0055/.0046`, and the true joint theta is at mean
retrieval percentile `.989/.988` among 4,096 independent prior candidates.
The likelihood-ratio scale is nevertheless invalid for tempering.  About
29--31% of audit logits have absolute magnitude above 20; the required
`E_joint[1/r]=1` log diagnostic is `-2.47/-2.36`; and the calibrated replicas
differ by centered RMSE `3.53` nats on audit pairs and `4.86` nats over the
1,048,576-cell conditional grid despite high Pearson correlations.  At
conditional beta=1, q10 ESS is only `26.5/32.7` of 4,096, minima are
`2.48/2.41`, and maximum weights reach `.595/.590`.  Ensemble conditional
weights fail at beta `.75` and `1`; superficially better global ESS cannot
rescue unreliable ratio scale.

The decision is `NO_GO`: no beta-conditioned NPE, real-outcome temperature
selection or predictive score was authorized.  Artifact:
`outputs/legacy/phase29_student_powerpost_nre_feasibility.json` (SHA-256
`c17a97a83481da696e5513428a6be78da54a0e8212aacea39cf31e413d0f569f`).

## 2026-08-16 -- final model-selection decision

All frozen registry candidates and the subsequently authorized literature
alternatives have now either completed their predictive protocol or failed a
preregistered recovery/release gate.  No model passes the joint CRPS,
proper-tail, calibration and stability requirements.  The Student-t NPE is
retained as the least-refuted primary model; the zero-event occurrence deficit
and omitted between-polygon heterogeneity are reported as detected but
unresolved simulator misspecifications.  The small covariate-contamination
cross-split mean gain is retained as exploratory and not promoted.  Full
method-by-method synthesis, metric caveats and evidence paths are in
`MODEL_SELECTION_FINAL.md`.

## 2026-08-16 -- Phase 30 full-training override of recovery-screen stops

At the author's request, every scientifically plausible `no bank` row in the
final selection table was run through a full CUDA experiment rather than being
stopped by weak parameter recovery.  Each arm used a 61,440-row simulation
bank, a trained NPE, two independent 2,048-row raw-count posterior-predictive
replicates, and the matched Student-t seed in the Phase-17 proper-score
evaluator.  These current-split comparisons remain exploratory because the
57-event split has already been reused.  Negative deltas favor the candidate.

| Candidate | seeds | mean delta C | mean delta S | mean delta twCRPS | disposition |
|---|---:|---:|---:|---:|---|
| mortality nugget | 3 | `-.005244` | `-.008054` | `-.002502` | 2/3 C/S signs favorable; cross-split queued |
| MMI-linked nonstationary variance | 3 | `+.000142` | `-.000047` | `+.000292` | effectively null; no cross-split |
| mortality hazard sharing | 3 | `-.009283` | `-.014621` | `-.004222` | all 3 C/S/tail signs favorable; cross-split queued |
| nonlinear MMI | 3 | `-.002340` | `-.005520` | `-.003266` | 2/3 C/S and 3/3 tail signs favorable; cross-split queued |
| ShakeMap `hazSD` | 1 | `+.003939` | `+.004183` | `+.000279` | adverse; stop |
| separate event/local tail indices | 3 | `-.004555` | `-.006748` | `-.001707` | 2/3 C/S/tail signs favorable; cross-split queued |
| positive-count polygon reporting | 3 | `-.010621` | `-.015441` | `-.003750` | all 3 C/S/tail signs favorable; cross-split queued |
| three-impact nugget | 1 | `+.023107` | `+.036640` | `+.008517` | clearly adverse; stop |
| three-impact hazard sharing | 1 | `+.025406` | `+.037826` | `+.005714` | clearly adverse; stop |
| three-impact range mixture | 1 | `+.016285` | `+.025772` | `+.003820` | clearly adverse; stop |

This changes the interpretation of the earlier recovery screens: they were
valid warnings that the added physical parameter itself would be weakly
identified, but not sufficient evidence that integrating over the enlarged
simulator could not improve prediction.  In particular, the hazard-share
posterior remains close to its shrinkage prior while its three predictive
replicates all improve C/S/tail; any scientific claim must therefore be about
predictive model averaging, not identification of the physical sharing
coefficient.  Five outcome-blind repeated-cross-split confirmations (two
design-only repeat plans x three folds x three training seeds) were queued in
the order nugget, hazard sharing, nonlinear MMI, separate tail indices, and
positive polygon reporting.  Their frozen Student reference forecasts are
reused, and all 18 candidate forecasts for an arm must exist before its first
fold label is scored.

## 2026-08-17 -- Phase 31 spatial-kernel and multivariate completion

The final author-requested sweep trained eight further simulator extensions on
CUDA, each with a 61,440-row all-event simulation bank and NPE seeds 31, 32 and
33. All 24 models completed. Each produced two independent 2,048-row joint
integer posterior-predictive replicates and was evaluated against the
seed-matched frozen Student-t forecast. All learning, context, fresh-SBC and
same-law PPC gates pass; every strict current-split shortlist decision is
false. Independent reconstruction from the saved raw counts reproduces every
event score and all 20,000 whole-event bootstrap values exactly.

The candidate mechanisms were:

1. `km_exp`: replace the degree-grid distance approximation with a local
   physical metric (`dy=111*dlat`, `dx=111*cos(latitude)*dlon` km) and retain
   an exponential kernel with 111-km range;
2. `km_matern32`: use a fixed Matérn-3/2 kernel on that physical metric, with
   length `89.5808` km chosen to match the exponential correlation at 111 km;
3. `km_matern32_nugget`: add a variance-preserving independent field,
   `sqrt(1-eta) Z_Matern + sqrt(eta) epsilon`, with `eta~Beta(1,4)`;
4. `smooth_mmi_v2`: replace the hard `I>4.3` activation with a compact cubic
   transition of inferred width `w~U(0,.30)`, retaining the exact hard-threshold
   Student-t path at `w=0`;
5. `separate_corr`: infer distinct cross-impact equicorrelations for the
   event-wide and local errors;
6. `impact_tau`: infer mortality, displacement and building-damage local/event
   scale ratios separately;
7. `vulnerability_scale`: multiply displacement and building vulnerability
   predictors by separate coefficients, with mortality fixed to one; and
8. `twofactor_lmc`: combine the established correlated long-range field with
   impact-specific independent short-range fields using three variance
   fractions.

Three-seed mean score differences (`candidate-reference`; negative is better)
are:

| Candidate | delta C | delta S | delta twCRPS | C/S favorable seeds |
|---|---:|---:|---:|:---:|
| `km_exp` | `-.010824` | `-.016688` | `-.003624` | `3/3; 3/3` |
| `km_matern32_nugget` | `-.003999` | `-.007333` | `-.002448` | `2/3; 2/3` |
| `km_matern32` | `-.001006` | `-.002962` | `-.002047` | `1/3; 1/3` |
| `smooth_mmi_v2` | `-.000180` | `-.001326` | `-.000620` | `1/3; 1/3` |
| `twofactor_lmc` | `+.005388` | `+.007495` | `-.001155` | `1/3; 1/3` |
| `vulnerability_scale` | `+.006296` | `+.010384` | `+.001661` | `0/3; 0/3` |
| `separate_corr` | `+.020913` | `+.029103` | `+.002689` | `0/3; 0/3` |
| `impact_tau` | `+.035046` | `+.047971` | `+.007849` | `0/3; 0/3` |

Only `km_exp` improves `C`, `S`, tail score, zero Brier and zero-fraction CRPS
at all three seeds. Its pooled event-bootstrap intervals still cross zero:
`C=-.0108 [-.0356,+.0144]` and `S=-.0167 [-.0545,+.0226]`, and only seed 32
passes the stringent forecast-Monte-Carlo precision gate. It is retained as a
directional physical-distance sensitivity, not promoted as a winner. The
plain Matérn result is driven by seed 31 and reverses at seeds 32--33;
Matérn+nugget is also seed-unstable; smooth MMI is effectively null. All four
multivariate candidates worsen mean `C/S`, and impact-specific `tau` is
clearly adverse with both pooled 95% intervals above zero.

Posterior contraction does not support mechanistic identification. Nugget
`eta` and smooth width have posterior 95% widths approximately equal to their
prior widths. Vulnerability and LMC weights are also prior-like. Event and
local cross-impact correlations both concentrate high, but their difference
does not contract materially. Impact-specific tau contrasts retain equality
while all three levels rail high. Positive lower quantiles for boundary-null
parameters are not evidence against their exact null under continuous priors.

Two implementation issues were recovered without invalidating completed
results. The first smooth-MMI runner evaluated `0*infinity` for inactive cells
whose design covariates contained infinities, causing a pre-bank NaN. An
isolated v2 masks inactive/invalid cells before the CDF and passes exact-null,
RNG and CUDA regression tests. The canonical multivariate Feather V1 file was
not corrupt, but PyArrow dataset scanning could not consume its legacy IPC
layout; a V2 copy was made and verified exactly equal for all 450x5 values.
The four multivariate plans lock both hashes and select only Train rows for the
model; byte-level reads of the single IPC record batch are not claimed to be
outcome-firewalled.

Evidence and plots:

- audited table/metadata: `outputs/legacy/phase31_results_audit.{json,md,csv}`;
- score overview plus eight posterior and eight predictive-check figures:
  `outputs/legacy/phase31_figures/README.md`;
- byte-identical local pod backup: `outputs/legacy/phase31_pod_backup/` and
  `cache/phase31_pod_backup/`.

The final 24-run result is therefore `NO-SHORTLIST`, not a claim that all
spatial alternatives are physically false. The most useful remaining signal
is that expressing the existing exponential correlation in physical
kilometres may be preferable to the degree-grid approximation. Confirmation
requires genuinely new events or an outcome-blind alternate-split protocol;
the reused 57-event split cannot support a definitive selection claim.

## 2026-08-17 -- Phase 32 clean Gaussian baseline SBC

The original `npe_subnat` SBC artifact was not reused: it predates the RNG and
training-provenance repairs, and its historical theta/simulator stream reuse
invalidates the saved rank result. A fresh architecture-identical baseline was
therefore trained on a new 61,440-row CUDA Gaussian prior-predictive bank. The
12-parameter model uses the established hierarchical count embedding and
conditional spline flow, with 55,296 fit rows, 6,144 held-out validation rows,
fit-only normalization, and distinct initialization and split/minibatch seeds.
No real outcome vector is used.

Training is healthy rather than collapsed: validation NLL improves from
`2.390` to `-3.980`; on 512 frozen validation pairs, correct-context log
density exceeds a cyclic no-fixed-point mismatch by `43.19` nats on average
(one-sided lower 95% bound `41.83`), with 99.6% of pairs favoring the correct
context. The checkpoint reload is bit-exact through `weights_only=True`, all
state and posterior tensors are finite, and every posterior draw respects the
prior support.

Two independent full SBC replications each used 500 fresh prior draws, an
independent CUDA simulator stream, and 1,000 posterior draws per simulated
panel. Ranks use the finite-ensemble randomized convention
`(less + U*(ties+1))/(L+1)` with a private tie stream. One replication passes
the familywise ECDF gate and one marginally fails it, so the predeclared
combined diagnostic uses all `M=1,000` observations at common `L=1,000`.

Aggregate central 50/80/90/95% coverage is
`0.497/0.790/0.891/0.939`, close to but slightly below nominal at the wider
intervals. Ten of twelve parameter ECDFs remain inside the 95% DKW band with
Bonferroni familywise control. `sigma` has mean rank `0.529`, maximum ECDF
deviation `0.0585`; `b_GNIc` has mean rank `0.530`, deviation `0.0670`; both
exceed the common band radius `0.0556`. The family-adjusted minimum
Cramér--von Mises p-value is `0.00747`. Both independent replications move
these parameters in the same direction, making the combined result more
consistent with small amortization bias than a single false-positive panel.
Ranks above one half mean the fitted posterior tends to place slightly too
much mass below the generating `sigma` and `b_GNIc` values. Coverage remains
near nominal, so this is mild location calibration error rather than gross
underdispersion or inference collapse.

Conclusion: the clean basic Gaussian NPE is broadly but not exactly calibrated
under its own simulator. This validates most of the inference pipeline while
also detecting a reproducible small approximation error in two coordinates.
It does not bear on real-data simulator adequacy. Evidence:

- combined ECDFs and readable summary:
  `outputs/legacy/phase32_sbc_gaussian_clean_s31_combined/README.md`;
- machine report:
  `outputs/legacy/phase32_sbc_gaussian_clean_s31_combined/phase32_gaussian_sbc_combined_report.json`;
- exact checkpoint: `cache/phase32_npe_gaussian_clean_s31.pt`;
- independent raw replications:
  `outputs/legacy/phase32_sbc_phase32_npe_gaussian_clean_s31*/phase32_gaussian_sbc_raw.pt`.

## 2026-08-17 -- Phase 32 Gaussian SBC with 245,760 simulations

To test whether the mild `sigma`/`b_GNIc` calibration error was caused by
limited amortization data, the architecture-identical basic Gaussian NPE was
retrained on a fresh 245,760-row CUDA bank, four times the preceding bank. The
model and initialization seed are unchanged. The split/minibatch seed remains
independent, normalization is estimated from the 221,184 fit rows only, and
24,576 simulations are held out for early stopping. Training takes 1,749 s on
the RTX 4090 and improves validation NLL from `1.287` to `-6.539`, compared
with `-3.980` for the 61,440-row model. Correct-context validation log density
beats a deterministic no-fixed-point mismatch by `60.52` nats.

The identical two SBC seed sets were reused deliberately. Consequently, all
1,000 generating theta values and their simulated totals/polygons are bit-exact
between the 61k and 245k models; this is a paired comparison of the fitted
posteriors. Each observation again has 1,000 posterior draws. Both 500-case
245k replications pass separately, and the combined result passes the 95%
familywise DKW gate for all 12 parameters. Aggregate 50/80/90/95% coverage is
`0.498/0.793/0.889/0.941`, and the Bonferroni-adjusted minimum CvM p-value is
`0.365`.

The earlier flagged deviations shrink strongly. `sigma` mean rank changes
from `0.5293` to `0.4986` and maximum ECDF deviation from `0.0585` to `0.0152`.
`b_GNIc` changes from `0.5299` to `0.5168` and `0.0670` to `0.0413`. Overall
coverage barely changes, so the main improvement is removal of systematic
rank-location error rather than indiscriminate posterior widening. Some other
coordinates move modestly in either direction, but all remain inside the
familywise band.

This experiment supports finite amortization/training information as a real
contributor to the 61k model's slight miscalibration. It does not isolate the
number of unique simulations from the larger number of optimizer updates per
epoch; an equal-gradient-update control would be needed for that distinction.
It also remains an under-simulator calibration result and says nothing about
whether the Gaussian simulator fits the observed earthquake panel.

Evidence:

- paired comparison: `outputs/legacy/phase32_sbc_gaussian_61k_vs_245k/README.md`;
- 245k ECDFs: `outputs/legacy/phase32_sbc_gaussian_clean_245k_s31_combined/README.md`;
- exact checkpoint: `cache/phase32_npe_gaussian_clean_245k_s31.pt`;
- bank audit: `outputs/legacy/phase32_phase32_npe_gaussian_clean_245k_s31_bank_audit.json`.
