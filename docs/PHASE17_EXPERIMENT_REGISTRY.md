# Phase 17 model-misspecification registry

Status: frozen before the Phase 17 candidate predictives are evaluated.

The existing 113/57 event split is an **exploratory development split**.  It
has been used repeatedly and is not a pristine confirmatory test.  It may be
used to reject weak simulator changes cheaply.  A candidate can support a
scientific claim only after the same implementation, priors, and scoring rule
are frozen and the improvement is reproduced across design-stratified event
splits.

## Scientific baseline and score

The controlled baseline is the Student-t latent-error NPE.  Every candidate
below retains that error model unless explicitly described otherwise.  The
historical residual conditional on observed mortality exceeding 100 is
descriptive only: selecting and residualising with the same realised outcome
makes its well-specified null positive.  It is not a bias estimate and is not
a selection criterion.

Primary scores, all on `log(y + 10)`, are:

1. ordinary CRPS for event totals;
2. ordinary CRPS for mortality polygons, reported both dimension-weighted and
   event-equal, with structurally empty polygons also reported separately;
3. proper upper-tail threshold-weighted CRPS at 100 deaths for totals and
   polygons; and
4. train-only posterior-predictive checks for the predeclared discrepancy that
   motivated each simulator change.

Every candidate and Student-t control uses two independently seeded 2,048-draw
joint posterior-predictive replicates (4,096 draws total).  Uncertainty uses
20,000 paired whole-event bootstrap resamples with seed 26174001.  Polygons are
never bootstrapped as independent observations.  For event `e`, define

```
C_e = .5 CRPS(total_e) + .5 mean_nonempty_polygon CRPS
T_e = .5 twCRPS100(total_e) + .5 mean_nonempty_polygon twCRPS100
Z_e = .5 Brier0(total_e) + .5 mean_nonempty_polygon Brier0
S_e = C_e + T_e + .25 Z_e.
```

A current-split candidate is shortlisted only when it passes its mechanistic
recovery/control gates and all of: one-sided `U95(delta C) < 0`;
`U95(delta S) < 0`; tail noninferiority
`U90(delta T) <= .05 * reference T`; and `U90(delta Z) < 0` for the reporting-
zero candidates.  Among events with at least two nonempty polygons, CRPS of
the within-event zero fraction and a fixed `p=.5` variogram score on the
bank-standardized vector `[log(total+10), log(sum polygons+10), zero fraction,
<=5 fraction]` must both have negative point deltas and `U90 <= 0`.

Monte-Carlo stability is checked using eight fixed 512-draw blocks.  For
`C` and `S`, block MCSE must be at most 10% of the event-cluster SE and the two
independent 2,048-draw replicate deltas must have the same sign.  Precision may
be doubled once only when this MC gate fails, never in response to the score
direction.  These are shortlist gates, not confirmatory p-values.  All point
estimates and 95% intervals are retained even when a gate fails.

## Ordered candidates

### 17A. Student-t plus constant additive reporting contamination

For each **non-empty** polygon `j`, independently,

```
C_j ~ Bernoulli(pi_c)
N_j ~ 1 + Poisson(lambda_c)
Y_reported,j = Y_latent,j + C_j N_j.
```

The same reported additions are added to the event total.  Structurally empty
polygons are fixed at zero.  Priors are `pi_c ~ U(0, .15)` and
`lambda_c ~ U(0, 20)`, matching the earlier Gaussian-contamination experiment;
the first 13 parameters retain the Student-t priors.  Dimension: 15.

### 17B. Student-t plus covariate-dependent contamination

For non-empty polygons,

```
logit(pi_c,j) = a0 + a_MMI z(max MMI)_j + a_pop z(log population)_j.
```

The design-only covariates and their standardisation are frozen across splits.
Priors are `a0 ~ U(-6,-1.5)`, both slopes `U(-2,2)`, and
`lambda_c ~ U(0,20)`.  Dimension: 17.  The directional diagnostic
`P(a_MMI < 0)` is reported but is not itself a predictive-success gate.

### 17C. Variance-preserving independent GRF nugget

The local Student-t field becomes

```
Z_omega(s) = sqrt(1-omega) Z_rho(s) + sqrt(omega) e(s),
e(s) iid N(0,1),
```

before the shared per-event Student-t scale mixture.  Thus marginal local
variance is unchanged and, for distinct cells, correlation is
`(1-omega) exp(-d/rho)`.  `omega=0` is the exact Student-t baseline and
`omega=1` is an iid local field.  The preregistered prior is
`omega ~ Beta(1,4)`, shrinking toward the thesis baseline while retaining full
support; `Beta(1,9)` is a predeclared prior-sensitivity check if a full model is
authorized.  Dimension: 14.  A paired simulation ladder at
`omega={0,.1,.25,.5,.75}` must demonstrate recovery before real fitting.

### 17D. Partly independent fields across hazards

For hazard `h` in a multi-hazard event,

```
Z_h(s) = sqrt(r_h) Z_shared(s) + sqrt(1-r_h) Z_ind,h(s).
```

The current model is `r_h=1`.  Because only 50/170 events have multiple
hazards and mortality is observed after cumulative aggregation, fixed screens
at `r_h={1,.5,0}` must first move a predeclared dependence statistic by at
least 0.5 baseline predictive SD and permit useful simulation recovery.  Only
then is `r_h` inferred, with the exact prior fixed before fitting.

### 17E--17I

In order: conservation-respecting polygon allocation/reporting; an
occurrence/severity hurdle; a nonlinear low/high-MMI mortality response;
nonstationary spatial variance/range; and, only as a labelled alternative,
the active R implementation's below-threshold leakage.  The last is not a
correction to the Python simulator: thesis equation 3.2 on revised-thesis page
55 thresholds the complete mortality impact, which the Python code implements,
whereas the active R algebra thresholds intensity before adding vulnerability
and error.

## Cross-split confirmation

Simulation banks contain all 170 events, so they are reused without generating
new outcomes.  Only encoders/flows are retrained.  Before cross-split scoring,
two repeated sets of three approximately equal design-stratified event folds
and their hashes will be frozen with seeds 26170301 and 26170302 using
outcome-blind exposure, polygon-count, hazard-count, and event-ID strata.
Every shortlisted model is retrained with model seeds 31, 32 and 33, paired to
the same Student-t control seeds.  Within each repeat, a stable improvement
requires negative `C` and `S` point deltas on at least two of three folds.  The
pooled whole-event `C` and `S` deltas must have paired-bootstrap `U95 < 0`, the
tail criterion above must pass, and no fold may degrade either primary score
by more than 2% of its Student reference.  A mechanistic claim additionally
requires consistent improvement of its motivating discrepancy.

### Frozen post-development performance lane for 17B

This amendment was written after the single development-split 17B scores but
before constructing or examining any cross-split fold.  The unchanged
covariate-contamination model is admitted only as a **generic proper-score
performance candidate**, because on the development split its `C`, `S`, `T`
and fixed variogram upper 95% bounds were all below zero.  It explicitly did
not repair its motivating reporting-zero discrepancy: zero Brier and
within-event zero-fraction CRPS worsened, and the inferred MMI direction did
not support the proposed low-MMI channel.  Therefore cross-split success could
support a predictive-performance claim, not a reporting-zero or large-event
mechanism claim.  The priors, design covariates, bank transformation, flow,
score definitions and seeds may not be changed.  `Z` and zero-fraction effects
will be reported on every fold with no post-hoc noninferiority margin and are
not removed from the model-selection record.

Candidates and literature alternatives that fail are retained in
`RESEARCH_LOG.md`; they are not silently retuned on the 57-event split.
