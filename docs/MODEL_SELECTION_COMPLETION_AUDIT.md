# Model-selection completion audit

Date: 2026-08-16

## Verdict

**Complete under the preregistered exhaustion / promising-model fallback.**

This is a defensible negative model-selection result. It does **not** claim
that a new model reproducibly fixed CRPS, proper tail performance, or the
historical outcome-selected large-event residual. The Student-t NPE is retained
as the least-refuted working model, not as a validated description of the full
data-generating process.

## Closure evidence

- Every approved simulator-misspecification family was either trained and
  evaluated or stopped by an outcome-blind identifiability/recovery gate.
- The only small, broadly promising alternative, Phase17B covariate reporting,
  was taken through three initial seeds and a full two-repeat, three-fold,
  three-seed comparison (18 candidate fits and 18 matched controls). Its mean
  improvements were small, split/seed unstable, and its uncertainty intervals
  included zero.
- Phase28 closed the remaining positive-count polygon-reporting and joint
  spatial-range avenues; both failed their frozen scientific gates.
- Phase29 closed the existing-bank likelihood-power/NRE route. Classification
  was strong, but ratio normalization, replica stability, and conditional ESS
  failed, so importance-weighted beta-NPE was not authorized.
- RNPE v7 remained invalid (`Rhat_max=1.2623`, minimum ESS 78.35--100.9,
  `converged=false`), and no RNPE posterior is used in the final comparison.
- The historical robust-summary route is not promoted; its implementation and
  scientific disposition are recorded in
  [`ROBUST_SUMMARY_DISPOSITION.md`](ROBUST_SUMMARY_DISPOSITION.md).
- Three pod archives contain 239 files that were independently checked as
  byte-identical to the live pod copies; see
  [`../artifacts/archives/pod/README.md`](../artifacts/archives/pod/README.md).
- The final focused Phase28/29 audit ran 21 tests successfully. The broader
  candidate-specific tests and artifact audits are recorded chronologically in
  [`RESEARCH_LOG.md`](RESEARCH_LOG.md).

## Independent audit

An independent repository/result audit returned **GO** with no scientific or
provenance closure blocker. It verified the final synthesis, decisive artifact
hashes, tests, archives, pod idleness, and the promising-model fallback.

Two nonblocking archival limitations remain:

1. Early historical Phase2/3 prose in `PHASE_LOG.md` preserves an obsolete RNPE
   interpretation; later sections and [`RNPE_HANDOVER.md`](RNPE_HANDOVER.md)
   explicitly invalidate it.
2. The Phase28 joint-range deterministic rerun overwrote the first report copy
   rather than retaining two separate files. The rerun reproduced the decision,
   exact-null and ladder hashes, with numerical differences at most `2.3e-16`.

The complete scientific interpretation and method-by-method decision table are
in [`MODEL_SELECTION_FINAL.md`](MODEL_SELECTION_FINAL.md).
