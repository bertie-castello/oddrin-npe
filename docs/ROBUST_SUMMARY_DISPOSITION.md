# Disposition of learned robust-summary NPE

Date: 2026-08-16

Decision: **do not run the historical Phase-6 robust-summary sweep as a model
selection candidate.**  This is a scientific/methodological no-go, not an
unreported failed training job.

## Why the existing runner is not valid evidence

`scripts/phase6_robstat.py` adapts Huang et al.'s robust-statistics method by
treating the 113 event tokens from one heterogeneous observation as the real
sample for an MMD penalty.  This is not the independent-real-dataset setting
used to motivate the method.  Event tokens differ systematically in exposure,
hazards and polygon design, and are coupled by one common posterior context.

The historical implementation also predates the audit repairs:

- it constructs the model before seeding and therefore does not provide the
  claimed bit-identical lambda-zero control;
- it fits standardisation on training and validation rows together;
- its `phase6_checks.py` equality test referenced in the docstring does not
  exist;
- it uses an unbiased finite-sample MMD that may become negative while the
  representation itself is optimized, allowing the encoder to exploit the
  estimator rather than match distributions; and
- its median bandwidth takes the first combined rows, which are simulated
  tokens only in the usual call, rather than a randomized balanced subset.

Repairing these implementation details would still leave the central
scientific issue: the penalty can reduce discrepancy by erasing the one
direction in which the simulator is known to fail.

## Stronger experiments that supersede the proposed sweep

1. The explicit-summary zero-hurdle experiment exposes the exact corrected
   `dead_event_share` to the flow.  It recovers the added parameter and repairs
   the train PPC at three seeds.  Proper polygon CRPS worsens from `0.05642` to
   a three-seed mean `0.06002`, and polygon-tail degradation replicates.  This
   shows that the problematic direction is learnable, but fitting it in the
   tested simulator family does not improve the forecast.
2. The pod-native Phase-26 PNPE uses 40 train-only summaries to place 25%-ESS
   positive weight near the observation while the final hierarchy still
   conditions on and predicts the complete count field.  All three seeds pass
   local calibration/context gates, but all worsen CRPS, compound score and
   `twCRPS@100` against matched Student controls.
3. Phase-16 mask-aware Cal-PIT supplies honest event-LOO train forecasts and
   selects the identity map.  There is no cross-fitted evidence that discarding
   or remapping the incompatible direction helps prediction.

Together these tests separate representation capacity, simulation-bank
locality and prediction.  They show that hiding the zero-event discrepancy is
not a credible path to a marked proper-score improvement and would not identify
a corrected scientific simulator.

## Reconsideration condition

Revisit robust-summary learning only with genuinely independent real
calibration datasets or a newly frozen external event panel, a corrected
nonnegative/held-out witness objective, and a mask-aware cross-fitted protocol.
It may then be useful as a robustness sensitivity analysis.  It is not an
outstanding candidate under the present data and model-selection goal.

Primary method reference: Huang, Bharti, Souza, Acerbi & Kaski (2023),
<https://arxiv.org/abs/2305.15871>.
