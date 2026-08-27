# Core model benchmark

`scripts/benchmark_core_models.py` is the supported controlled comparison for
the four core models. It holds the flow, training schedule, held-out split,
posterior/predictive draw counts, predictive RNG seed, masks, and CRPS
implementation fixed while varying only:

- Gaussian versus Student-t latent errors;
- mortality-only versus joint-impact conditioning;
- pooled-across-impact versus per-impact polygon pooling for joint models;
- simulation-bank size;
- the final pooled context width, in the dedicated bottleneck ablation.

The benchmark training protocol permits at most 600 epochs and restores the
lowest-validation-loss checkpoint. Early stopping requires 30 consecutive
epochs without an improvement of at least `1e-4`; the plateau scheduler uses
patience 8. The generous ceiling is intentional: a run reaching the ceiling
before accumulating 30 bad epochs is not treated as converged. Every metrics
row records `max_epochs_configured`, `patience_configured`, and `batch_size`.

Exploratory architecture screens may explicitly use `--epochs 350` to reduce
turnaround time while retaining patience 30. This is the declared protocol for
the seed-0 bottleneck and impact-specific-tail screens; the Gaussian 245k/524k
convergence check retains 600 epochs. A 350-epoch screen that reaches its
ceiling before early stopping is labelled ceiling-limited and must be rerun
under the convergence protocol before being treated as a final estimate.

The exploratory seed-0 suite contains the two univariate models at 61,440
simulations, both multivariate models and encoders at 61,440 and 245,760, and
pooled multivariate Gaussian and Student-t at 524,288 simulations. The abandoned per-impact
524,288 fit is deliberately absent: seed 0 already showed that its larger,
separate impact encoders were inferior. The confirmatory matrix uses seeds 0,
1, and 2 for univariate Gaussian/Student-t at 61,440, pooled multivariate
Gaussian at 245,760, and pooled multivariate Student-t at 524,288. The last
budget is 20.97% of ABC-SMC's approximately 2.5 million simulator calls per
fit.

## Fair ABC-SMC reference

The ABC-SMC archive is resampled in its complete 19-parameter joint order and
run through the current Gaussian multivariate Python simulator. It is scored
on the same 57 held-out events and the same usable polygon masks as
multivariate NPE. It remains Gaussian; the benchmark does not append an
artificial Student-t `nu` value. Thus every method uses its own fitted error
law and the same downstream scoring protocol.

## Run locally or on CUDA

Install the package, restore its data and banks, then run:

```bash
python scripts/benchmark_core_models.py \
  --seed 0 \
  --sim-device cpu \
  --train-device cpu
```

On a GPU host, only the device flags change:

```bash
python scripts/build_bank.py \
  --variant multi_t --target 524288 --batch 512 --device cuda

python scripts/benchmark_core_models.py \
  --seed 0 \
  --sim-device cuda \
  --train-device cuda
```

Paths can be separated from the checkout without source edits:

```bash
export ODDRIN_CACHE_DIR=/attached-volume/cache
export ODDRIN_OUTPUT_DIR=/attached-volume/outputs
```

Alternatively pass `--bank-root` and `--output-root`. Do not mix CPU- and
CUDA-generated chunks in one bank directory. The command is resumable: a run
with a complete `metrics.json` is skipped. Filters such as
`--models multivariate_student_t`, `--encoders pooled_across_impacts`, and
`--bank-sizes 524288` make isolated replay possible.

For each focused follow-up seed, run the same command with the filters below:

```bash
python scripts/benchmark_core_models.py \
  --seed 1 \
  --confirmatory \
  --sim-device cuda --train-device cuda
```

The named profile selects only the four intended runs and does not retrain the
per-impact encoder or smaller multivariate banks. Repeat with `--seed 2`, then
consolidate the completed roots and score the equal-weight predictive mixtures:

```bash
python scripts/summarize_core_model_seeds.py
python scripts/bootstrap_core_model_comparison.py
```

To isolate whether a more compressed pooled representation helps, run the
predeclared one-seed bottleneck sweep:

```bash
python scripts/benchmark_core_models.py \
  --seed 0 \
  --bottleneck-sweep \
  --output-root outputs/benchmarks/gaussian_bottleneck_seed0 \
  --sim-device cuda --train-device cuda \
  --no-abc
```

This holds the Gaussian joint model, pooled encoder, 245,760-row bank,
polygon/event feature widths, flow, optimizer, seeds, and evaluation fixed. It
changes only the final context passed to the flow: 128, 64, or 32. The
`context_dim` column and nondefault `__ctx<width>` run suffix make the ablation
explicit and safely resumable.

The impact-specific Student-t modification is run separately so it cannot be
confused with the four core models or with the common-tail-index t-copula:

```bash
python scripts/build_bank.py \
  --variant multi_t_impact_tails --target 245760 \
  --batch 512 --device cuda

python scripts/modifications/run_impact_specific_tail_indices.py \
  --seed 0 \
  --output-root outputs/benchmarks/multivariate_t_impact_tails_seed0 \
  --sim-device cuda --train-device cuda
```

This 22-parameter model replaces the common `nu` with `nu_mortality`,
`nu_displacement`, and `nu_building_damage`. Each marginal remains Student-t,
but the impact-specific scale mixtures remove the common extreme-event scale
shock. Consequently `rho` is the latent Gaussian innovation correlation, not
an exact marginal t-copula correlation. This is the intended ablation: it asks
whether forcing all impacts to share one tail weight and one tail shock caused
the joint Student-t model's mortality loss.

## Outputs

```text
outputs/benchmarks/core_models_seed0/
├── core_model_benchmark.csv
├── core_model_benchmark.json
├── metric_definitions.csv
├── crps_by_bank_size.png
└── runs/<model>__<encoder>__n<bank>__seed0/
    ├── checkpoint.pt
    ├── posterior.pt
    ├── predictive.pt
    ├── training_history.json
    └── metrics.json
```

The wide CSV reports event and polygon CRPS, counts, 90% coverage, and mean
residual for mortality, displacement, and building damage. A matching
`*_delta_vs_abc` column is negative exactly when the run beats ABC-SMC for
that metric. Univariate rows leave non-mortality cells blank by design.

The consolidated copies are
`outputs/comparison/core_model_benchmark_seed0.csv` and
`outputs/comparison/core_model_benchmark_metric_definitions.csv`, with the
matching plot at `outputs/comparison/plots/core_model_benchmark_seed0.png`.

The confirmatory outputs are:

```text
outputs/comparison/
├── core_model_benchmark_all_seeds.csv
├── core_model_benchmark_multiseed_metric_definitions.csv
└── plots/core_model_benchmark_multiseed.png
```

`result_type=single_seed` preserves every completed run. `seed_mean` reports
the arithmetic mean and sample standard deviation across independently
initialized fits. `seed_ensemble` concatenates the three predictive ensembles
with equal weights and computes CRPS from that combined distribution; it is
not an average of the three CRPS values.

For the completed seeds, pooled multivariate Gaussian at 245,760 is the best
tested NPE for event mortality: mean CRPS 0.314423 (SD 0.014092) and ensemble
CRPS 0.311527, versus ABC-SMC 0.314969. Its polygon CRPS is worse than ABC-SMC
(ensemble 0.070324 versus 0.065595), and only one of the three individual
Gaussian fits beats ABC-SMC on event CRPS. This is evidence of a promising
model, not a seed-stable dominance claim. Pooled multivariate Student-t at
524,288 is consistently worse on event mortality (mean 0.334981; ensemble
0.333619), so increasing that bank beyond 500k did not close the gap.

The paired held-out-event bootstrap reaches the same cautious conclusion. For
the pooled Gaussian ensemble, event CRPS delta is -0.003441, but its 95%
interval is [-0.054593, 0.041447]; the data do not establish a statistically
stable win over ABC-SMC. Polygon delta is +0.004728 with interval [-0.005934,
0.013659]. These intervals resample held-out events as clusters, preserving all
of a sampled event's polygons.
