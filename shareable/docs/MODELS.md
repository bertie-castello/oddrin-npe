# Running and using the report models

Run these commands from the `shareable/` checkout after installing the package.
The commands use CPU by default; add `--device cuda --sim-device cuda` for
training on a CUDA host. Generated data and fitted models belong in `.cache/`
and `results/`, respectively. Full dissertation budgets require substantial
memory and compute; smoke runs test the complete code path on a small design.

## Use a supplied checkpoint

No training or simulation-bank download is needed to draw a new posterior and
posterior predictive from any supplied core, embedding-width or SBC checkpoint:

```bash
python models/predict.py \
  --checkpoint checkpoints/core_models/univariate_gaussian__hierarchical_mortality__n61440__seed0.pt \
  --draws 1000 --output results/predictions/gaussian.pt
```

Replace `--checkpoint` with a file in `checkpoints/core_models/`,
`checkpoints/embedding_width/` or `checkpoints/sbc/`. Simulator identity,
parameter count, encoder and context width are read from checkpoint metadata
or descriptive filenames. For an externally supplied checkpoint without enough
metadata, provide `--model`. A 13-parameter model alone cannot distinguish the
shared Student-t model from the local-only Student-t model.

The result contains `theta`, `total_log`, `polygon_log`, `event_ids`, `model_id`
and `seed`. Counts are on the report scale `log(count + 10)`; recover counts
with `exp(value) - 10`. The full observation design and original Train/Test
split are used. This runner also loads checkpoints created by `models/train.py`.
A smoke checkpoint records its smaller event design and remains usable.

## Train a model

`models/train.py` generates prior simulations, trains the conditional flow,
draws its posterior, simulates held-out predictions and writes metrics:

```bash
python models/train.py univariate_gaussian
python models/train.py univariate_student_t
python models/train.py multivariate_gaussian
python models/train.py multivariate_student_t
```

| Model ID | Default simulations | Description |
|---|---:|---|
| `univariate_gaussian` | 61,440 | Gaussian mortality errors |
| `univariate_student_t` | 61,440 | Student-t event and local mortality errors |
| `multivariate_gaussian` | 245,760 | Joint Gaussian mortality, displacement and building damage |
| `multivariate_student_t` | 524,288 | Joint Student-t impacts |
| `univariate_local_student_t` | 61,440 | Gaussian event error and Student-t local error |
| `spatial_exponential_km` | 61,440 | Physical-distance exponential field |
| `spatial_matern32_km` | 61,440 | Matched physical-distance Matérn 3/2 field |
| `spatial_matern32_nugget` | 61,440 | Matérn field plus independent nugget |
| `spatial_range_mixture` | 61,440 | Short/long exponential range mixture |
| `smooth_mmi` | 61,440 | Smooth MMI activation |
| `zero_deflation` | 61,440 | Zero-reporting alteration and explicit dead-event summary |
| `nonlinear_mmi` | 61,440 | MMI bend with truncated Normal(0, 0.25²) coefficient on [−0.5, 0.5] |

Every ID uses the same entry point, for example:

```bash
python models/train.py spatial_matern32_nugget --seed 1
python models/train.py nonlinear_mmi --seed 1
```

Defaults are eight spline-coupling layers, width 128, up to 600 epochs with
30-epoch patience, batches of 512, 2,000 posterior draws and 1,000 predictive
draws. Override these with `--epochs`, `--patience`, `--batch-size`,
`--posterior-draws`, `--predictive-draws` and `--simulations`. `--output` selects
an independent run directory. A completed directory is not silently reused.

A bounded real-data execution check is:

```bash
python models/train.py multivariate_gaussian --smoke
```

This builds 64 simulations on five small real events, fits for two epochs,
samples and scores. Zero deflation additionally includes a training event with
multiple nonempty polygons. Its output is labelled `smoke`; these runs do not
estimate dissertation-quality posteriors.

Each run contains `checkpoint.pt`, `simulation_bank.pt` (when generated there),
`posterior.pt`, `predictive.pt`, `training_history.json` and `metrics.json`.
Metrics are computed on held-out events and exclude structurally empty
polygons. Model definitions are in `src/oddrin_npe/models/`, simulator mechanisms
in `simulation/` and `modifications/`, inference in `strategies/`, and plotting
entry points separately under `plots/`.

## Reuse simulation banks and compare embeddings

Build chunked simulations once, then fit multiple encoders or widths without
repeating simulation:

```bash
python models/build_bank.py multivariate_gaussian \
  --simulations 245760 --output .cache/multivariate_gaussian
python models/train.py multivariate_gaussian \
  --bank .cache/multivariate_gaussian --encoder pooled_across_impacts \
  --context-dim 128 --output results/runs/pooled_128
python models/train.py multivariate_gaussian \
  --bank .cache/multivariate_gaussian --encoder per_impact \
  --context-dim 128 --output results/runs/per_impact_128
python models/train.py multivariate_gaussian \
  --bank .cache/multivariate_gaussian --context-dim 32 \
  --output results/runs/pooled_32
```

Repeat with widths 64, 128 or 192 for the context-width comparison. Use
`--simulations 61440` or `245760` for the reported encoder/budget comparisons;
Student-t also uses 524,288. Chunked bank generation is resumable and checks
model, event ordering, device and seed before appending. The trainer still
loads the requested bank into memory; chunking limits simulation-generation
memory and enables reuse, not out-of-core neural training.

## Simulation-based calibration

```bash
python models/calibrate.py multivariate_gaussian \
  --checkpoint checkpoints/sbc/multivariate_gaussian_per_impact_245k.pt \
  --observations 1000 --posterior-draws 1000 \
  --output results/calibration/multivariate_gaussian_245k
```

The same command accepts the 61k joint checkpoint and the 245k mortality
Gaussian checkpoint (with `univariate_gaussian`). It generates independent
prior parameters, simulations, posterior samples and randomized SBC ranks,
then writes `calibration.pt`, diagnostics and ECDF figures. For a quick
execution check use `--observations 4 --posterior-draws 8`.
The report figure regeneration workflow is `evaluation/simulated_studies.py`;
use its `--help` for the selected simulated-study artifacts.

## RNPE representations

First generate a Gaussian mortality bank. The report explored larger budgets
up to 245,760 for the summary density:

```bash
python models/build_bank.py univariate_gaussian \
  --simulations 245760 --output .cache/rnpe_gaussian
python models/rnpe_summaries.py --channels 2 \
  --bank .cache/rnpe_gaussian --max-sims 245760 --name total_max
python models/rnpe_summaries.py --channels 3 \
  --bank .cache/rnpe_gaussian --max-sims 245760 --name total_mean_max
python models/rnpe_direct.py --bank .cache/rnpe_gaussian \
  --max-sims 245760 --name direct_counts
```

Two-channel mode retains the original total/maximum implementation. The
three-channel historical runner could not be located; the provided
reconstruction uses total, mean and maximum polygon counts, then the
`log(count + 10)` transform. Here “mean” means the mean of raw polygon counts,
not the mean of transformed values. This interpretation is documented because
the report does not specify the order of those operations. Exact duplicate
coordinates are removed before fitting the marginal density.

RNPE learns a marginal observation density and uses spike-and-slab HMC
cleaning before conditioning the parameter flow. The direct-count method
checks the fitted marginal density and MCMC convergence and saves failed-chain
diagnostics when those checks fail. A failure of those scientific checks is a
possible reproduced result, including the mixing difficulty discussed in the
report. Short chains verify execution, not convergence. The report's failed
chain traces are supplied for immediate figure regeneration.

## Generalized Bayes / multifidelity ACE

Use the supplied cost network with fresh mixture importance sampling:

```bash
python models/predict_gbi.py --draws 1000 --candidates 65536 \
  --output results/predictions/gbi.pt
```

The saved output includes importance-weight diagnostics. A small candidate
count checks execution; a useful posterior requires adequate effective sample
size. The code uses inverse temperature `beta_sum=0.0316` multiplying a sum of
113 training-event costs. The equivalent inverse temperature for their mean
is `beta_mean=113 × 0.0316=3.5708`, the approximately 3.57 value reported in the
thesis. Do not pass 3.57 to the summed-cost CLI.

To retrain the cost network and repeat the temperature-selection procedure:

```bash
python models/build_bank.py univariate_gaussian \
  --simulations 61440 --output .cache/gbi_gaussian
python models/train_gbi.py --bank .cache/gbi_gaussian \
  --npe-checkpoint checkpoints/core_models/univariate_gaussian__hierarchical_mortality__n61440__seed0.pt \
  --run-id report_gbi --device cuda --sim-device cuda
```

The full workflow validates the learned cost and selects the largest
continuously passing temperature. Different simulations can select a
different temperature. Its `--smoke` option reduces computational budgets;
validation gates can legitimately reject the resulting rough surrogate.

## Nonlinear mechanism screening

The report's fitted nonlinear model is `models/train.py nonlinear_mmi` above.
The earlier identifiability and fixed-coefficient ladder can also be rerun:

```bash
python models/screen_nonlinear_mmi.py \
  --output results/nonlinear_mmi_identifiability.json
```

A `NO-GO` screening decision is written as a scientific result rather than
reported as a command execution error. Repeated data splits require refitting
the exposure-based basis on each training design; the basis estimator excludes
held-out outcomes.

## Rosenbrock example

The Chapter 2 example has its own two-dimensional affine/spline implementation
in `examples/`. Fitting and plotting are separate commands:

```bash
python -m models.train_rosenbrock --simulations 50000 --epochs 300
python -m plots.introduction.rosenbrock \
  --checkpoint results/runs/rosenbrock/flows.pt \
  --output-dir results/runs/rosenbrock/figures \
  --table-dir results/runs/rosenbrock/tables
```

`--smoke` on the fitting command runs two epochs on 64 simulated examples.

## Repeated nonlinear-MMI comparison

The Appendix comparison has two balanced three-fold partitions and fitted
seeds 31–33. Rebuild its reported scores and confidence intervals from all
18 bundled individual score reports with:

```bash
python models/repeated_splits.py aggregate
```

To generate fresh banks, train both the nonlinear-MMI model and its
mortality-only Student-t reference, predict and score every cell:

```bash
python models/repeated_splits.py run --device cuda --sim-device cuda
```

CPU execution is supported with the default device settings. The full
experiment fits 36 networks, each using 61,440 simulations, a 300-epoch
limit and patience 20. Its cost is much greater than redrawing the report
figures. One bank per model and fold is reused across the three fitted seeds;
nonlinear MMI's basis is fitted on that fold's training design, so its bank
is not reused across folds. Existing forecasts resume only when the stored
experiment configuration and source hashes match.

A small executable check trains both models for two epochs using five real
events, 64 simulations and eight predictive draws:

```bash
python models/repeated_splits.py run --smoke --output results/runs/repeated_smoke
```

The reduced run checks execution and is not a scientific confirmation.
`--repeats`, `--folds`, `--seeds`, `--simulations`, `--epochs` and
`--predictive-draws` allow other explicit budgets. Partial runs are labelled
in their aggregate output.

Held-out numeric outcomes are replaced with placeholders during fitting,
and every requested forecast is persisted before actual held-out scoring.
C averages total and event-equal polygon CRPS, T applies the corresponding
100-death tail transform, Z averages zero-count Brier scores, and
S = C + T + 0.25 Z. Scores are averaged over fitted seeds and repeats for
each event before the event-cluster bootstrap. This reproduces the Appendix
estimand; newly trained weights and simulation streams may change the values.
The archived experiment's separate simulation-validation and Monte Carlo
selection diagnostics remain in its individual score reports. A new run
reports scores and does not claim to have passed those historical gates.
