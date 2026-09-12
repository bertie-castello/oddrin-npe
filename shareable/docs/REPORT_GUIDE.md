# Guide to the report results

This repository accompanies **Neural Posterior Estimation for Earthquake Impact Prediction: Extensions to the ODDRIN Model**, MSc thesis Draft 9, Umberto Castello. The scope follows the figures, numerical tables, models, and experiments in that report. Supporting data and fitted results are included so figures can be rebuilt without a GPU or access to the author's original workspace.

Run commands from the repository root after installing the project:

```bash
python -m plots.reproduce
python -m evaluation.report_tables
```

The first command recreates all 21 numbered figures (22 PDF files because Figure 2.1 has two panels), alongside PNG previews. The second recomputes the numerical results tables from the included forecasts and experiment summaries. Figures go to `figures/`; numerical tables and diagnostic summaries go to `tables/`. The two architecture diagrams require a working LaTeX/TikZ installation. `python -m plots.reproduce --skip-diagrams` rebuilds the remaining figures.

The commands render retained report evidence. Fresh model training is a separate workflow described in [MODELS.md](MODELS.md). Retraining can change the results, and expensive experiments use substantially larger budgets than the smoke checks. File hashes and asset roles are recorded in [the asset manifest](../data/asset_manifest.json); [DATA.md](DATA.md) describes the input data.

## Figures

The machine-readable list is [report_manifest.json](../report_manifest.json). Figure filenames retain their report names to make the connection to the manuscript unambiguous.

| Report figure | Content | Plot implementation |
|---|---|---|
| 1.1–1.3 | Event hazard, covariate, and impact-polygon maps | `plots/introduction/event_anatomy.py` |
| 2.1 | Affine and spline transformations and log derivatives | `plots/introduction/transformers.py` |
| 2.2–2.3 | Conditional Rosenbrock posterior and KL comparisons | `plots/introduction/rosenbrock.py` |
| 2.4–2.5 | NPE architecture and spline coupling diagrams | `plots/introduction/architecture.py` |
| 3.1 | Randomised-rank SBC ECDFs | `plots/calibration/sbc.py` |
| 3.2 | Marginal credible-interval coverage | `plots/calibration/sbc.py` |
| 3.3 | Posterior location accuracy and contraction | `plots/calibration/sbc.py` |
| 3.4 | Held-out synthetic predictive recovery | `plots/calibration/predictive_recovery.py` |
| 4.1 | Gaussian CRPS illustration | `plots/introduction/crps.py` |
| 4.2 | Paired mortality CRPS differences against ABC–SMC | `plots/performance/crps_comparison.py` |
| 4.3 | Held-out PIT, interval width, and event residuals | `plots/performance/predictive_diagnostics.py` |
| 4.4 | Derived local variance share and latent standard deviation | `plots/performance/predictive_diagnostics.py` |
| 4.5 | All 19 joint-model posterior marginals | `plots/performance/predictive_diagnostics.py` |
| 5.1 | RNPE clean-state and slab-responsibility traces | `plots/robustness/rnpe_mixing.py` |
| 6.1 | Gaussian and Student-t posteriors for tau and nu | `plots/alterations/tail_parameters.py` |
| 6.2 | Gaussian event errors with local Student-t errors | `plots/alterations/local_student_t.py` |
| A.1 | Spatial, nonlinear-MMI, and zero-deflation comparisons | `plots/alterations/sensitivity.py` |

To rebuild a subset:

```bash
python -m plots.reproduce --only calibration performance
python -m plots.reproduce --only robustness alterations
```

## Tables

| Report table | Content | Reproduction source |
|---|---|---|
| 1.1 | Model notation | Model specification, not an estimated result |
| 1.2–1.3 | Error and fragility priors | `src/oddrin_npe/core/config.py` and `core/priors.py` |
| 2.1 | Rosenbrock NLL and KL divergence | `python -m plots.introduction.rosenbrock` |
| 2.2–2.3 | Embedding input features | `src/oddrin_npe/core/embedding.py` and `core/summaries.py` |
| 4.1 | Held-out mortality CRPS | `tables/table_4_1_mortality_crps.csv` |
| 4.2 | Computational cost | `tables/table_4_2_computational_cost.csv` |
| 4.3 | Context width and impact-pooling ablations | `tables/table_4_3_embedding_architecture.csv` |
| 5.1 | RNPE nominal and retained dimensions | `tables/table_5_1_rnpe_representations.csv` |
| 5.2 | GBI versus joint Gaussian NPE | `tables/table_5_2_gbi_crps.csv` |
| 6.1 | Gaussian, Student-t, and local Student-t scores | `tables/table_6_1_error_distributions.csv` |
| 6.2 | Spatial-kernel comparisons | `tables/table_6_2_spatial_kernels.csv` |
| A.1 | CRPS for all three impacts | `tables/table_a_1_all_impacts.csv` |
| A.2 | Selected direct model alterations | `tables/table_a_2_model_alterations.csv` |

Each generated numerical table also has a `.tex` fragment. Tables 1.1–1.3 and 2.2–2.3 describe definitions and architecture; they do not require a statistical rerun. Historical runtime measurements in Table 4.2 are preserved as evidence. The bank-generation estimate and the published ABC–SMC runtime were obtained under different computing conditions, so this table does not establish a common-hardware benchmark.

## Comparisons that must remain distinct

- **Calibration:** Figures 3.1–3.2 use the historical **per-impact** Gaussian encoders at 61,440 and 245,760 simulations. Figure 3.3 also includes a mortality-only Gaussian fit at 245,760 simulations. The main real-data model instead uses the pooled-across-impacts encoder.
- **Single fit versus ensemble:** Figure 4.2 and Tables 4.1 and A.1 use the original seed-0 forecasts. Figures 4.3–4.5 use the retained three-fit Gaussian ensemble. These are different reported comparisons.
- **Tail comparisons:** Figure 6.1 combines the posterior draws from seeds 0–2 for each of the four core models. Figure 6.2 and Table 6.1 use single seed-0 fits, including the local Student-t experiment.
- **Spatial comparisons:** Table 6.2 averages scores from separately evaluated fits at seeds 31–33. Pooling their predictive draws before scoring would produce a different estimand. These variants condition on mortality only.
- **Nonlinear MMI:** Its Appendix A comparison uses repeated splits across all 170 events. The spatial comparisons use the original 57-event test cohort. Figure A.1 explicitly distinguishes these settings.
- **Zero-deflation:** The three displayed runs are seeds 17, 18, and 19. This experiment also changes the supplied embedding statistic and is retained as a diagnostic investigation.
- **RNPE:** Figure 5.1 documents failure to mix. The retained traces reproduce that diagnostic; they must not be interpreted as a converged posterior. The report also describes total/maximum and total/mean/maximum summaries with dimensions 159 and 205 after removing duplicate coordinates.
- **GBI:** The report's GBI experiment uses a mortality-only Gaussian simulator, amortised cost estimation, and the temperature reported as beta = 3.57. The archived implementation multiplies the sum of 113 event costs by 0.0316; equivalently it multiplies their mean by 3.5708. Its benchmark is joint-impact Gaussian NPE, so the table changes both inference procedure and conditioning information.

Mortality scores use `log(count + 10)` and exclude structurally empty polygons. The main held-out mortality cohort contains 57 events and 579 non-empty polygons. The reporting availability masks differ for displacement and building damage. Threshold-weighted CRPS in Chapter 6 uses a threshold of 100 deaths.

The retained archive does not contain an independently identifiable original runner for the three-channel RNPE summary trial. Its reported dimensions and construction are recorded, and the public summary workflow provides that construction; this is not a claim that an exact historical chain has been recovered.

## Fresh simulated studies

The following command generates new prior-predictive calibration observations and a new synthetic prediction-recovery experiment using the included checkpoints. Its defaults use 1,000 SBC observations, 1,000 posterior draws per observation, and 200 predictive draws. It can run on CPU; `--sim-device cuda --device cuda` enables a compatible GPU.

```bash
python -m evaluation.simulated_studies --output-dir results/generated/simulated_studies
python -m plots.calibration \
  --sbc-data results/generated/simulated_studies/multivariate_gaussian_sbc_compact.pt \
  --predictive-data results/generated/simulated_studies/npe_245k_pooled_simulated_predictive_vs_true.csv \
  --output-dir figures/generated/simulated_studies
```

`--study sbc` or `--study predictive` selects one study. `--seed` changes the random streams; each checkpoint also has an explicit override flag. The SBC comparison checks that the provided models have the report's Gaussian parameter dimensions, per-impact encoding, and bank budgets. The mortality-only calibration is regenerated from its prior and simulator, whereas the retained report data combined two historical replications. The fresh compact artifact records this distinction and feeds the same plotting functions.

For a quick execution check, use `--observations 2 --posterior-draws 4 --predictive-draws 4 --simulation-batch 2 --posterior-batch 2`. That budget checks the simulator, checkpoint loading, posterior sampling, and output format; statistical assessment requires a larger run.
