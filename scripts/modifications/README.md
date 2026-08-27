# Model-modification runners

Each file has a mechanism-based name and delegates to the shared run pipeline.
The folder covers the retained, rejected and diagnostic generative-model
changes so old conclusions remain reproducible without phase-numbered commands.

- Spatial dependence: `run_km_*`, `run_two_scale_*`, `run_*nugget.py`,
  `run_*hazard_sharing.py`, `run_joint_range_mixture.py`,
  `run_nonstationary_variance.py`.
- Fragility and hazard: `run_*mmi.py`, `run_robit_link.py`,
  `run_magnitude_*.py`, `run_shakemap_uncertainty.py`,
  `run_active_r_threshold.py`.
- Reporting and latent errors: `run_*reporting*.py`, `run_skew_t*.py`,
  `run_separate_tail_indices.py`, `run_latent_polygon_*.py`,
  `run_zero_hurdle_student_t.py`.
- Joint-impact structure: `run_separate_impact_correlations.py`,
  `run_impact_specific_tau.py`, `run_impact_specific_tail_indices.py`,
  `run_impact_vulnerability_scale.py`, and `run_two_factor_lmc.py`.

List the package-level mechanisms with `oddrin-npe list modifications` and the
exact executable registry entries with `oddrin-npe run --list`.
