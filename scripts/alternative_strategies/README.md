# Alternative inference strategies

These runners change inference while keeping simulator families conceptually
separate:

- `run_rnpe.py` and `run_multivariate_rnpe.py`: spike-and-slab denoising RNPE;
- `run_gbi.py` and `run_mmd_gbi.py`: generalised Bayes objectives;
- `run_scoring_rule.py`: scoring-rule-trained posterior flow;
- `run_renyi_npe.py`: Renyi-divergence sweep;
- `run_preconditioned_npe.py`: random-forest preconditioned NPE.

All use the shared registry launcher and therefore emit the same `run.json`,
log and artifact directory structure.
