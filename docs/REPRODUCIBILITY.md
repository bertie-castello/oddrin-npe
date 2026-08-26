# Reproducibility contract

This repository separates four different claims that are easy to conflate in
simulation-based inference projects.

## 1. Source reproducibility

A clean checkout must install without private paths or large local files:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
.venv/bin/python scripts/check_project.py --source-only
.venv/bin/python scripts/verify_models.py
```

The last command deterministically renders every registered recipe and
initializes every referenced implementation. CI runs the same checks on Linux.
`requirements-lock.txt` records the exact audited macOS environment;
`requirements-gpu-cu128.txt` records the available production CUDA identity.

## 2. Historical-result continuity

Existing models, simulations and outputs were not regenerated merely to move
them. Their canonical files are listed in `artifacts/manifest.csv`. Every
model has `outputs/models/<model-id>/metadata/provenance.json`, which binds:

- its stable registry id and reproduction commands;
- the retained implementation SHA-256;
- every model-view link to its canonical artifact SHA-256;
- standardized metric and scorecard hashes.

The consolidated result is `outputs/comparison/reproduction_audit.csv`.
Run `python scripts/check_project.py --full-hash` to read and rehash every
canonical byte rather than trusting the stored manifest.

## 3. Bounded execution verification

The laptop-safe execution audit is:

```bash
python scripts/verify_models.py --simulate-core \
  --output-prefix outputs/comparison/execution_smoke_audit
```

It checks all 48 model contracts, initializes the 30 unique implementation
targets, and executes two exact seeded replays of each of the four core
simulators on the retained test-event split. It deliberately labels
full-budget training as not rerun. This is smoke verification, not evidence
that weeks of historical training were repeated during a directory refactor.

## 4. Full model reproduction

Each local model has an `all` stage in `configs/models.json`:

```bash
oddrin-npe run MODEL_ID --stage all --device cpu --seed 31
oddrin-npe run MODEL_ID --stage all --device cuda --seed 31
```

New results are isolated under
`outputs/models/<model-id>/runs/<run-id>/`. `run.json` records the commands,
seed, budget, Git commit, dependency and source hashes, device configuration,
and actual library versions. Python children pass through the common RNG
launcher. CPU and CUDA simulations follow the same law but do not share a
bit-identical random-number stream, so their bank chunks must never be mixed.

ABC-SMC is the sole non-local recipe. Its registry row pins the upstream
ODDRIN repository, commit and R entry point.

## GitHub Release restoration

Large files live in a checksum-verified GitHub Release rather than Git history:

```bash
python scripts/releases/fetch_assets.py \
  --repository bertie-castello/oddrin-npe \
  --group simulation_banks \
  --group trained_models \
  --group results \
  --group input_data
make verify
```

Release construction fails when any declared source is unavailable. At the
time of the standalone refactor, five simulation-bank links still refer to the
previous GPU host. They must be recovered or regenerated before the first
complete Release is published; they are never silently omitted.
`outputs/comparison/simulation_bank_audit.csv` is the machine-readable status
of all 13 declared banks (eight locally verified, five currently offloaded).
Once SSH access to the previous GPU host is available, preview and then perform
the guarded restoration with:

```bash
POD_IP=<host> POD_PORT=<port> python scripts/recover_gpu_banks.py
POD_IP=<host> POD_PORT=<port> python scripts/recover_gpu_banks.py --apply
```

The command infers the remote parent from the preserved links. It copies into
a new staging directory, validates every chunk and every available retained
checksum, and only then replaces a broken link. It refuses to overwrite a real
bank or an existing staging directory.
