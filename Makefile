PYTHON ?= .venv/bin/python

.PHONY: setup test list list-core source-check entrypoint-check release-plan catalog evaluate plots audit verify verify-portable

setup:
	$(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m unittest discover -s tests -v

list:
	$(PYTHON) scripts/run_model.py --list

list-core:
	$(PYTHON) -m oddrin_npe.cli list models

source-check:
	$(PYTHON) scripts/check_project.py --source-only

entrypoint-check:
	$(PYTHON) scripts/check_entrypoints.py

release-plan:
	$(PYTHON) scripts/releases/build_assets.py --dry-run

catalog:
	$(PYTHON) scripts/organize_outputs.py

evaluate:
	$(PYTHON) scripts/evaluate_models.py

plots: evaluate
	$(PYTHON) scripts/plot_models.py

audit: evaluate catalog
	$(PYTHON) scripts/audit_registry.py --check
	$(PYTHON) scripts/audit_scripts.py --check

verify: audit plots
	$(PYTHON) scripts/check_project.py

verify-portable: audit plots
	$(PYTHON) scripts/check_project.py --portable
