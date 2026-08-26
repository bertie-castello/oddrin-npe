PYTHON ?= .venv/bin/python

.PHONY: setup test list list-core source-check entrypoint-check model-check bank-audit release-plan catalog provenance evaluate plots audit verify verify-portable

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

model-check:
	$(PYTHON) scripts/verify_models.py --simulate-core \
		--output-prefix outputs/comparison/execution_smoke_audit

bank-audit:
	$(PYTHON) scripts/verify_banks.py --allow-missing

release-plan:
	$(PYTHON) scripts/releases/build_assets.py --dry-run

catalog:
	$(PYTHON) scripts/organize_outputs.py

provenance: catalog plots
	$(PYTHON) scripts/build_provenance.py

evaluate:
	$(PYTHON) scripts/evaluate_models.py

plots: evaluate
	$(PYTHON) scripts/plot_models.py

audit: provenance bank-audit
	$(PYTHON) scripts/audit_registry.py --check
	$(PYTHON) scripts/audit_scripts.py --check

verify: audit
	$(PYTHON) scripts/check_project.py

verify-portable: audit
	$(PYTHON) scripts/check_project.py --portable
