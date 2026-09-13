PYTHON ?= python

.PHONY: verify test figures tables smoke
verify:
	$(PYTHON) -m tools.verify_assets

test:
	$(PYTHON) -m pytest -q

figures:
	$(PYTHON) -m plots.reproduce

tables:
	$(PYTHON) -m evaluation.report_tables

smoke:
	@set -eu; \
	smoke_dir=$$(mktemp -d); \
	trap 'rm -rf "$$smoke_dir"' EXIT; \
	models=$$($(PYTHON) -c 'from oddrin_npe.workflows.training import MODEL_IDS; print(" ".join(MODEL_IDS))'); \
	for model in $$models; do \
		$(PYTHON) -m models.train "$$model" --smoke --output "$$smoke_dir/$$model"; \
	done
