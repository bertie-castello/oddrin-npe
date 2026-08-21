PYTHON ?= .venv/bin/python

.PHONY: setup test list catalog evaluate plots verify

setup:
	$(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m unittest discover -s tests -v

list:
	$(PYTHON) scripts/run_model.py --list

catalog:
	$(PYTHON) scripts/organize_outputs.py

evaluate:
	$(PYTHON) scripts/evaluate_models.py

plots: evaluate
	$(PYTHON) scripts/plot_models.py

verify:
	$(PYTHON) scripts/check_project.py
