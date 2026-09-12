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
	$(PYTHON) -m models.train univariate_gaussian --smoke
	$(PYTHON) -m models.train univariate_student_t --smoke
	$(PYTHON) -m models.train multivariate_gaussian --smoke
	$(PYTHON) -m models.train multivariate_student_t --smoke
