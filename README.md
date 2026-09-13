# ODDRIN NPE thesis companion

The public thesis companion is **[bertie-castello/oddrin-npe-thesis](https://github.com/bertie-castello/oddrin-npe-thesis)**,
with the fixed thesis snapshot at [v1.0.0](https://github.com/bertie-castello/oddrin-npe-thesis/releases/tag/v1.0.0).
The standalone source in this private workspace is in **[shareable/](shareable/)**.
It contains the report's source code, data, fitted models, figures, numerical
results and reproduction instructions.

```bash
cd shareable
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m tools.verify_assets
python -m pytest -q
python -m evaluation.report_tables
python -m plots.reproduce
```

See the [project guide](shareable/README.md),
[report map](shareable/docs/REPORT_GUIDE.md) and
[validation record](shareable/docs/VALIDATION.md).

After installing the project, `python -m pytest -q` also works from this parent
directory. Its test configuration selects the shareable suite and excludes
the archived legacy tests.

The non-report research workspace is preserved locally under `legacy/` and
is excluded from the current Git tree. This existing repository remains
private; its historical commits and old releases still contain research
material. Share the public companion repository linked above or use the clean
export command:

```bash
cd shareable
python -m tools.export_release ../oddrin-npe-thesis.tar.gz
```

The standalone export contains no legacy directory or Git history.
