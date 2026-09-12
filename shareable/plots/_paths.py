"""Paths anchored to the installed shareable repository, independent of cwd."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"


def portable_path(path):
    """Use repository-relative paths for bundled files in generated metadata."""
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)
