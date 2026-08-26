"""Compatibility namespace for historical ``npe_oddrin`` imports.

New code should import :mod:`oddrin_npe`. The compatibility path points at the
frozen legacy implementation modules so dissertation commands and serialized
provenance remain reproducible during the public-package migration.
"""

from pathlib import Path

__path__ = [
    str(Path(__file__).resolve().parents[1] / "oddrin_npe" / "_legacy")
]
