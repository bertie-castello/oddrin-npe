"""ODDRIN neural posterior estimation companion package.

The public API is organised by responsibility: reusable infrastructure in
``core``, generative mechanisms in ``simulation`` and ``modifications``, and
inference algorithms in ``strategies``. Historical experiment modules remain
available under ``oddrin_npe._legacy`` solely for result reproduction.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("oddrin-npe")
except PackageNotFoundError:  # source tree before installation
    __version__ = "0.2.0.dev0"

__all__ = ["__version__"]
