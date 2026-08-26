#!/usr/bin/env python3
"""Run energy-score generalised Bayesian inference."""

import sys

from oddrin_npe.pipelines.runner import main


if __name__ == "__main__":
    main(["gbi_energy", *sys.argv[1:]])
