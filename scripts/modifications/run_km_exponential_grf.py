#!/usr/bin/env python3
"""Run the Student-t model with a physical-distance exponential GRF."""

import sys

from oddrin_npe.pipelines.runner import main


if __name__ == "__main__":
    main(["km_exponential", *sys.argv[1:]])
