#!/usr/bin/env python3
"""Run the Student-t model with a physical-distance Matern-3/2 GRF."""

import sys

from oddrin_npe.pipelines.runner import main


if __name__ == "__main__":
    main(["km_matern32", *sys.argv[1:]])
