#!/usr/bin/env python3
"""Run the physical-distance Matern-3/2 GRF with a nugget."""

import sys

from oddrin_npe.pipelines.runner import main


if __name__ == "__main__":
    main(["km_matern32_nugget", *sys.argv[1:]])
