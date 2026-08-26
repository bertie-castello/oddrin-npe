#!/usr/bin/env python3
"""Run the joint model with a two-factor linear model of coregionalisation."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["two_factor_lmc", *sys.argv[1:]])
