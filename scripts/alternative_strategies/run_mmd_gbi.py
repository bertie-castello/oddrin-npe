#!/usr/bin/env python3
"""Run MMD generalised Bayesian inference."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["mmd_gbi", *sys.argv[1:]])
