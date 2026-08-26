#!/usr/bin/env python3
"""Run the joint model with separate event/local impact correlations."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["separate_impact_correlations", *sys.argv[1:]])
