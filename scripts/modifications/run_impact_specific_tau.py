#!/usr/bin/env python3
"""Run the joint model with impact-specific local scales."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["impact_specific_tau", *sys.argv[1:]])
