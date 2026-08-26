#!/usr/bin/env python3
"""Run the joint-impact Student-t short/long-range GRF mixture."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["joint_range_mixture", *sys.argv[1:]])
