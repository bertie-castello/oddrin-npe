#!/usr/bin/env python3
"""Run the joint-impact Student-t model with a GRF nugget."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["joint_nugget", *sys.argv[1:]])
