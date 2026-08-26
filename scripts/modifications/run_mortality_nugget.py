#!/usr/bin/env python3
"""Run the Student-t mortality model with a GRF nugget."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["mortality_nugget", *sys.argv[1:]])
