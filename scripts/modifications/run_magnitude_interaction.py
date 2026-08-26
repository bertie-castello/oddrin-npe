#!/usr/bin/env python3
"""Run the magnitude-by-intensity interaction model."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["magnitude_interaction", *sys.argv[1:]])
