#!/usr/bin/env python3
"""Run the magnitude-dependent pooled-scale model."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["pooled_scale", *sys.argv[1:]])
