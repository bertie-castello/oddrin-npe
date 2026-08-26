#!/usr/bin/env python3
"""Run the Gaussian model with a latent polygon random effect."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["latent_polygon_gaussian", *sys.argv[1:]])
