#!/usr/bin/env python3
"""Run the magnitude-dependent latent-error model."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["magnitude_error", *sys.argv[1:]])
