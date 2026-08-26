#!/usr/bin/env python3
"""Run the skew-Student-t latent-error model."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["skew_t_npe", *sys.argv[1:]])
