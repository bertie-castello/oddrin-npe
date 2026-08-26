#!/usr/bin/env python3
"""Run direct-count robust NPE with spike-and-slab denoising."""

import sys

from oddrin_npe.pipelines.runner import main


if __name__ == "__main__":
    main(["rnpe", *sys.argv[1:]])
