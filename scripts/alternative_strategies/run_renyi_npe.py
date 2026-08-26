#!/usr/bin/env python3
"""Run the Renyi-divergence Student-t NPE sweep."""

import sys

from oddrin_npe.pipelines.runner import main


if __name__ == "__main__":
    main(["renyi_npe", *sys.argv[1:]])
