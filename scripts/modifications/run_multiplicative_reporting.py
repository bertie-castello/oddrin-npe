#!/usr/bin/env python3
"""Run the multiplicative reporting-error model."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["multiplicative_reporting", *sys.argv[1:]])
