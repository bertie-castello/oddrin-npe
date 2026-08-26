#!/usr/bin/env python3
"""Run the positive-count polygon reporting model."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["polygon_reporting", *sys.argv[1:]])
