#!/usr/bin/env python3
"""Run the Student-t model with ShakeMap uncertainty."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["shakemap_uncertainty", *sys.argv[1:]])
