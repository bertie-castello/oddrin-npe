#!/usr/bin/env python3
"""Run the Student-t mortality model with partial hazard-field sharing."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["hazard_sharing", *sys.argv[1:]])
