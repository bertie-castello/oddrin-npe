#!/usr/bin/env python3
"""Run the skew-Student-t model with reporting contamination."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["skew_t_contamination", *sys.argv[1:]])
