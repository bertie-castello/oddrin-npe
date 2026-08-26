#!/usr/bin/env python3
"""Run the active-R threshold-ordering simulator ablation."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["active_r_threshold", *sys.argv[1:]])
