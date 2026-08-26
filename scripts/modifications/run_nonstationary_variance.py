#!/usr/bin/env python3
"""Run the Student-t model with MMI-dependent local variance."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["nonstationary_variance", *sys.argv[1:]])
