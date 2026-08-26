#!/usr/bin/env python3
"""Run preconditioned neural posterior estimation."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["pnpe", *sys.argv[1:]])
