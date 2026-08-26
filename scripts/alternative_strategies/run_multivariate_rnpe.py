#!/usr/bin/env python3
"""Run robust NPE for the joint-impact model."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["multivariate_rnpe", *sys.argv[1:]])
