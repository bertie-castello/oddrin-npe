#!/usr/bin/env python3
"""Run the covariate-dependent reporting-contamination model."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["covariate_contamination", *sys.argv[1:]])
