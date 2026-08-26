#!/usr/bin/env python3
"""Run the reporting-contamination observation model."""

import sys

from oddrin_npe.pipelines.runner import main


if __name__ == "__main__":
    main(["reporting_contamination", *sys.argv[1:]])
