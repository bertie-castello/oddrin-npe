#!/usr/bin/env python3
"""Run the core multivariate Gaussian model."""

import sys

from oddrin_npe.pipelines.runner import main


if __name__ == "__main__":
    main(["multivariate_gaussian", *sys.argv[1:]])
