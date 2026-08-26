#!/usr/bin/env python3
"""Run the core multivariate Student-t model."""

import sys

from oddrin_npe.pipelines.runner import main


if __name__ == "__main__":
    main(["multivariate_student_t", *sys.argv[1:]])
