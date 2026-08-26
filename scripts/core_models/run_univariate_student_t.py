#!/usr/bin/env python3
"""Run the core univariate Student-t model."""

import sys

from oddrin_npe.pipelines.runner import main


if __name__ == "__main__":
    main(["univariate_student_t", *sys.argv[1:]])
