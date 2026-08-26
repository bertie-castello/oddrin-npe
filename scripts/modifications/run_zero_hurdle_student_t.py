#!/usr/bin/env python3
"""Run the zero-hurdle Student-t mortality model."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["zero_hurdle_student_t", *sys.argv[1:]])
