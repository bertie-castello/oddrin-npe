#!/usr/bin/env python3
"""Run the Student-t mortality model with a two-scale GRF."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["two_scale_student_t", *sys.argv[1:]])
