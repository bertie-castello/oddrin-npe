#!/usr/bin/env python3
"""Run the Student-t model with a latent polygon random effect."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["latent_polygon_student_t", *sys.argv[1:]])
