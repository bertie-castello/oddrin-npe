#!/usr/bin/env python3
"""Run the Student-t mortality model with a nonlinear MMI response."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["nonlinear_mmi", *sys.argv[1:]])
