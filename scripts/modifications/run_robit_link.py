#!/usr/bin/env python3
"""Run the mortality model with a Student-t (robit) link."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["robit_npe", *sys.argv[1:]])
