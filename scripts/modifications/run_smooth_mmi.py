#!/usr/bin/env python3
"""Run the Student-t model with smooth MMI activation."""

import sys

from oddrin_npe.pipelines.runner import main


if __name__ == "__main__":
    main(["smooth_mmi", *sys.argv[1:]])
