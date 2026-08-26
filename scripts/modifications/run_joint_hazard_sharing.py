#!/usr/bin/env python3
"""Run the joint-impact Student-t model with hazard-field sharing."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["joint_hazard_sharing", *sys.argv[1:]])
