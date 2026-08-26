#!/usr/bin/env python3
"""Run the model with separate event and local Student-t tail indices."""
import sys
from oddrin_npe.pipelines.runner import main
if __name__ == "__main__":
    main(["separate_tail_indices", *sys.argv[1:]])
