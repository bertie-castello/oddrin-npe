#!/usr/bin/env python3
"""Run the amortised scoring-rule posterior flow."""

import sys

from oddrin_npe.pipelines.runner import main


if __name__ == "__main__":
    main(["scoring_rule_flow", *sys.argv[1:]])
