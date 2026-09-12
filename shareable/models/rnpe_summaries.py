#!/usr/bin/env python3
"""Run the report rnpe summaries workflow."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from oddrin_npe.workflows.rnpe_summaries import main
if __name__ == "__main__":
    sys.exit(main())
