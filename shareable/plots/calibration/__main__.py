"""Render retained or freshly simulated study data."""
import argparse
from . import main
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sbc-data", help="Compact SBC tensor from evaluation.simulated_studies")
parser.add_argument("--predictive-data", help="Predictive summary CSV from evaluation.simulated_studies")
parser.add_argument("--output-dir", help="Directory for the four figure groups")
args = parser.parse_args()
main(args.output_dir, sbc_data=args.sbc_data, predictive_data=args.predictive_data)
