"""Held-out predictive performance and posterior diagnostics."""
def main(output_dir=None):
    from . import crps_comparison, predictive_diagnostics
    return crps_comparison.main(output_dir) + predictive_diagnostics.main(output_dir)
