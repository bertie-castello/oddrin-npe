"""Report simulation-calibration and synthetic-prediction figures."""
def main(output_dir=None, *, sbc_data=None, predictive_data=None):
    from . import sbc, predictive_recovery
    return sbc.main(output_dir, artifact_path=sbc_data) + predictive_recovery.main(output_dir, summary_path=predictive_data)
