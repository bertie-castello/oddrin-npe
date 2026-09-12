"""Report figures for direct model alterations."""
def main(output_dir=None):
    from . import tail_parameters, local_student_t, sensitivity
    paths = tail_parameters.main(output_dir) or []
    return paths + local_student_t.main(output_dir) + sensitivity.main(output_dir)
