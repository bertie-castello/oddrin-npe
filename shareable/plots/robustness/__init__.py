"""Robust inference diagnostic figures."""
def main(output_dir=None):
    from .rnpe_mixing import main as render
    return render(output_dir)
