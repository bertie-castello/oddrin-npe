"""Compile the two report architecture diagrams from their TikZ sources."""
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCES = Path(__file__).resolve().parent / "diagrams"


def main(output_dir=None):
    output = Path(output_dir) if output_dir else ROOT / "figures"
    output.mkdir(parents=True, exist_ok=True)
    latex = shutil.which("pdflatex")
    if latex is None:
        raise SystemExit("Install a TeX distribution with pdflatex, TikZ and standalone "
                         "(Ubuntu: texlive-latex-extra texlive-pictures texlive-fonts-recommended).")
    paths = []
    with tempfile.TemporaryDirectory(prefix="oddrin-diagrams-") as scratch:
        for stem in ("fig_npe_architecture", "fig_coupling_layer"):
            run = subprocess.run([latex, "-interaction=nonstopmode", "-halt-on-error",
                                  f"-output-directory={scratch}", f"{stem}.tex"],
                                 cwd=SOURCES, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
            if run.returncode:
                raise RuntimeError(run.stdout[-8000:])
            target = output / f"{stem}.pdf"
            shutil.copy2(Path(scratch) / f"{stem}.pdf", target)
            paths.append(target)
    return paths


if __name__ == "__main__":
    for path in main():
        print(path)
