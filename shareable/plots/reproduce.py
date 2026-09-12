"""Regenerate the report figures from the included data and fitted results."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    'introduction': [
        'plots.introduction.event_anatomy',
        'plots.introduction.transformers',
        'plots.introduction.rosenbrock',
        'plots.introduction.crps',
        'plots.introduction.architecture',
    ],
    'calibration': ['plots.calibration'],
    'performance': ['plots.performance'],
    'robustness': ['plots.robustness'],
    'alterations': ['plots.alterations'],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', nargs='+', choices=GROUPS, help='Only rebuild selected figure groups')
    parser.add_argument('--skip-diagrams', action='store_true', help='Skip the two TikZ diagrams if TeX is unavailable')
    args = parser.parse_args()
    selected = args.only or list(GROUPS)
    env = os.environ.copy()
    env['MPLBACKEND'] = 'Agg'
    env['ODDRIN_PROJECT_ROOT'] = str(ROOT)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env.setdefault(key, '4')
    start = time.monotonic()
    for group in selected:
        for module in GROUPS[group]:
            if args.skip_diagrams and module.endswith('.architecture'):
                continue
            print(f'Rebuilding {module}', flush=True)
            subprocess.run([sys.executable, '-m', module], cwd=ROOT, env=env, check=True)
    manifest = json.loads((ROOT / 'report_manifest.json').read_text())
    expected = [ROOT / f for row in manifest['figures'] for f in row['files']
                if any(row['command'].removeprefix('python -m ') in GROUPS[g] for g in selected)
                and not (args.skip_diagrams and row['number'] in ('2.4', '2.5'))]
    missing = [str(p.relative_to(ROOT)) for p in expected if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise RuntimeError(f'Missing report figures: {missing}')
    print(f'Generated {len(expected)} report PDF assets in {time.monotonic()-start:.1f}s.')


if __name__ == '__main__':
    main()
