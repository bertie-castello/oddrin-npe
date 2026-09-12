"""Export this standalone directory without Git history or local research archives."""
import argparse
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'.git', '.venv', '.cache', '__pycache__', '.pytest_cache', '.ruff_cache',
             'artifacts', 'build', 'dist', 'validation'}
SKIP_RESULTS = {'runs', 'models', 'legacy'}


def files(root=ROOT):
    # Data and evidence use explicit paths: running an experiment must never
    # silently add it to a later public export.
    assets = {r['path'] for r in json.loads((root/'data/asset_manifest.json').read_text())}
    report = json.loads((root/'report_manifest.json').read_text())
    figures = {f for row in report['figures'] for f in row['files']}
    tables = set(report.get('table_files', []))
    root_files = {'README.md', 'Makefile', '.gitignore', 'CITATION.cff',
                  'pyproject.toml', 'requirements-tested.txt', 'report_manifest.json'}
    source_dirs = {'src', 'models', 'examples', 'evaluation', 'plots', 'tests',
                   'tools', 'docs', '.github'}
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root)
        name = rel.as_posix()
        if any(part in SKIP_DIRS or part.endswith('.egg-info') for part in rel.parts):
            continue
        if path.name=='.DS_Store' or path.suffix in {'.pyc','.pyo','.aux','.log'}:
            continue
        included = (name in assets or name in figures or name in tables
                    or name=='data/asset_manifest.json'
                    or name in root_files or rel.parts[0] in source_dirs)
        if not included:
            continue
        if path.is_symlink():
            raise RuntimeError(f'Release must not depend on symbolic links: {rel}')
        if path.is_file():
            yield path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    output=args.output.resolve()
    if output.is_relative_to(ROOT):
        raise SystemExit('Write the archive outside the source directory.')
    output.parent.mkdir(parents=True,exist_ok=True)
    from tools.verify_assets import verify
    verify(ROOT)
    report=json.loads((ROOT/'report_manifest.json').read_text())
    required=[f for row in report['figures'] for f in row['files']]+report.get('table_files',[])
    missing=[name for name in required if not (ROOT/name).is_file()]
    if missing:
        raise SystemExit(f'Regenerate report outputs before exporting: {missing}')
    items=list(files())
    with tarfile.open(output,'w:gz') as archive:
        for path in items:
            archive.add(path,arcname=Path('oddrin-npe')/path.relative_to(ROOT),recursive=False)
    print(f'Exported {len(items)} files to {output} ({output.stat().st_size:,} bytes)')


if __name__=='__main__':
    main()
