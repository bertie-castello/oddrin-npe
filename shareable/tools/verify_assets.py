"""Verify every published data/result/checkpoint against its SHA-256 manifest."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(root=ROOT):
    rows = json.loads((root / 'data' / 'asset_manifest.json').read_text())
    problems = []
    seen = set()
    for row in rows:
        name = row['path']
        path = root / name
        if name in seen:
            problems.append(f'Duplicate manifest path: {name}')
        seen.add(name)
        if not path.resolve().is_relative_to(root.resolve()):
            problems.append(f'Path leaves the release: {name}')
            continue
        if not path.is_file() or path.is_symlink():
            problems.append(f'Missing regular file: {name}')
            continue
        if path.stat().st_size != row['bytes']:
            problems.append(f'Size mismatch: {name}')
            continue
        with path.open('rb') as handle:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != row['sha256']:
            problems.append(f'Checksum mismatch: {name}')
    if problems:
        raise RuntimeError('\n'.join(problems))
    return {'verified_assets': len(rows), 'verified_bytes': sum(r['bytes'] for r in rows)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
