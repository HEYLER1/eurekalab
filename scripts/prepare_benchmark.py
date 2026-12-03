"""Restore the public three-page benchmark and weights, verifying every file."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.request
from urllib.parse import urlsplit


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_asset(project_dir, asset):
    """Download once, or verify an existing file; never replace different bytes."""
    root = Path(project_dir).resolve()
    relative = Path(asset['path'])
    expected = asset['sha256']
    if relative.is_absolute() or '..' in relative.parts or relative == Path('.'):
        raise ValueError('Asset path must be relative and inside the project')
    destination = root / relative
    if not destination.resolve().is_relative_to(root):
        raise ValueError('Asset path must remain inside the project')
    if not re.fullmatch(r'[0-9a-f]{64}', expected):
        raise ValueError('Invalid SHA-256 in asset manifest')
    source = urlsplit(asset['source'])
    if source.scheme != 'https' or not source.netloc:
        raise ValueError('Asset source must be HTTPS')

    def verify_existing():
        if not destination.is_file() or file_sha256(destination) != expected:
            raise ValueError(f'SHA-256 mismatch; existing file preserved: {relative}')
        return 'verified'

    if destination.exists() or destination.is_symlink():
        return verify_existing()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.download-',
                                         suffix='.part', delete=False) as output:
            temporary = Path(output.name)
            digest = hashlib.sha256()
            with urllib.request.urlopen(asset['source'], timeout=60) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b''):
                    output.write(chunk)
                    digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f'SHA-256 mismatch in download: {relative}')
        # Linking on the same filesystem publishes complete bytes exclusively.
        try:
            os.link(temporary, destination)
        except FileExistsError:
            return verify_existing()
        return 'downloaded'
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    manifest_path = Path(__file__).resolve().parents[1] / 'docs/benchmarks/devanagari-three.json'
    manifest = json.loads(manifest_path.read_text())
    assets = [f for sample in manifest['dataset']['samples'] for f in sample['files']]
    assets += [manifest['cage_params']]
    assets += list(manifest['model_info']['weight_files'].values())
    for asset in assets:
        print(f"Preparing {asset['path']} ...", flush=True)
        print(f"  {prepare_asset(args.project_dir, asset)}", flush=True)
    print(f'All {len(assets)} public files verified.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
