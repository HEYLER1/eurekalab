"""Restore a public benchmark from its manifest and verify every asset."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import urllib.request
from urllib.parse import urlsplit

DOWNLOAD_CHUNK_SIZE = 4 * 1024 * 1024


def download_chunks(asset):
    """Bound large transfers and validate each HTTP range before hashing the file."""
    size = asset.get('bytes', 0)
    if size <= DOWNLOAD_CHUNK_SIZE:
        with urllib.request.urlopen(asset['source'], timeout=60) as response:
            yield from iter(lambda: response.read(1024 * 1024), b'')
        return
    for start in range(0, size, DOWNLOAD_CHUNK_SIZE):
        end = min(start + DOWNLOAD_CHUNK_SIZE, size) - 1
        request = urllib.request.Request(asset['source'], headers={
            'Range': f'bytes={start}-{end}', 'User-Agent': 'mindee/doctr'})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                raise ValueError('Invalid HTTP range response; asset not published')
            received = 0
            for chunk in iter(lambda: response.read(1024 * 1024), b''):
                received += len(chunk)
                if received > end - start + 1:
                    raise ValueError('HTTP range body exceeds requested length')
                yield chunk
            if received != end - start + 1:
                raise ValueError('Incomplete HTTP range body; asset not published')


def open_parent(root_fd, parts, create=False):
    """Walk relative to an open root, refusing symlinks at every component."""
    current = os.dup(root_fd)
    try:
        for part in parts:
            if create:
                try:
                    os.mkdir(part, dir_fd=current)
                except FileExistsError:
                    pass
            following = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                dir_fd=current)
            os.close(current)
            current = following
        return current
    except BaseException:
        os.close(current)
        raise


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

    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    parent_fd = None
    temporary = None
    try:
        try:
            parent_fd = open_parent(root_fd, relative.parts[:-1], create=True)
        except OSError as exc:
            raise ValueError('Asset parent must be a directory inside the project') from exc

        def verify_existing():
            try:
                fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent_fd)
            except FileNotFoundError:
                return None
            except OSError as exc:
                raise ValueError(f'Existing asset is not a regular file: {relative}') from exc
            with os.fdopen(fd, 'rb') as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError(f'Existing asset is not a regular file: {relative}')
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                    raise ValueError(f'SHA-256 mismatch; existing file preserved: {relative}')
            return 'verified'

        if verify_existing():
            return 'verified'
        candidate = f'.download-{secrets.token_hex(16)}.part'
        fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                     0o600, dir_fd=parent_fd)
        temporary = candidate
        with os.fdopen(fd, 'wb') as output:
            digest = hashlib.sha256()
            for chunk in download_chunks(asset):
                output.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f'SHA-256 mismatch in download: {relative}')
        try:
            current_fd = open_parent(root_fd, relative.parts[:-1])
            try:
                original, current = os.fstat(parent_fd), os.fstat(current_fd)
                if (original.st_dev, original.st_ino) != (current.st_dev, current.st_ino):
                    raise ValueError('Asset parent changed during download')
            finally:
                os.close(current_fd)
        except OSError as exc:
            raise ValueError('Asset parent changed during download') from exc
        # Linking on the same filesystem publishes complete bytes exclusively.
        try:
            os.link(temporary, relative.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd,
                    follow_symlinks=False)
        except FileExistsError:
            return verify_existing()
        return 'downloaded'
    finally:
        try:
            if temporary is not None and parent_fd is not None:
                try:
                    os.unlink(temporary, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
        finally:
            if parent_fd is not None:
                os.close(parent_fd)
            os.close(root_fd)


def manifest_assets(manifest):
    """Resolve data, checkpoint, and model assets from a benchmark manifest."""
    if 'holdout_files' in manifest:
        root = Path(manifest['asset_root'])
        assets = [dict(asset, path=(root / asset['path']).as_posix())
                  for asset in manifest['holdout_files']]
    else:
        assets = [asset for sample in manifest['dataset']['samples']
                  for asset in sample['files']]
    assets.append(manifest['cage_params'])
    assets.extend(manifest['model_info']['weight_files'].values())
    return assets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--manifest', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'docs/benchmarks/devanagari-three.json')
    args = parser.parse_args(argv)
    manifest_path = args.manifest if args.manifest.is_absolute() else Path(__file__).resolve().parents[1] / args.manifest
    manifest = json.loads(manifest_path.read_text())
    assets = manifest_assets(manifest)
    for asset in assets:
        print(f"Preparing {asset['path']} ...", flush=True)
        print(f"  {prepare_asset(args.project_dir, asset)}", flush=True)
    print(f'All {len(assets)} public files verified.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
