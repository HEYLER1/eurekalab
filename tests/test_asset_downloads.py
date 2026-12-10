import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.prepare_benchmark import main, manifest_assets, prepare_asset


class AssetDownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.payload = b'public benchmark fixture'
        self.asset = {
            'path': 'data/sample.bin',
            'source': 'https://example.org/sample.bin',
            'sha256': hashlib.sha256(self.payload).hexdigest(),
        }

    def test_manifest_assets_include_holdout_pages_checkpoint_and_model_weights(self):
        manifest = {
            'asset_root': 'data/eurekalab/holdout',
            'holdout_files': [{'path': 'images/0001.jpg', 'source': 'https://example.org/0001.jpg',
                               'sha256': 'image-hash'}],
            'cage_params': {'path': 'results/params/cage.pkl', 'source': 'https://example.org/cage.pkl',
                            'sha256': 'cage-hash'},
            'model_info': {'weight_files': {'detector': {
                'path': '.cache/doctr/models/detector.pt', 'source': 'https://example.org/detector.pt',
                'sha256': 'model-hash'}}},
        }
        assets = manifest_assets(manifest)
        self.assertEqual([asset['path'] for asset in assets], [
            'data/eurekalab/holdout/images/0001.jpg',
            'results/params/cage.pkl',
            '.cache/doctr/models/detector.pt',
        ])

    def test_primary_benchmark_manifest_assets_remain_supported(self):
        manifest = {
            'dataset': {'samples': [{'files': [self.asset]}]},
            'cage_params': {'path': 'results/params/cage.pkl'},
            'model_info': {'weight_files': {'detector': {'path': '.cache/detector.pt'}}},
        }
        self.assertEqual([asset['path'] for asset in manifest_assets(manifest)], [
            'data/sample.bin', 'results/params/cage.pkl', '.cache/detector.pt',
        ])

    def test_cli_prepares_every_asset_in_the_selected_manifest(self):
        manifest = {
            'asset_root': 'data/eurekalab/holdout',
            'holdout_files': [{'path': 'images/0001.jpg', 'source': 'https://example.org/0001.jpg',
                               'sha256': 'image-hash'}],
            'cage_params': {'path': 'results/params/cage.pkl', 'source': 'https://example.org/cage.pkl',
                            'sha256': 'cage-hash'},
            'model_info': {'weight_files': {'detector': {
                'path': '.cache/doctr/models/detector.pt', 'source': 'https://example.org/detector.pt',
                'sha256': 'model-hash'}}},
        }
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / 'manifest.json'
            manifest_path.write_text(json.dumps(manifest))
            with patch('scripts.prepare_benchmark.prepare_asset', return_value='verified') as prepare:
                self.assertEqual(main(['--project-dir', directory, '--manifest', str(manifest_path)]), 0)
            self.assertEqual(prepare.call_count, 3)

    def test_download_is_verified_and_second_call_uses_existing_file(self):
        with patch('urllib.request.urlopen', return_value=io.BytesIO(self.payload)) as download:
            self.assertEqual(prepare_asset(self.root, self.asset), 'downloaded')
            self.assertEqual(prepare_asset(self.root, self.asset), 'verified')
        download.assert_called_once()
        self.assertEqual((self.root / self.asset['path']).read_bytes(), self.payload)
        self.assertEqual(list((self.root / 'data').iterdir()), [self.root / self.asset['path']])

    def test_corrupt_download_never_becomes_a_complete_asset(self):
        with patch('urllib.request.urlopen', return_value=io.BytesIO(b'corrupt')):
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                prepare_asset(self.root, self.asset)
        self.assertEqual(list((self.root / 'data').iterdir()), [])

    def test_interrupted_download_removes_only_its_temporary_file(self):
        class Interrupted(io.BytesIO):
            def read(self, size=-1):
                raise ConnectionError('connection lost')
        (self.root / 'data').mkdir()
        unrelated = self.root / 'data/keep.part'
        unrelated.write_bytes(b'keep')
        with patch('urllib.request.urlopen', return_value=Interrupted(self.payload)):
            with self.assertRaises(ConnectionError):
                prepare_asset(self.root, self.asset)
        self.assertEqual(list((self.root / 'data').iterdir()), [unrelated])

    def test_existing_mismatched_asset_is_preserved_without_network(self):
        dest = self.root / self.asset['path']
        dest.parent.mkdir()
        dest.write_bytes(b'user file')
        with patch('urllib.request.urlopen') as download:
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                prepare_asset(self.root, self.asset)
        download.assert_not_called()
        self.assertEqual(dest.read_bytes(), b'user file')

    def test_escaping_and_absolute_paths_are_rejected(self):
        for path in ['../outside.bin', str(self.root.parent / 'outside.bin')]:
            with self.subTest(path=path), patch('urllib.request.urlopen') as download:
                with self.assertRaises(ValueError):
                    prepare_asset(self.root, dict(self.asset, path=path))
                download.assert_not_called()

    def test_symlink_to_an_external_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as outside:
            (self.root / 'data').symlink_to(outside, target_is_directory=True)
            with patch('urllib.request.urlopen') as download:
                with self.assertRaises(ValueError):
                    prepare_asset(self.root, self.asset)
                download.assert_not_called()
            self.assertEqual(list(Path(outside).iterdir()), [])

    def test_concurrently_created_file_is_not_overwritten(self):
        dest = self.root / self.asset['path']
        def response(*args, **kwargs):
            dest.write_bytes(b'created during download')
            return io.BytesIO(self.payload)
        with patch('urllib.request.urlopen', side_effect=response):
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                prepare_asset(self.root, self.asset)
        self.assertEqual(dest.read_bytes(), b'created during download')
        self.assertEqual(list(dest.parent.iterdir()), [dest])

    def test_non_https_sources_are_rejected(self):
        with patch('urllib.request.urlopen') as download:
            with self.assertRaises(ValueError):
                prepare_asset(self.root, dict(self.asset, source='http://example.org/a'))
            download.assert_not_called()

    def test_parent_swap_cannot_publish_or_delete_in_external_directory(self):
        for payload in [self.payload, b'corrupt']:
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as project, tempfile.TemporaryDirectory() as outside:
                root = Path(project)
                parent = root / 'data'
                external = Path(outside)
                foreign = []
                def response(*args, **kwargs):
                    temp_name = next(parent.glob('.download-*.part')).name
                    parent.rename(root / 'original-data')
                    parent.symlink_to(external, target_is_directory=True)
                    sentinel = external / temp_name
                    sentinel.write_bytes(b'foreign file')
                    foreign.append(sentinel)
                    return io.BytesIO(payload)
                with patch('urllib.request.urlopen', side_effect=response):
                    with self.assertRaises(ValueError):
                        prepare_asset(root, self.asset)
                self.assertEqual(foreign[0].read_bytes(), b'foreign file')
                self.assertFalse((external / 'sample.bin').exists())
                self.assertEqual(list((root / 'original-data').iterdir()), [])

    def test_large_asset_is_downloaded_in_validated_http_ranges(self):
        requests = []
        def response(request, **kwargs):
            requested = request.headers.get('Range') if hasattr(request, 'headers') else None
            self.assertIsNotNone(requested, 'large downloads must request bounded ranges')
            requests.append(requested)
            start, end = map(int, requested.removeprefix('bytes=').split('-'))
            result = io.BytesIO(self.payload[start:end + 1])
            result.status = 206
            result.headers = {'Content-Range': f'bytes {start}-{end}/{len(self.payload)}'}
            return result
        with patch('scripts.prepare_benchmark.DOWNLOAD_CHUNK_SIZE', 8, create=True), patch('urllib.request.urlopen', side_effect=response):
            self.assertEqual(prepare_asset(self.root, dict(self.asset, bytes=len(self.payload))), 'downloaded')
        self.assertEqual(requests, ['bytes=0-7', 'bytes=8-15', 'bytes=16-23'])
        self.assertEqual((self.root / self.asset['path']).read_bytes(), self.payload)

    def test_invalid_http_range_is_rejected_even_when_body_hash_matches(self):
        result = io.BytesIO(self.payload)
        result.status = 206
        result.headers = {'Content-Range': 'bytes 1-24/25'}
        with patch('scripts.prepare_benchmark.DOWNLOAD_CHUNK_SIZE', 8, create=True), patch('urllib.request.urlopen', return_value=result):
            with self.assertRaisesRegex(ValueError, 'range'):
                prepare_asset(self.root, dict(self.asset, bytes=len(self.payload)))
        self.assertEqual(list((self.root / 'data').iterdir()), [])

    def test_temporary_name_collision_preserves_the_other_file(self):
        parent = self.root / 'data'
        parent.mkdir()
        existing = parent / '.download-collision.part'
        existing.write_bytes(b'other operation')
        with patch('scripts.prepare_benchmark.secrets.token_hex', return_value='collision'):
            with self.assertRaises(FileExistsError):
                prepare_asset(self.root, self.asset)
        self.assertEqual(existing.read_bytes(), b'other operation')
