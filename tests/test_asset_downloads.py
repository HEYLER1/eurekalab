import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.prepare_benchmark import prepare_asset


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
