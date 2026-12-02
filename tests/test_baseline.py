import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import src.baseline as baseline_module

from PIL import Image

from src.baseline import prepare_run, run_baseline, select_images

REAL_RUN = subprocess.run

def worker_only(result=None, handler=None):
    def dispatch(command, **kwargs):
        if command[0] == "git":
            return REAL_RUN(command, **kwargs)
        if not any(str(part).endswith("main.py") for part in command):
            raise AssertionError(f"Unexpected subprocess: {command}")
        return handler(command, **kwargs) if handler else result
    return dispatch


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = self.root / 'images'
        self.images.mkdir()
        self.params = self.root / 'weights.pkl'
        self.params.write_bytes(b'checkpoint fixture; worker is replaced in orchestration tests')
        self.cache = self.root / 'model-cache'
        (self.cache/'models').mkdir(parents=True)
        for name in ['db_resnet50-79bd7d70.pt', 'crnn_vgg16_bn-0417f351.pt']:
            (self.cache/'models'/name).write_bytes(b'fixture: external model inference replaced')
        Image.new('RGBA', (7, 9), (0, 0, 0, 0)).save(self.images / 'b.png')
        Image.new('RGB', (11, 5), 'black').save(self.images / 'a.png')

    def prepare(self, **kwargs):
        return prepare_run(self.images, self.params, self.root / 'runs',
                           kwargs.pop('run_id', 'trial'), **kwargs)

    def test_selection_is_sorted_and_limited(self):
        self.assertEqual([p.name for p in select_images(self.images, 1)], ['a.png'])

    def test_duplicate_stems_are_rejected(self):
        Image.new('RGB', (2, 2)).save(self.images / 'a.jpg')
        with self.assertRaisesRegex(ValueError, 'ambigu'):
            select_images(self.images, None)

    def test_invalid_limit_is_rejected(self):
        with self.assertRaises(ValueError):
            select_images(self.images, 0)

    def test_rgba_is_composited_on_white_without_changing_source(self):
        source = (self.images / 'b.png').read_bytes()
        run_dir, record = self.prepare()
        with Image.open(run_dir / 'input/images/b.png') as im:
            self.assertEqual((im.mode, im.size, im.getpixel((0, 0))), ('RGB', (7, 9), (255, 255, 255)))
        self.assertEqual((self.images / 'b.png').read_bytes(), source)
        self.assertEqual(record['inputs'][1]['original_mode'], 'RGBA')
        self.assertIsNone(record['metrics'])

    def test_existing_run_is_never_overwritten(self):
        run_dir, _ = self.prepare()
        sentinel = run_dir / 'keep.txt'
        sentinel.write_text('original')
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(sentinel.read_text(), 'original')

    def test_missing_checkpoint_is_rejected_before_creating_run(self):
        self.params.unlink()
        with self.assertRaisesRegex(ValueError, 'parámetros'):
            self.prepare()
        self.assertFalse((self.root / 'runs/trial').exists())

    def test_partial_ground_truth_is_rejected_before_creating_run(self):
        gt = self.root / 'gt'
        gt.mkdir()
        (gt / 'a.txt').write_text('text 0 0 3 4\n')
        with self.assertRaisesRegex(ValueError, 'anotaci'):
            self.prepare(ground_truth_dir=gt)
        self.assertFalse((self.root / 'runs/trial').exists())

    def test_failed_worker_leaves_failed_record_and_no_metrics(self):
        args = ['--input-dir', str(self.images), '--params', str(self.params),
                '--output-root', str(self.root / 'runs'), '--run-id', 'failure',
                '--model-cache', str(self.cache)]
        # Replace only expensive external inference; real preparation and records run.
        with patch('src.baseline._run_worker', side_effect=worker_only(result=subprocess.CompletedProcess([], 7))):
            code = run_baseline(args)
        record = json.loads((self.root / 'runs/failure/run.json').read_text())
        self.assertNotEqual(code, 0)
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['worker_exit_code'], 7)
        self.assertIsNone(record['metrics'])
        self.assertTrue((self.root / 'runs/failure/inference.log').is_file())

    def test_successful_worker_records_real_artifacts_without_inventing_f1(self):
        args = ['--input-dir', str(self.images), '--params', str(self.params),
                '--output-root', str(self.root / 'runs'), '--run-id', 'success',
                '--model-cache', str(self.cache)]

        def inference(command, **kwargs):
            output = Path(kwargs['env']['TEXTRON_RESULTS_DATA_DIR'])
            for name in ['a', 'b']:
                boxes = output / 'txt/devanagari'
                boxes.mkdir(parents=True, exist_ok=True)
                (boxes / f'{name}.txt').write_text('text 1 0 0 3 4\n')
                overlays = output / 'predictions/devanagari'
                overlays.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (4, 4)).save(overlays / f'{name}_pred.jpg')
            return subprocess.CompletedProcess(command, 0)

        with patch('src.baseline._run_worker', side_effect=worker_only(handler=inference)):
            self.assertEqual(run_baseline(args), 0)
        record = json.loads((self.root / 'runs/success/run.json').read_text())
        self.assertEqual(record['status'], 'completed')
        self.assertIsNone(record['metrics'])
        self.assertEqual([p['boxes'] for p in record['predictions']], [1, 1])

    def test_zero_exit_without_predictions_is_still_a_failure(self):
        args = ['--input-dir', str(self.images), '--params', str(self.params),
                '--output-root', str(self.root / 'runs'), '--run-id', 'incomplete',
                '--model-cache', str(self.cache)]
        with patch('src.baseline._run_worker', side_effect=worker_only(result=subprocess.CompletedProcess([], 0))):
            self.assertNotEqual(run_baseline(args), 0)
        record = json.loads((self.root / 'runs/incomplete/run.json').read_text())
        self.assertEqual(record['status'], 'failed')

    def test_cli_help_does_not_initialize_model(self):
        result = subprocess.run([sys.executable, 'run_baseline.py', '--help'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--input-dir', result.stdout)

    def test_cache_read_failure_does_not_lose_original_worker_failure(self):
        cache = self.root/'cache'
        (cache/'models').mkdir(parents=True)
        (cache/'models/db_resnet50-79bd7d70.pt').write_bytes(b'cached fixture')
        original_hash = baseline_module.sha256

        def unreadable_weight(path):
            if Path(path).suffix == '.pt':
                raise PermissionError('cache entry became unreadable')
            return original_hash(path)

        args = ['--input-dir', str(self.images), '--params', str(self.params),
                '--output-root', str(self.root/'runs'), '--run-id', 'cache-failure',
                '--model-cache', str(cache)]
        with patch('src.baseline.sha256', side_effect=unreadable_weight), \
             patch('src.baseline._run_worker', side_effect=worker_only(result=subprocess.CompletedProcess([], 7))):
            code = run_baseline(args)
        self.assertNotEqual(code, 0)
        record = json.loads((self.root/'runs/cache-failure/run.json').read_text())
        self.assertEqual(record['status'], 'failed')
        self.assertIn('exit 7', record['error'])
        self.assertTrue(any('error' in f for f in record['model_cache']['files']))


if __name__ == '__main__':
    unittest.main()
