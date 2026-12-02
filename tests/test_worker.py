import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class WorkerTests(unittest.TestCase):
    def child(self, code, env=None, cwd=None):
        return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                              env=dict(os.environ, **(env or {})), cwd=cwd or ROOT)

    def test_importing_main_does_not_initialize_or_download_models(self):
        code = "from unittest.mock import patch\nwith patch('doctr.models.ocr_predictor', side_effect=AssertionError('model initialized on import')):\n import main\nprint('safe import')"
        result = self.child(code)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('safe import', result.stdout)

    def test_config_uses_explicit_paths_without_creating_output_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory).resolve()
            env = {'TEXTRON_INPUT_DATA_DIR': str(p/'inputs'),
                   'TEXTRON_RESULTS_DATA_DIR': str(p/'out'),
                   'TEXTRON_PARAMS_FILE': str(p/'checkpoint.pkl')}
            result = self.child("import json; from src import config as c; print(json.dumps([c.INPUT_IMG_DIR,c.PARAMS_FILE,c.RESULTS_DIR]))", env)
            self.assertEqual(result.returncode, 0, result.stderr)
            paths = json.loads(result.stdout)
            self.assertEqual(Path(paths[0]), p/'inputs/images')
            self.assertEqual(Path(paths[1]), p/'checkpoint.pkl')
            self.assertFalse((p/'out').exists())

    def test_missing_checkpoint_stops_worker_before_model_download(self):
        with tempfile.TemporaryDirectory() as directory:
            code = "from unittest.mock import patch\nimport runpy\nwith patch('doctr.models.ocr_predictor', side_effect=AssertionError('download attempted')):\n runpy.run_path('main.py', run_name='__main__')"
            result = self.child(code, {'TEXTRON_PARAMS_FILE': str(Path(directory)/'missing.pkl')})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('parámetros CAGE', result.stderr)
            self.assertNotIn('download attempted', result.stderr)

    def test_coco_ids_are_unique_across_images(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root/'input/images'
            boxes = root/'out/txt/devanagari'
            images.mkdir(parents=True)
            boxes.mkdir(parents=True)
            for name in ['a', 'b']:
                Image.new('RGB', (10, 10), 'white').save(images/f'{name}.png')
                (boxes/f'{name}.txt').write_text('text 1 1 1 3 3\n')
            result = self.child('from src.post_processing import coco_conversion; coco_conversion()',
                                {'TEXTRON_INPUT_DATA_DIR': str(root/'input'),
                                 'TEXTRON_RESULTS_DATA_DIR': str(root/'out')})
            self.assertEqual(result.returncode, 0, result.stderr)
            output = json.loads((root/'out/coco_output.json').read_text())
            self.assertEqual([a['id'] for a in output['annotations']], [1, 2])

    def test_fast_inference_creates_its_output_directory(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root/'input/images'
            images.mkdir(parents=True)
            Image.new('RGB', (100, 100), 'white').save(images/'a.png')
            code = "from unittest.mock import patch\nimport numpy as np\nwith patch('doctr.models.ocr_predictor', return_value=None):\n import fast_inference as f\nf.get_bboxes(np.zeros((100,100), dtype=np.uint8), 'a.png')"
            result = self.child(code, {'TEXTRON_INPUT_DATA_DIR': str(root/'input'),
                                       'TEXTRON_RESULTS_DATA_DIR': str(root/'out')})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root/'out/cage/devanagari/a_pred.jpg').is_file())


if __name__ == '__main__':
    unittest.main()
