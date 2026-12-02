import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from metrics.evaluate import evaluate_directories


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.gt = self.root / 'gt'
        self.det = self.root / 'det'
        self.gt.mkdir()
        self.det.mkdir()

    def page(self, name, gt, det):
        (self.gt / f'{name}.txt').write_text(gt)
        (self.det / f'{name}.txt').write_text(det)

    def test_duplicates_are_false_positives_and_missing_words_are_false_negatives(self):
        self.page('a', 'text 10 10 20 10\n',
                  'text 1 10 10 20 10\ntext 0.9 10 10 20 10\ntext 0.8 200 200 10 10\n')
        self.page('b', 'text 100 100 20 10\n', '')
        result = evaluate_directories(self.gt, self.det, ['a.png', 'b.png'])
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 2, 1))
        self.assertAlmostEqual(result['precision'], 1/3)
        self.assertEqual(result['recall'], 0.5)
        self.assertEqual(result['f1'], 0.4)

    def test_perfect_xywh_match(self):
        self.page('a', 'text 10 20 3 4\n', 'text 1 10 20 3 4\n')
        self.assertEqual(evaluate_directories(self.gt, self.det, ['a.png'])['f1'], 1.0)

    def test_no_detections_has_zero_recall_without_division_error(self):
        self.page('a', 'text 10 20 3 4\n', '')
        result = evaluate_directories(self.gt, self.det, ['a.png'])
        self.assertEqual((result['tp'], result['fp'], result['fn']), (0, 0, 1))
        self.assertEqual(result['f1'], 0.0)

    def test_annotated_empty_page_counts_detections_as_false_positives(self):
        self.page('a', '', 'text 1 10 20 3 4\n')
        result = evaluate_directories(self.gt, self.det, ['a.png'])
        self.assertEqual((result['tp'], result['fp'], result['fn']), (0, 1, 0))
        self.assertEqual(result['f1'], 0.0)

    def test_empty_annotation_and_prediction_files_have_defined_zero_metrics(self):
        self.page('a', '', '')
        result = evaluate_directories(self.gt, self.det, ['a.png'])
        self.assertEqual((result['tp'], result['fp'], result['fn']), (0, 0, 0))
        self.assertEqual(result['f1'], 0.0)

    def test_missing_ground_truth_is_an_error(self):
        (self.det / 'a.txt').write_text('text 1 10 20 3 4\n')
        with self.assertRaisesRegex(ValueError, 'anotaci'):
            evaluate_directories(self.gt, self.det, ['a.png'])

    def test_missing_prediction_file_is_an_error(self):
        (self.gt / 'a.txt').write_text('text 10 20 3 4\n')
        with self.assertRaises(ValueError):
            evaluate_directories(self.gt, self.det, ['a.png'])

    def test_invalid_coordinates_and_unknown_classes_are_rejected(self):
        for gt in ['text nan 0 3 4\n', 'text 0 0 -3 4\n', 'title 0 0 3 4\n']:
            with self.subTest(gt=gt):
                self.page('a', gt, '')
                with self.assertRaises(ValueError):
                    evaluate_directories(self.gt, self.det, ['a.png'])

    def test_empty_selection_is_not_an_evaluation(self):
        with self.assertRaises(ValueError):
            evaluate_directories(self.gt, self.det, [])

    def test_cli_evaluates_and_does_not_overwrite_report(self):
        self.page('a', 'text 10 20 3 4\n', 'text 1 10 20 3 4\n')
        report = self.root / 'metrics.json'
        cmd = [sys.executable, 'metrics/pascalvoc.py', '-gt', str(self.gt),
               '-det', str(self.det), '--output', str(report)]
        first = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(json.loads(report.read_text())['f1'], 1.0)
        second = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(second.returncode, 0)
        self.assertEqual(json.loads(report.read_text())['f1'], 1.0)

    def test_cli_preserves_dots_in_image_stems(self):
        self.page('page.v1', 'text 10 20 3 4\n', 'text 1 10 20 3 4\n')
        result = subprocess.run([sys.executable, 'metrics/pascalvoc.py', '-gt', str(self.gt),
                                 '-det', str(self.det)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['f1'], 1.0)


if __name__ == '__main__':
    unittest.main()
