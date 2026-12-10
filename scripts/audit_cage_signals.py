"""Measure which saved TEXTRON signals cover ink excluded by the CAGE mask."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from metrics.evaluate import _read_boxes, evaluate_directories
from metrics.utils.Evaluator import Evaluator
from metrics.utils.utils import BBFormat


def unmatched_truth(truth, predictions):
    """Mirror the reference match order, including how duplicates are handled."""
    matches = set()
    if truth:
        for prediction in predictions:
            overlaps = [Evaluator.iou(prediction, annotation) for annotation in truth]
            best = max(range(len(overlaps)), key=overlaps.__getitem__)
            if overlaps[best] >= .5:
                matches.add(best)
    return [box for index, box in enumerate(truth) if index not in matches]


def audit(run):
    predictions_dir = run / 'output/txt/devanagari'
    mask_dir = run / 'output/cage/devanagari'
    truth_dir = run / 'input/txt'
    pages = sorted((run / 'input/images').glob('*.png'))
    inside_patterns = np.zeros(16, dtype=np.int64)
    outside_patterns = np.zeros(16, dtype=np.int64)
    outside_all_patterns = np.zeros(16, dtype=np.int64)
    missed_words = 0
    missed_ink = 0
    outside_ink = 0
    for page in pages:
        stem = page.stem
        gray = cv2.imread(str(page), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f'Cannot decode {page.name}')
        _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        ink = binary != 0
        cage = cv2.imread(str(mask_dir / page.name), cv2.IMREAD_GRAYSCALE)
        codes = np.load(mask_dir / f'{stem}.patterns.npy', allow_pickle=False)
        if cage is None or cage.shape != ink.shape or codes.shape != ink.shape:
            raise ValueError(f'Incompatible mask dimensions for {page.name}')
        truth = [b.getAbsoluteBoundingBox(BBFormat.XYX2Y2)
                 for b in _read_boxes(truth_dir / f'{stem}.txt', False, stem)]
        boxes = [b.getAbsoluteBoundingBox(BBFormat.XYX2Y2)
                 for b in _read_boxes(predictions_dir / f'{stem}.txt', True, stem)]
        missed = unmatched_truth(truth, boxes)
        missed_words += len(missed)
        annotated = np.zeros_like(ink)
        omitted = np.zeros_like(ink)
        for group, area in ((truth, annotated), (missed, omitted)):
            for x0, y0, x1, y1 in group:
                area[int(y0):int(y1)+1, int(x0):int(x1)+1] = True
        missing = ink & omitted & (cage != 0)
        outside = ink & ~annotated & (cage != 0)
        missed_ink += int(np.count_nonzero(ink & omitted))
        outside_ink += int(np.count_nonzero(ink & ~annotated))
        inside_patterns += np.bincount(codes[missing], minlength=16)
        outside_patterns += np.bincount(codes[outside], minlength=16)
        outside_all_patterns += np.bincount(codes[~annotated & (cage != 0)], minlength=16)

    metric = evaluate_directories(truth_dir, predictions_dir, [p.name for p in pages])
    if missed_words != metric['fn']:
        raise ValueError('Audit missed-word count differs from the evaluator')
    patterns = np.arange(16)
    coverage = {}
    for bit, name in zip((3, 2, 1, 0), ('docTR', 'Tesseract', 'contours', 'segmentation')):
        text_vote = ((patterns >> bit) & 1) == 0
        coverage[name] = {'inside_missed': int(inside_patterns[text_vote].sum()),
                          'outside_annotations': int(outside_patterns[text_vote].sum()),
                          'outside_annotations_all_pixels': int(outside_all_patterns[text_vote].sum())}
    return {'missed_words': missed_words, 'ink_in_missed_words': missed_ink,
            'ink_outside_annotations': outside_ink,
            'excluded_ink_in_missed_words': int(inside_patterns.sum()),
            'excluded_ink_outside_annotations': int(outside_patterns.sum()),
            'coverage': coverage,
            'patterns': [{'pattern': f'{i:04b}', 'inside_missed': int(a), 'outside_annotations': int(b),
                          'outside_annotations_all_pixels': int(outside_all_patterns[i])}
                         for i, (a, b) in enumerate(zip(inside_patterns, outside_patterns)) if a or b]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    print(json.dumps(audit(parser.parse_args().run), indent=2))
