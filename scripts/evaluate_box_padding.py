"""Evaluate a fixed top padding on saved word boxes without running OCR."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from metrics.evaluate import evaluate_directories


def connected_ink_padding(ink, x, y, width, height, max_padding, extension=None):
    """Find foreground above the box connected to its first interior rows."""
    top = max(0, y - max_padding)
    left = max(0, x)
    right = min(ink.shape[1], x + width)
    bottom = min(ink.shape[0], y + min(height, 3))
    if top >= y or bottom <= y or left >= right:
        return 0
    inside = y - top
    crop = ink[top:bottom, left:right].copy()
    if extension is not None:
        crop[:inside] &= extension[top:y, left:right]
    _, components = cv2.connectedComponents(crop, connectivity=8)
    touching = np.unique(components[inside])
    rows = np.flatnonzero(np.isin(components[:inside], touching[touching != 0]).any(axis=1))
    return inside - int(rows[0]) if rows.size else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Completed annotated baseline run')
    parser.add_argument('--top-padding', type=int, default=3)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--connected-ink', action='store_true')
    modes.add_argument('--cage-evidence', action='store_true')
    args = parser.parse_args()
    if args.top_padding < 0:
        parser.error('Top padding must be non-negative')

    record = json.loads((args.run / 'run.json').read_text())
    if record['status'] != 'completed' or record['metrics'] is None:
        parser.error('An annotated completed run is required')
    names = [row['image'] for row in record['predictions']]
    truth = args.run / 'input/txt'
    predictions = args.run / 'output/txt/devanagari'
    if args.cage_evidence:
        from src.config import QUALITY_GUIDE, TEXT_CLASSES_FILE, lab_funcs
        from src.pattern_fusion import build_pattern_scores

        scores = build_pattern_scores(args.run / 'params/cage.pkl', TEXT_CLASSES_FILE,
                                      QUALITY_GUIDE, lab_funcs)
        text_score = scores[:, 0] / scores.sum(axis=1)
        # Keep only pixels that CAGE labeled background but scored nearly as text.
        borderline = (text_score >= .45) & (scores.argmax(axis=1) != 0)

    def measure(directory):
        return {str(iou): evaluate_directories(truth, directory, names, iou)
                for iou in (0.5, 0.75)}

    with TemporaryDirectory() as temporary:
        adjusted = Path(temporary)
        start = perf_counter()
        changed = 0
        for name in names:
            filename = Path(name).stem + '.txt'
            extension = None
            if args.cage_evidence:
                path = args.run / 'output/cage/devanagari' / (Path(name).stem + '.patterns.npy')
                extension = borderline[np.load(path, allow_pickle=False)]
            if args.connected_ink or args.cage_evidence:
                gray = cv2.imread(str(args.run / 'input/images' / name), cv2.IMREAD_GRAYSCALE)
                if gray is None:
                    parser.error(f'Cannot read saved page {name}')
                _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
            rows = []
            for line in (predictions / filename).read_text().splitlines():
                if not line.strip():
                    continue
                label, score, x, y, width, height = line.split()
                offset = min(float(y), args.top_padding)
                if args.connected_ink or args.cage_evidence:
                    offset = connected_ink_padding(
                        ink, *map(lambda v: int(float(v)), (x, y, width, height)),
                        args.top_padding, extension)
                changed += bool(offset)
                rows.append(f'{label} {score} {x} {float(y)-offset:g} {width} {float(height)+offset:g}\n')
            (adjusted / filename).write_text(''.join(rows))
        seconds = perf_counter() - start
        print(json.dumps({'run': record['run_id'], 'pages': names, 'top_padding': args.top_padding,
                          'connected_ink': args.connected_ink,
                          'cage_evidence': args.cage_evidence, 'changed_boxes': changed,
                          'preparation_seconds': seconds, 'reference': measure(predictions),
                          'adjusted': measure(adjusted)}, indent=2))


if __name__ == '__main__':
    main()
