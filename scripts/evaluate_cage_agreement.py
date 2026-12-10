"""Evaluate a single vote override through TEXTRON's original box extraction."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from metrics.evaluate import evaluate_directories
from src.pattern_fusion import connected_agreement


def main():
    parser = argparse.ArgumentParser(description='Evaluate the fixed 1100 vote on a saved TEXTRON run')
    parser.add_argument('run', type=Path)
    parser.add_argument('--connected', action='store_true')
    parser.add_argument('--geometry-only', action='store_true')
    resizing = parser.add_mutually_exclusive_group()
    resizing.add_argument('--expansion', type=float)
    resizing.add_argument('--height-scale', type=float)
    parser.add_argument('--anchored', action='store_true')
    args = parser.parse_args()
    if args.expansion is not None and not 0 <= args.expansion <= 3:
        parser.error('--expansion must be between 0 and 3')
    if args.height_scale is not None and not 1 <= args.height_scale <= 2:
        parser.error('--height-scale must be between 1 and 2')
    if args.geometry_only and (args.connected or (args.expansion is None and args.height_scale is None)):
        parser.error('--geometry-only requires a resizing mode and cannot be combined with --connected')
    if args.anchored and args.expansion is None:
        parser.error('--anchored requires --expansion')
    run = args.run.resolve()
    pages = sorted((run / 'input/images').glob('*.png'))
    names = [page.name for page in pages]
    with TemporaryDirectory() as directory:
        os.environ['TEXTRON_INPUT_DATA_DIR'] = str(run / 'input')
        os.environ['TEXTRON_RESULTS_DATA_DIR'] = directory

        from src.config import RESULTS_DIR, OUT_TXT_DIR, PREDICTIONS_DIR
        from src.post_processing import get_bboxes

        for folder in (RESULTS_DIR, OUT_TXT_DIR, PREDICTIONS_DIR):
            Path(folder).mkdir(parents=True)
        source = run / 'output/cage/devanagari'
        start = perf_counter()
        added = 0
        for page in pages:
            codes = np.load(source / f'{page.stem}.patterns.npy', allow_pickle=False)
            mask = cv2.imread(str(source / page.name), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != codes.shape:
                raise ValueError(f'Incompatible mask dimensions for {page.name}')
            # 1 is a background vote, 0 is a text vote, in fixed signal order.
            text = mask == 0
            agreement = codes == 0b1100
            if args.geometry_only:
                additions = np.zeros_like(text)
            else:
                additions = connected_agreement(text, agreement) if args.connected else agreement & ~text
            added += int(np.count_nonzero(additions))
            mask[additions] = 0
            if not cv2.imwrite(str(Path(RESULTS_DIR) / page.name), mask):
                raise OSError(f'Cannot write updated mask for {page.name}')
            get_bboxes(page.name, expansion=args.expansion, anchored=args.anchored,
                       height_scale=args.height_scale)
        elapsed = perf_counter() - start
        truth = run / 'input/txt'
        reference = run / 'output/txt/devanagari'
        print(json.dumps({'seconds': elapsed, 'connected': args.connected, 'added_pixels': added,
                          'geometry_only': args.geometry_only, 'expansion': args.expansion,
                          'anchored': args.anchored, 'height_scale': args.height_scale,
                          'reference': {str(i): evaluate_directories(truth, reference, names, i) for i in (.5, .75)},
                          'override': {str(i): evaluate_directories(truth, OUT_TXT_DIR, names, i) for i in (.5, .75)}}))


if __name__ == "__main__":
    main()
