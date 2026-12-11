"""Evaluate Sauvola binarization and Tesseract language variants on saved runs.

Reuses the saved docTR bit from ``<page>.patterns.npy`` so image-processing and
Tesseract hypotheses can be tested deterministically in seconds without
re-running neural detection. When ``--verify-reference`` is passed, asserts
that recomputing the reference signals reproduces the saved pattern codes and
word boxes byte for byte.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from skimage import io

from metrics.evaluate import evaluate_directories
from src import post_processing
from src.config import (CONTOUR_THICKNESS, HEIGHT_THRESHOLD, QUALITY_GUIDE,
                        SEGMENT_THICKNESS, TEXT_CLASSES_FILE, WIDTH_THRESHOLD, lab_funcs)
from src.lf_utils import get_contour_labels, get_segmentation_labels, get_tesseract_labels
from src.pattern_fusion import build_pattern_table, connected_agreement, encode_patterns


def configure_native_tesseract():
    native = Path(sys.prefix) / 'native'
    if (native / 'bin/tesseract').is_file():
        os.environ['PATH'] = str(native / 'bin') + os.pathsep + os.environ.get('PATH', '')
        os.environ['TESSDATA_PREFIX'] = str(native / 'share/tessdata')


def evaluate_variant(run, binarization='otsu', window=25, k=0.2, tesseract_lang=None,
                     rerun_tesseract=False, connected=False, nested_containment=None,
                     verify_reference=False):
    run = Path(run).resolve()
    pages = sorted((run / 'input/images').glob('*.png'))
    names = [p.name for p in pages]
    pattern_dir = run / 'output/cage/devanagari'
    table = build_pattern_table(run / 'params/cage.pkl', TEXT_CLASSES_FILE, QUALITY_GUIDE, lab_funcs)

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        mask_dir = root / 'cage'
        txt_dir = root / 'txt'
        pred_dir = root / 'pred'
        for folder in (mask_dir, txt_dir, pred_dir):
            folder.mkdir()

        start = perf_counter()
        for page in pages:
            saved_codes = np.load(pattern_dir / f'{page.stem}.patterns.npy', allow_pickle=False)
            doctr = ((saved_codes >> 3) & 1).astype(np.uint8)

            image_rgb = io.imread(str(page))
            image_bgr = cv2.imread(str(page))

            if rerun_tesseract or tesseract_lang is not None:
                tesseract = (get_tesseract_labels(image_rgb, WIDTH_THRESHOLD, HEIGHT_THRESHOLD,
                                                  lang=tesseract_lang) != 0).astype(np.uint8)
            else:
                tesseract = ((saved_codes >> 2) & 1).astype(np.uint8)

            if binarization == 'otsu' and not verify_reference:
                contour = ((saved_codes >> 1) & 1).astype(np.uint8)
                segmentation = (saved_codes & 1).astype(np.uint8)
            else:
                contour = (get_contour_labels(image_bgr.copy(), WIDTH_THRESHOLD, HEIGHT_THRESHOLD,
                                              CONTOUR_THICKNESS, binarization, window, k) != 0).astype(np.uint8)
                segmentation = (get_segmentation_labels(image_rgb, WIDTH_THRESHOLD, HEIGHT_THRESHOLD,
                                                        SEGMENT_THICKNESS, binarization, window, k) != 0).astype(np.uint8)

            codes = encode_patterns(doctr, tesseract, contour, segmentation)
            if verify_reference and not np.array_equal(codes, saved_codes):
                diff = int(np.count_nonzero(codes != saved_codes))
                raise SystemExit(f'Reference signal mismatch on {page.name}: {diff} pixels differ')

            mask = table[codes] * np.uint8(255)
            if connected:
                mask[connected_agreement(mask == 0, codes == 0b1100)] = 0
            Image.fromarray(mask).save(mask_dir / page.name)

            with patch.multiple(post_processing,
                                RESULTS_DIR=f'{mask_dir}/',
                                INPUT_IMG_DIR=f"{run / 'input/images'}/",
                                OUT_TXT_DIR=f'{txt_dir}/',
                                PREDICTIONS_DIR=f'{pred_dir}/',
                                NESTED_CONTAINMENT=nested_containment):
                post_processing.get_bboxes(page.name)

            if verify_reference:
                new_bytes = (txt_dir / f'{page.stem}.txt').read_bytes()
                old_bytes = (run / 'output/txt/devanagari' / f'{page.stem}.txt').read_bytes()
                if hashlib.sha256(new_bytes).digest() != hashlib.sha256(old_bytes).digest():
                    raise SystemExit(f'Reference box mismatch on {page.name}')

        elapsed = perf_counter() - start
        metrics = {}
        for iou in (0.5, 0.75):
            m = evaluate_directories(run / 'input/txt', txt_dir, names, iou)
            metrics[str(iou)] = {key: m[key] for key in ('tp', 'fp', 'fn')} | {'f1': round(m['f1'], 4)}
        return {
            'run': run.name, 'binarization': binarization,
            'window': window if binarization == 'sauvola' else None,
            'k': k if binarization == 'sauvola' else None,
            'tesseract_lang': tesseract_lang, 'connected': connected,
            'nested_containment': nested_containment,
            'seconds': round(elapsed, 2), 'metrics': metrics,
        }


def main():
    configure_native_tesseract()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--binarization', choices=['otsu', 'sauvola'], default='otsu')
    parser.add_argument('--windows', type=int, nargs='+', default=[25])
    parser.add_argument('--ks', type=float, nargs='+', default=[0.2])
    parser.add_argument('--tesseract-lang')
    parser.add_argument('--rerun-tesseract', action='store_true')
    parser.add_argument('--connected', action='store_true')
    parser.add_argument('--nested-containment', type=float)
    parser.add_argument('--verify-reference', action='store_true')
    args = parser.parse_args()

    for run in args.runs:
        if args.binarization == 'sauvola':
            combos = [(w, k) for w in args.windows for k in args.ks]
        else:
            combos = [(25, 0.2)]
        for window, k in combos:
            row = evaluate_variant(
                run, binarization=args.binarization, window=window, k=k,
                tesseract_lang=args.tesseract_lang, rerun_tesseract=args.rerun_tesseract,
                connected=args.connected, nested_containment=args.nested_containment,
                verify_reference=args.verify_reference,
            )
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
