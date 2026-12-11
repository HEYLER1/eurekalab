"""Evaluate post-processing variants on the saved CAGE masks of completed runs.

Each variant re-extracts word boxes from ``output/cage/devanagari/<page>.png``
(no OCR or CAGE inference), optionally refines them, and evaluates them with
the repository evaluator at IoU 0.50 and 0.75. The ``reference`` variant must
reproduce the saved predictions byte for byte; the script aborts otherwise.

    .venv/bin/python -m scripts.evaluate_postprocessing results/baseline/cage-score-dev
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2

from metrics.evaluate import evaluate_directories
from src import post_processing
from src.box_refinement import merge_line_fragments, suppress_nested


def variants(gaps=(0.2, 0.3, 0.4, 0.5), containments=(0.7,)):
    yield 'reference', dict(retrieval=cv2.RETR_TREE), []
    yield 'external', dict(retrieval=cv2.RETR_EXTERNAL), []
    for c in containments:
        yield f'nested{c}', dict(retrieval=cv2.RETR_TREE), [('nested', {'containment': c})]
    for gap in gaps:
        yield f'nested+merge{gap}', dict(retrieval=cv2.RETR_TREE), [('nested', {}), ('merge', {'gap': gap})]


def extract(run, target, retrieval):
    pages = sorted(p.name for p in (run / 'input/images').glob('*.png'))
    (target / 'pred').mkdir(parents=True, exist_ok=True)
    with patch.multiple(post_processing,
                        RESULTS_DIR=f"{run / 'output/cage/devanagari'}/",
                        INPUT_IMG_DIR=f"{run / 'input/images'}/",
                        OUT_TXT_DIR=f'{target}/', PREDICTIONS_DIR=f"{target / 'pred'}/"):
        for page in pages:
            post_processing.get_bboxes(page, retrieval=retrieval)
    return pages


def refine(path, steps):
    boxes = [tuple(int(v) for v in line.split()[2:6]) for line in path.read_text().splitlines() if line]
    for name, kwargs in steps:
        boxes = suppress_nested(boxes, **kwargs) if name == 'nested' else merge_line_fragments(boxes, **kwargs)
    path.write_text(''.join(f'text 1 {x} {y} {w} {h}\n' for x, y, w, h in boxes))


def evaluate_run(run, gaps, containments):
    run = Path(run)
    rows = []
    for name, extraction, steps in variants(gaps, containments):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            pages = extract(run, target, **extraction)
            for page in pages:
                txt = target / f'{Path(page).stem}.txt'
                if name == 'reference':
                    saved = run / 'output/txt/devanagari' / txt.name
                    if hashlib.sha256(txt.read_bytes()).digest() != hashlib.sha256(saved.read_bytes()).digest():
                        raise SystemExit(f'Reference re-extraction differs for {run}/{page}')
                refine(txt, steps)
            row = {'run': run.name, 'variant': name}
            for iou in (0.5, 0.75):
                m = evaluate_directories(run / 'input/txt', target, pages, iou)
                row[str(iou)] = {k: m[k] for k in ('tp', 'fp', 'fn')} | {'f1': round(m['f1'], 4)}
            rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--gaps', type=float, nargs='*', default=[0.2, 0.3, 0.4, 0.5])
    parser.add_argument('--containments', type=float, nargs='*', default=[0.7])
    args = parser.parse_args()
    for run in args.runs:
        for row in evaluate_run(run, args.gaps, args.containments):
            print(json.dumps(row), flush=True)
