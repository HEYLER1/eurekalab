"""Classify word-detection errors of saved runs into interpretable categories.

False positives (predictions without an IoU >= 0.5 match):
  merged      covers >= 50% of the area of two or more annotated words
  fragment    lies mostly (>= 70%) inside one annotated word
  duplicate   lies mostly (>= 70%) inside another prediction
  background  overlaps no annotated word (max IoU < 0.1 and < 30% inside words)
  misaligned  everything else (partial overlap with one word)

False negatives (annotated words without a match):
  merged      >= 50% of the word lies inside a prediction that covers 2+ words
  split       two or more predictions each lie mostly inside the word
  misaligned  best IoU with any prediction in [0.1, 0.5)
  missed      best IoU < 0.1
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from metrics.evaluate import evaluate_directories


def read_boxes(path, detected):
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields:
            x, y, w, h = map(float, fields[2:6] if detected else fields[1:5])
            rows.append((x, y, x + w, y + h))
    return np.array(rows, dtype=float).reshape(-1, 4)


def pairwise(a, b):
    """Return intersection areas, IoU, and intersection/area(a) for all pairs."""
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    iou = inter / (area_a[:, None] + area_b[None, :] - inter)
    return inter, iou, inter / area_a[:, None]


def greedy_match(iou, threshold=0.5):
    """Each prediction (rows) claims the best still-free word; mirrors VOC order."""
    matched_pred, matched_gt = set(), set()
    for p in range(iou.shape[0]):
        if not iou.shape[1]:
            break
        g = int(np.argmax(iou[p]))
        if iou[p, g] >= threshold and g not in matched_gt:
            matched_pred.add(p)
            matched_gt.add(g)
    return matched_pred, matched_gt


def classify_page(gt, pred):
    fp, fn = Counter(), Counter()
    if not len(pred):
        fn['missed'] += len(gt)
        return fp, fn
    _, iou_pg, pred_in_gt = pairwise(pred, gt)
    _, _, gt_in_pred = pairwise(gt, pred)
    _, _, pred_in_pred = pairwise(pred, pred)
    np.fill_diagonal(pred_in_pred, 0)
    matched_pred, matched_gt = greedy_match(iou_pg)
    words_covered = (gt_in_pred.T >= 0.5).sum(axis=1)  # per prediction
    for p in range(len(pred)):
        if p in matched_pred:
            continue
        if words_covered[p] >= 2:
            fp['merged'] += 1
        elif len(gt) and pred_in_gt[p].max() >= 0.7:
            fp['fragment'] += 1
        elif pred_in_pred[p].max() >= 0.7:
            fp['duplicate'] += 1
        elif not len(gt) or (iou_pg[p].max() < 0.1 and pred_in_gt[p].sum() < 0.3):
            fp['background'] += 1
        else:
            fp['misaligned'] += 1
    for g in range(len(gt)):
        if g in matched_gt:
            continue
        merging = [p for p in range(len(pred)) if gt_in_pred[g, p] >= 0.5 and words_covered[p] >= 2]
        if merging:
            fn['merged'] += 1
        elif (pred_in_gt[:, g] >= 0.7).sum() >= 2:
            fn['split'] += 1
        elif iou_pg[:, g].max() >= 0.1:
            fn['misaligned'] += 1
        else:
            fn['missed'] += 1
    return fp, fn


def diagnose(run, det_subdir='output/txt/devanagari'):
    run = Path(run)
    names = sorted(p.name for p in (run / 'input/images').glob('*.png'))
    fp, fn, pages = Counter(), Counter(), {}
    for name in names:
        stem = Path(name).stem
        gt = read_boxes(run / 'input/txt' / f'{stem}.txt', False)
        pred = read_boxes(run / det_subdir / f'{stem}.txt', True)
        page_fp, page_fn = classify_page(gt, pred)
        fp += page_fp
        fn += page_fn
        pages[stem] = {'fp': dict(page_fp), 'fn': dict(page_fn)}
    metrics = evaluate_directories(run / 'input/txt', run / det_subdir, names)
    return {'run': str(run), 'tp': metrics['tp'], 'fp': metrics['fp'], 'fn': metrics['fn'],
            'f1': round(metrics['f1'], 4), 'fp_types': dict(fp), 'fn_types': dict(fn), 'pages': pages}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', type=Path)
    for run in parser.parse_args().runs:
        print(json.dumps(diagnose(run)))
