"""Word-box evaluation using the repository's Pascal VOC matching rules."""
import argparse
import contextlib
import io
import json
import math
from pathlib import Path

from .utils.BoundingBox import BoundingBox
from .utils.BoundingBoxes import BoundingBoxes
from .utils.Evaluator import Evaluator
from .utils.utils import BBType


def _read_boxes(path, detected, image_name):
    if not path.is_file():
        kind = 'predicción' if detected else 'anotación'
        raise ValueError(f'Falta archivo de {kind}: {path}')
    boxes = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != (6 if detected else 5) or fields[0] != 'text':
            raise ValueError(f'{path}:{number}: se requiere clase text y coordenadas xywh')
        try:
            values = [float(x) for x in fields[1:]]
        except ValueError as exc:
            raise ValueError(f'{path}:{number}: valores no numéricos') from exc
        if not all(math.isfinite(x) for x in values):
            raise ValueError(f'{path}:{number}: valores no finitos')
        score, coords = (values[0], values[1:]) if detected else (None, values)
        x, y, w, h = coords
        if x < 0 or y < 0 or w <= 0 or h <= 0 or (detected and not 0 <= score <= 1):
            raise ValueError(f'{path}:{number}: caja o confianza inválida')
        boxes.append(BoundingBox(image_name, 'text', x, y, w, h,
                                 bbType=BBType.Detected if detected else BBType.GroundTruth,
                                 classConfidence=score))
    return boxes


def evaluate_directories(gt_dir, det_dir, image_names, iou=0.5):
    """Evaluate exactly the selected images. Empty GT files mean annotated negatives."""
    if not 0 < iou <= 1 or not image_names:
        raise ValueError('Se necesitan imágenes y un umbral IoU entre 0 y 1')
    names = [Path(name).stem for name in image_names]
    if len(set(names)) != len(names):
        raise ValueError('Nombres base de imágenes ambiguos')
    collection = BoundingBoxes()
    n_gt = n_det = 0
    for name in names:
        truth = _read_boxes(Path(gt_dir) / f'{name}.txt', False, name)
        predicted = _read_boxes(Path(det_dir) / f'{name}.txt', True, name)
        n_gt += len(truth)
        n_det += len(predicted)
        for box in truth + predicted:
            collection.addBoundingBox(box)
    # The reference implementation has no class entry for a GT-empty dataset.
    with contextlib.redirect_stdout(io.StringIO()):
        results = Evaluator().GetPascalVOCMetrics(collection, IOUThreshold=iou)
    tp = int(sum(row['total TP'] for row in results))
    fp, fn = n_det - tp, n_gt - tp
    return {
        'tp': tp, 'fp': fp, 'fn': fn,
        'precision': tp / (tp + fp) if tp + fp else 0.0,
        'recall': tp / (tp + fn) if tp + fn else 0.0,
        'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        'images': len(names), 'iou_threshold': iou,
        'box_format': 'xywh', 'class': 'text',
        'matcher': 'repository Pascal VOC; stable descending confidence; input row order for ties',
        'coordinate_convention': 'reference evaluator inclusive endpoints',
        'zero_denominator_policy': '0.0 for independently annotated empty cases',
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description='Evaluación reproducible de palabras; cajas absolutas xywh.')
    parser.add_argument('-gt', '--ground-truth', required=True, type=Path)
    parser.add_argument('-det', '--detections', required=True, type=Path)
    parser.add_argument('-t', '--iou', type=float, default=0.5)
    parser.add_argument('--output', type=Path, help='Informe JSON nuevo; nunca se sobrescribe')
    args = parser.parse_args(argv)
    try:
        gt_names = {p.stem for p in args.ground_truth.glob('*.txt')}
        det_names = {p.stem for p in args.detections.glob('*.txt')}
        names = sorted(gt_names | det_names)
        result = evaluate_directories(args.ground_truth, args.detections,
                                      [name + '.png' for name in names], args.iou)
        report = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            with args.output.open('x') as stream:
                stream.write(report + '\n')
        print(report)
    except (OSError, ValueError) as exc:
        parser.exit(2, f'Error de evaluación: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
