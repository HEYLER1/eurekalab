"""Evaluate Paddle's ONNX probability map using lightweight contour extraction."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import pyclipper

from metrics.evaluate import evaluate_directories


def detect(network, image):
    height, width = image.shape[:2]
    scale = 736 / max(height, width)
    resized_width = max(32, round(width * scale / 32) * 32)
    resized_height = max(32, round(height * scale / 32) * 32)
    resized = cv2.resize(image, (resized_width, resized_height)).astype(np.float32) / 255
    normalized = (resized - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
    network.setInput(np.ascontiguousarray(normalized.transpose(2, 0, 1)[None]))
    probability = network.forward()[0, 0]
    contours, _ = cv2.findContours((probability > .2).astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours[:3000]:
        rectangle = cv2.minAreaRect(contour)
        if min(rectangle[1]) < 3:
            continue
        quad = cv2.boxPoints(rectangle)
        x, y, w, h = cv2.boundingRect(quad)
        x, y = max(x, 0), max(y, 0)
        region = probability[y:y+h, x:x+w]
        mask = np.zeros(region.shape, np.uint8)
        cv2.fillPoly(mask, [np.rint(quad - (x, y)).astype(np.int32)], 1)
        score = cv2.mean(region, mask)[0]
        if score < .4:
            continue
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(np.rint(quad).astype(int).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        paths = offset.Execute(1.4 * cv2.contourArea(quad) / cv2.arcLength(quad, True))
        if len(paths) != 1:
            continue
        points = np.array(paths[0]) * (width / resized_width, height / resized_height)
        left, top = np.maximum(0, np.rint(points.min(axis=0)).astype(int))
        right, bottom = np.minimum((width, height), np.rint(points.max(axis=0)).astype(int))
        if right > left and bottom > top:
            yield f'text {score} {left} {top} {right-left} {bottom-top}\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    network = cv2.dnn.readNetFromONNX(str(args.model))
    for run in args.runs:
        pages = sorted((run / 'input/images').glob('*.png'))
        names = [page.name for page in pages]
        with TemporaryDirectory() as tmp:
            target = Path(tmp)
            started = perf_counter()
            for page in pages:
                image = cv2.imread(str(page))
                (target / (page.stem + '.txt')).write_text(''.join(detect(network, image)))
            seconds = perf_counter() - started
            report = {'run': run.name, 'seconds': seconds}
            for iou in (.5, .75):
                report[str(iou)] = evaluate_directories(run / 'input/txt', target, names, iou)
            print(json.dumps(report))


if __name__ == '__main__':
    main()
