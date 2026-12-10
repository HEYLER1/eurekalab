"""Compare a standalone docTR detector on saved annotated pages."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import torch
from PIL import Image
from doctr.io import DocumentFile
from doctr.models import detection_predictor
from metrics.evaluate import evaluate_directories

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", choices=["db_resnet50", "fast_base"])
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = detection_predictor(args.detector, pretrained=True).eval()
    for run in args.runs:
        names = [p.name for p in sorted((run/'input/images').glob('*.png'))]
        with TemporaryDirectory() as tmp:
            target = Path(tmp)
            start = perf_counter()
            for name in names:
                path = run/'input/images'/name
                with Image.open(path) as image:
                    width, height = image.size
                with torch.inference_mode():
                    result = model(DocumentFile.from_images(str(path)))[0]['words']
                rows = []
                for xmin,ymin,xmax,ymax,score in result:
                    x, y = max(0, round(float(xmin)*width)), max(0, round(float(ymin)*height))
                    x1, y1 = min(width, round(float(xmax)*width)), min(height, round(float(ymax)*height))
                    if x1>x and y1>y:
                        rows.append(f'text {score} {x} {y} {x1-x} {y1-y}\n')
                (target/(Path(name).stem+'.txt')).write_text(''.join(rows))
            seconds = perf_counter() - start
            metrics = {str(i):evaluate_directories(run/'input/txt',target,names,i) for i in (0.5,0.75)}
            print(json.dumps(dict(run=str(run), detector=args.detector, seconds=seconds, metrics=metrics)),flush=True)


if __name__ == "__main__":
    main()
