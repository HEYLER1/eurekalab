# Connected CAGE agreement

This EurekaLab experiment adds a selective refinement to TEXTRON's existing CAGE fusion. It keeps TEXTRON's four labeling signals, checkpoint, contour extraction, and word-box post-processing. The only change is which pixels become text.

## Rule

TEXTRON encodes the binary votes from docTR, Tesseract, contour detection, and segmentation as a four-bit pattern. The candidate targets pattern `1100`: docTR and Tesseract vote background while contour detection and segmentation vote text. It adds pixels from that pattern only when their 8-connected component touches foreground already selected by CAGE. Isolated components remain background. The original box extraction then runs unchanged.

This is a small, interpretable hypothesis about using agreement between image-processing signals while requiring spatial support from the CAGE result. It does not replace CAGE or train new model weights.

## Results

We fixed the rule using development pages 0001–0003, examined pages 0007–0009 as a diagnostic group, then evaluated the candidate on pages 0010–0012. The candidate was also run through the integrated `run_baseline.py` path on those three holdout pages. Both methods used the same TEXTRON checkpoint and the repository's Pascal VOC word-box evaluator.

| Holdout pages | IoU | Reference F1 | Connected F1 | Reference TP / FP / FN | Connected TP / FP / FN |
|:--|--:|--:|--:|:--|:--|
| 0010–0012 | 0.50 | 82.63% | 83.31% | 295 / 76 / 48 | 297 / 73 / 46 |
| 0010–0012 | 0.75 | 50.14% | 50.77% | 179 / 192 / 164 | 181 / 189 / 162 |

The change is +0.68 percentage points at IoU 0.50 and +0.63 points at IoU 0.75. On this small holdout it adds two true positives and removes three false positives at both thresholds. The result is preliminary and does not establish statistical significance or generalization to other scripts, datasets, or checkpoints. The broader pilot history, including earlier groups and rejected alternatives, is in [the experiment log](box-padding-pilot.md); machine-readable results and source hashes are in [the benchmark record](benchmarks/cage-connected-pilot.json).

## Reproduce

After installing the documented environment, download the three holdout pages, annotations, checkpoint, and model weights with checksum verification:

```bash
.venv/bin/python scripts/prepare_benchmark.py \
  --manifest docs/benchmarks/cage-connected-pilot.json
```

Run the reference and candidate methods with separate run IDs:

```bash
.venv/bin/python run_baseline.py \
  --input-dir data/eurekalab/cage-connected-holdout-3/images \
  --ground-truth-dir data/eurekalab/cage-connected-holdout-3/txt \
  --run-id cage-connected-reference

.venv/bin/python run_baseline.py \
  --fusion cage-connected --save-patterns \
  --input-dir data/eurekalab/cage-connected-holdout-3/images \
  --ground-truth-dir data/eurekalab/cage-connected-holdout-3/txt \
  --run-id cage-connected-candidate
```

Each run records its configuration, input and output hashes, environment, and detection metrics under `results/baseline/<run-id>/`.
