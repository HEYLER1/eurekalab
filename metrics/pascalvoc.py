"""Safe CLI for the Pascal VOC evaluator originally developed by Rafael Padilla.

Matching is implemented in metrics/utils/Evaluator.py, with its original attribution.
This entry point reports global word-level TP/FP/FN and F1 without deleting outputs.
"""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics.evaluate import main

if __name__ == "__main__":
    raise SystemExit(main())
