<div align="center">

# EurekaLab

**A research framework for AI-assisted scientific discovery.**

From research questions to hypotheses, controlled experiments, and reproducible evidence.

[![Status](https://img.shields.io/badge/status-MVP%200-64748b?style=flat-square)](#project-status)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Research](https://img.shields.io/badge/research-reproducible-0f766e?style=flat-square)](docs/reproduce.md)
[![License](https://img.shields.io/badge/license-GPL--3.0-334155?style=flat-square)](LICENSE)

[Overview](#overview) · [Benchmark](#experimental-benchmark) · [Quickstart](#quickstart) · [Architecture](#architecture) · [Roadmap](#roadmap) · [Citation](#citation)

</div>

---

## Overview

**EurekaLab** is an open-source research project exploring how artificial intelligence can support the scientific process: formulating testable hypotheses, designing experiments, evaluating evidence, and documenting reproducible findings.

Rather than starting with an autonomous agent that produces unverified conclusions, EurekaLab begins with a controlled experimental foundation. Its first research domain is multilingual text detection in document images, using weak supervision and the published **TEXTRON** method.

The long-term goal is to integrate a research agent with an auditable execution and evaluation layer, keeping empirical evidence separate from model-generated interpretations.

> [!IMPORTANT]
> **Project status — MVP 0.** The reproducible text-detection baseline, experiment runner, evaluation, and provenance tracking are implemented. LLM-driven hypothesis generation, autonomous experiment planning, and scientific report generation are proposed capabilities, not currently available features.

## Project status

| Capability | Status |
|:--|:--|
| Isolated execution of the TEXTRON baseline | Implemented |
| Experimental CAGE connected-agreement refinement | Implemented; three-page pilot |
| Independent ground-truth evaluation | Implemented |
| Experiment artifacts and provenance tracking | Implemented |
| Hash-verified public benchmark assets | Implemented |
| Clean-environment verification on macOS ARM64 | Verified with documented setup caveats |
| LLM-driven hypothesis generation | Planned |
| Autonomous experiment design and iteration | Planned |
| Evidence-grounded scientific reporting | Planned |

## Experimental benchmark

### Initial research domain: multilingual text detection

EurekaLab uses the TEXTRON weak-supervision pipeline as its first experimental backend. The current benchmark is a deliberately small reproducibility check using three publicly available, independently annotated handwritten Devanagari pages from the authors' dataset.

<div align="center">

| Precision | Recall | F1 score |
|:---:|:---:|:---:|
| **89.20%** | **93.03%** | **91.08%** |

<sub>Three annotated pages · 373 reference words · IoU threshold 0.50 · CPU inference</sub>

</div>

```mermaid
xychart-beta
    title "Initial text-detection benchmark (%)"
    x-axis [Precision, Recall, F1]
    y-axis "Score (%)" 0 --> 100
    bar [89.20, 93.03, 91.08]
```

| Evaluation detail | Observed value |
|:--|--:|
| Pages evaluated | 3 |
| Ground-truth words | 373 |
| Predicted bounding boxes | 389 |
| True positives | 347 |
| False positives | 42 |
| False negatives | 26 |

**Evaluation protocol.** Single-class word-level bounding-box detection, Pascal VOC matching, and global precision, recall, and F1 at IoU 0.50. The three pages were selected before inference; their annotations were not used for parameter tuning. Each ground-truth box can be matched at most once.

**Reproducibility check.** On December 3, 2026, an independent macOS ARM64 environment reproduced the reference counts and F1. All three prediction files matched byte-for-byte, and 43 tests passed. Network interruptions required alternative, hash-verified acquisition of some source and dependency files; the Git transport itself was not verified in that environment.

> [!NOTE]
> This is a preliminary reproducibility benchmark, not a full-dataset evaluation, a reproduction of the original paper's reported results, or evidence of improvement over TEXTRON. Text detection is evaluated here; character recognition accuracy and autonomous research performance are not measured.

The [pattern fusion pilot](docs/fusion-pilot.md) evaluates a faster way to apply the same CAGE checkpoint. On three validation pages, runtime fell from 132.80 to 37.16 seconds with identical masks and word boxes. The report includes the protocol and results for all six pages.

The [connected-agreement pilot](docs/connected-agreement.md) adds only four-signal patterns that form an 8-connected component touching TEXTRON's existing foreground. The three-page holdout improved F1 by 0.68 percentage points at IoU 0.50 and 0.63 points at IoU 0.75. Treat this as an early result; a larger independent evaluation is still needed.

The [error diagnosis and nested-suppression pilots](docs/nested-suppression-and-signal-pilots.md) classify all false positives across the 12 saved pages and evaluate opt-in nested-box suppression (`--nested-containment 0.6`), Hindi Tesseract (`--tesseract-lang hin`), and Sauvola binarization. Combined with connected agreement, holdout F1 reached 84.21% (+1.58 points) at IoU 0.50 and 51.78% (+1.64 points) at IoU 0.75 while keeping the default baseline unchanged.

**Evidence:** [Baseline protocol](docs/baseline.md) · [Benchmark manifest](docs/benchmarks/devanagari-three.json) · [Clean-install verification](docs/benchmarks/clean-install-macos-arm64.json)

## Architecture

EurekaLab separates the planned research orchestration layer from the implemented experimental backend. The dashed nodes below represent planned components; the solid nodes show the existing foundation.

```mermaid
flowchart TD
    Q[Research question] --> H[Hypothesis generation]
    H --> P[Experiment planning]
    P --> R[Experiment runner]
    R --> T[TEXTRON backend]
    D[Public images and annotations] --> R
    T --> E[Evaluation engine]
    E --> A[Run artifacts and provenance]
    A --> S[Scientific analysis and reporting]
    S -. Hypothesis refinement .-> H

    classDef planned fill:none,stroke:#94a3b8,stroke-width:1.5px,stroke-dasharray:5 4;
    classDef implemented fill:none,stroke:#0d9488,stroke-width:2px;
    class Q,H,P,S planned;
    class R,T,D,E,A implemented;
```

### Experimental backend

| Component | Responsibility |
|:--|:--|
| **TEXTRON** | Multilingual word-level text detection through weak supervision |
| **Labeling functions** | Eight existing functions using model-based and image-processing signals |
| **CAGE / SPEAR** | Aggregation of weak labels using the published CAGE checkpoint |
| **docTR / Tesseract** | Existing pretrained document-analysis and OCR components |
| **Evaluation engine** | Bounding-box matching and detection metrics against independent annotations |
| **Experiment runner** | Isolated inputs, execution logs, configuration, hashes, and output artifacts |

## Quickstart

### 1. Clone the repository

```bash
git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/HEYLER1/eurekalab.git
cd eurekalab
```

### 2. Create the reference environment

The documented reference setup uses **Apple Silicon, macOS 14+, Python 3.11.15, and CPU inference**. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) before running the following commands.

```bash
uv venv --python 3.11.15
uv pip sync --python .venv/bin/python --require-hashes --system-certs requirements/macos-arm64-py311.txt
micromamba create --yes --root-prefix "$PWD/.cache/mamba" --prefix "$PWD/.venv/native" --file requirements/native-macos-arm64.explicit.txt
.venv/native/bin/tesseract --version
```

Linux, Windows, and GPU environments require separate validation. For detailed dependency and download information, see the [reproduction guide](docs/reproduce.md).

### 3. Prepare benchmark assets

```bash
.venv/bin/python scripts/prepare_benchmark.py
```

The preparer downloads and verifies the three public images, their annotations, the official CAGE checkpoint, and two docTR model-weight files using recorded SHA-256 checksums.

### 4. Run tests and reproduce the benchmark

```bash
.venv/bin/python -m unittest discover -s tests -v

.venv/bin/python run_baseline.py \
  --input-dir data/eurekalab/textron-devanagari-3/images \
  --ground-truth-dir data/eurekalab/textron-devanagari-3/txt \
  --params results/params/SAP_8LF_params.pkl \
  --model-cache .cache/doctr \
  --run-id clean-devanagari-three
```

Expected reference: **TP = 347, FP = 42, FN = 26, F1 = 91.08%**. Use a different `--run-id` for subsequent executions to preserve existing artifacts.

<details>
<summary><strong>Run on your own annotated documents</strong></summary>

<br>

```bash
.venv/bin/python run_baseline.py \
  --input-dir /path/to/images \
  --ground-truth-dir /path/to/annotations \
  --params results/params/SAP_8LF_params.pkl \
  --model-cache .cache/doctr \
  --run-id custom-experiment
```

Each image must have a corresponding annotation file with the same base name. Each annotation row contains `text x y width height` in absolute pixel coordinates. Without ground truth, the runner can produce detections but does not report evaluation metrics. See [the baseline protocol](docs/baseline.md) for input conventions.

</details>

## Reproducible by design

Experiments are stored in `results/baseline/<run-id>/`. Existing run IDs are rejected rather than overwritten. Each run produces an auditable record of its inputs, configuration, model provenance, predictions, and metrics when ground truth is available.

```text
results/baseline/<run-id>/
├── run.json                  # Configuration, hashes, metrics, and status
├── inference.log             # Execution log and errors
├── model_info.json            # Model architecture and device information
├── input/                    # Copies of the experiment inputs
├── params/
│   └── cage.pkl              # CAGE checkpoint used in the run
└── output/
    ├── txt/devanagari/       # Word-level bounding boxes
    ├── predictions/devanagari/ # Visualized detections
    └── coco_output.json      # COCO-format bounding boxes
```

> The output folder name `devanagari` is inherited from the reference configuration and does not identify the language of arbitrary input documents.

EurekaLab records public benchmark provenance without committing private input documents or generated model files. This foundation is intended to support future controlled comparisons and automated experiments.

## Repository layout

```text
eurekalab/
├── docs/                   # Research protocol and reproducibility documentation
│   ├── baseline.md
│   ├── reproduce.md
│   └── benchmarks/         # Public manifests and verification reports
├── examples/spanish/       # Unannotated Spanish smoke-test documents
├── metrics/                # Reference evaluation implementation
├── requirements/           # Reference-platform dependency locks
├── scripts/                # Public benchmark preparation
├── spear/                  # Pinned upstream SPEAR submodule
├── src/                    # Baseline orchestration and detection pipeline
├── tests/                  # Automated test suite
├── utilities/              # Research and data-processing notebooks
├── run_baseline.py          # EurekaLab reproducible execution entry point
├── main.py                 # Original detection pipeline entry point
├── fast_inference.py       # Original fast-inference entry point
└── LICENSE
```

## Roadmap

| Milestone | Research objective | Status |
|:--|:--|:--|
| **MVP 0 · Experimental foundation** | Reproducible baseline, metrics, provenance, and a pinned reference environment | Implemented |
| **MVP 1 · Research engine** | Integrate an LLM and structured, falsifiable hypothesis generation | Planned |
| **MVP 2 · Experiment orchestration** | Controlled parameter sweeps, experiment scheduling, and baseline comparisons | Planned |
| **MVP 3 · Scientific reasoning** | Evidence-grounded interpretation, error analysis, and hypothesis refinement | Planned |
| **MVP 4 · Research workflow** | Human-supervised end-to-end research and reproducible scientific reports | Planned |

Future stages will require broader held-out evaluation, clear baselines, documented controls, and explicit checks against unsupported conclusions. The roadmap describes research goals, not release commitments.

## Documentation

| Resource | Description |
|:--|:--|
| [Baseline protocol](docs/baseline.md) | Implementation, execution records, metrics, parameters, and scientific limitations |
| [Reproduction guide](docs/reproduce.md) | Reference environment, benchmark downloads, tests, and reproduction commands |
| [Benchmark manifest](docs/benchmarks/devanagari-three.json) | Public benchmark data and provenance |
| [Clean-install verification](docs/benchmarks/clean-install-macos-arm64.json) | Independent environment verification and observed results |

## Research foundations

EurekaLab builds on the original research and software of the following projects. Their scientific contributions belong to their respective authors.

| Resource | Role |
|:--|:--|
| [TEXTRON — WACV 2024](https://arxiv.org/abs/2402.09811) | Weakly supervised multilingual text detection through data programming |
| [TEXTRON source code](https://github.com/IITB-LEAP-OCR/TEXTRON) | Original detection pipeline and labeling functions |
| [TEXTRON Indic datasets](https://huggingface.co/datasets/badrivishalk/TEXTRON_INDIC_DATASETS) | Public benchmark images and annotations |
| [CAGE](https://arxiv.org/abs/1911.09860) · [SPEAR](https://github.com/decile-team/spear) | Weak-supervision framework and label aggregation |
| [docTR](https://github.com/mindee/doctr) · [Tesseract](https://github.com/tesseract-ocr/tesseract) | Pretrained document-analysis and OCR components |
| [DocBank](https://github.com/doc-analysis/DocBank) · [scikit-image](https://scikit-image.org/) | Reference research data and image-processing tooling |

The original TEXTRON work was developed by researchers associated with IIT Bombay. We acknowledge the paper's authors, the dataset annotators, and the upstream funding and research contributions described in the original publication.

## Citation

If your research uses the TEXTRON method, its code, or its associated datasets, please cite the original paper:

```bibtex
@inproceedings{Kudale2024TEXTRON,
  author    = {Dhruv Kudale and Badri Vishal Kasuba and
               Venkatapathy Subramanian and Parag Chaudhuri and
               Ganesh Ramakrishnan},
  title     = {TEXTRON: Weakly Supervised Multilingual Text Detection
               Through Data Programming},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on
               Applications of Computer Vision (WACV)},
  year      = {2024},
  month     = {January},
  pages     = {2871--2880},
  url       = {https://arxiv.org/abs/2402.09811}
}
```

When referencing EurekaLab-specific experiments, link to this repository, identify the commit used, and include the corresponding benchmark manifest and run ID where available. EurekaLab does not yet have an independently published research paper.

## Contributing

Contributions are welcome, especially in reproducible experimentation, benchmark coverage, evaluation methodology, and research tooling.

When reporting an issue or proposing an experiment, include the commit, environment, commands, configuration, observed behavior, and relevant logs. Avoid attaching private documents or credentials.

[Open an issue](https://github.com/HEYLER1/eurekalab/issues/new) · [View pull requests](https://github.com/HEYLER1/eurekalab/pulls)

## License

The repository is distributed under the [GNU General Public License v3.0](LICENSE). The original TEXTRON attribution and license are retained; the prior repository license file is preserved in [LICENSE.repository-initial](LICENSE.repository-initial). Upstream datasets, model weights, and dependencies remain subject to their respective terms.

---

<div align="center">

**EurekaLab**

*Scientific discovery begins with evidence.*

[Source code](https://github.com/HEYLER1/eurekalab) · [Research documentation](docs/) · [Issues](https://github.com/HEYLER1/eurekalab/issues)

</div>
