# EurekaLab Clean Installation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. The user approved the four-step guide; execute in this session.

**Goal:** Reconstruct the baseline in a fresh clone and Python environment, run the tests, and repeat the same annotated benchmark.

**Architecture:** Keep the detector and experimental settings fixed. Pin the Python dependency graph, export native Tesseract package specifications, and add a small verified asset downloader that follows the published benchmark manifest. Test in an independent directory with new packages and assets.

**Tech Stack:** CPython 3.11.15, uv, Python requirements lock, micromamba explicit native package specification, unittest, SHA-256.

**Spec:** User-approved four steps in this chat (dependencies; verified data and weights; clean installation and tests; repeated benchmark), extending `docs/superpowers/specs/2026-12-01-eurekalab-mvp0-design.md`.

## Global Constraints

- Preserve the existing `.venv`, local documents, datasets, results, and SPEAR checkout.
- Verify on macOS ARM64 and CPU; do not claim validation on other platforms.
- Use public package distributions and the existing immutable data/model hashes.
- Never overwrite an existing asset with different bytes or alter experimental thresholds.
- Keep personal data and generated runs out of GitHub; publication remains authorized for HEYLER1/eurekalab.

## Review Focus

- An existing mismatched asset must remain untouched.
- A corrupted or interrupted download must not appear as a complete asset.
- Manifest output paths must remain inside the selected project directory.
- A repeated preparation must verify existing assets without requiring a new download.
- The clean environment must not import libraries or use native binaries from the original `.venv`.

### Task 1: Compatible, fixed environments

**Files:** `requirements.txt`, `requirements/constraints-reference.txt`, `requirements/macos-arm64-py311.txt`, `requirements/native-macos-arm64.explicit.txt`.

**Interfaces:** Fixed direct requirements plus a resolved Python lock with hashes, and an explicit native package specification.

- [ ] Record the incompatible RapidFuzz/docTR requirements from installed package metadata.
- [ ] Pin direct runtime dependencies to the observed versions and resolve the complete graph with hashes.
- [ ] Export the existing native environment as public distribution URLs with integrity hashes.
- [ ] Create a new Python environment in the GitHub clone and install the lock without using original installed packages.

### Task 2: Verified benchmark preparation

**Files:** `scripts/prepare_benchmark.py`, `tests/test_asset_downloads.py`, extend `docs/benchmarks/devanagari-three.json` with the two observed model SHA-256 hashes.

**Interfaces:** `prepare_asset(project_dir, asset) -> str`, where asset contains relative `path`, HTTPS `source`, `sha256`; CLI `python scripts/prepare_benchmark.py` restores only public benchmark inputs and weights.

- [ ] Write real temporary-file tests for integrity failure, existing mismatched file, successful/idempotent preparation, and escaping paths. Observe RED.
- [ ] Implement verified streaming downloads using uniquely owned temporary files and exclusive publication; observe GREEN.
- [ ] Prepare all nine public assets in the clean clone without reading the original data/model cache.

### Task 3: Independent execution and guide

**Files:** `docs/reproduce.md`, README entry, public verification report; ignored evidence in the temporary clone.

**Interfaces:** documented clone, Python/native setup, asset preparation, tests and baseline commands.

- [ ] Install the pinned Tesseract distributions into the clean `.venv/native` and record its version.
- [ ] Run the complete project test suite from the clean interpreter.
- [ ] Run the same three annotated pages and compare TP/FP/FN, F1, and prediction hashes with the saved reference.
- [ ] Request one independent code review for the downloader and installation instructions; verify required fixes with regressions.
- [ ] Document observed results and platform limits, then publish only reviewed source and public reports.
