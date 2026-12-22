# LabelCheck — Industrial Barcode Readability Benchmark

**Independent project using ZXing-C++ and OpenCV.**

LabelCheck V1 is a controlled, reproducible offline Python proof of concept that measures how simulated blur, contrast reduction, vertical occlusion, and rotation affect Code 128 barcode decoding reliability and evaluates whether a fixed CLAHE + unsharp-mask retry pipeline recovers initially unreadable samples.

> **Scope & Independence Notice:** This is an independent portfolio project inspired by industrial print-and-apply labelling workflows. It is **not** a commissioned project, an Evolabel product, an upstream ZXing-C++ contribution, a hardware-verified verifier, or an ISO/IEC 15416 barcode quality grading tool.

## Open-Source Research Context

This project relates to practical questions raised in the open-source barcode decoding community, notably **ZXing-C++ GitHub Discussion #1019** (*"Recommended pre-processing for 1D barcodes"*, 17 December 2025, https://github.com/zxing-cpp/zxing-cpp/discussions/1019), which discusses real-world challenges in decoding one-dimensional barcodes under image degradation and the potential value of image pre-processing.

Identified as relevant technical context for this project, LabelCheck independently investigates related questions through controlled blur, contrast reduction, vertical occlusion, and rotation experiments—comparing baseline `zxing-cpp` decoding against a fixed CLAHE + unsharp-mask retry pipeline under a frozen synthetic protocol. LabelCheck was **not** commissioned by the ZXing-C++ maintainers, does **not** reproduce the images from Discussion #1019, and does **not** claim to resolve that discussion or constitute an upstream contribution.

## Architecture

A single shared Python package (`labelcheck/`) serves the deterministic dataset generator, the command-line benchmark runner, and the local Streamlit interface:

- `labelcheck/config.py` — immutable configuration loading, bounds validation, and exact SHA-256 hashing (`config/benchmark.json`).
- `labelcheck/imaging.py` — PNG/JPEG validation (10 MB / 12 MP limits, magic-byte inspection, alpha-to-white compositing), diagnostic image indicators (Laplacian variance sharpness, P95 − P5 contrast), four controlled degradations, and the fixed CLAHE + unsharp-mask enhancement pipeline.
- `labelcheck/decoding.py` — `zxing-cpp` 3.0.0 Code 128-restricted decoder adapter, exact-match status rules (`correct`, `incorrect`, `decoded_unverified`, `unreadable`, `ambiguous`), and retry logic (triggers only on `unreadable`).
- `labelcheck/dataset.py` — deterministic pilot (`36` images) and formal test (`180` images) dataset generation, SHA-256 manifest validation, and protocol freeze lock (`config/protocol_lock.json`).
- `labelcheck/benchmark.py` — warm-up, three-repeat `time.perf_counter_ns()` median timing, grouped aggregation (`results/summary.csv`), atomic output publication (`results/results.csv`, `results/run_metadata.json`), and checksum reconciliation for the dashboard.
- `app.py` — two-tab Streamlit dashboard (**Image Inspector** and **Benchmark Results**) reading directly from `labelcheck/` and saved `results/` files without duplicating logic or fabricating data.

## Setup and Run Commands (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Reproduce the full experimental workflow from the repository root:

```powershell
# 1. Generate and inspect the independent 36-image pilot split
.\.venv\Scripts\python.exe -m labelcheck generate --split pilot

# 2. Freeze the validated protocol (writes/verifies config/protocol_lock.json)
.\.venv\Scripts\python.exe -m labelcheck freeze

# 3. Generate the frozen 180-image formal test split
.\.venv\Scripts\python.exe -m labelcheck generate --split test

# 4. Run the controlled benchmark (writes results/results.csv, summary.csv, run_metadata.json)
.\.venv\Scripts\python.exe -m labelcheck benchmark

# 5. Run the automated test suite
.\.venv\Scripts\python.exe -m pytest -q

# 6. Launch the local Streamlit interface
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Experimental Design

- **Pilot split:** 4 synthetic IDs (`LC-PILOT-0001`–`LC-PILOT-0004`) × 9 conditions = **36 images**, validated before freezing (`config/protocol_lock.json`).
- **Formal test split:** 20 disjoint synthetic IDs (`LC-TEST-0001`–`LC-TEST-0020`) × 9 conditions = **180 images** (20 per `(condition, severity)` group), base seed `20261222`.
- **Single-degradation design:** Each degraded image applies exactly one transform to the clean padded Code 128 barcode (`scale=4`, `32 px` white margin): Gaussian blur (`sigma=1.0` / `3.0`), linear contrast scaling around `127.5` (`factor=0.60` / `0.20`), central vertical white occlusion (`5%` / `15%` width), or rotation (`±10°` / `±25°` with expanded white border).
- **Compared methods:**
  - **Baseline:** Single `zxing-cpp` 3.0.0 decode restricted to `BarcodeFormat.Code128`.
  - **Enhanced:** Identical baseline decode; retries once **only** when baseline returns `0` Code 128 results (`unreadable`), applying CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`) followed by mild unsharp masking (`1.5 * CLAHE - 0.5 * GaussianBlur(sigma=1.0)`).

## Observed Formal Benchmark Results (`results/summary.csv`)

| Condition | Severity | n | Baseline Correct | Enhanced Correct | Baseline Rate | Enhanced Rate | Recovered | Baseline Median (ms) | Enhanced Median (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `clean` | `none` | 20 | 20 | 20 | 100.0% | 100.0% | 0 | 1.91 | 1.86 |
| `blur` | `mild` | 20 | 20 | 20 | 100.0% | 100.0% | 0 | 1.87 | 1.82 |
| `blur` | `severe` | 20 | 0 | 0 | 0.0% | 0.0% | 0 | 1.64 | 5.48 |
| `low_contrast` | `mild` | 20 | 20 | 20 | 100.0% | 100.0% | 0 | 2.00 | 1.88 |
| `low_contrast` | `severe` | 20 | 20 | 20 | 100.0% | 100.0% | 0 | 1.87 | 1.85 |
| `occlusion` | `mild` | 20 | 0 | 0 | 0.0% | 0.0% | 0 | 2.10 | 6.35 |
| `occlusion` | `severe` | 20 | 0 | 0 | 0.0% | 0.0% | 0 | 2.21 | 6.27 |
| `rotation` | `mild` | 20 | 8 | 8 | 40.0% | 40.0% | 0 | 3.04 | 3.18 |
| `rotation` | `severe` | 20 | 0 | 0 | 0.0% | 0.0% | 0 | 4.99 | 12.95 |
| **`all`** | **`all`** | **180** | **88** | **88** | **48.89%** | **48.89%** | **0** | **2.6894** | **4.3617** |

**Key observed finding (honest negative result for enhancement):** Under the frozen V1 protocol, the fixed CLAHE + unsharp retry recovered **0 of 80** initially unreadable samples (`0.00 pp` change in overall correct rate: `88/180` = `48.89%` for both baseline and enhanced) while increasing overall median per-image processing time from `2.6894 ms` to `4.3617 ms` (+1.6723 ms overall; ~2.6×–3.4× slower on unreadable samples that triggered the retry). Additionally, `rotation/mild` (`±10°`) produced `12/20` `ambiguous` results where ZXing-C++ returned both the true payload and a spurious checksum-passing read from skewed scanlines, illustrating why multi-detection ambiguity handling is necessary. Full analysis is recorded in [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md).

## Synthetic Labels vs. Automated Readability Verification

- In the **Benchmark Results** tab, condition/severity labels (`blur`, `low_contrast`, `occlusion`, `rotation`) are **ground truth recorded by the synthetic dataset generator**, not defect causes classified automatically from arbitrary images.
- In the **Image Inspector** tab, `sharpness` (Laplacian variance) and `contrast` (P95 − P5) are raw, scale- and content-sensitive diagnostic indicators only. LabelCheck V1 performs automated **Code 128 readability and exact-payload verification** (when expected text is supplied), not defect classification or calibrated quality grading.

## Limitations & UI Verification Note

- **Synthetic same-library data:** Both barcode generation and decoding use `zxing-cpp` 3.0.0 on noiseless synthetic grayscale images rather than physically printed labels and camera captures.
- **Single symbology:** Restricted strictly to one Code 128 barcode per image; no GS1/SSCC compliance, ISO/IEC 15416 grading, PLC/hardware integration, or industrial throughput claims.
- **UI screenshots:** Interactive browser screenshot capture was not completed because the automated browser verification session timed out and was canceled; both Streamlit tabs, metric reconciliation against `summary.csv`, filter widgets, inspector validation/state rules, and live HTTP startup (`200 OK` on `/_stcore/health` and `/`) were verified programmatically via `streamlit.testing.v1.AppTest` and unit tests (`27 passed`).
