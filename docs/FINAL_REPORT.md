# LabelCheck V1 Final Report

**Project:** LabelCheck — Industrial Barcode Readability Benchmark  
**Positioning:** Independent project using ZXing-C++ and OpenCV.  
**Protocol Version:** `v1` (Frozen 2026-12-22)  
**Benchmark Run Date (UTC):** `2026-12-22T21:44:14Z`  
**Status:** Independent portfolio proof of concept (not affiliated with Evolabel, not commissioned by ZXing-C++ maintainers, and not an industrial deployment)

---

## 0. Open-Source Research Context

Relevant technical context for this project includes **ZXing-C++ GitHub Discussion #1019** (*"Recommended pre-processing for 1D barcodes"*, 17 December 2025, https://github.com/zxing-cpp/zxing-cpp/discussions/1019), which highlights practical challenges in decoding one-dimensional barcodes under image degradation and examines whether image pre-processing helps recover unreadable inputs.

LabelCheck independently investigates related questions through controlled blur, contrast reduction, vertical occlusion, and rotation experiments—comparing baseline `zxing-cpp` 3.0.0 Code 128 decoding against a fixed CLAHE + unsharp-mask retry pipeline under a SHA-256-frozen synthetic protocol. This discussion is cited solely as relevant technical context: LabelCheck was not commissioned by the ZXing-C++ maintainers, does not reproduce their original images, does not claim to resolve the discussion, and is not an upstream contribution.

---

## 1. Observed Overall Findings

Across the frozen formal test set of **180 synthetic Code 128 images** (20 unique payloads `LC-TEST-0001`–`LC-TEST-0020` × 9 conditions, 3 timed repeats per method after warm-up):

| Metric | Baseline | Enhanced Pipeline | Difference |
|---|---:|---:|---:|
| Correct (`exact match`) | `88 / 180` (`48.89%`) | `88 / 180` (`48.89%`) | `0.00 pp` |
| Unreadable (`0` detections) | `80 / 180` (`44.44%`) | `80 / 180` (`44.44%`) | `0` |
| Incorrect (`1` mismatched detection) | `0 / 180` (`0.00%`) | `0 / 180` (`0.00%`) | `0` |
| Ambiguous (`>1` Code 128 detections) | `12 / 180` (`6.67%`) | `12 / 180` (`6.67%`) | `0` |
| Recovered (`unreadable -> correct`) | — | `0 / 80` (`0.00%`) | `0` |
| Retries triggered | `0` | `80` | `+80` |
| Overall Median Processing Time | `2.69 ms` (`2.6894 ms`) | `4.36 ms` (`4.3617 ms`) | `+1.67 ms` (`+62.2%`) |

**Headline conclusion (honest negative result):** The fixed CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`) + mild unsharp mask (`1.5 * CLAHE - 0.5 * GaussianBlur(sigma=1.0)`) fallback pipeline did **not** recover any of the 80 initially unreadable formal test samples (`0` recoveries, `0.00 pp` improvement), while adding measurable latency whenever a sample was unreadable.

---

## 2. Per-Condition Breakdown (`results/summary.csv`)

| Condition | Severity | n | Base Correct | Base Unread | Base Incorr | Base Ambig | Base Rate | Base Med (ms) | Enh Correct | Enh Unread | Enh Incorr | Enh Ambig | Enh Rate | Enh Med (ms) | Recovered |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `clean` | `none` | 20 | 20 | 0 | 0 | 0 | 100.0% | 1.91 | 20 | 0 | 0 | 0 | 100.0% | 1.86 | 0 |
| `blur` | `mild` | 20 | 20 | 0 | 0 | 0 | 100.0% | 1.87 | 20 | 0 | 0 | 0 | 100.0% | 1.82 | 0 |
| `blur` | `severe` | 20 | 0 | 20 | 0 | 0 | 0.0% | 1.64 | 0 | 20 | 0 | 0 | 0.0% | 5.48 | 0 |
| `low_contrast` | `mild` | 20 | 20 | 0 | 0 | 0 | 100.0% | 2.00 | 20 | 0 | 0 | 0 | 100.0% | 1.88 | 0 |
| `low_contrast` | `severe` | 20 | 20 | 0 | 0 | 0 | 100.0% | 1.87 | 20 | 0 | 0 | 0 | 100.0% | 1.85 | 0 |
| `occlusion` | `mild` | 20 | 0 | 20 | 0 | 0 | 0.0% | 2.10 | 0 | 20 | 0 | 0 | 0.0% | 6.35 | 0 |
| `occlusion` | `severe` | 20 | 0 | 20 | 0 | 0 | 0.0% | 2.21 | 0 | 20 | 0 | 0 | 0.0% | 6.27 | 0 |
| `rotation` | `mild` | 20 | 8 | 0 | 0 | 12 | 40.0% | 3.04 | 8 | 0 | 0 | 12 | 40.0% | 3.18 | 0 |
| `rotation` | `severe` | 20 | 0 | 20 | 0 | 0 | 0.0% | 4.99 | 0 | 20 | 0 | 0 | 0.0% | 12.95 | 0 |
| **`all`** | **`all`** | **180** | **88** | **80** | **0** | **12** | **48.89%** | **2.6894** | **88** | **80** | **0** | **12** | **48.89%** | **4.3617** | **0** |

---

## 3. Analysis of Failure Modes, Why Enhancement Did Not Help, and Timing Trade-off

1. **Ceiling effect on `low_contrast` (`40/40` baseline correct):** Even at `factor=0.20` (where P95 − P5 contrast dropped from `255.0` to `51.0` gray levels), `zxing-cpp`'s `LocalAverage` adaptive binarizer decoded all 20 mild and all 20 severe contrast-compressed images cleanly on the first attempt. Because enhancement only retries `unreadable` images, CLAHE never needed to run on `low_contrast` samples.
2. **Severe blur (`blur/severe`, `sigma=3.0`, `0/20` correct):** At `scale=4` (4 px narrowest module width), Gaussian smoothing with `sigma=3.0` attenuates narrow single-module bar transitions (Laplacian variance drops from ~`11,700` to ~`32`). Mild unsharp masking (`sigma=1.0`, weight `1.5/-0.5`) after CLAHE did not restore bar-width fidelity enough for ZXing-C++ to decode (`0/20` recovered), while raising median latency from `1.64 ms` to `5.48 ms` (3.35×).
3. **Vertical occlusion (`occlusion/mild` 5% and `occlusion/severe` 15%, `0/40` correct):** Erasing a full-height vertical stripe removes entire Code 128 characters across every horizontal scanline. Because 1-D Code 128 has no 2-D erasure correction, pixel enhancement cannot reconstruct missing bars (`0/40` recovered; median latency increased from `2.10 ms` to `6.35 ms` on mild and `2.21 ms` to `6.27 ms` on severe).
4. **Mild rotation (`rotation/mild`, `±10°`, `8/20` correct, `12/20` ambiguous):** Direct inspection of `zxingcpp.read_barcodes` outputs on failed mild-rotation images revealed a noteworthy real-world hazard: horizontal scanlines crossing a tilted 1-D barcode occasionally satisfied Code 128's modulo-103 checksum with a corrupted payload alongside the true barcode, causing `read_barcodes` to return **2 detections** on a single-barcode image:
   - `LC-TEST-0001__rotation_mild` (`+10.0°`): returned `['LC-TEST-0001', '%C-TEST%0001']` → classified as `ambiguous`.
   - `LC-TEST-0002__rotation_mild` (`-10.0°`): returned `['LC-TEST-0002', '%C-TEST%0002']` → classified as `ambiguous`.
   - `LC-TEST-0008__rotation_mild` (`-10.0°`): returned `['LC-TEST-0008', '%C-TESTU0048']` → classified as `ambiguous`.
   Because the baseline status was `ambiguous` (not `unreadable`), the enhanced pipeline correctly did **not** trigger a retry and did **not** silently pick the first detection.
5. **Severe rotation (`rotation/severe`, `±25°`, `0/20` correct):** Horizontal/vertical scanlines in ZXing-C++ failed to traverse the full barcode at `±25°` (`20/20` unreadable). Intensity-domain CLAHE + unsharp masking cannot correct geometric rotation (`0/20` recovered), while increasing median time on larger rotated canvases from `4.99 ms` to `12.95 ms` (2.60×).
6. **Timing trade-off:** On the 100 images where baseline returned `correct` (88) or `ambiguous` (12), the enhanced pipeline incurred essentially zero overhead (`retried=False`). On the 80 `unreadable` images, triggering CLAHE + unsharp masking + a second decode increased median execution time by ~2.6×–3.4× with zero recovery gain under this frozen protocol.

---

## 4. Limitations

- **Same-library writer and decoder:** Clean barcodes were generated and decoded with `zxing-cpp` 3.0.0; results may differ with independent encoders, physical thermal-transfer print heads, or camera optics.
- **Controlled synthetic degradations:** Each test sample applies a single noiseless image transform rather than real-world compound artifacts (sensor noise, uneven glare, curved packaging, print-head streaks, motion blur).
- **Single format and single barcode scope:** V1 is strictly restricted to one Code 128 barcode per PNG/JPEG image; no GS1/SSCC validation, multi-symbology support, or ISO/IEC 15416 print-quality grading.
- **No industrial throughput or hardware claims:** Timing measurements reflect local offline CPU execution on one Windows machine and must not be extrapolated to conveyor or applicator line speeds.
- **UI verification limitation:** Interactive browser screenshots could not be captured because the automated browser session timed out and was canceled; UI correctness was verified programmatically via `streamlit.testing.v1.AppTest`, unit tests, and a live HTTP health check (`200 OK`).

---

## 5. Reproducibility Metadata

- **Platform:** `Windows-11-10.0.26300-SP0` (64-bit)
- **Python:** `3.13.16`
- **Pinned Direct Dependencies:** `numpy==2.5.5`, `opencv-python-headless==5.1.0.95`, `zxing-cpp==3.0.0`, `Pillow==13.0.0`, `pandas==3.1.2`, `streamlit==1.69.0`, `pytest==9.2.0`
- **Base Seed:** `20261222`
- **Repeats per method per image:** `3` (median reported in ms, excluding I/O and indicator computation)
- **Checksums (SHA-256):**
  - `config/benchmark.json`: `408f0805d46ffa7e4aec56f67cd946c9a33968ed7e9ee81932c06dc7f4ffabe3`
  - `config/protocol_lock.json`: `44b80cd544e6bf25b7846c91300dbbd4c2c8fd410008c9d1b68ed8b731e11f95`
  - `data/pilot/manifest.csv`: `fa50f0e618ea08cee55a161249c0b28bb863a192f87bf52726a3d7699f91efb5`
  - `data/test/manifest.csv`: `1b6e5cd7e68308c504a6128333b5eb27ca1860a0616fd033a029d729d7e11c54`
  - `results/results.csv`: `cde663563b86dcd1cea998dfbb5f1c1db788c98ee6656327cdabbda2d3ca9547`
  - `results/summary.csv`: `d093431609efdafaa9f9fa75137d11db932b862fbe188e778062a32a7e47f027`

---

## 6. Verification Commands and Observed Results

1. **Clean virtual environment install & dependency check (`py -3.13 -m venv` + `pip install -r requirements.txt` + `pip check`):**
   - Result: Exited `0`; `No broken requirements found.`
2. **Automated test suite (`python -m pytest -q` in both repo `.venv` and clean temp venv):**
   - Result: `27 passed` (`0 failed`), covering imaging validation, metrics, degradations, Code 128 exact/format/ambiguous/error/retry rules, deterministic dataset generation, protocol lock enforcement, benchmark aggregation/integrity/preservation, inspector stale-state clearing, and Streamlit `AppTest` rendering + summary metric reconciliation.
3. **Dataset byte-reproducibility & benchmark integrity check (in clean temp venv):**
   - Result: Freshly regenerated `pilot` (36 images) and `test` (180 images) manifests matched the frozen SHA-256 hashes identically; `load_validated_results(...)` verified `180` rows and `10` summary rows (`CLEAN_ENV_AND_REPRO_OK 180 10`).
4. **Streamlit live launch smoke check (`python -m streamlit run app.py --server.headless true --server.port 8501`):**
   - Result: `GET /_stcore/health` returned `200 ok`; `GET /` returned `200` (`2943` bytes). Interactive browser screenshot capture was not completed (canceled after hang).

---

## 7. Completed V1 Checklist

- [x] Phase 0: Python 3.13.16 environment, exact pinned `requirements.txt`, verified `zxing-cpp` 3.0.0 Code 128 writer/reader round trip, `.gitignore`, `docs/ENVIRONMENT.md`.
- [x] Phase 1: Validated config, image loader/indicators/degradations/enhancement, Code 128 decoder and retry pipeline, 15 core unit tests passing.
- [x] Phase 2: Deterministic dataset generator, manifest/hash validation, 36-image pilot inspection, frozen `config/protocol_lock.json`, `docs/EXPERIMENT_PROTOCOL.md`, 180-image formal test split (20/20 clean verified).
- [x] Phase 3: Timed formal benchmark runner, grouped summary, atomic publication, shared integrity validator, real reconciled `results/` outputs.
- [x] Phase 4: Two-tab Streamlit dashboard (`app.py`) with stale-state clearing, validation, and CSV downloads; programmatic `AppTest` + HTTP health verification (browser screenshots explicitly noted as not captured).
- [x] Phase 5: `README.md`, `docs/FINAL_REPORT.md`, clean-venv install/test/reproducibility verification, clean local Git history with no bulk generated data or secrets committed.
