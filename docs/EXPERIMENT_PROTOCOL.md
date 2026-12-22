# LabelCheck V1 Experiment Protocol

**Protocol Version:** `v1`  
**Freeze Date:** 2026-12-22  
**Base Random Seed:** `20261222`

## Frozen Integrity Checksums

| Artifact | SHA-256 |
|---|---|
| `config/benchmark.json` | `408f0805d46ffa7e4aec56f67cd946c9a33968ed7e9ee81932c06dc7f4ffabe3` |
| `data/pilot/manifest.csv` (36 samples) | `fa50f0e618ea08cee55a161249c0b28bb863a192f87bf52726a3d7699f91efb5` |
| `config/protocol_lock.json` | `44b80cd544e6bf25b7846c91300dbbd4c2c8fd410008c9d1b68ed8b731e11f95` |
| `data/test/manifest.csv` (180 samples) | `1b6e5cd7e68308c504a6128333b5eb27ca1860a0616fd033a029d729d7e11c54` |

## Dataset Design

- **Symbology:** Code 128 only, one barcode per image, generated via `zxingcpp.create_barcode(..., BarcodeFormat.Code128)` at `scale=4`, `add_hrt=False`, `add_quiet_zones=True`, padded with a `32` px solid white margin (`uint8` grayscale PNG).
- **Pilot Split (separate from formal evaluation):** 4 unique IDs (`LC-PILOT-0001` through `LC-PILOT-0004`) × 9 conditions = **36 images**.
- **Formal Test Split:** 20 unique IDs (`LC-TEST-0001` through `LC-TEST-0020`) × 9 conditions = **180 images**.
- **Ground Truth Rule:** Exact string equality against `expected_payload` (no case folding, trimming, or partial matches).
- **Per-Sample Seed Derivation:** `int.from_bytes(SHA-256(f"{seed}|{split}|{payload}|{condition}|{severity}")[:8], "big")`.

## Frozen Degradation Parameters

Each degraded image receives exactly one transformation applied to the clean padded barcode:

| Condition | Severity | Frozen Parameters | Parameter Changes from Initial Defaults |
|---|---|---|---|
| `clean` | `none` | Unchanged padded grayscale barcode | Unchanged |
| `blur` | `mild` | Gaussian blur `sigma=1.0` (`BORDER_REPLICATE`) | Unchanged |
| `blur` | `severe` | Gaussian blur `sigma=3.0` (`BORDER_REPLICATE`) | Unchanged |
| `low_contrast` | `mild` | Linear scaling around midpoint `127.5`, `factor=0.60` | Unchanged |
| `low_contrast` | `severe` | Linear scaling around midpoint `127.5`, `factor=0.20` | Unchanged |
| `occlusion` | `mild` | Vertical white stripe covering `5%` of dark-pixel barcode width in central band | Unchanged |
| `occlusion` | `severe` | Vertical white stripe covering `15%` of dark-pixel barcode width in central band | Unchanged |
| `rotation` | `mild` | `±10.0°` (deterministic sign), expanded white-padded canvas, `INTER_LINEAR` | Unchanged |
| `rotation` | `severe` | `±25.0°` (deterministic sign), expanded white-padded canvas, `INTER_LINEAR` | Unchanged |

## Fixed Comparison Methods

- **Baseline:** Single call to `zxingcpp.read_barcodes(gray, formats=Code128, try_rotate=True, try_downscale=True, try_invert=True, is_pure=False, return_errors=False)`.
- **Enhanced Pipeline:** Identical baseline call; retry **only** if baseline status is `unreadable` (0 returned Code 128 results). Fixed enhancement sequence:
  1. CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`).
  2. Unsharp mask: Gaussian blur (`sigma=1.0`, `BORDER_REPLICATE`), combined as `1.5 * CLAHE - 0.5 * blurred`, rounded with `rint` and clipped to `uint8`.
  3. Second single decode with identical ZXing-C++ reader settings.

## Pilot Inspection Notes (Pre-Freeze)

All 36 pilot images were generated and inspected before freezing (`python -m labelcheck generate --split pilot`):

1. **Clean verification:** All 4 clean pilot images (`LC-PILOT-0001`..`LC-PILOT-0004`, shape `264x812`) decoded to their exact payloads (`4/4 correct`).
2. **Visual & numeric verification:** Representative pilot images across all nine conditions (`LC-PILOT-0001__*`) were visually inspected and verified quantitatively:
   - `blur`: visibly softens bar edges at two distinct levels; Laplacian variance drops from ~`11,704` (`clean`) to ~`811` (`mild`) and ~`32` (`severe`). Baseline pilot decode: `4/4` (`mild`), `0/4` (`severe`).
   - `low_contrast`: visibly compresses dynamic range into gray-on-gray; P95−P5 contrast drops from `255.0` (`clean`) to `153.0` (`mild`) and `51.0` (`severe`). Baseline pilot decode: `4/4` (`mild`) and `4/4` (`severe`), reflecting ZXing's `LocalAverage` adaptive binarizer coping well with noiseless linear contrast compression.
   - `occlusion`: visibly erases a full-height vertical white stripe across the central region at two distinct widths (`5%` and `15%`), preserving the `264x812` image dimensions. Baseline pilot decode: `0/4` (`mild`) and `0/4` (`severe`), as expected because 1-D Code 128 lacks 2-D erasure recovery when entire symbol columns are removed across all scanlines.
   - `rotation`: visibly rotates the entire barcode onto an expanded white canvas (`401x846` at `±10°`, `583x848` at `±25°`) without clipping. Baseline pilot decode: `4/4` (`mild`), `0/4` (`severe`).
3. **Parameter freeze decision:** All starting parameters from the specification were retained unchanged. In particular, `low_contrast/severe` was intentionally **not** pushed lower to induce failures, both to avoid biasing the protocol toward the CLAHE-based enhancement pipeline and to honestly observe any ceiling effects under noiseless contrast scaling.

## Post-Freeze Formal Generation Verification

After running `python -m labelcheck freeze`, `python -m labelcheck generate --split test` verified the protocol lock and generated 180 formal test images (`20` per `(condition, severity)` group), with all `20/20` clean formal images confirmed to decode to their exact payloads. No parameters were modified after freezing.
