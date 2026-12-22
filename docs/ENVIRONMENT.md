# Environment and Preflight Record

**Date:** 2026-12-22  
**Operating System / Platform:** Windows-11-10.0.26300-SP0 (64-bit, AMD64)  
**Python Version:** Python 3.13.16 (`py -3.13`, CPython 3.13.16, MSC v.1944 64-bit)  
**Virtual Environment:** `.venv` created via `py -3.13 -m venv .venv`  
**pip Version:** 26.3.1

## Pinned Direct Dependencies (`requirements.txt`)

| Package | Version |
|---|---|
| `numpy` | `2.5.5` |
| `opencv-python-headless` | `5.1.0.95` |
| `zxing-cpp` | `3.0.0` |
| `Pillow` | `13.0.0` |
| `pandas` | `3.1.2` |
| `streamlit` | `1.69.0` |
| `pytest` | `9.2.0` |

Note: Only `opencv-python-headless` is installed (not `opencv-python`). `python -m pip check` reported `No broken requirements found.`

## Verified `zxing-cpp` 3.0.0 API Signatures

Verified directly against the installed `zxingcpp` module:

- Writer: `zxingcpp.create_barcode(content, zxingcpp.BarcodeFormat.Code128)` -> `zxingcpp.Barcode`
- Image rendering: `barcode.to_image(scale=4, add_hrt=False, add_quiet_zones=True)` -> `zxingcpp.Image` (convertible to 2-D `uint8` NumPy array with values in `{0, 255}`)
- Reader: `zxingcpp.read_barcodes(image, formats=zxingcpp.BarcodeFormat.Code128, try_rotate=True, try_downscale=True, try_invert=True, text_mode=zxingcpp.TextMode.HRI, binarizer=zxingcpp.Binarizer.LocalAverage, is_pure=False, ean_add_on_symbol=zxingcpp.EanAddOnSymbol.Ignore, return_errors=False)` -> `list[zxingcpp.Barcode]`

## Phase 0 Preflight Smoke Test

- Imported `numpy`, `cv2`, `zxingcpp`, `PIL`, `pandas`, `streamlit`, and `pytest` cleanly.
- Generated Code 128 barcode for `LC-PREFLIGHT-0001` at `scale=4` with quiet zones and 32 px white margin; rendered image shape was `(200, 924)` (`uint8`, min `0`, max `255`) before padding.
- Decoded padded grayscale `uint8` array via `zxingcpp.read_barcodes(..., formats=zxingcpp.BarcodeFormat.Code128)`: returned `1` result with exact text `'LC-PREFLIGHT-0001'`, format `Code 128`, `valid=True`.
- Verified format restriction on a generated QRCode (`LC-QR-TEST`): returned `0` results under `formats=zxingcpp.BarcodeFormat.Code128` and `1` result when unfiltered.
