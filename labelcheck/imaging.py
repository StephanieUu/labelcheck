"""Image loading, validation, diagnostic metrics, degradations, and enhancement."""

from __future__ import annotations

import io
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import zxingcpp
from PIL import Image, UnidentifiedImageError

from labelcheck.config import EnhancementSettings

MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_PIXELS: int = 12_000_000  # 12 megapixels
ALLOWED_IMAGE_FORMATS: frozenset[str] = frozenset({"PNG", "JPEG"})


class ImageValidationError(ValueError):
    """Raised when an input image is invalid, unsupported, or violates limits."""


@dataclass(frozen=True)
class ImageIndicators:
    """Diagnostic image-level indicators (not calibrated quality scores)."""

    sharpness: float
    contrast: float


def _validate_gray_uint8(gray: np.ndarray, name: str = "gray") -> None:
    if not isinstance(gray, np.ndarray):
        raise ImageValidationError(f"Expected NumPy array for '{name}', got {type(gray).__name__}.")
    if gray.ndim != 2:
        raise ImageValidationError(
            f"Expected 2-D grayscale image for '{name}', got shape {gray.shape}."
        )
    if gray.dtype != np.uint8:
        raise ImageValidationError(
            f"Expected uint8 image for '{name}', got dtype {gray.dtype}."
        )
    if gray.shape[0] == 0 or gray.shape[1] == 0:
        raise ImageValidationError(f"Image '{name}' must be non-empty.")


def load_image(
    source: Path | bytes,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> np.ndarray:
    """Load and validate a PNG or JPEG image as a 2-D uint8 grayscale array.

    Transparent images are composited onto a solid white background before
    grayscale conversion.
    """
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if not path.is_file():
            raise ImageValidationError(f"Image file does not exist: {path}")
        size = path.stat().st_size
        if size == 0:
            raise ImageValidationError("Image file is empty (0 bytes).")
        if size > max_bytes:
            limit_mb = max_bytes / (1024 * 1024)
            raise ImageValidationError(
                f"Image file exceeds the {limit_mb:.1f} MB size limit ({size} bytes)."
            )
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(source)
        size = len(raw_bytes)
        if size == 0:
            raise ImageValidationError("Uploaded image is empty (0 bytes).")
        if size > max_bytes:
            limit_mb = max_bytes / (1024 * 1024)
            raise ImageValidationError(
                f"Uploaded image exceeds the {limit_mb:.1f} MB size limit ({size} bytes)."
            )
    else:
        raise ImageValidationError(
            f"Unsupported image source type: {type(source).__name__}. Expected Path or bytes."
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                fmt = (img.format or "").upper()
                if fmt not in ALLOWED_IMAGE_FORMATS:
                    raise ImageValidationError(
                        f"Unsupported image format '{fmt or 'unknown'}'. "
                        "Only PNG and JPEG images are accepted."
                    )
                width, height = img.size
                if width <= 0 or height <= 0:
                    raise ImageValidationError(
                        f"Invalid image dimensions: {width}x{height}."
                    )
                total_pixels = width * height
                if total_pixels > max_pixels:
                    raise ImageValidationError(
                        f"Image dimensions ({width}x{height} = {total_pixels:,} pixels) "
                        f"exceed the {max_pixels:,}-pixel limit."
                    )

                # Trigger actual pixel decoding inside error guards
                img.load()

                has_alpha = img.mode in ("RGBA", "LA", "PA") or (
                    img.mode == "P" and "transparency" in img.info
                ) or (img.mode in ("RGB", "L") and "transparency" in img.info)

                if has_alpha:
                    rgba = img.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    composited = Image.alpha_composite(background, rgba)
                    gray_img = composited.convert("L")
                else:
                    gray_img = img.convert("L")

                arr = np.ascontiguousarray(np.asarray(gray_img, dtype=np.uint8))
    except ImageValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError(
            f"Image rejected due to pixel limit / decompression bomb protection: {exc}"
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(f"Could not decode image as a valid PNG/JPEG: {exc}") from exc

    _validate_gray_uint8(arr, "loaded_image")
    return arr


def image_indicators(gray: np.ndarray) -> ImageIndicators:
    """Compute diagnostic sharpness (Laplacian variance) and contrast (P95 - P5)."""
    _validate_gray_uint8(gray)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(lap.var())
    p95, p5 = np.percentile(gray, [95, 5])
    contrast = float(p95 - p5)
    return ImageIndicators(sharpness=sharpness, contrast=contrast)


def generate_code128_image(payload: str, scale: int = 4, margin_px: int = 32) -> np.ndarray:
    """Generate a clean grayscale uint8 Code 128 barcode with quiet zones and white margin."""
    if not payload:
        raise ValueError("Barcode payload must be non-empty.")
    if scale < 1:
        raise ValueError(f"Barcode scale must be >= 1, got {scale}.")
    if margin_px < 32:
        raise ValueError(f"White margin must be >= 32 pixels, got {margin_px}.")

    barcode = zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.Code128)
    raw = barcode.to_image(scale=scale, add_hrt=False, add_quiet_zones=True)
    arr = np.asarray(raw, dtype=np.uint8)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    padded = np.pad(arr, pad_width=margin_px, mode="constant", constant_values=255)
    return np.ascontiguousarray(padded, dtype=np.uint8)


def apply_degradation_with_metadata(
    gray: np.ndarray,
    condition: str,
    severity: str,
    params: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a single controlled degradation and return (image, realized_params)."""
    _validate_gray_uint8(gray)

    if condition == "clean":
        if severity != "none":
            raise ValueError(f"Clean condition requires severity 'none', got {severity!r}.")
        return gray.copy(), {"condition": "clean", "severity": "none"}

    if condition == "blur":
        sigma = float(params["sigma"])
        if not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError(f"Blur sigma must be positive and finite, got {sigma}.")
        blurred = cv2.GaussianBlur(
            gray.astype(np.float32),
            ksize=(0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REPLICATE,
        )
        out = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
        return out, {"sigma": sigma, "border": "BORDER_REPLICATE"}

    if condition == "low_contrast":
        factor = float(params["factor"])
        midpoint = float(params.get("midpoint", 127.5))
        if not (0.0 < factor <= 1.0):
            raise ValueError(f"Low contrast factor must be in (0, 1], got {factor}.")
        adjusted = midpoint + factor * (gray.astype(np.float64) - midpoint)
        out = np.clip(np.rint(adjusted), 0, 255).astype(np.uint8)
        return out, {"factor": factor, "midpoint": midpoint, "rounding": "rint"}

    if condition == "occlusion":
        width_fraction = float(params["width_fraction"])
        if not (0.0 < width_fraction < 1.0):
            raise ValueError(
                f"Occlusion width_fraction must be in (0, 1), got {width_fraction}."
            )
        dark_ys, dark_xs = np.where(gray < 128)
        if dark_xs.size == 0:
            raise ValueError("Cannot apply occlusion: no dark barcode pixels found in image.")
        x_min = int(dark_xs.min())
        x_max = int(dark_xs.max())
        y_min = int(dark_ys.min())
        y_max = int(dark_ys.max())
        barcode_width = x_max - x_min + 1
        stripe_width = max(1, int(round(barcode_width * width_fraction)))
        stripe_width = min(stripe_width, barcode_width)

        # Restrict start position to a feasible central band of the barcode bounding box
        edge_margin = int(round(0.20 * barcode_width))
        low = x_min + edge_margin
        high = x_max - edge_margin - stripe_width + 1
        if high < low:
            low = x_min + (barcode_width - stripe_width) // 2
            high = low

        rng = np.random.default_rng(seed)
        x_start = int(rng.integers(low, high + 1))
        x_end = x_start + stripe_width

        out = gray.copy()
        out[y_min : y_max + 1, x_start:x_end] = 255
        return out, {
            "width_fraction": width_fraction,
            "barcode_bbox": [x_min, y_min, x_max, y_max],
            "stripe_x_start": x_start,
            "stripe_x_end": x_end,
            "stripe_width_px": stripe_width,
        }

    if condition == "rotation":
        angle_mag = abs(float(params["angle_deg"]))
        if not (0.0 < angle_mag < 90.0):
            raise ValueError(f"Rotation angle_deg must be in (0, 90), got {angle_mag}.")
        rng = np.random.default_rng(seed)
        sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
        signed_angle = sign * angle_mag

        h, w = gray.shape
        cx, cy = w / 2.0, h / 2.0
        rot_mat = cv2.getRotationMatrix2D((cx, cy), signed_angle, 1.0)
        cos_a = abs(float(rot_mat[0, 0]))
        sin_a = abs(float(rot_mat[0, 1]))
        new_w = int(math.ceil(h * sin_a + w * cos_a))
        new_h = int(math.ceil(h * cos_a + w * sin_a))

        rot_mat[0, 2] += (new_w / 2.0) - cx
        rot_mat[1, 2] += (new_h / 2.0) - cy

        out = cv2.warpAffine(
            gray,
            rot_mat,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        return np.ascontiguousarray(out, dtype=np.uint8), {
            "angle_deg": angle_mag,
            "signed_angle_deg": signed_angle,
            "interpolation": "INTER_LINEAR",
            "border_value": 255,
            "output_shape": [new_h, new_w],
        }

    raise ValueError(f"Unknown degradation condition: {condition!r}")


def apply_degradation(
    gray: np.ndarray,
    condition: str,
    severity: str,
    params: dict[str, Any],
    seed: int,
) -> np.ndarray:
    """Apply a single controlled degradation and return the degraded uint8 grayscale array."""
    degraded, _ = apply_degradation_with_metadata(gray, condition, severity, params, seed)
    return degraded


def enhance_image(gray: np.ndarray, settings: EnhancementSettings) -> np.ndarray:
    """Apply the fixed V1 enhancement sequence: CLAHE followed by mild unsharp masking."""
    _validate_gray_uint8(gray)
    clahe = cv2.createCLAHE(
        clipLimit=settings.clahe_clip_limit,
        tileGridSize=settings.clahe_tile_grid_size,
    )
    clahe_img = clahe.apply(gray)
    clahe_f = clahe_img.astype(np.float32)
    blurred_f = cv2.GaussianBlur(
        clahe_f,
        ksize=(0, 0),
        sigmaX=settings.unsharp_sigma,
        sigmaY=settings.unsharp_sigma,
        borderType=cv2.BORDER_REPLICATE,
    )
    sharpened = settings.unsharp_alpha * clahe_f + settings.unsharp_beta * blurred_f
    return np.ascontiguousarray(np.clip(np.rint(sharpened), 0, 255).astype(np.uint8))
