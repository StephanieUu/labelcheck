"""ZXing-C++ Code 128 decoder adapter and shared inspection pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import zxingcpp

from labelcheck.config import EnhancementSettings
from labelcheck.imaging import ImageValidationError, enhance_image

VALID_DECODE_STATUSES: frozenset[str] = frozenset(
    {"unreadable", "ambiguous", "correct", "incorrect", "decoded_unverified"}
)


class DecoderError(RuntimeError):
    """Raised when the underlying barcode decoder fails unexpectedly."""


@dataclass(frozen=True)
class DecodeResult:
    """Outcome of a single Code 128 decoding attempt."""

    status: str
    decoded_text: str | None
    result_count: int

    def __post_init__(self) -> None:
        if self.status not in VALID_DECODE_STATUSES:
            raise ValueError(f"Invalid decode status: {self.status!r}")
        if self.result_count < 0:
            raise ValueError(f"result_count cannot be negative: {self.result_count}")


@dataclass(frozen=True)
class InspectionResult:
    """Outcome of the enhanced fallback inspection pipeline."""

    baseline: DecodeResult
    final: DecodeResult
    retried: bool
    enhanced_image: np.ndarray | None


def _validate_decoder_input(gray: np.ndarray) -> np.ndarray:
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8:
        raise ImageValidationError(
            "Decoder input must be a 2-D uint8 grayscale NumPy array."
        )
    if gray.shape[0] == 0 or gray.shape[1] == 0:
        raise ImageValidationError("Decoder input image must be non-empty.")
    return np.ascontiguousarray(gray)


def _read_code128_barcodes(gray: np.ndarray) -> list:
    """Call ZXing-C++ with fixed, Code 128-restricted reader settings."""
    try:
        return list(
            zxingcpp.read_barcodes(
                gray,
                formats=zxingcpp.BarcodeFormat.Code128,
                try_rotate=True,
                try_downscale=True,
                try_invert=True,
                is_pure=False,
                return_errors=False,
            )
        )
    except Exception as exc:
        raise DecoderError(f"Code 128 decoder failed: {exc}") from exc


def decode_once(gray: np.ndarray, expected_payload: str | None = None) -> DecodeResult:
    """Decode a grayscale image once using Code 128 restriction and exact matching rules."""
    arr = _validate_decoder_input(gray)
    results = _read_code128_barcodes(arr)
    count = len(results)

    if count == 0:
        return DecodeResult(status="unreadable", decoded_text=None, result_count=0)
    if count > 1:
        return DecodeResult(status="ambiguous", decoded_text=None, result_count=count)

    decoded_text = str(results[0].text)
    if expected_payload is None or expected_payload == "":
        return DecodeResult(
            status="decoded_unverified",
            decoded_text=decoded_text,
            result_count=1,
        )

    if decoded_text == expected_payload:
        return DecodeResult(
            status="correct",
            decoded_text=decoded_text,
            result_count=1,
        )
    return DecodeResult(
        status="incorrect",
        decoded_text=decoded_text,
        result_count=1,
    )


def inspect_image(
    gray: np.ndarray,
    expected_payload: str | None,
    settings: EnhancementSettings,
) -> InspectionResult:
    """Run baseline decode and retry once with fixed enhancement only if unreadable."""
    baseline = decode_once(gray, expected_payload=expected_payload)
    if baseline.status != "unreadable":
        return InspectionResult(
            baseline=baseline,
            final=baseline,
            retried=False,
            enhanced_image=None,
        )

    enhanced = enhance_image(gray, settings)
    final = decode_once(enhanced, expected_payload=expected_payload)
    return InspectionResult(
        baseline=baseline,
        final=final,
        retried=True,
        enhanced_image=enhanced,
    )
