from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock

import numpy as np
import pytest
import zxingcpp

from labelcheck import decoding
from labelcheck.config import EnhancementSettings
from labelcheck.decoding import (
    DecodeResult,
    DecoderError,
    InspectionResult,
    decode_once,
    inspect_image,
)
from labelcheck.imaging import generate_code128_image


@dataclass
class _FakeBarcode:
    text: str


def test_real_clean_code128_decode_statuses_and_leading_zeroes() -> None:
    payload = "00123-LC-CLEAN"
    img = generate_code128_image(payload, scale=4, margin_px=32)

    res_correct = decode_once(img, expected_payload=payload)
    assert res_correct == DecodeResult(status="correct", decoded_text=payload, result_count=1)

    # Leading zeroes checked strictly
    res_mismatch_zero = decode_once(img, expected_payload="123-LC-CLEAN")
    assert res_mismatch_zero == DecodeResult(
        status="incorrect", decoded_text=payload, result_count=1
    )

    res_unverified_none = decode_once(img, expected_payload=None)
    assert res_unverified_none == DecodeResult(
        status="decoded_unverified", decoded_text=payload, result_count=1
    )

    res_unverified_empty = decode_once(img, expected_payload="")
    assert res_unverified_empty == DecodeResult(
        status="decoded_unverified", decoded_text=payload, result_count=1
    )


def test_format_restriction_rejects_non_code128_and_handles_mixed_format() -> None:
    # Real QRCode-only image must be unreadable under Code 128 restriction
    qr = zxingcpp.create_barcode("QR-ONLY-001", zxingcpp.BarcodeFormat.QRCode)
    qr_arr = np.pad(
        np.asarray(qr.to_image(scale=4), dtype=np.uint8),
        pad_width=32,
        mode="constant",
        constant_values=255,
    )
    res_qr = decode_once(qr_arr, expected_payload="QR-ONLY-001")
    assert res_qr == DecodeResult(status="unreadable", decoded_text=None, result_count=0)

    # Mixed-format image (one Code 128 + one QRCode) yields one in-scope Code 128 result
    c128_arr = generate_code128_image("LC-MIXED-001", scale=4, margin_px=32)
    max_w = max(c128_arr.shape[1], qr_arr.shape[1])
    top = np.pad(
        c128_arr,
        ((0, 0), (0, max_w - c128_arr.shape[1])),
        mode="constant",
        constant_values=255,
    )
    bottom = np.pad(
        qr_arr,
        ((0, 0), (0, max_w - qr_arr.shape[1])),
        mode="constant",
        constant_values=255,
    )
    mixed = np.vstack([top, bottom])
    res_mixed = decode_once(mixed, expected_payload="LC-MIXED-001")
    assert res_mixed == DecodeResult(
        status="correct", decoded_text="LC-MIXED-001", result_count=1
    )


def test_mocked_zero_ambiguous_and_decoder_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = np.full((64, 64), 255, dtype=np.uint8)

    monkeypatch.setattr(decoding, "_read_code128_barcodes", lambda img: [])
    assert decode_once(dummy, expected_payload="ABC") == DecodeResult(
        status="unreadable", decoded_text=None, result_count=0
    )

    monkeypatch.setattr(
        decoding,
        "_read_code128_barcodes",
        lambda img: [_FakeBarcode("ABC"), _FakeBarcode("DEF")],
    )
    assert decode_once(dummy, expected_payload="ABC") == DecodeResult(
        status="ambiguous", decoded_text=None, result_count=2
    )

    def _boom(*args, **kwargs) -> list:
        raise RuntimeError("backend failure")

    monkeypatch.undo()
    monkeypatch.setattr(decoding.zxingcpp, "read_barcodes", _boom)
    with pytest.raises(DecoderError, match="backend failure"):
        decode_once(dummy, expected_payload="ABC")


def test_real_two_code128_barcodes_returns_ambiguous() -> None:
    b1 = generate_code128_image("LC-DUAL-0001", scale=4, margin_px=32)
    b2 = generate_code128_image("LC-DUAL-0002", scale=4, margin_px=32)
    stacked = np.vstack([b1, b2])
    res = decode_once(stacked, expected_payload="LC-DUAL-0001")
    assert res == DecodeResult(status="ambiguous", decoded_text=None, result_count=2)


def test_inspect_image_retries_only_on_unreadable_and_ignores_ground_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = np.full((64, 64), 128, dtype=np.uint8)
    enhanced_dummy = np.full((64, 64), 200, dtype=np.uint8)
    settings = EnhancementSettings()

    # Case 1: unreadable baseline -> enhancer called once, decoder called twice
    enhancer_mock = MagicMock(return_value=enhanced_dummy)
    decoder_calls = MagicMock(side_effect=[[], [_FakeBarcode("LC-RECOVERED")]])
    monkeypatch.setattr(decoding, "enhance_image", enhancer_mock)
    monkeypatch.setattr(decoding, "_read_code128_barcodes", decoder_calls)

    result = inspect_image(dummy, expected_payload="LC-RECOVERED", settings=settings)
    assert isinstance(result, InspectionResult)
    assert result.baseline.status == "unreadable"
    assert result.final.status == "correct"
    assert result.final.decoded_text == "LC-RECOVERED"
    assert result.retried is True
    assert result.enhanced_image is not None
    assert np.array_equal(result.enhanced_image, enhanced_dummy)
    assert enhancer_mock.call_count == 1
    assert decoder_calls.call_count == 2

    # Case 2: correct, incorrect, ambiguous, decoded_unverified -> enhancer called 0 times
    for fake_results, expected, exp_status in [
        ([_FakeBarcode("LC-OK")], "LC-OK", "correct"),
        ([_FakeBarcode("LC-WRONG")], "LC-OK", "incorrect"),
        ([_FakeBarcode("A"), _FakeBarcode("B")], "A", "ambiguous"),
        ([_FakeBarcode("LC-OK")], None, "decoded_unverified"),
    ]:
        enhancer_mock = MagicMock(return_value=enhanced_dummy)
        decoder_calls = MagicMock(return_value=fake_results)
        monkeypatch.setattr(decoding, "enhance_image", enhancer_mock)
        monkeypatch.setattr(decoding, "_read_code128_barcodes", decoder_calls)

        res = inspect_image(dummy, expected_payload=expected, settings=settings)
        assert res.baseline.status == exp_status
        assert res.final == res.baseline
        assert res.retried is False
        assert res.enhanced_image is None
        assert enhancer_mock.call_count == 0
        assert decoder_calls.call_count == 1
