from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from labelcheck.config import EnhancementSettings, load_config
from labelcheck.imaging import (
    ImageIndicators,
    ImageValidationError,
    apply_degradation,
    enhance_image,
    generate_code128_image,
    image_indicators,
    load_image,
)


def _encode_image(img: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_load_image_png_and_jpeg_return_2d_uint8(tmp_path: Path) -> None:
    rgb = Image.new("RGB", (64, 48), color=(40, 120, 200))
    png_bytes = _encode_image(rgb, "PNG")
    jpg_path = tmp_path / "sample.jpg"
    rgb.save(jpg_path, format="JPEG")

    arr_png = load_image(png_bytes)
    arr_jpg = load_image(jpg_path)

    for arr in (arr_png, arr_jpg):
        assert isinstance(arr, np.ndarray)
        assert arr.ndim == 2
        assert arr.dtype == np.uint8
        assert arr.shape == (48, 64)


def test_load_image_transparent_pixels_composite_onto_white() -> None:
    # Left half fully transparent black; right half opaque black
    rgba = Image.new("RGBA", (20, 10), color=(0, 0, 0, 0))
    for y in range(10):
        for x in range(10, 20):
            rgba.putpixel((x, y), (0, 0, 0, 255))
    data = _encode_image(rgba, "PNG")

    gray = load_image(data)
    assert gray.shape == (10, 20)
    assert gray.dtype == np.uint8
    assert np.all(gray[:, :10] == 255)
    assert np.all(gray[:, 10:] == 0)


def test_load_image_rejects_empty_corrupt_unsupported_and_oversize(tmp_path: Path) -> None:
    # Empty bytes
    with pytest.raises(ImageValidationError, match="empty"):
        load_image(b"")

    # Corrupt bytes pretending to be PNG
    bad_path = tmp_path / "fake.png"
    bad_path.write_bytes(b"not-a-valid-image-payload")
    with pytest.raises(ImageValidationError):
        load_image(bad_path)

    # Unsupported image format (BMP saved with .png extension to ensure magic-byte inspection)
    bmp_img = Image.new("L", (16, 16), color=128)
    bmp_bytes = _encode_image(bmp_img, "BMP")
    disguised_path = tmp_path / "disguised.png"
    disguised_path.write_bytes(bmp_bytes)
    with pytest.raises(ImageValidationError, match="PNG|JPEG"):
        load_image(disguised_path)

    # Oversize byte limit (boundary check without huge allocation)
    small_png = _encode_image(Image.new("L", (16, 16), color=200), "PNG")
    with pytest.raises(ImageValidationError, match="size|MB|limit"):
        load_image(small_png, max_bytes=len(small_png) - 1)

    # Oversize pixel limit (boundary check without huge allocation)
    medium_png = _encode_image(Image.new("L", (100, 100), color=200), "PNG")
    with pytest.raises(ImageValidationError, match="pixel|dimension|limit"):
        load_image(medium_png, max_pixels=5000)


def test_image_indicators_blur_and_contrast_behaviour() -> None:
    # Controlled high-frequency black-and-white vertical stripes
    clean = np.zeros((100, 200), dtype=np.uint8)
    clean[:, ::4] = 255
    clean[:, 1::4] = 255

    ind_clean = image_indicators(clean)
    assert isinstance(ind_clean, ImageIndicators)
    assert np.isfinite(ind_clean.sharpness) and ind_clean.sharpness >= 0.0
    assert np.isfinite(ind_clean.contrast) and ind_clean.contrast >= 0.0

    blurred = apply_degradation(clean, "blur", "severe", {"sigma": 3.0}, seed=123)
    ind_blurred = image_indicators(blurred)
    assert ind_blurred.sharpness < ind_clean.sharpness

    low_c = apply_degradation(
        clean, "low_contrast", "severe", {"factor": 0.2, "midpoint": 127.5}, seed=123
    )
    ind_low_c = image_indicators(low_c)
    assert ind_low_c.contrast < ind_clean.contrast


@pytest.mark.parametrize(
    ("condition", "severity", "params"),
    [
        ("blur", "mild", {"sigma": 1.0}),
        ("low_contrast", "mild", {"factor": 0.6, "midpoint": 127.5}),
        ("occlusion", "mild", {"width_fraction": 0.05}),
        ("rotation", "mild", {"angle_deg": 10.0}),
    ],
)
def test_degradations_preserve_uint8_alter_image_and_are_deterministic(
    condition: str, severity: str, params: dict
) -> None:
    clean = generate_code128_image("LC-TEST-UNIT", scale=4, margin_px=32)

    out1 = apply_degradation(clean, condition, severity, params, seed=20261222)
    out2 = apply_degradation(clean, condition, severity, params, seed=20261222)

    assert out1.dtype == np.uint8
    assert out1.ndim == 2
    assert np.array_equal(out1, out2)

    if condition == "rotation":
        # Expanded canvas must contain the entire rotated source image
        assert out1.shape[0] > clean.shape[0]
        assert out1.shape[1] > clean.shape[1]
        # Borders must be white
        assert out1[0, 0] == 255
        assert out1[-1, -1] == 255
    else:
        assert out1.shape == clean.shape
        assert not np.array_equal(out1, clean)


def test_enhance_image_returns_valid_2d_uint8() -> None:
    clean = generate_code128_image("LC-ENHANCE-001", scale=4, margin_px=32)
    low_c = apply_degradation(
        clean, "low_contrast", "severe", {"factor": 0.2, "midpoint": 127.5}, seed=7
    )
    settings = EnhancementSettings()
    enhanced = enhance_image(low_c, settings)
    assert enhanced.shape == low_c.shape
    assert enhanced.dtype == np.uint8
    assert not np.array_equal(enhanced, low_c)


def test_default_benchmark_config_loads_and_hashes() -> None:
    cfg = load_config(Path("config/benchmark.json"))
    assert cfg.seed == 20261222
    assert cfg.pilot_count == 4
    assert cfg.test_count == 20
    assert cfg.margin_px >= 32
    assert len(cfg.config_sha256) == 64
