from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

import app as labelcheck_app
from labelcheck.config import EnhancementSettings
from labelcheck.imaging import apply_degradation, generate_code128_image


def _png_bytes(arr) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def test_inspector_state_clears_stale_results_on_new_upload_or_payload() -> None:
    settings = EnhancementSettings()
    img_a = _png_bytes(generate_code128_image("LC-UI-0001", scale=4, margin_px=32))
    img_b = _png_bytes(generate_code128_image("LC-UI-0002", scale=4, margin_px=32))

    state: dict = {}
    out_a = labelcheck_app.run_inspector_pipeline(img_a, "a.png", "LC-UI-0001", settings)
    assert out_a.error_message is None
    assert out_a.inspection is not None
    assert out_a.inspection.final.status == "correct"
    state["inspector_output"] = out_a

    # Same file and expected payload keeps cached output
    sig_same = labelcheck_app.compute_inspection_signature(img_a, "a.png", "LC-UI-0001")
    assert labelcheck_app.reconcile_inspector_state(state, sig_same) is out_a

    # Changing expected payload clears stale output
    sig_new_payload = labelcheck_app.compute_inspection_signature(img_a, "a.png", "LC-UI-9999")
    assert labelcheck_app.reconcile_inspector_state(state, sig_new_payload) is None
    assert "inspector_output" not in state

    # Uploading a different image clears stale output
    state["inspector_output"] = out_a
    sig_new_file = labelcheck_app.compute_inspection_signature(img_b, "b.png", "LC-UI-0001")
    assert labelcheck_app.reconcile_inspector_state(state, sig_new_file) is None
    assert "inspector_output" not in state


def test_inspector_pipeline_handles_clean_match_mismatch_optional_stressed_and_invalid() -> None:
    settings = EnhancementSettings()
    clean = generate_code128_image("LC-UI-0003", scale=4, margin_px=32)

    # Clean match -> correct, no retry
    out_match = labelcheck_app.run_inspector_pipeline(
        _png_bytes(clean), "clean.png", "LC-UI-0003", settings
    )
    assert out_match.error_message is None
    assert out_match.inspection is not None
    assert out_match.inspection.final.status == "correct"
    assert out_match.inspection.final.decoded_text == "LC-UI-0003"
    assert out_match.inspection.retried is False

    # Clean mismatch -> incorrect, no retry, exact decoded text preserved
    out_mismatch = labelcheck_app.run_inspector_pipeline(
        _png_bytes(clean), "clean.png", "LC-WRONG-9999", settings
    )
    assert out_mismatch.error_message is None
    assert out_mismatch.inspection is not None
    assert out_mismatch.inspection.final.status == "incorrect"
    assert out_mismatch.inspection.final.decoded_text == "LC-UI-0003"
    assert out_mismatch.inspection.retried is False

    # Empty expected payload -> decoded_unverified, no retry
    out_unverified = labelcheck_app.run_inspector_pipeline(
        _png_bytes(clean), "clean.png", "", settings
    )
    assert out_unverified.error_message is None
    assert out_unverified.inspection is not None
    assert out_unverified.inspection.final.status == "decoded_unverified"
    assert out_unverified.inspection.retried is False
    assert out_unverified.inspection.enhanced_image is None

    # Severely blurred image -> unreadable baseline triggers enhancement retry and preview
    blurred = apply_degradation(clean, "blur", "severe", {"sigma": 3.0}, seed=42)
    out_stressed = labelcheck_app.run_inspector_pipeline(
        _png_bytes(blurred), "blur.png", "LC-UI-0003", settings
    )
    assert out_stressed.error_message is None
    assert out_stressed.inspection is not None
    assert out_stressed.inspection.baseline.status == "unreadable"
    assert out_stressed.inspection.retried is True
    assert out_stressed.inspection.enhanced_image is not None

    # Invalid file bytes -> clear user-facing error, no crash
    out_bad = labelcheck_app.run_inspector_pipeline(b"corrupt-data", "bad.png", "", settings)
    assert out_bad.error_message is not None
    assert out_bad.inspection is None


def test_benchmark_loader_handles_missing_results_and_missing_example_image(
    tmp_path: Path,
) -> None:
    empty_results = tmp_path / "empty_results"
    empty_results.mkdir()
    status, res_df, sum_df, meta, msg = labelcheck_app.load_benchmark_bundle_safe(
        results_dir=empty_results
    )
    assert status == "missing"
    assert res_df is None and sum_df is None and meta is None
    assert msg is not None

    # Real saved benchmark bundle validates cleanly
    status_ok, res_ok, sum_ok, meta_ok, err_ok = labelcheck_app.load_benchmark_bundle_safe()
    assert status_ok == "ok", err_ok
    assert res_ok is not None and len(res_ok) == 180
    assert sum_ok is not None and len(sum_ok) == 10
    assert meta_ok is not None

    # Missing example image returns None safely instead of raising
    assert labelcheck_app.resolve_example_image_path(tmp_path, "images/nonexistent.png") is None
    assert labelcheck_app.resolve_example_image_path(tmp_path, "../secret.png") is None


def test_streamlit_apptest_renders_both_tabs_and_reconciles_summary_metrics() -> None:
    import pandas as pd
    from streamlit.testing.v1 import AppTest

    summary_df = pd.read_csv(labelcheck_app.RESULTS_DIR / "summary.csv")
    overall = summary_df[
        (summary_df["condition"] == "all") & (summary_df["severity"] == "all")
    ].iloc[0]

    at = AppTest.from_file(str(Path(labelcheck_app.__file__)), default_timeout=20)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 2

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Baseline Correct"] == f"{float(overall['baseline_correct_rate']) * 100.0:.1f}%"
    assert metrics["Enhanced Correct"] == f"{float(overall['enhanced_correct_rate']) * 100.0:.1f}%"
    assert metrics["Recovered"] == str(int(overall["recovered_count"]))
    assert metrics["Median Time (ms)"] == f"{float(overall['enhanced_median_ms']):.2f} ms"

    # Exercise Benchmark Results filter widgets in AppTest
    at.selectbox[0].select("rotation").run()
    assert not at.exception, [e.value for e in at.exception]


