"""LabelCheck V1 Streamlit application: Image Inspector and Benchmark Results."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from labelcheck.benchmark import (
    ResultsValidationError,
    load_run_metadata,
    load_validated_results,
)
from labelcheck.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_PROTOCOL_LOCK_PATH,
    BenchmarkConfig,
    ConfigValidationError,
    EnhancementSettings,
    load_config,
)
from labelcheck.decoding import DecoderError, InspectionResult, inspect_image
from labelcheck.imaging import (
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
    ImageIndicators,
    ImageValidationError,
    image_indicators,
    load_image,
)

REPO_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / DEFAULT_CONFIG_PATH
PROTOCOL_LOCK_PATH = REPO_ROOT / DEFAULT_PROTOCOL_LOCK_PATH
PILOT_ROOT = REPO_ROOT / "data" / "pilot"
TEST_ROOT = REPO_ROOT / "data" / "test"
RESULTS_DIR = REPO_ROOT / "results"

STATUS_LABELS: dict[str, str] = {
    "correct": "Correct (exact match with expected payload)",
    "incorrect": "Incorrect (decoded payload does not match expected payload)",
    "decoded_unverified": "Decoded — Unverified (no expected payload supplied)",
    "unreadable": "Unreadable (0 Code 128 barcodes detected)",
    "ambiguous": "Ambiguous (multiple Code 128 detections returned)",
}

CLI_INSTRUCTIONS = """python -m labelcheck generate --split pilot
python -m labelcheck freeze
python -m labelcheck generate --split test
python -m labelcheck benchmark"""


@dataclass(frozen=True)
class InspectorOutput:
    """Validated inspection payload stored in session state for a single input signature."""

    signature: str
    file_name: str
    expected_payload: str
    gray: np.ndarray | None
    indicators: ImageIndicators | None
    inspection: InspectionResult | None
    error_message: str | None


def compute_inspection_signature(
    file_bytes: bytes, file_name: str, expected_payload: str
) -> str:
    """Compute a deterministic key tying cached results to exact upload bytes and expected text."""
    h = hashlib.sha256()
    h.update(file_name.encode("utf-8", errors="replace"))
    h.update(b"\x00")
    h.update(expected_payload.encode("utf-8", errors="replace"))
    h.update(b"\x00")
    h.update(file_bytes)
    return h.hexdigest()


def reconcile_inspector_state(
    state: dict[str, Any], current_signature: str | None
) -> InspectorOutput | None:
    """Clear stale inspection state whenever the uploaded file or expected payload changes."""
    stored: InspectorOutput | None = state.get("inspector_output")
    if current_signature is None:
        state.pop("inspector_output", None)
        return None
    if stored is not None and stored.signature != current_signature:
        state.pop("inspector_output", None)
        return None
    return stored


def run_inspector_pipeline(
    file_bytes: bytes,
    file_name: str,
    expected_payload: str,
    settings: EnhancementSettings,
) -> InspectorOutput:
    """Run shared validation, indicator computation, and Code 128 inspection safely."""
    signature = compute_inspection_signature(file_bytes, file_name, expected_payload)
    expected_arg = expected_payload if expected_payload != "" else None
    try:
        gray = load_image(
            file_bytes,
            max_bytes=MAX_UPLOAD_BYTES,
            max_pixels=MAX_IMAGE_PIXELS,
        )
        indicators = image_indicators(gray)
        inspection = inspect_image(gray, expected_payload=expected_arg, settings=settings)
        return InspectorOutput(
            signature=signature,
            file_name=file_name,
            expected_payload=expected_payload,
            gray=gray,
            indicators=indicators,
            inspection=inspection,
            error_message=None,
        )
    except (ImageValidationError, DecoderError) as exc:
        return InspectorOutput(
            signature=signature,
            file_name=file_name,
            expected_payload=expected_payload,
            gray=None,
            indicators=None,
            inspection=None,
            error_message=str(exc),
        )


def load_benchmark_bundle_safe(
    results_dir: Path = RESULTS_DIR,
    test_root: Path = TEST_ROOT,
    pilot_root: Path = PILOT_ROOT,
    config_path: Path = CONFIG_PATH,
    protocol_lock_path: Path = PROTOCOL_LOCK_PATH,
) -> tuple[str, pd.DataFrame | None, pd.DataFrame | None, dict[str, Any] | None, str | None]:
    """Classify benchmark files as 'ok', 'missing', or 'invalid' without auto-generating data."""
    required_files = [
        results_dir / "results.csv",
        results_dir / "summary.csv",
        results_dir / "run_metadata.json",
    ]
    if not any(p.exists() for p in required_files):
        return ("missing", None, None, None, "Benchmark output files have not been generated yet.")

    try:
        results_df, summary_df = load_validated_results(
            results_dir=results_dir,
            test_root=test_root,
            pilot_root=pilot_root,
            config_path=config_path,
            protocol_lock_path=protocol_lock_path,
        )
        metadata = load_run_metadata(results_dir)
        return ("ok", results_df, summary_df, metadata, None)
    except (ResultsValidationError, ConfigValidationError, OSError) as exc:
        return ("invalid", None, None, None, str(exc))


def resolve_example_image_path(test_root: Path, image_relpath: str) -> Path | None:
    """Safely resolve a benchmark example image path, returning None if missing or outside root."""
    rel = Path(image_relpath)
    if rel.is_absolute() or ".." in rel.parts:
        return None
    root_resolved = test_root.resolve()
    candidate = (root_resolved / rel).resolve()
    if not candidate.is_relative_to(root_resolved) or not candidate.is_file():
        return None
    return candidate


def _render_status_box(status: str, result_count: int) -> None:
    label = STATUS_LABELS.get(status, status)
    if status == "correct":
        st.success(f"**Status:** `{status}` — {label}")
    elif status == "decoded_unverified":
        st.info(f"**Status:** `{status}` — {label}")
    elif status in ("incorrect", "ambiguous"):
        st.warning(f"**Status:** `{status}` ({result_count} detections) — {label}")
    else:
        st.error(f"**Status:** `{status}` — {label}")


def _render_inspector_tab(config: BenchmarkConfig) -> None:
    st.subheader("Single-Image Code 128 Inspection")
    st.caption(
        "Scope: PNG or JPEG only, up to 10 MB and 12 megapixels, one Code 128 barcode per image. "
        "Diagnostic sharpness and contrast are raw image indicators, not ISO grades or pass/fail thresholds."
    )

    col_in1, col_in2 = st.columns([2, 2])
    with col_in1:
        uploaded = st.file_uploader(
            "Upload barcode image (PNG / JPEG)",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=False,
            help="File format and pixel dimensions are verified from image bytes before decoding.",
        )
    with col_in2:
        expected_payload = st.text_input(
            "Expected payload (optional)",
            value="",
            placeholder="Leave blank for unverified decode",
            help="Exact case-sensitive match (leading zeroes and whitespace preserved). Leave empty if unknown.",
        )

    current_bytes: bytes | None = None
    current_name: str = ""
    current_sig: str | None = None
    if uploaded is not None:
        current_bytes = uploaded.getvalue()
        current_name = uploaded.name
        current_sig = compute_inspection_signature(current_bytes, current_name, expected_payload)

    cached = reconcile_inspector_state(st.session_state, current_sig)

    inspect_clicked = st.button(
        "Inspect",
        type="primary",
        disabled=(uploaded is None),
    )

    if inspect_clicked and current_bytes is not None:
        output = run_inspector_pipeline(
            file_bytes=current_bytes,
            file_name=current_name,
            expected_payload=expected_payload,
            settings=config.enhancement,
        )
        st.session_state["inspector_output"] = output
        cached = output

    if cached is None:
        if uploaded is not None:
            st.info("File loaded. Click **Inspect** to run Code 128 decoding and image diagnostics.")
        else:
            st.info("Upload a PNG or JPEG barcode image to begin inspection.")
        return

    if cached.error_message is not None:
        st.error(f"Validation / decoding error: {cached.error_message}")
        return

    assert cached.gray is not None
    assert cached.indicators is not None
    assert cached.inspection is not None

    insp = cached.inspection
    _render_status_box(insp.final.status, insp.final.result_count)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Baseline Status", insp.baseline.status)
    m2.metric("Enhancement Retry", "Yes" if insp.retried else "No")
    m3.metric("Sharpness (Laplacian var)", f"{cached.indicators.sharpness:,.1f}")
    m4.metric("Contrast (P95 - P5)", f"{cached.indicators.contrast:.1f}")

    if insp.final.result_count == 1 and insp.final.decoded_text is not None:
        st.markdown("**Decoded Code 128 payload:**")
        st.code(insp.final.decoded_text, language=None)
        if cached.expected_payload == "":
            st.caption(
                "Note: No expected payload was supplied; this text is decoded but **not verified**."
            )
    elif insp.final.status == "ambiguous":
        st.caption(
            f"{insp.final.result_count} Code 128 detections were returned. "
            "LabelCheck V1 does not pick one barcode from an ambiguous multi-detection result."
        )
    else:
        st.caption("No Code 128 payload decoded.")

    if insp.retried and insp.enhanced_image is not None:
        c_orig, c_enh = st.columns(2)
        with c_orig:
            st.markdown("**Original grayscale input**")
            st.image(cached.gray, clamp=True, width="stretch")
        with c_enh:
            st.markdown("**Enhanced retry input (CLAHE + unsharp mask)**")
            st.image(insp.enhanced_image, clamp=True, width="stretch")
    else:
        st.markdown("**Original grayscale input**")
        st.image(cached.gray, clamp=True, width="stretch")


def _render_benchmark_tab() -> None:
    st.subheader("Controlled Benchmark Results (Saved Outputs)")

    status, results_df, summary_df, metadata, error_msg = load_benchmark_bundle_safe()
    if status == "missing":
        st.warning("No saved benchmark results were found in `results/`.")
        st.markdown("Run the following CLI commands from the repository root to generate them:")
        st.code(CLI_INSTRUCTIONS, language="bash")
        return

    if status == "invalid" or results_df is None or summary_df is None or metadata is None:
        st.error(
            "Saved benchmark outputs failed integrity validation and cannot be displayed as current."
        )
        if error_msg:
            st.caption(f"Details: {error_msg}")
        st.markdown("Re-run the formal benchmark after verifying the frozen protocol:")
        st.code("python -m labelcheck benchmark", language="bash")
        return

    overall = summary_df[
        (summary_df["condition"] == "all") & (summary_df["severity"] == "all")
    ].iloc[0]
    total_n = int(overall["n"])
    base_rate_pct = float(overall["baseline_correct_rate"]) * 100.0
    enh_rate_pct = float(overall["enhanced_correct_rate"]) * 100.0
    diff_pp = enh_rate_pct - base_rate_pct
    recovered_count = int(overall["recovered_count"])
    base_unreadable = int(overall["baseline_unreadable"])
    base_ms = float(overall["baseline_median_ms"])
    enh_ms = float(overall["enhanced_median_ms"])

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Baseline Correct", f"{base_rate_pct:.1f}%", f"{int(overall['baseline_correct'])}/{total_n}")
    k2.metric("Enhanced Correct", f"{enh_rate_pct:.1f}%", f"{int(overall['enhanced_correct'])}/{total_n}")
    k3.metric("Difference (pp)", f"{diff_pp:+.2f} pp")
    k4.metric("Recovered", f"{recovered_count}", f"of {base_unreadable} unreadable")
    k5.metric("Median Time (ms)", f"{enh_ms:.2f} ms", f"vs {base_ms:.2f} ms baseline")

    st.caption(
        "Condition labels are ground truth from the synthetic dataset generator, not automatically "
        "classified defect causes. Timing reflects local offline CPU execution, not production line throughput."
    )

    # Grouped bar chart across the 9 condition/severity groups
    group_df = summary_df[summary_df["condition"] != "all"].copy()
    group_df["group_label"] = (
        group_df["condition"] + " / " + group_df["severity"] + " (n=" + group_df["n"].astype(str) + ")"
    )
    group_order = list(group_df["group_label"])

    chart_long = pd.DataFrame(
        {
            "Condition / Severity": list(group_df["group_label"]) * 2,
            "Method": ["Baseline"] * len(group_df) + ["Enhanced"] * len(group_df),
            "Correct Rate (%)": (
                list(group_df["baseline_correct_rate"].astype(float) * 100.0)
                + list(group_df["enhanced_correct_rate"].astype(float) * 100.0)
            ),
        }
    )

    chart = (
        alt.Chart(chart_long)
        .mark_bar()
        .encode(
            x=alt.X(
                "Condition / Severity:N",
                sort=group_order,
                axis=alt.Axis(labelAngle=-25, title="Condition / Severity"),
            ),
            xOffset="Method:N",
            y=alt.Y("Correct Rate (%):Q", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "Method:N",
                scale=alt.Scale(domain=["Baseline", "Enhanced"], range=["#4c6a85", "#2a9d8f"]),
            ),
            tooltip=["Condition / Severity", "Method", alt.Tooltip("Correct Rate (%):Q", format=".1f")],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch")

    # Formatted summary table directly from summary.csv
    display_summary = summary_df.copy()
    display_summary["baseline_correct_rate"] = (
        display_summary["baseline_correct_rate"].astype(float) * 100.0
    ).map(lambda x: f"{x:.1f}%")
    display_summary["enhanced_correct_rate"] = (
        display_summary["enhanced_correct_rate"].astype(float) * 100.0
    ).map(lambda x: f"{x:.1f}%")
    display_summary["baseline_median_ms"] = display_summary["baseline_median_ms"].astype(float).map(
        lambda x: f"{x:.2f}"
    )
    display_summary["enhanced_median_ms"] = display_summary["enhanced_median_ms"].astype(float).map(
        lambda x: f"{x:.2f}"
    )
    st.markdown("**Grouped Summary (`results/summary.csv`)**")
    st.dataframe(display_summary, width="stretch", hide_index=True)

    # Exact saved CSV downloads
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="Download summary.csv",
            data=(RESULTS_DIR / "summary.csv").read_bytes(),
            file_name="summary.csv",
            mime="text/csv",
        )
    with d2:
        st.download_button(
            label="Download results.csv",
            data=(RESULTS_DIR / "results.csv").read_bytes(),
            file_name="results.csv",
            mime="text/csv",
        )

    st.divider()
    st.markdown("**Row-Level Explorer & Visual Examples**")

    f1, f2, f3, f4 = st.columns(4)
    cond_options = ["All"] + sorted(results_df["condition"].unique().tolist())
    sev_options = ["All"] + sorted(results_df["severity"].unique().tolist())
    base_status_options = ["All"] + sorted(results_df["baseline_status"].unique().tolist())
    enh_status_options = ["All"] + sorted(results_df["enhanced_status"].unique().tolist())

    sel_cond = f1.selectbox("Condition", cond_options)
    sel_sev = f2.selectbox("Severity", sev_options)
    sel_bstat = f3.selectbox("Baseline Status", base_status_options)
    sel_estat = f4.selectbox("Enhanced Status", enh_status_options)

    filtered = results_df.copy()
    if sel_cond != "All":
        filtered = filtered[filtered["condition"] == sel_cond]
    if sel_sev != "All":
        filtered = filtered[filtered["severity"] == sel_sev]
    if sel_bstat != "All":
        filtered = filtered[filtered["baseline_status"] == sel_bstat]
    if sel_estat != "All":
        filtered = filtered[filtered["enhanced_status"] == sel_estat]

    st.caption(f"Showing {len(filtered)} of {len(results_df)} formal test samples.")
    st.dataframe(filtered, width="stretch", hide_index=True)

    if not filtered.empty:
        st.markdown("**Sample Image Previews (up to 4 matching rows)**")
        preview_rows = filtered.head(4)
        cols = st.columns(min(2, len(preview_rows)))
        for idx, (_, row) in enumerate(preview_rows.iterrows()):
            with cols[idx % len(cols)]:
                st.markdown(
                    f"`{row['sample_id']}` — baseline: **{row['baseline_status']}**, "
                    f"enhanced: **{row['enhanced_status']}**"
                )
                img_path = resolve_example_image_path(TEST_ROOT, str(row["image_relpath"]))
                if img_path is None:
                    st.warning(
                        f"Example image not found on disk: `{row['image_relpath']}`. "
                        "Run `python -m labelcheck generate --split test` to regenerate local images."
                    )
                else:
                    st.image(str(img_path), width="stretch")

    st.divider()
    st.caption(
        f"Traceability: protocol `{metadata.get('protocol_version')}` | "
        f"seed `{metadata.get('seed')}` | "
        f"config `{str(metadata.get('config_sha256', ''))[:12]}` | "
        f"lock `{str(metadata.get('protocol_lock_sha256', ''))[:12]}` | "
        f"run UTC `{metadata.get('run_date_utc')}`"
    )


def main() -> None:
    st.set_page_config(
        page_title="LabelCheck V1 — Code 128 Inspection & Benchmark",
        layout="wide",
    )
    st.title("LabelCheck V1")
    st.caption(
        "Controlled offline Code 128 barcode inspection and degradation benchmark "
        "(independent portfolio proof of concept)."
    )

    try:
        config = load_config(CONFIG_PATH)
    except ConfigValidationError as exc:
        st.error(f"Could not load configuration `{CONFIG_PATH}`: {exc}")
        return

    tab_inspector, tab_benchmark = st.tabs(["Image Inspector", "Benchmark Results"])
    with tab_inspector:
        _render_inspector_tab(config)
    with tab_benchmark:
        _render_benchmark_tab()


if __name__ == "__main__":
    main()
