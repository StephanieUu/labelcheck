from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from labelcheck import benchmark
from labelcheck.benchmark import (
    RESULTS_COLUMNS,
    SUMMARY_COLUMNS,
    BenchmarkIntegrityError,
    ResultsValidationError,
    load_validated_results,
    run_benchmark,
    summarise_results,
)
from labelcheck.config import CONDITION_ORDER, load_config
from labelcheck.dataset import (
    DatasetValidationError,
    ProtocolLockError,
    freeze_protocol,
    generate_dataset,
)
from labelcheck.decoding import DecodeResult, InspectionResult

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_row(
    sample_id: str,
    condition: str,
    severity: str,
    baseline_status: str,
    enhanced_status: str,
    baseline_ms: float,
    enhanced_ms: float,
    *,
    retried: bool | None = None,
) -> dict:
    if retried is None:
        retried = baseline_status == "unreadable"
    recovered = baseline_status == "unreadable" and enhanced_status == "correct"
    return {
        "sample_id": sample_id,
        "label_id": sample_id.split("__")[0],
        "expected_payload": sample_id.split("__")[0],
        "condition": condition,
        "severity": severity,
        "image_relpath": f"images/{sample_id}.png",
        "sharpness": 100.0,
        "contrast": 200.0,
        "baseline_status": baseline_status,
        "baseline_decoded_text": "OK" if baseline_status == "correct" else "",
        "baseline_ms": baseline_ms,
        "enhanced_status": enhanced_status,
        "enhanced_decoded_text": "OK" if enhanced_status == "correct" else "",
        "enhanced_ms": enhanced_ms,
        "enhanced_retried": retried,
        "recovered": recovered,
    }


def test_summarise_results_exact_counts_rates_medians_and_recovery_rules() -> None:
    # Build 9 groups with 4 rows each (36 rows) covering every status and recovery edge case
    rows: list[dict] = []
    # Group 1: clean/none -> 4 already-correct (never recovered)
    for i in range(4):
        rows.append(_make_row(f"L{i}__clean_none", "clean", "none", "correct", "correct", 1.0 + i, 1.1 + i))

    # Group 2: blur/mild -> 1 unreadable->correct (recovered), 1 unreadable->incorrect (NOT recovered),
    # 1 unreadable->ambiguous (NOT recovered), 1 incorrect->incorrect (NOT recovered)
    rows.append(_make_row("L0__blur_mild", "blur", "mild", "unreadable", "correct", 2.0, 5.0))
    rows.append(_make_row("L1__blur_mild", "blur", "mild", "unreadable", "incorrect", 4.0, 7.0))
    rows.append(_make_row("L2__blur_mild", "blur", "mild", "unreadable", "ambiguous", 6.0, 9.0))
    rows.append(_make_row("L3__blur_mild", "blur", "mild", "incorrect", "incorrect", 8.0, 8.0))

    # Remaining 7 groups: mix of unreadable->unreadable, ambiguous->ambiguous, unreadable->correct
    for cond, sev in CONDITION_ORDER[2:]:
        rows.append(_make_row(f"L0__{cond}_{sev}", cond, sev, "unreadable", "unreadable", 3.0, 6.0))
        rows.append(_make_row(f"L1__{cond}_{sev}", cond, sev, "ambiguous", "ambiguous", 3.0, 3.0))
        rows.append(_make_row(f"L2__{cond}_{sev}", cond, sev, "correct", "correct", 2.0, 2.0))
        rows.append(_make_row(f"L3__{cond}_{sev}", cond, sev, "unreadable", "correct", 4.0, 8.0))

    df = pd.DataFrame(rows)
    summary = summarise_results(df)

    assert tuple(summary.columns) == SUMMARY_COLUMNS
    assert len(summary) == 10  # 9 groups + overall all/all

    # Check every row status totals sum to n and rates are fractions
    for _, srow in summary.iterrows():
        b_sum = (
            srow["baseline_correct"]
            + srow["baseline_unreadable"]
            + srow["baseline_incorrect"]
            + srow["baseline_ambiguous"]
        )
        e_sum = (
            srow["enhanced_correct"]
            + srow["enhanced_unreadable"]
            + srow["enhanced_incorrect"]
            + srow["enhanced_ambiguous"]
        )
        assert b_sum == srow["n"]
        assert e_sum == srow["n"]
        assert srow["baseline_correct_rate"] == pytest.approx(srow["baseline_correct"] / srow["n"])
        assert srow["enhanced_correct_rate"] == pytest.approx(srow["enhanced_correct"] / srow["n"])

    # Check blur/mild specifically
    bm = summary[(summary["condition"] == "blur") & (summary["severity"] == "mild")].iloc[0]
    assert bm["n"] == 4
    assert bm["baseline_correct"] == 0
    assert bm["baseline_unreadable"] == 3
    assert bm["baseline_incorrect"] == 1
    assert bm["baseline_ambiguous"] == 0
    assert bm["enhanced_correct"] == 1
    assert bm["enhanced_unreadable"] == 0
    assert bm["enhanced_incorrect"] == 2
    assert bm["enhanced_ambiguous"] == 1
    assert bm["recovered_count"] == 1
    assert bm["baseline_median_ms"] == pytest.approx(5.0)
    assert bm["enhanced_median_ms"] == pytest.approx(7.5)

    # Check clean/none has 0 recoveries
    cl = summary[(summary["condition"] == "clean") & (summary["severity"] == "none")].iloc[0]
    assert cl["baseline_correct"] == 4
    assert cl["enhanced_correct"] == 4
    assert cl["recovered_count"] == 0

    # Check overall all/all row
    overall = summary[(summary["condition"] == "all") & (summary["severity"] == "all")].iloc[0]
    assert overall["n"] == 36
    assert overall["baseline_correct"] == 4 + 7  # 4 clean + 1 per remaining 7 groups
    assert overall["enhanced_correct"] == 4 + 1 + 14  # 4 clean + 1 blur/mild + 2 per 7 groups
    assert overall["recovered_count"] == 1 + 7  # 1 blur/mild + 1 per 7 groups


def _build_mini_workspace(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    """Create a small valid 2-pilot / 2-test workspace so integration tests run fast."""
    raw_cfg = json.loads((REPO_ROOT / "config" / "benchmark.json").read_text(encoding="utf-8"))
    raw_cfg["pilot_count"] = 2
    raw_cfg["test_count"] = 2
    raw_cfg["benchmark_repeats"] = 3
    cfg_path = tmp_path / "config" / "benchmark.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    cfg = load_config(cfg_path)
    pilot_root = tmp_path / "data" / "pilot"
    test_root = tmp_path / "data" / "test"
    lock_path = tmp_path / "config" / "protocol_lock.json"
    results_dir = tmp_path / "results"

    generate_dataset("pilot", pilot_root, cfg)
    freeze_protocol(pilot_root, cfg, lock_path)
    generate_dataset("test", test_root, cfg)
    return cfg_path, pilot_root, test_root, lock_path, results_dir


def test_benchmark_validation_rejects_corrupt_manifest_images_and_lock(tmp_path: Path) -> None:
    cfg_path, pilot_root, test_root, lock_path, results_dir = _build_mini_workspace(tmp_path)
    cfg = load_config(cfg_path)

    # 1. Missing protocol lock fails
    with pytest.raises(ProtocolLockError):
        run_benchmark(test_root, pilot_root, results_dir, cfg, tmp_path / "missing_lock.json")

    # 2. Tampered image bytes fail
    manifest_path = test_root / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    first_img = test_root / rows[0]["image_relpath"]
    orig_bytes = first_img.read_bytes()
    first_img.write_bytes(orig_bytes + b"\x00")
    with pytest.raises(DatasetValidationError, match="hash mismatch"):
        run_benchmark(test_root, pilot_root, results_dir, cfg, lock_path)
    first_img.write_bytes(orig_bytes)

    # 3. Missing image file fails
    first_img.unlink()
    with pytest.raises(DatasetValidationError, match="not found"):
        run_benchmark(test_root, pilot_root, results_dir, cfg, lock_path)
    first_img.write_bytes(orig_bytes)

    # 4. Path traversal in manifest fails
    orig_manifest = manifest_path.read_text(encoding="utf-8")
    tampered = orig_manifest.replace(rows[0]["image_relpath"], "../pilot/manifest.csv", 1)
    manifest_path.write_text(tampered, encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="unsafe|escapes"):
        run_benchmark(test_root, pilot_root, results_dir, cfg, lock_path)

    # 5. Wrong row count fails
    lines = orig_manifest.splitlines()
    manifest_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="rows"):
        run_benchmark(test_root, pilot_root, results_dir, cfg, lock_path)

    # 6. Duplicate sample_id fails
    dup_lines = lines[:-1] + [lines[1]]
    manifest_path.write_text("\n".join(dup_lines) + "\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="duplicate"):
        run_benchmark(test_root, pilot_root, results_dir, cfg, lock_path)

    # 7. Invalid JSON in transform_parameters fails
    bad_rows = [dict(r) for r in rows]
    bad_rows[0]["transform_parameters"] = "{not-json"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(bad_rows)
    with pytest.raises(DatasetValidationError, match="JSON"):
        run_benchmark(test_root, pilot_root, results_dir, cfg, lock_path)

    # 8. Wrong split fails
    wrong_split = orig_manifest.replace(",test,", ",pilot,", 1)
    manifest_path.write_text(wrong_split, encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="split"):
        run_benchmark(test_root, pilot_root, results_dir, cfg, lock_path)

    manifest_path.write_text(orig_manifest, encoding="utf-8")


def test_benchmark_run_publication_preservation_and_hash_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path, pilot_root, test_root, lock_path, results_dir = _build_mini_workspace(tmp_path)
    cfg = load_config(cfg_path)

    # Run a valid benchmark first
    results_csv = run_benchmark(test_root, pilot_root, results_dir, cfg, lock_path)
    assert results_csv == results_dir / "results.csv"
    assert (results_dir / "summary.csv").is_file()
    assert (results_dir / "run_metadata.json").is_file()

    # Validate loaded results via shared dashboard validator
    res_df, sum_df = load_validated_results(
        results_dir, test_root, pilot_root, cfg_path, lock_path
    )
    assert tuple(res_df.columns) == RESULTS_COLUMNS
    assert tuple(sum_df.columns) == SUMMARY_COLUMNS
    assert len(res_df) == 18  # 2 labels * 9 conditions
    assert res_df["sample_id"].is_unique
    assert len(sum_df) == 10

    orig_results_bytes = (results_dir / "results.csv").read_bytes()
    orig_summary_bytes = (results_dir / "summary.csv").read_bytes()
    orig_meta_bytes = (results_dir / "run_metadata.json").read_bytes()

    # Inconsistent repeated decode must fail AND preserve prior valid outputs
    call_counter = {"n": 0}
    orig_decode = benchmark.decode_once

    def _flaky_decode(gray, expected_payload=None):
        call_counter["n"] += 1
        # Allow warm-up call (call 1), then oscillate on first formal test sample
        if call_counter["n"] == 2:
            return DecodeResult(status="correct", decoded_text=expected_payload, result_count=1)
        if call_counter["n"] == 3:
            return DecodeResult(status="unreadable", decoded_text=None, result_count=0)
        return orig_decode(gray, expected_payload=expected_payload)

    monkeypatch.setattr(benchmark, "decode_once", _flaky_decode)
    with pytest.raises(BenchmarkIntegrityError, match="Inconsistent"):
        run_benchmark(test_root, pilot_root, results_dir, cfg, lock_path)

    assert (results_dir / "results.csv").read_bytes() == orig_results_bytes
    assert (results_dir / "summary.csv").read_bytes() == orig_summary_bytes
    assert (results_dir / "run_metadata.json").read_bytes() == orig_meta_bytes

    # Processing exception must also fail and preserve prior valid outputs
    def _crashing_inspect(*args, **kwargs) -> InspectionResult:
        raise RuntimeError("simulated crash")

    monkeypatch.undo()
    monkeypatch.setattr(benchmark, "inspect_image", _crashing_inspect)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_benchmark(test_root, pilot_root, results_dir, cfg, lock_path)

    assert (results_dir / "results.csv").read_bytes() == orig_results_bytes
    assert (results_dir / "summary.csv").read_bytes() == orig_summary_bytes
    assert (results_dir / "run_metadata.json").read_bytes() == orig_meta_bytes

    # Deliberate CSV hash tampering must be rejected by load_validated_results
    monkeypatch.undo()
    (results_dir / "results.csv").write_bytes(orig_results_bytes + b"\n")
    with pytest.raises(ResultsValidationError, match="checksum|SHA-256|hash"):
        load_validated_results(results_dir, test_root, pilot_root, cfg_path, lock_path)
