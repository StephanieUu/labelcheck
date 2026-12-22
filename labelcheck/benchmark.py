"""Controlled benchmark runner, grouped summary aggregation, and integrity verification."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from labelcheck.config import (
    CONDITION_ORDER,
    BenchmarkConfig,
    compute_file_sha256,
    load_config,
)
from labelcheck.dataset import (
    PROTOCOL_VERSION,
    validate_manifest,
    verify_protocol_lock,
)
from labelcheck.decoding import decode_once, inspect_image
from labelcheck.imaging import image_indicators, load_image

RESULTS_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "label_id",
    "expected_payload",
    "condition",
    "severity",
    "image_relpath",
    "sharpness",
    "contrast",
    "baseline_status",
    "baseline_decoded_text",
    "baseline_ms",
    "enhanced_status",
    "enhanced_decoded_text",
    "enhanced_ms",
    "enhanced_retried",
    "recovered",
)

SUMMARY_COLUMNS: tuple[str, ...] = (
    "condition",
    "severity",
    "n",
    "baseline_correct",
    "baseline_unreadable",
    "baseline_incorrect",
    "baseline_ambiguous",
    "baseline_correct_rate",
    "baseline_median_ms",
    "enhanced_correct",
    "enhanced_unreadable",
    "enhanced_incorrect",
    "enhanced_ambiguous",
    "enhanced_correct_rate",
    "enhanced_median_ms",
    "recovered_count",
)

BENCHMARK_VALID_STATUSES: frozenset[str] = frozenset(
    {"correct", "unreadable", "incorrect", "ambiguous"}
)

DIRECT_DEPENDENCIES: tuple[str, ...] = (
    "numpy",
    "opencv-python-headless",
    "zxing-cpp",
    "Pillow",
    "pandas",
    "streamlit",
    "pytest",
)


class BenchmarkIntegrityError(RuntimeError):
    """Raised when benchmark execution encounters inconsistent or invalid decoding outcomes."""


class ResultsValidationError(ValueError):
    """Raised when saved benchmark outputs are missing, corrupt, stale, or unreconciled."""


def _collect_dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in DIRECT_DEPENDENCIES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _coerce_bool_series(series: pd.Series, col_name: str) -> pd.Series:
    if series.dtype == bool:
        return series
    mapped = series.map(
        {
            True: True,
            False: False,
            "True": True,
            "False": False,
            "true": True,
            "false": False,
        }
    )
    if mapped.isna().any():
        raise ResultsValidationError(f"Column '{col_name}' contains invalid boolean values.")
    return mapped.astype(bool)


def summarise_results(rows: pd.DataFrame) -> pd.DataFrame:
    """Aggregate row-level benchmark observations into nine condition/severity rows plus overall."""
    if not isinstance(rows, pd.DataFrame) or rows.empty:
        raise ResultsValidationError("Row-level results DataFrame must be non-empty.")

    missing_cols = [c for c in RESULTS_COLUMNS if c not in rows.columns]
    if missing_cols:
        raise ResultsValidationError(f"Row-level results missing required columns: {missing_cols}")

    if not rows["sample_id"].is_unique:
        raise ResultsValidationError("Row-level results contain duplicate sample_id values.")

    for status_col in ("baseline_status", "enhanced_status"):
        invalid = set(rows[status_col].astype(str)) - BENCHMARK_VALID_STATUSES
        if invalid:
            raise ResultsValidationError(
                f"Invalid benchmark status values in '{status_col}': {sorted(invalid)}"
            )

    recovered_bool = _coerce_bool_series(rows["recovered"], "recovered")
    expected_recovered = (rows["baseline_status"] == "unreadable") & (
        rows["enhanced_status"] == "correct"
    )
    if not bool((recovered_bool == expected_recovered).all()):
        raise ResultsValidationError(
            "Column 'recovered' does not match (baseline_status == 'unreadable' and enhanced_status == 'correct')."
        )

    def _agg_slice(condition: str, severity: str, subset: pd.DataFrame) -> dict[str, Any]:
        n = int(len(subset))
        if n == 0:
            raise ResultsValidationError(
                f"Missing benchmark observations for group ({condition}, {severity})."
            )
        b_counts = subset["baseline_status"].value_counts()
        e_counts = subset["enhanced_status"].value_counts()

        b_correct = int(b_counts.get("correct", 0))
        b_unreadable = int(b_counts.get("unreadable", 0))
        b_incorrect = int(b_counts.get("incorrect", 0))
        b_ambiguous = int(b_counts.get("ambiguous", 0))

        e_correct = int(e_counts.get("correct", 0))
        e_unreadable = int(e_counts.get("unreadable", 0))
        e_incorrect = int(e_counts.get("incorrect", 0))
        e_ambiguous = int(e_counts.get("ambiguous", 0))

        if (b_correct + b_unreadable + b_incorrect + b_ambiguous) != n:
            raise ResultsValidationError(
                f"Baseline status counts do not sum to n={n} for ({condition}, {severity})."
            )
        if (e_correct + e_unreadable + e_incorrect + e_ambiguous) != n:
            raise ResultsValidationError(
                f"Enhanced status counts do not sum to n={n} for ({condition}, {severity})."
            )

        rec_count = int(
            ((subset["baseline_status"] == "unreadable") & (subset["enhanced_status"] == "correct")).sum()
        )
        return {
            "condition": condition,
            "severity": severity,
            "n": n,
            "baseline_correct": b_correct,
            "baseline_unreadable": b_unreadable,
            "baseline_incorrect": b_incorrect,
            "baseline_ambiguous": b_ambiguous,
            "baseline_correct_rate": b_correct / n,
            "baseline_median_ms": float(subset["baseline_ms"].astype(float).median()),
            "enhanced_correct": e_correct,
            "enhanced_unreadable": e_unreadable,
            "enhanced_incorrect": e_incorrect,
            "enhanced_ambiguous": e_ambiguous,
            "enhanced_correct_rate": e_correct / n,
            "enhanced_median_ms": float(subset["enhanced_ms"].astype(float).median()),
            "recovered_count": rec_count,
        }

    summary_rows: list[dict[str, Any]] = []
    for cond, sev in CONDITION_ORDER:
        subset = rows[(rows["condition"] == cond) & (rows["severity"] == sev)]
        summary_rows.append(_agg_slice(cond, sev, subset))

    summary_rows.append(_agg_slice("all", "all", rows))
    return pd.DataFrame(summary_rows, columns=list(SUMMARY_COLUMNS))


def _run_timed_baseline(
    gray: np.ndarray,
    expected_payload: str,
    repeats: int,
    sample_id: str,
):
    durations_ns: list[int] = []
    first_result = None
    for rep in range(repeats):
        t0 = time.perf_counter_ns()
        res = decode_once(gray, expected_payload=expected_payload)
        dt = time.perf_counter_ns() - t0
        durations_ns.append(dt)
        if first_result is None:
            first_result = res
        elif res != first_result:
            raise BenchmarkIntegrityError(
                f"Inconsistent baseline decode across repeats for {sample_id}: "
                f"repeat 0={first_result}, repeat {rep}={res}."
            )
    assert first_result is not None
    median_ms = float(statistics.median(durations_ns)) / 1_000_000.0
    return first_result, median_ms


def _run_timed_enhanced(
    gray: np.ndarray,
    expected_payload: str,
    config: BenchmarkConfig,
    repeats: int,
    sample_id: str,
):
    durations_ns: list[int] = []
    first_signature = None
    first_result = None
    for rep in range(repeats):
        t0 = time.perf_counter_ns()
        res = inspect_image(gray, expected_payload=expected_payload, settings=config.enhancement)
        dt = time.perf_counter_ns() - t0
        durations_ns.append(dt)
        sig = (res.baseline, res.final, res.retried)
        if first_signature is None:
            first_signature = sig
            first_result = res
        elif sig != first_signature:
            raise BenchmarkIntegrityError(
                f"Inconsistent enhanced decode across repeats for {sample_id}: "
                f"repeat 0={first_signature}, repeat {rep}={sig}."
            )
    assert first_result is not None
    median_ms = float(statistics.median(durations_ns)) / 1_000_000.0
    return first_result, median_ms


def run_benchmark(
    test_root: Path,
    pilot_root: Path,
    results_dir: Path,
    config: BenchmarkConfig,
    protocol_lock_path: Path,
) -> Path:
    """Validate frozen protocol and manifests, run timed pipelines, and atomically publish outputs."""
    test_dir = Path(test_root)
    pilot_dir = Path(pilot_root)
    out_dir = Path(results_dir)
    lock_file = Path(protocol_lock_path)

    # 1. Hard validation before warm-up or computation
    verify_protocol_lock(
        lock_file,
        config,
        pilot_dir,
        verify_pilot_image_hashes=True,
    )
    pilot_rows = validate_manifest(pilot_dir, "pilot", config, verify_image_hashes=True)
    test_rows = validate_manifest(test_dir, "test", config, verify_image_hashes=True)

    # 2. Small warm-up outside reported timing using a clean pilot image
    warmup_row = next(
        r for r in pilot_rows if r["condition"] == "clean" and r["severity"] == "none"
    )
    warmup_gray = load_image(pilot_dir / warmup_row["image_relpath"])
    decode_once(warmup_gray, expected_payload=warmup_row["expected_payload"])
    inspect_image(
        warmup_gray,
        expected_payload=warmup_row["expected_payload"],
        settings=config.enhancement,
    )

    # 3. Execute independent timed runs on every formal test sample
    observations: list[dict[str, Any]] = []
    for row in test_rows:
        sample_id = row["sample_id"]
        payload = row["expected_payload"]
        img_path = test_dir / row["image_relpath"]

        # Load and compute diagnostic indicators outside decoding timing
        gray = load_image(img_path)
        indicators = image_indicators(gray)

        base_res, base_ms = _run_timed_baseline(
            gray, payload, config.benchmark_repeats, sample_id
        )
        enh_res, enh_ms = _run_timed_enhanced(
            gray, payload, config, config.benchmark_repeats, sample_id
        )

        if base_res.status not in BENCHMARK_VALID_STATUSES:
            raise BenchmarkIntegrityError(
                f"Invalid baseline benchmark status {base_res.status!r} for {sample_id}."
            )
        if enh_res.final.status not in BENCHMARK_VALID_STATUSES:
            raise BenchmarkIntegrityError(
                f"Invalid enhanced benchmark status {enh_res.final.status!r} for {sample_id}."
            )

        if row["condition"] == "clean" and row["severity"] == "none":
            if base_res.status != "correct" or enh_res.final.status != "correct":
                raise BenchmarkIntegrityError(
                    f"Formal clean sample {sample_id} failed exact decoding: "
                    f"baseline={base_res.status!r}, enhanced={enh_res.final.status!r}."
                )

        recovered = (base_res.status == "unreadable") and (enh_res.final.status == "correct")

        observations.append(
            {
                "sample_id": sample_id,
                "label_id": row["label_id"],
                "expected_payload": payload,
                "condition": row["condition"],
                "severity": row["severity"],
                "image_relpath": row["image_relpath"],
                "sharpness": round(indicators.sharpness, 6),
                "contrast": round(indicators.contrast, 6),
                "baseline_status": base_res.status,
                "baseline_decoded_text": base_res.decoded_text or "",
                "baseline_ms": round(base_ms, 6),
                "enhanced_status": enh_res.final.status,
                "enhanced_decoded_text": enh_res.final.decoded_text or "",
                "enhanced_ms": round(enh_ms, 6),
                "enhanced_retried": bool(enh_res.retried),
                "recovered": bool(recovered),
            }
        )

    results_df = pd.DataFrame(observations, columns=list(RESULTS_COLUMNS))
    summary_df = summarise_results(results_df)

    # 4. Stage all three output files in a temporary directory and verify before publishing
    out_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = out_dir / f".staging-{uuid.uuid4().hex[:12]}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        staged_results = staging_dir / "results.csv"
        staged_summary = staging_dir / "summary.csv"
        staged_meta = staging_dir / "run_metadata.json"

        results_df.to_csv(staged_results, index=False, encoding="utf-8", lineterminator="\n")
        summary_df.to_csv(staged_summary, index=False, encoding="utf-8", lineterminator="\n")

        metadata = {
            "protocol_version": PROTOCOL_VERSION,
            "config_sha256": config.config_sha256,
            "protocol_lock_sha256": compute_file_sha256(lock_file),
            "pilot_manifest_sha256": compute_file_sha256(pilot_dir / "manifest.csv"),
            "test_manifest_sha256": compute_file_sha256(test_dir / "manifest.csv"),
            "results_csv_sha256": compute_file_sha256(staged_results),
            "summary_csv_sha256": compute_file_sha256(staged_summary),
            "seed": config.seed,
            "python_version": sys.version.split()[0],
            "dependencies": _collect_dependency_versions(),
            "formal_sample_count": int(len(results_df)),
            "benchmark_repeats": config.benchmark_repeats,
            "run_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "platform": platform.platform(),
        }
        staged_meta.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        # Verify staged outputs reconcile cleanly before replacing published outputs
        _validate_results_bundle(
            results_dir=staging_dir,
            test_root=test_dir,
            pilot_root=pilot_dir,
            config=config,
            protocol_lock_path=lock_file,
        )

        # Publish the three validated files together
        os.replace(staged_results, out_dir / "results.csv")
        os.replace(staged_summary, out_dir / "summary.csv")
        os.replace(staged_meta, out_dir / "run_metadata.json")
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return out_dir / "results.csv"


def load_run_metadata(results_dir: Path) -> dict[str, Any]:
    """Read run_metadata.json from results_dir."""
    meta_path = Path(results_dir) / "run_metadata.json"
    if not meta_path.is_file():
        raise ResultsValidationError(f"Benchmark metadata file not found: {meta_path}")
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResultsValidationError(f"Could not parse {meta_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ResultsValidationError(f"Invalid metadata format in {meta_path}.")
    return data


def _validate_results_bundle(
    *,
    results_dir: Path,
    test_root: Path,
    pilot_root: Path,
    config: BenchmarkConfig,
    protocol_lock_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    res_dir = Path(results_dir)
    results_csv = res_dir / "results.csv"
    summary_csv = res_dir / "summary.csv"
    metadata_json = res_dir / "run_metadata.json"

    for p in (results_csv, summary_csv, metadata_json):
        if not p.is_file():
            raise ResultsValidationError(f"Missing required benchmark output file: {p}")

    metadata = load_run_metadata(res_dir)

    # Verify protocol lock & manifests against current config (without re-hashing every PNG)
    try:
        verify_protocol_lock(
            protocol_lock_path,
            config,
            pilot_root,
            verify_pilot_image_hashes=False,
        )
    except Exception as exc:
        raise ResultsValidationError(f"Protocol lock verification failed: {exc}") from exc

    test_manifest = Path(test_root) / "manifest.csv"
    pilot_manifest = Path(pilot_root) / "manifest.csv"
    if not test_manifest.is_file():
        raise ResultsValidationError(f"Test manifest not found: {test_manifest}")
    if not pilot_manifest.is_file():
        raise ResultsValidationError(f"Pilot manifest not found: {pilot_manifest}")

    # Verify all recorded SHA-256 hashes
    expected_hashes = {
        "config_sha256": config.config_sha256,
        "protocol_lock_sha256": compute_file_sha256(protocol_lock_path),
        "pilot_manifest_sha256": compute_file_sha256(pilot_manifest),
        "test_manifest_sha256": compute_file_sha256(test_manifest),
        "results_csv_sha256": compute_file_sha256(results_csv),
        "summary_csv_sha256": compute_file_sha256(summary_csv),
    }
    for key, actual_hash in expected_hashes.items():
        recorded = metadata.get(key)
        if recorded != actual_hash:
            raise ResultsValidationError(
                f"Benchmark integrity checksum mismatch for '{key}' "
                f"(recorded={recorded!r}, current={actual_hash!r}). "
                "Re-run 'python -m labelcheck benchmark' to regenerate consistent outputs."
            )

    if metadata.get("seed") != config.seed:
        raise ResultsValidationError(
            f"Metadata seed ({metadata.get('seed')!r}) does not match config ({config.seed!r})."
        )

    try:
        results_df = pd.read_csv(
            results_csv,
            encoding="utf-8",
            keep_default_na=False,
            dtype={
                "sample_id": str,
                "label_id": str,
                "expected_payload": str,
                "condition": str,
                "severity": str,
                "image_relpath": str,
                "baseline_status": str,
                "baseline_decoded_text": str,
                "enhanced_status": str,
                "enhanced_decoded_text": str,
            },
        )
        summary_df = pd.read_csv(
            summary_csv,
            encoding="utf-8",
            keep_default_na=False,
            dtype={"condition": str, "severity": str},
        )
    except Exception as exc:
        raise ResultsValidationError(f"Failed to read benchmark CSV files: {exc}") from exc

    if tuple(results_df.columns) != RESULTS_COLUMNS:
        raise ResultsValidationError(
            f"results.csv columns mismatch: expected {RESULTS_COLUMNS}, got {tuple(results_df.columns)}"
        )
    if tuple(summary_df.columns) != SUMMARY_COLUMNS:
        raise ResultsValidationError(
            f"summary.csv columns mismatch: expected {SUMMARY_COLUMNS}, got {tuple(summary_df.columns)}"
        )

    expected_n = config.test_count * len(CONDITION_ORDER)
    if len(results_df) != expected_n:
        raise ResultsValidationError(
            f"results.csv has {len(results_df)} rows; expected {expected_n}."
        )
    if metadata.get("formal_sample_count") != expected_n:
        raise ResultsValidationError(
            f"Metadata formal_sample_count ({metadata.get('formal_sample_count')!r}) "
            f"does not match expected ({expected_n})."
        )

    results_df["enhanced_retried"] = _coerce_bool_series(
        results_df["enhanced_retried"], "enhanced_retried"
    )
    results_df["recovered"] = _coerce_bool_series(results_df["recovered"], "recovered")

    # Recompute summary from row-level results and verify exact reconciliation
    recomputed = summarise_results(results_df)
    if len(summary_df) != len(recomputed):
        raise ResultsValidationError(
            f"summary.csv has {len(summary_df)} rows; expected {len(recomputed)}."
        )

    int_cols = (
        "n",
        "baseline_correct",
        "baseline_unreadable",
        "baseline_incorrect",
        "baseline_ambiguous",
        "enhanced_correct",
        "enhanced_unreadable",
        "enhanced_incorrect",
        "enhanced_ambiguous",
        "recovered_count",
    )
    float_cols = (
        "baseline_correct_rate",
        "baseline_median_ms",
        "enhanced_correct_rate",
        "enhanced_median_ms",
    )

    for col in ("condition", "severity"):
        if list(summary_df[col]) != list(recomputed[col]):
            raise ResultsValidationError(f"summary.csv '{col}' ordering does not reconcile.")
    for col in int_cols:
        if list(summary_df[col].astype(int)) != list(recomputed[col].astype(int)):
            raise ResultsValidationError(f"summary.csv '{col}' counts do not reconcile with results.csv.")
    for col in float_cols:
        if not np.allclose(
            summary_df[col].astype(float).to_numpy(),
            recomputed[col].astype(float).to_numpy(),
            rtol=1e-9,
            atol=1e-9,
        ):
            raise ResultsValidationError(f"summary.csv '{col}' values do not reconcile with results.csv.")

    return results_df, summary_df, metadata


def load_validated_results(
    results_dir: Path,
    test_root: Path,
    pilot_root: Path,
    config_path: Path,
    protocol_lock_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate saved benchmark outputs against current config, lock, manifests, and CSV checksums."""
    config = load_config(config_path)
    results_df, summary_df, _ = _validate_results_bundle(
        results_dir=results_dir,
        test_root=test_root,
        pilot_root=pilot_root,
        config=config,
        protocol_lock_path=protocol_lock_path,
    )
    return results_df, summary_df
