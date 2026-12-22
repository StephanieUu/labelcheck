"""Deterministic synthetic Code 128 dataset generation, manifest validation, and protocol lock."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

from labelcheck.config import (
    CONDITION_ORDER,
    BenchmarkConfig,
    compute_bytes_sha256,
    compute_file_sha256,
)
from labelcheck.decoding import decode_once
from labelcheck.imaging import (
    apply_degradation_with_metadata,
    generate_code128_image,
    load_image,
)

MANIFEST_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "split",
    "label_id",
    "expected_payload",
    "condition",
    "severity",
    "image_relpath",
    "seed",
    "transform_parameters",
    "config_sha256",
    "image_sha256",
)

VALID_SPLITS: frozenset[str] = frozenset({"pilot", "test"})
PROTOCOL_VERSION: str = "v1"


class DatasetError(RuntimeError):
    """Raised when dataset generation fails or refuses accidental overwrite."""


class DatasetValidationError(ValueError):
    """Raised when a dataset manifest or generated image fails integrity checks."""


class ProtocolLockError(RuntimeError):
    """Raised when the protocol lock is missing, mismatched, or would be overwritten."""


def derive_sample_seed(
    base_seed: int, split: str, payload: str, condition: str, severity: str
) -> int:
    """Derive a deterministic 64-bit integer seed from stable sample identity using SHA-256."""
    material = f"{base_seed}|{split}|{payload}|{condition}|{severity}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def expected_label_ids(split: str, config: BenchmarkConfig) -> list[str]:
    """Return the exact ordered list of synthetic label IDs for a split."""
    if split == "pilot":
        return [f"LC-PILOT-{i:04d}" for i in range(1, config.pilot_count + 1)]
    if split == "test":
        return [f"LC-TEST-{i:04d}" for i in range(1, config.test_count + 1)]
    raise ValueError(f"Unsupported split {split!r}. Expected 'pilot' or 'test'.")


def _encode_deterministic_png(arr) -> bytes:
    """Serialize a 2-D uint8 grayscale array into deterministic PNG bytes."""
    import io

    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=6, optimize=False)
    return buf.getvalue()


def generate_dataset(
    split: str,
    output_root: Path,
    config: BenchmarkConfig,
    force: bool = False,
) -> Path:
    """Generate a deterministic pilot or test dataset split and return its manifest path."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split {split!r}. Expected 'pilot' or 'test'.")

    dest_root = Path(output_root)
    if dest_root.exists():
        if not dest_root.is_dir():
            raise DatasetError(f"Output path exists and is not a directory: {dest_root}")
        if any(dest_root.iterdir()) and not force:
            raise DatasetError(
                f"Output directory '{dest_root}' already exists and is non-empty. "
                "Pass --force to overwrite."
            )

    dest_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = dest_root.parent / f".{dest_root.name}.staging-{uuid.uuid4().hex[:12]}"
    images_dir = staging_root / "images"

    try:
        images_dir.mkdir(parents=True, exist_ok=False)
        rows: list[dict[str, str]] = []
        label_ids = expected_label_ids(split, config)

        for label_id in label_ids:
            payload = label_id
            clean_gray = generate_code128_image(
                payload,
                scale=config.barcode_scale,
                margin_px=config.margin_px,
            )

            for condition, severity in CONDITION_ORDER:
                sample_id = f"{label_id}__{condition}_{severity}"
                sample_seed = derive_sample_seed(
                    config.seed, split, payload, condition, severity
                )
                params = config.get_degradation_params(condition, severity)
                degraded_gray, realized_params = apply_degradation_with_metadata(
                    clean_gray, condition, severity, params, sample_seed
                )

                png_bytes = _encode_deterministic_png(degraded_gray)
                image_sha256 = compute_bytes_sha256(png_bytes)
                relpath = f"images/{sample_id}.png"
                (staging_root / relpath).write_bytes(png_bytes)

                rows.append(
                    {
                        "sample_id": sample_id,
                        "split": split,
                        "label_id": label_id,
                        "expected_payload": payload,
                        "condition": condition,
                        "severity": severity,
                        "image_relpath": relpath,
                        "seed": str(sample_seed),
                        "transform_parameters": json.dumps(
                            realized_params, sort_keys=True, separators=(",", ":")
                        ),
                        "config_sha256": config.config_sha256,
                        "image_sha256": image_sha256,
                    }
                )

        manifest_staging = staging_root / "manifest.csv"
        with manifest_staging.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(MANIFEST_COLUMNS), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)

        # Validate staged dataset completely before publishing
        validate_manifest(staging_root, split, config, verify_image_hashes=True)

        # Publish atomically (replace existing directory if force=True)
        if dest_root.exists():
            shutil.rmtree(dest_root)
        os.replace(staging_root, dest_root)
        return dest_root / "manifest.csv"
    except Exception:
        if staging_root.exists():
            shutil.rmtree(staging_root, ignore_errors=True)
        raise


def validate_manifest(
    split_root: Path,
    expected_split: str,
    config: BenchmarkConfig,
    *,
    verify_image_hashes: bool = True,
) -> list[dict[str, str]]:
    """Validate manifest schema, counts, IDs, paths, config hash, and optional PNG byte hashes."""
    if expected_split not in VALID_SPLITS:
        raise DatasetValidationError(f"Unsupported expected_split: {expected_split!r}")

    root = Path(split_root)
    manifest_path = root / "manifest.csv"
    if not manifest_path.is_file():
        raise DatasetValidationError(f"Manifest file not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise DatasetValidationError(f"Manifest file is empty: {manifest_path}")
        if tuple(reader.fieldnames) != MANIFEST_COLUMNS:
            raise DatasetValidationError(
                f"Manifest columns mismatch in {manifest_path}. "
                f"Expected {MANIFEST_COLUMNS}, got {tuple(reader.fieldnames)}."
            )
        rows = list(reader)

    expected_ids = expected_label_ids(expected_split, config)
    expected_id_set = set(expected_ids)
    expected_group_size = len(expected_ids)
    expected_total = expected_group_size * len(CONDITION_ORDER)

    if len(rows) != expected_total:
        raise DatasetValidationError(
            f"Manifest {manifest_path} has {len(rows)} rows; expected {expected_total}."
        )

    other_split = "test" if expected_split == "pilot" else "pilot"
    forbidden_prefix = "LC-TEST-" if expected_split == "pilot" else "LC-PILOT-"

    resolved_root = root.resolve()
    seen_sample_ids: set[str] = set()
    seen_label_ids: set[str] = set()
    group_counts: dict[tuple[str, str], int] = {pair: 0 for pair in CONDITION_ORDER}

    for idx, row in enumerate(rows, start=1):
        sample_id = row["sample_id"]
        if not sample_id or sample_id in seen_sample_ids:
            raise DatasetValidationError(
                f"Row {idx}: missing or duplicate sample_id {sample_id!r}."
            )
        seen_sample_ids.add(sample_id)

        if row["split"] != expected_split:
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): split is {row['split']!r}, expected {expected_split!r}."
            )

        label_id = row["label_id"]
        if label_id.startswith(forbidden_prefix):
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): contains {other_split} label ID {label_id!r}."
            )
        if label_id not in expected_id_set:
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): unexpected label_id {label_id!r}."
            )
        seen_label_ids.add(label_id)

        if row["expected_payload"] != label_id:
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): expected_payload {row['expected_payload']!r} "
                f"does not match label_id {label_id!r}."
            )

        pair = (row["condition"], row["severity"])
        if pair not in group_counts:
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): invalid (condition, severity) pair {pair!r}."
            )
        group_counts[pair] += 1

        if row["config_sha256"] != config.config_sha256:
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): config_sha256 mismatch "
                f"(manifest has {row['config_sha256']!r}, current config is {config.config_sha256!r})."
            )

        try:
            seed_val = int(row["seed"])
            if seed_val < 0:
                raise ValueError("negative")
        except ValueError as exc:
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): invalid seed {row['seed']!r}."
            ) from exc

        try:
            parsed_params = json.loads(row["transform_parameters"])
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): invalid JSON in transform_parameters: {exc}"
            ) from exc
        if not isinstance(parsed_params, dict):
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): transform_parameters must be a JSON object."
            )

        rel_str = row["image_relpath"]
        if not rel_str:
            raise DatasetValidationError(f"Row {idx} ({sample_id}): empty image_relpath.")
        rel_path = Path(rel_str)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): unsafe image_relpath {rel_str!r}."
            )
        full_path = (resolved_root / rel_path).resolve()
        if not full_path.is_relative_to(resolved_root):
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): image_relpath escapes split root: {rel_str!r}."
            )
        if not full_path.is_file():
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): image file not found at {full_path}."
            )

        recorded_hash = row["image_sha256"]
        if len(recorded_hash) != 64:
            raise DatasetValidationError(
                f"Row {idx} ({sample_id}): malformed image_sha256 {recorded_hash!r}."
            )
        if verify_image_hashes:
            actual_hash = compute_file_sha256(full_path)
            if actual_hash != recorded_hash:
                raise DatasetValidationError(
                    f"Row {idx} ({sample_id}): image byte hash mismatch for {rel_str} "
                    f"(expected {recorded_hash}, got {actual_hash})."
                )

    if seen_label_ids != expected_id_set:
        missing = sorted(expected_id_set - seen_label_ids)
        raise DatasetValidationError(
            f"Manifest {manifest_path} is missing expected label IDs: {missing}"
        )

    for pair, count in group_counts.items():
        if count != expected_group_size:
            raise DatasetValidationError(
                f"Manifest {manifest_path} has {count} rows for {pair}; "
                f"expected {expected_group_size}."
            )

    return rows


def verify_clean_samples(split_root: Path, rows: list[dict[str, str]]) -> int:
    """Verify that every clean sample in rows decodes to its exact expected payload."""
    root = Path(split_root)
    clean_rows = [r for r in rows if r["condition"] == "clean" and r["severity"] == "none"]
    if not clean_rows:
        raise DatasetValidationError("No clean samples found in manifest.")

    for row in clean_rows:
        img_path = root / row["image_relpath"]
        gray = load_image(img_path)
        res = decode_once(gray, expected_payload=row["expected_payload"])
        if res.status != "correct" or res.decoded_text != row["expected_payload"]:
            raise DatasetValidationError(
                f"Clean sample {row['sample_id']} failed exact decoding: "
                f"status={res.status!r}, decoded_text={res.decoded_text!r}, "
                f"expected={row['expected_payload']!r}."
            )
    return len(clean_rows)


def freeze_protocol(
    pilot_root: Path,
    config: BenchmarkConfig,
    lock_path: Path,
) -> dict[str, Any]:
    """Validate pilot dataset and clean cases, then write or verify protocol_lock.json."""
    pilot_dir = Path(pilot_root)
    lock_file = Path(lock_path)

    rows = validate_manifest(pilot_dir, "pilot", config, verify_image_hashes=True)
    verify_clean_samples(pilot_dir, rows)
    pilot_manifest_sha256 = compute_file_sha256(pilot_dir / "manifest.csv")

    lock_payload: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "config_sha256": config.config_sha256,
        "pilot_manifest_sha256": pilot_manifest_sha256,
        "seed": config.seed,
        "pilot_label_count": config.pilot_count,
        "pilot_sample_count": len(rows),
    }

    if lock_file.exists():
        try:
            existing = json.loads(lock_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProtocolLockError(
                f"Existing protocol lock {lock_file} is unreadable or corrupt: {exc}"
            ) from exc
        if existing == lock_payload:
            return existing
        raise ProtocolLockError(
            f"A different protocol lock already exists at {lock_file}. "
            "Refusing to overwrite an existing frozen protocol."
        )

    lock_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_lock = lock_file.parent / f".{lock_file.name}.tmp-{uuid.uuid4().hex[:8]}"
    try:
        tmp_lock.write_text(
            json.dumps(lock_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_lock, lock_file)
    except Exception:
        if tmp_lock.exists():
            tmp_lock.unlink(missing_ok=True)
        raise

    return lock_payload


def verify_protocol_lock(
    lock_path: Path,
    config: BenchmarkConfig,
    pilot_root: Path,
    *,
    verify_pilot_image_hashes: bool = True,
) -> dict[str, Any]:
    """Verify that protocol_lock.json exists and matches the frozen config and pilot dataset."""
    lock_file = Path(lock_path)
    pilot_dir = Path(pilot_root)
    if not lock_file.is_file():
        raise ProtocolLockError(
            f"Protocol lock not found at {lock_file}. "
            "Run 'python -m labelcheck freeze' after validating the pilot split."
        )

    try:
        lock_data = json.loads(lock_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProtocolLockError(f"Invalid protocol lock JSON at {lock_file}: {exc}") from exc

    if not isinstance(lock_data, dict):
        raise ProtocolLockError(f"Protocol lock {lock_file} must be a JSON object.")

    if lock_data.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolLockError(
            f"Unsupported protocol_version in {lock_file}: {lock_data.get('protocol_version')!r}"
        )
    if lock_data.get("config_sha256") != config.config_sha256:
        raise ProtocolLockError(
            "Configuration SHA-256 does not match protocol_lock.json "
            f"(lock={lock_data.get('config_sha256')!r}, current={config.config_sha256!r})."
        )
    if lock_data.get("seed") != config.seed:
        raise ProtocolLockError(
            f"Seed mismatch between protocol lock ({lock_data.get('seed')!r}) "
            f"and config ({config.seed!r})."
        )
    if lock_data.get("pilot_label_count") != config.pilot_count:
        raise ProtocolLockError(
            f"Pilot label count mismatch between protocol lock "
            f"({lock_data.get('pilot_label_count')!r}) and config ({config.pilot_count!r})."
        )
    expected_pilot_samples = config.pilot_count * len(CONDITION_ORDER)
    if lock_data.get("pilot_sample_count") != expected_pilot_samples:
        raise ProtocolLockError(
            f"Pilot sample count mismatch between protocol lock "
            f"({lock_data.get('pilot_sample_count')!r}) and expected ({expected_pilot_samples})."
        )

    pilot_manifest_path = pilot_dir / "manifest.csv"
    if not pilot_manifest_path.is_file():
        raise ProtocolLockError(f"Pilot manifest not found at {pilot_manifest_path}.")

    actual_pilot_manifest_sha = compute_file_sha256(pilot_manifest_path)
    if lock_data.get("pilot_manifest_sha256") != actual_pilot_manifest_sha:
        raise ProtocolLockError(
            "Pilot manifest SHA-256 does not match protocol_lock.json "
            f"(lock={lock_data.get('pilot_manifest_sha256')!r}, "
            f"current={actual_pilot_manifest_sha!r})."
        )

    validate_manifest(
        pilot_dir,
        "pilot",
        config,
        verify_image_hashes=verify_pilot_image_hashes,
    )
    return lock_data
