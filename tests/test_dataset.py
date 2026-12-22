from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from labelcheck.config import CONDITION_ORDER, load_config
from labelcheck.dataset import (
    DatasetError,
    DatasetValidationError,
    ProtocolLockError,
    freeze_protocol,
    generate_dataset,
    validate_manifest,
    verify_protocol_lock,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_manifest_rows(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_generate_pilot_and_test_structure_and_disjoint_ids(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "config" / "benchmark.json")

    pilot_root = tmp_path / "pilot"
    test_root = tmp_path / "test"

    pilot_manifest = generate_dataset("pilot", pilot_root, cfg)
    test_manifest = generate_dataset("test", test_root, cfg)

    pilot_rows = _read_manifest_rows(pilot_manifest)
    test_rows = _read_manifest_rows(test_manifest)

    assert len(pilot_rows) == 36
    assert len(test_rows) == 180

    pilot_ids = {r["label_id"] for r in pilot_rows}
    test_ids = {r["label_id"] for r in test_rows}
    assert pilot_ids == {f"LC-PILOT-{i:04d}" for i in range(1, 5)}
    assert test_ids == {f"LC-TEST-{i:04d}" for i in range(1, 21)}
    assert pilot_ids.isdisjoint(test_ids)

    # Check unique sample_ids, exact condition counts, contained paths, existing files, valid JSON
    assert len({r["sample_id"] for r in pilot_rows}) == 36
    assert len({r["sample_id"] for r in test_rows}) == 180

    group_counts: dict[tuple[str, str], int] = {}
    for row in test_rows:
        key = (row["condition"], row["severity"])
        group_counts[key] = group_counts.get(key, 0) + 1
        assert row["expected_payload"] == row["label_id"]
        assert row["config_sha256"] == cfg.config_sha256
        rel = Path(row["image_relpath"])
        assert not rel.is_absolute()
        resolved = (test_root / rel).resolve()
        assert resolved.is_relative_to(test_root.resolve())
        assert resolved.is_file()
        parsed_params = json.loads(row["transform_parameters"])
        assert isinstance(parsed_params, dict)

    assert set(group_counts.keys()) == set(CONDITION_ORDER)
    assert all(count == 20 for count in group_counts.values())

    # Full manifest validation including byte hashes
    validate_manifest(pilot_root, "pilot", cfg, verify_image_hashes=True)
    validate_manifest(test_root, "test", cfg, verify_image_hashes=True)


def test_generation_is_byte_deterministic_across_fresh_directories(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "config" / "benchmark.json")
    dir_a = tmp_path / "run_a" / "pilot"
    dir_b = tmp_path / "run_b" / "pilot"

    manifest_a = generate_dataset("pilot", dir_a, cfg)
    manifest_b = generate_dataset("pilot", dir_b, cfg)

    assert manifest_a.read_bytes() == manifest_b.read_bytes()

    rows_a = _read_manifest_rows(manifest_a)
    rows_b = _read_manifest_rows(manifest_b)
    assert [r["image_sha256"] for r in rows_a] == [r["image_sha256"] for r in rows_b]

    for row in rows_a:
        bytes_a = (dir_a / row["image_relpath"]).read_bytes()
        bytes_b = (dir_b / row["image_relpath"]).read_bytes()
        assert bytes_a == bytes_b


def test_overwrite_refused_without_force_and_allowed_with_force(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "config" / "benchmark.json")
    pilot_root = tmp_path / "pilot"

    generate_dataset("pilot", pilot_root, cfg)
    with pytest.raises(DatasetError, match="already exists|force"):
        generate_dataset("pilot", pilot_root, cfg, force=False)

    # With force=True it replaces cleanly
    manifest_path = generate_dataset("pilot", pilot_root, cfg, force=True)
    assert manifest_path.is_file()


def test_protocol_lock_idempotency_and_mismatch_rejection(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "config" / "benchmark.json")
    pilot_root = tmp_path / "data" / "pilot"
    lock_path = tmp_path / "config" / "protocol_lock.json"

    generate_dataset("pilot", pilot_root, cfg)

    lock1 = freeze_protocol(pilot_root, cfg, lock_path)
    assert lock_path.is_file()
    assert lock1["config_sha256"] == cfg.config_sha256
    assert lock1["pilot_sample_count"] == 36

    # Re-freezing with identical pilot and config is idempotent
    lock2 = freeze_protocol(pilot_root, cfg, lock_path)
    assert lock2 == lock1

    # Verification succeeds with matching config
    verify_protocol_lock(lock_path, cfg, pilot_root)

    # Modified config must fail both freeze and verify
    mod_cfg_path = tmp_path / "modified.json"
    raw = json.loads((REPO_ROOT / "config" / "benchmark.json").read_text(encoding="utf-8"))
    raw["seed"] = 999999
    mod_cfg_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    mod_cfg = load_config(mod_cfg_path)

    with pytest.raises(ProtocolLockError):
        verify_protocol_lock(lock_path, mod_cfg, pilot_root)

    with pytest.raises((ProtocolLockError, DatasetValidationError)):
        freeze_protocol(pilot_root, mod_cfg, lock_path)


def test_cli_formal_generate_requires_valid_lock_and_matching_config(tmp_path: Path) -> None:
    cfg_path = tmp_path / "benchmark.json"
    cfg_path.write_bytes((REPO_ROOT / "config" / "benchmark.json").read_bytes())
    data_dir = tmp_path / "data"
    lock_path = tmp_path / "protocol_lock.json"

    def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "labelcheck", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )

    # Formal generate without lock must fail non-zero
    res_no_lock = _run_cli(
        "generate",
        "--split",
        "test",
        "--config",
        str(cfg_path),
        "--data-dir",
        str(data_dir),
        "--lock-path",
        str(lock_path),
    )
    assert res_no_lock.returncode != 0

    # Generate pilot, freeze, then modify config -> formal generate must fail
    res_pilot = _run_cli(
        "generate",
        "--split",
        "pilot",
        "--config",
        str(cfg_path),
        "--data-dir",
        str(data_dir),
        "--lock-path",
        str(lock_path),
    )
    assert res_pilot.returncode == 0, res_pilot.stderr

    res_freeze = _run_cli(
        "freeze",
        "--config",
        str(cfg_path),
        "--data-dir",
        str(data_dir),
        "--lock-path",
        str(lock_path),
    )
    assert res_freeze.returncode == 0, res_freeze.stderr

    # Modify config after freeze
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw["degradations"]["blur"]["severe"]["sigma"] = 4.5
    cfg_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    res_mod = _run_cli(
        "generate",
        "--split",
        "test",
        "--config",
        str(cfg_path),
        "--data-dir",
        str(data_dir),
        "--lock-path",
        str(lock_path),
    )
    assert res_mod.returncode != 0
