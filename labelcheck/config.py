"""Configuration loading, validation, and immutable settings for LabelCheck."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

DEFAULT_CONFIG_PATH = Path("config/benchmark.json")
DEFAULT_PROTOCOL_LOCK_PATH = Path("config/protocol_lock.json")

CONDITION_ORDER: tuple[tuple[str, str], ...] = (
    ("clean", "none"),
    ("blur", "mild"),
    ("blur", "severe"),
    ("low_contrast", "mild"),
    ("low_contrast", "severe"),
    ("occlusion", "mild"),
    ("occlusion", "severe"),
    ("rotation", "mild"),
    ("rotation", "severe"),
)

REQUIRED_DEGRADATION_CONDITIONS: tuple[str, ...] = (
    "blur",
    "low_contrast",
    "occlusion",
    "rotation",
)
REQUIRED_SEVERITIES: tuple[str, ...] = ("mild", "severe")


class ConfigValidationError(ValueError):
    """Raised when a benchmark configuration file is missing or invalid."""


def compute_bytes_sha256(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a file's exact bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigValidationError(f"Config field '{name}' must be an integer.")
    if min_value is not None and value < min_value:
        raise ConfigValidationError(
            f"Config field '{name}' must be >= {min_value}, got {value}."
        )
    return value


def _require_float(
    value: Any,
    name: str,
    *,
    min_exclusive: float | None = None,
    min_inclusive: float | None = None,
    max_inclusive: float | None = None,
    max_exclusive: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigValidationError(f"Config field '{name}' must be a finite number.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ConfigValidationError(f"Config field '{name}' must be finite.")
    if min_exclusive is not None and not (fval > min_exclusive):
        raise ConfigValidationError(
            f"Config field '{name}' must be > {min_exclusive}, got {fval}."
        )
    if min_inclusive is not None and not (fval >= min_inclusive):
        raise ConfigValidationError(
            f"Config field '{name}' must be >= {min_inclusive}, got {fval}."
        )
    if max_inclusive is not None and not (fval <= max_inclusive):
        raise ConfigValidationError(
            f"Config field '{name}' must be <= {max_inclusive}, got {fval}."
        )
    if max_exclusive is not None and not (fval < max_exclusive):
        raise ConfigValidationError(
            f"Config field '{name}' must be < {max_exclusive}, got {fval}."
        )
    return fval


@dataclass(frozen=True)
class EnhancementSettings:
    """Immutable parameters for the fixed image-enhancement retry pipeline."""

    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    unsharp_sigma: float = 1.0
    unsharp_alpha: float = 1.5
    unsharp_beta: float = -0.5

    def __post_init__(self) -> None:
        _require_float(self.clahe_clip_limit, "enhancement.clahe_clip_limit", min_exclusive=0.0)
        if (
            not isinstance(self.clahe_tile_grid_size, tuple)
            or len(self.clahe_tile_grid_size) != 2
        ):
            raise ConfigValidationError(
                "enhancement.clahe_tile_grid_size must be a 2-tuple of positive integers."
            )
        gx, gy = self.clahe_tile_grid_size
        _require_int(gx, "enhancement.clahe_tile_grid_size[0]", min_value=1)
        _require_int(gy, "enhancement.clahe_tile_grid_size[1]", min_value=1)
        _require_float(self.unsharp_sigma, "enhancement.unsharp_sigma", min_exclusive=0.0)
        _require_float(self.unsharp_alpha, "enhancement.unsharp_alpha")
        _require_float(self.unsharp_beta, "enhancement.unsharp_beta")


@dataclass(frozen=True)
class BenchmarkConfig:
    """Validated immutable configuration loaded from disk, carrying source SHA-256."""

    seed: int
    barcode_scale: int
    margin_px: int
    pilot_count: int
    test_count: int
    benchmark_repeats: int
    degradations: Mapping[str, Mapping[str, Mapping[str, Any]]]
    enhancement: EnhancementSettings
    config_sha256: str

    def get_degradation_params(self, condition: str, severity: str) -> dict[str, Any]:
        """Return a mutable copy of parameters for a (condition, severity) pair."""
        if condition == "clean" and severity == "none":
            return {}
        if condition not in self.degradations:
            raise ConfigValidationError(f"Unknown degradation condition: {condition!r}")
        severities = self.degradations[condition]
        if severity not in severities:
            raise ConfigValidationError(
                f"Unknown severity {severity!r} for condition {condition!r}"
            )
        return dict(severities[severity])


def _validate_degradations(raw: Any) -> Mapping[str, Mapping[str, Mapping[str, Any]]]:
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config field 'degradations' must be an object.")
    extra_conds = set(raw.keys()) - set(REQUIRED_DEGRADATION_CONDITIONS)
    if extra_conds:
        raise ConfigValidationError(f"Unexpected degradation conditions: {sorted(extra_conds)}")

    frozen_outer: dict[str, Mapping[str, Mapping[str, Any]]] = {}
    for cond in REQUIRED_DEGRADATION_CONDITIONS:
        if cond not in raw or not isinstance(raw[cond], dict):
            raise ConfigValidationError(f"Missing or invalid degradation config for '{cond}'.")
        cond_obj = raw[cond]
        extra_sevs = set(cond_obj.keys()) - set(REQUIRED_SEVERITIES)
        if extra_sevs:
            raise ConfigValidationError(
                f"Unexpected severities for '{cond}': {sorted(extra_sevs)}"
            )
        frozen_inner: dict[str, Mapping[str, Any]] = {}
        for sev in REQUIRED_SEVERITIES:
            if sev not in cond_obj or not isinstance(cond_obj[sev], dict):
                raise ConfigValidationError(
                    f"Missing or invalid parameters for '{cond}.{sev}'."
                )
            p = cond_obj[sev]
            validated: dict[str, Any]
            if cond == "blur":
                sigma = _require_float(
                    p.get("sigma"), f"degradations.blur.{sev}.sigma", min_exclusive=0.0
                )
                validated = {"sigma": sigma}
            elif cond == "low_contrast":
                factor = _require_float(
                    p.get("factor"),
                    f"degradations.low_contrast.{sev}.factor",
                    min_exclusive=0.0,
                    max_inclusive=1.0,
                )
                midpoint = _require_float(
                    p.get("midpoint", 127.5),
                    f"degradations.low_contrast.{sev}.midpoint",
                    min_inclusive=0.0,
                    max_inclusive=255.0,
                )
                validated = {"factor": factor, "midpoint": midpoint}
            elif cond == "occlusion":
                frac = _require_float(
                    p.get("width_fraction"),
                    f"degradations.occlusion.{sev}.width_fraction",
                    min_exclusive=0.0,
                    max_exclusive=1.0,
                )
                validated = {"width_fraction": frac}
            elif cond == "rotation":
                angle = _require_float(
                    p.get("angle_deg"),
                    f"degradations.rotation.{sev}.angle_deg",
                    min_exclusive=0.0,
                    max_exclusive=90.0,
                )
                validated = {"angle_deg": angle}
            else:  # pragma: no cover
                raise ConfigValidationError(f"Unsupported condition: {cond}")
            frozen_inner[sev] = MappingProxyType(validated)

        # Ensure severe is strictly stronger than mild for each condition
        if cond == "blur":
            if frozen_inner["severe"]["sigma"] <= frozen_inner["mild"]["sigma"]:
                raise ConfigValidationError("blur.severe.sigma must exceed blur.mild.sigma.")
        elif cond == "low_contrast":
            if frozen_inner["severe"]["factor"] >= frozen_inner["mild"]["factor"]:
                raise ConfigValidationError(
                    "low_contrast.severe.factor must be smaller than low_contrast.mild.factor."
                )
        elif cond == "occlusion":
            if frozen_inner["severe"]["width_fraction"] <= frozen_inner["mild"]["width_fraction"]:
                raise ConfigValidationError(
                    "occlusion.severe.width_fraction must exceed occlusion.mild.width_fraction."
                )
        elif cond == "rotation":
            if frozen_inner["severe"]["angle_deg"] <= frozen_inner["mild"]["angle_deg"]:
                raise ConfigValidationError(
                    "rotation.severe.angle_deg must exceed rotation.mild.angle_deg."
                )

        frozen_outer[cond] = MappingProxyType(frozen_inner)

    return MappingProxyType(frozen_outer)


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> BenchmarkConfig:
    """Load and validate a benchmark configuration JSON file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigValidationError(f"Configuration file not found: {cfg_path}")

    raw_bytes = cfg_path.read_bytes()
    config_sha256 = compute_bytes_sha256(raw_bytes)
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigValidationError(f"Invalid JSON in configuration file {cfg_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigValidationError("Configuration root must be a JSON object.")

    seed = _require_int(data.get("seed"), "seed", min_value=0)
    barcode_scale = _require_int(data.get("barcode_scale"), "barcode_scale", min_value=1)
    margin_px = _require_int(data.get("margin_px"), "margin_px", min_value=32)
    pilot_count = _require_int(data.get("pilot_count"), "pilot_count", min_value=1)
    test_count = _require_int(data.get("test_count"), "test_count", min_value=1)
    benchmark_repeats = _require_int(
        data.get("benchmark_repeats"), "benchmark_repeats", min_value=1
    )

    degradations = _validate_degradations(data.get("degradations"))

    enh_raw = data.get("enhancement")
    if not isinstance(enh_raw, dict):
        raise ConfigValidationError("Config field 'enhancement' must be an object.")
    tile_raw = enh_raw.get("clahe_tile_grid_size")
    if not isinstance(tile_raw, list) or len(tile_raw) != 2:
        raise ConfigValidationError(
            "Config field 'enhancement.clahe_tile_grid_size' must be a 2-element list."
        )
    enhancement = EnhancementSettings(
        clahe_clip_limit=_require_float(
            enh_raw.get("clahe_clip_limit"),
            "enhancement.clahe_clip_limit",
            min_exclusive=0.0,
        ),
        clahe_tile_grid_size=(
            _require_int(tile_raw[0], "enhancement.clahe_tile_grid_size[0]", min_value=1),
            _require_int(tile_raw[1], "enhancement.clahe_tile_grid_size[1]", min_value=1),
        ),
        unsharp_sigma=_require_float(
            enh_raw.get("unsharp_sigma"),
            "enhancement.unsharp_sigma",
            min_exclusive=0.0,
        ),
        unsharp_alpha=_require_float(enh_raw.get("unsharp_alpha"), "enhancement.unsharp_alpha"),
        unsharp_beta=_require_float(enh_raw.get("unsharp_beta"), "enhancement.unsharp_beta"),
    )

    return BenchmarkConfig(
        seed=seed,
        barcode_scale=barcode_scale,
        margin_px=margin_px,
        pilot_count=pilot_count,
        test_count=test_count,
        benchmark_repeats=benchmark_repeats,
        degradations=degradations,
        enhancement=enhancement,
        config_sha256=config_sha256,
    )
