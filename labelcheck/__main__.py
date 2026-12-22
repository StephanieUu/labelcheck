"""Command-line interface for LabelCheck dataset generation, protocol freeze, and benchmarking."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from labelcheck.config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_PROTOCOL_LOCK_PATH,
    load_config,
)
from labelcheck.dataset import (
    freeze_protocol,
    generate_dataset,
    validate_manifest,
    verify_clean_samples,
    verify_protocol_lock,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m labelcheck",
        description=(
            "LabelCheck V1 CLI: generate deterministic synthetic Code 128 datasets, "
            "freeze the experimental protocol, and run the controlled benchmark."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser(
        "generate",
        help="Generate deterministic pilot (36 images) or formal test (180 images) split.",
    )
    gen_parser.add_argument(
        "--split",
        required=True,
        choices=("pilot", "test"),
        help="Dataset split to generate.",
    )
    gen_parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to benchmark configuration JSON (default: config/benchmark.json).",
    )
    gen_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root directory for generated dataset splits (default: data).",
    )
    gen_parser.add_argument(
        "--lock-path",
        type=Path,
        default=DEFAULT_PROTOCOL_LOCK_PATH,
        help="Path to protocol lock file (required for --split test).",
    )
    gen_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing non-empty split directory.",
    )

    freeze_parser = subparsers.add_parser(
        "freeze",
        help="Validate the pilot dataset and write config/protocol_lock.json.",
    )
    freeze_parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to benchmark configuration JSON (default: config/benchmark.json).",
    )
    freeze_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root directory containing the pilot split (default: data).",
    )
    freeze_parser.add_argument(
        "--lock-path",
        type=Path,
        default=DEFAULT_PROTOCOL_LOCK_PATH,
        help="Destination path for protocol lock JSON (default: config/protocol_lock.json).",
    )

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Run the formal benchmark comparing baseline and enhanced pipelines.",
    )
    bench_parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to benchmark configuration JSON (default: config/benchmark.json).",
    )
    bench_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root directory containing pilot and test splits (default: data).",
    )
    bench_parser.add_argument(
        "--lock-path",
        type=Path,
        default=DEFAULT_PROTOCOL_LOCK_PATH,
        help="Path to protocol lock JSON (default: config/protocol_lock.json).",
    )
    bench_parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Output directory for results.csv, summary.csv, and run_metadata.json.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)

        if args.command == "generate":
            split: str = args.split
            pilot_root = args.data_dir / "pilot"
            split_root = args.data_dir / split

            if split == "test":
                verify_protocol_lock(
                    args.lock_path,
                    config,
                    pilot_root,
                    verify_pilot_image_hashes=True,
                )

            manifest_path = generate_dataset(
                split=split,
                output_root=split_root,
                config=config,
                force=bool(args.force),
            )
            rows = validate_manifest(split_root, split, config, verify_image_hashes=True)
            clean_ok = verify_clean_samples(split_root, rows)
            print(
                f"Generated {split} split: {len(rows)} images "
                f"({clean_ok} clean verified) -> {manifest_path}"
            )
            return 0

        if args.command == "freeze":
            pilot_root = args.data_dir / "pilot"
            lock_data = freeze_protocol(pilot_root, config, args.lock_path)
            print(
                f"Protocol locked at {args.lock_path} "
                f"(config_sha256={lock_data['config_sha256']}, "
                f"pilot_samples={lock_data['pilot_sample_count']})"
            )
            return 0

        if args.command == "benchmark":
            from labelcheck.benchmark import run_benchmark

            test_root = args.data_dir / "test"
            pilot_root = args.data_dir / "pilot"
            results_csv = run_benchmark(
                test_root=test_root,
                pilot_root=pilot_root,
                results_dir=args.results_dir,
                config=config,
                protocol_lock_path=args.lock_path,
            )
            summary_csv = args.results_dir / "summary.csv"
            metadata_json = args.results_dir / "run_metadata.json"
            print(f"Benchmark complete:")
            print(f"  Row-level results: {results_csv}")
            print(f"  Summary table:     {summary_csv}")
            print(f"  Run metadata:      {metadata_json}")
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
