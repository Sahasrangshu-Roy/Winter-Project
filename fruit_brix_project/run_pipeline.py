"""End-to-end orchestrator for the Fruit Brix data-processing pipeline."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from common import load_config, resolve_path, setup_logger
from inspect_dataset import inspect_dataset
from parse_metadata import parse_metadata
from summarise_samples import summarise_samples
from summarise_references import summarise_references
from match_references import match_references
from build_sample_table import build_sample_table
from quality_checks import quality_checks


def run_pipeline(config_path: str | Path | None = None) -> dict[str, Any]:
    """Execute all 7 pipeline stages sequentially, stopping on any failure."""
    cfg, root = load_config(config_path)
    logs_dir = resolve_path(cfg["paths"]["logs_dir"], root)
    logger = setup_logger("run_pipeline", logs_dir)

    stages = [
        ("0_inspect_dataset", inspect_dataset),
        ("1_parse_metadata", parse_metadata),
        ("2_summarise_samples", summarise_samples),
        ("3_summarise_references", summarise_references),
        ("4_match_references", match_references),
        ("5_build_sample_table", build_sample_table),
        ("6_quality_checks", quality_checks),
    ]

    results: dict[str, Any] = {}
    t0 = time.perf_counter()
    logger.info("=== Starting Fruit Brix Data-Processing Pipeline ===")

    for name, fn in stages:
        st = time.perf_counter()
        logger.info("--- Stage %s ---", name)
        try:
            res = fn(config_path)
            results[name] = res
            logger.info("--- Completed %s in %.2fs ---", name, time.perf_counter() - st)
        except Exception as exc:
            logger.exception("Stage %s FAILED: %s", name, exc)
            raise

    total_time = time.perf_counter() - t0
    logger.info("=== Pipeline completed successfully in %.2fs ===", total_time)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Fruit Brix data-processing pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to project_config.yaml (defaults to config/project_config.yaml)",
    )
    args = parser.parse_args()
    run_pipeline(args.config)


if __name__ == "__main__":
    main()
