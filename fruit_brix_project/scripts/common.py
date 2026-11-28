"""Shared configuration, path resolution, and logging utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "project_config.yaml"


def load_config(config_path: str | Path | None = None) -> tuple[dict[str, Any], Path]:
    """Load YAML configuration and return (config_dict, project_root_path)."""
    cfg_file = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not cfg_file.is_absolute():
        cfg_file = (PROJECT_ROOT / cfg_file).resolve()
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Anchor relative paths to the parent of config/ if config lives in <root>/config/
    root = cfg_file.parent.parent if cfg_file.parent.name == "config" else cfg_file.parent
    return cfg, root


def resolve_path(path_str: str | Path, root: Path) -> Path:
    """Resolve a path relative to project root if not already absolute."""
    p = Path(path_str)
    return p if p.is_absolute() else (root / p).resolve()


def setup_logger(name: str, logs_dir: Path | None = None) -> logging.Logger:
    """Configure a deterministic console + optional file logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if logs_dir is not None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logs_dir / "pipeline.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger
