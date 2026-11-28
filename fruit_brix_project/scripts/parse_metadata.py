"""Stage 1: Centralised metadata extraction and variety harmonisation."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, resolve_path, setup_logger


def load_variety_mapping(mapping_path: Path) -> dict[tuple[str, str], str]:
    """Load (fruit_type, variety_original) -> variety_harmonised mapping."""
    df = pd.read_csv(mapping_path)
    mapping: dict[tuple[str, str], str] = {}
    for _, row in df.iterrows():
        key = (str(row["fruit_type"]).strip(), str(row["variety_original"]).strip())
        mapping[key] = str(row["variety_harmonised"]).strip()
    return mapping


def parse_metadata(config_path: str | Path | None = None) -> dict[str, Any]:
    """Extract and harmonise metadata for every fruit subsample CSV."""
    cfg, root = load_config(config_path)
    logs_dir = resolve_path(cfg["paths"]["logs_dir"], root)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"], root)
    processed_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("parse_metadata", logs_dir)

    mapping_path = resolve_path(cfg["paths"]["variety_mapping_file"], root)
    variety_map = load_variety_mapping(mapping_path)
    fruit_re = re.compile(cfg["parsing"]["fruit_filename_regex"])
    ts_col = cfg["parsing"]["timestamp_column"]

    rows: list[dict[str, Any]] = []
    unmapped_varieties: set[tuple[str, str]] = set()
    unparsed_files: list[str] = []

    for fruit_type, rel_dir in cfg["paths"]["raw_fruit_dirs"].items():
        fdir = resolve_path(rel_dir, root)
        for fpath in sorted(fdir.glob("*.csv")):
            m = fruit_re.match(fpath.name)
            if not m:
                unparsed_files.append(str(fpath))
                logger.error("Filename did not match fruit pattern: %s", fpath.name)
                continue

            df = pd.read_csv(fpath)
            if df.empty:
                unparsed_files.append(str(fpath))
                logger.error("Empty CSV file: %s", fpath.name)
                continue

            fruit_id = m.group("fruit_id")
            subsample_id = m.group("subsample_id")
            fn_variety = m.group("variety")

            # Original variety comes from CSV 'variant' column; preserve verbatim
            if "variant" in df.columns and pd.notna(df["variant"].iloc[0]):
                variety_original = str(df["variant"].iloc[0]).strip()
            else:
                variety_original = fn_variety

            variety_harmonised = variety_map.get((fruit_type, variety_original))
            variety_mapped = variety_harmonised is not None
            if not variety_mapped:
                unmapped_varieties.add((fruit_type, variety_original))
                logger.warning("Unmapped variety: (%s, %s) in %s", fruit_type, variety_original, fpath.name)

            # Check device_id, channel_id, timestamp consistency within file
            dev_vals = df["device_id"].dropna().unique()
            ch_vals = df["channel_id"].dropna().unique()
            ts_vals = df[ts_col].dropna().unique()
            if len(dev_vals) != 1 or len(ch_vals) != 1:
                logger.warning(
                    "Multiple or missing device/channel values in %s: devices=%s, channels=%s",
                    fpath.name, dev_vals, ch_vals,
                )

            device_id = int(dev_vals[0]) if len(dev_vals) >= 1 else None
            channel_id = int(ch_vals[0]) if len(ch_vals) >= 1 else None
            received_at = str(ts_vals[0]) if len(ts_vals) >= 1 else None

            fruit_group_id = f"{fruit_type}_{fruit_id}"
            sample_row_id = f"{fruit_type}__{fruit_id}__{subsample_id}"

            rows.append({
                "sample_row_id": sample_row_id,
                "fruit_type": fruit_type,
                "variety_original": variety_original,
                "variety_harmonised": variety_harmonised,
                "variety_mapped": variety_mapped,
                "variety_from_filename": fn_variety,
                "fruit_id": fruit_id,
                "fruit_group_id": fruit_group_id,
                "subsample_id": subsample_id,
                "source_filename": fpath.name,
                "source_filepath": str(fpath.resolve()),
                "device_id": device_id,
                "channel_id": channel_id,
                "received_at": received_at,
                "raw_sample_id": str(df["sample_id"].iloc[0]) if "sample_id" in df.columns else None,
                "raw_sample_name": str(df["sample_name"].iloc[0]) if "sample_name" in df.columns else None,
                "sub_sample_number": int(df["sub_sample_number"].iloc[0]) if "sub_sample_number" in df.columns else None,
                "submitted_by": str(df["submitted_by"].iloc[0]) if "submitted_by" in df.columns else None,
                "status": str(df["status"].iloc[0]) if "status" in df.columns else None,
            })

    meta_df = pd.DataFrame(rows).sort_values("sample_row_id").reset_index(drop=True)

    # Check duplicate sample_row_id
    dup_ids = meta_df[meta_df["sample_row_id"].duplicated(keep=False)]["sample_row_id"].tolist()
    if dup_ids:
        logger.error("Duplicate sample_row_id detected: %s", dup_ids)
        raise ValueError(f"Duplicate sample_row_id values found: {dup_ids}")

    out_path = processed_dir / "sample_metadata.csv"
    meta_df.to_csv(out_path, index=False)

    logger.info(
        "Metadata parsed: %d subsample rows, %d unique fruit_group_ids, %d unmapped varieties, %d unparsed files",
        len(meta_df),
        meta_df["fruit_group_id"].nunique(),
        len(unmapped_varieties),
        len(unparsed_files),
    )
    return {
        "n_subsamples": len(meta_df),
        "n_unique_fruits": int(meta_df["fruit_group_id"].nunique()),
        "unmapped_varieties": sorted(unmapped_varieties),
        "unparsed_files": unparsed_files,
        "output_path": str(out_path),
    }


if __name__ == "__main__":
    parse_metadata()
