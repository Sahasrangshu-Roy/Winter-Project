"""Stage 0: Inspect raw dataset structure, schema, and potential anomalies."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, resolve_path, setup_logger


def inspect_dataset(config_path: str | Path | None = None) -> dict[str, Any]:
    """Inspect all files in configured raw directories and write inventory + reports."""
    cfg, root = load_config(config_path)
    logs_dir = resolve_path(cfg["paths"]["logs_dir"], root)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"], root)
    reports_dir = resolve_path(cfg["paths"]["reports_dir"], root)
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("inspect_dataset", logs_dir)
    logger.info("Starting dataset inspection...")

    fruit_re = re.compile(cfg["parsing"]["fruit_filename_regex"])
    ref_re = re.compile(cfg["parsing"]["reference_filename_regex"])
    expected_cols = cfg["schema"]["metadata_columns"] + cfg["schema"]["spectral_channels"]
    spectral_cols = cfg["schema"]["spectral_channels"]

    inventory_rows: list[dict[str, Any]] = []
    schema_samples: dict[str, tuple[str, list[str], list[dict[str, Any]]]] = {}
    anomalies: list[str] = []
    column_sets: dict[str, set[str]] = {}

    # Scan fruit directories
    for fruit_type, rel_dir in cfg["paths"]["raw_fruit_dirs"].items():
        fdir = resolve_path(rel_dir, root)
        if not fdir.exists():
            raise FileNotFoundError(f"Configured raw fruit directory does not exist: {fdir}")
        for fpath in sorted(fdir.iterdir()):
            if fpath.is_dir():
                anomalies.append(f"Unexpected subdirectory inside {fruit_type} folder: {fpath}")
                continue
            row = _inspect_single_file(
                fpath=fpath,
                source_group=fruit_type,
                fruit_re=fruit_re,
                ref_re=ref_re,
                expected_cols=expected_cols,
                spectral_cols=spectral_cols,
                is_ref_dir=False,
            )
            inventory_rows.append(row)
            col_sig = row.pop("_col_signature")
            column_sets.setdefault(col_sig, set()).add(row["file_classification"])
            if row["file_classification"] == "fruit_sample" and fruit_type not in schema_samples:
                df_head = pd.read_csv(fpath, nrows=3)
                schema_samples[fruit_type] = (fpath.name, list(df_head.columns), df_head.to_dict(orient="records"))
            if row["anomaly_notes"]:
                anomalies.append(f"{fpath.name}: {row['anomaly_notes']}")

    # Scan reference directory
    ref_dir = resolve_path(cfg["paths"]["raw_reference_dir"], root)
    if not ref_dir.exists():
        raise FileNotFoundError(f"Configured raw reference directory does not exist: {ref_dir}")
    for fpath in sorted(ref_dir.iterdir()):
        if fpath.is_dir():
            anomalies.append(f"Unexpected subdirectory inside reference folder: {fpath}")
            continue
        row = _inspect_single_file(
            fpath=fpath,
            source_group="reference",
            fruit_re=fruit_re,
            ref_re=ref_re,
            expected_cols=expected_cols,
            spectral_cols=spectral_cols,
            is_ref_dir=True,
        )
        inventory_rows.append(row)
        col_sig = row.pop("_col_signature")
        column_sets.setdefault(col_sig, set()).add(row["file_classification"])
        cls_key = row["file_classification"]
        if cls_key in ("white_reference", "dark_reference") and cls_key not in schema_samples:
            df_head = pd.read_csv(fpath, nrows=3)
            schema_samples[cls_key] = (fpath.name, list(df_head.columns), df_head.to_dict(orient="records"))
        if row["anomaly_notes"]:
            anomalies.append(f"{fpath.name}: {row['anomaly_notes']}")

    inv_df = pd.DataFrame(inventory_rows)
    inv_path = processed_dir / "dataset_inventory.csv"
    inv_df.to_csv(inv_path, index=False)

    # Counts summary
    counts = inv_df["file_classification"].value_counts().to_dict()
    n_fruit = int(counts.get("fruit_sample", 0))
    n_white = int(counts.get("white_reference", 0))
    n_dark = int(counts.get("dark_reference", 0))
    n_unknown = int(counts.get("unknown", 0))

    # Write dataset_schema_report.txt
    schema_report_path = reports_dir / "dataset_schema_report.txt"
    with open(schema_report_path, "w", encoding="utf-8") as f:
        f.write("DATASET SCHEMA REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write("1. DISCOVERED COLUMN SIGNATURES\n")
        for idx, (sig, classes) in enumerate(column_sets.items(), 1):
            f.write(f"Signature #{idx} (classifications: {sorted(classes)}):\n  {sig}\n\n")

        f.write("2. CHANNEL-TO-WAVELENGTH MAPPING (from config)\n")
        for ch, wl in cfg["channel_to_wavelength"].items():
            f.write(f"  {ch} -> {wl} nm\n")
        f.write("\n3. REPRESENTATIVE FILE HEADS (first 3 rows)\n")
        for key, (fname, cols, recs) in schema_samples.items():
            f.write(f"\n--- {key}: {fname} ({len(cols)} columns) ---\n")
            f.write(f"Columns: {cols}\n")
            for r_i, rec in enumerate(recs, 1):
                f.write(f"  Row {r_i}: {rec}\n")

    # Write inspection_summary.txt
    summary_path = reports_dir / "inspection_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("DATASET INSPECTION SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Total files scanned: {len(inv_df)}\n")
        f.write(f"  Fruit sample CSVs: {n_fruit}\n")
        f.write(f"  White reference CSVs: {n_white}\n")
        f.write(f"  Dark reference CSVs: {n_dark}\n")
        f.write(f"  Unknown files: {n_unknown}\n\n")

        fruit_sub = inv_df[inv_df["file_classification"] == "fruit_sample"]
        if not fruit_sub.empty:
            f.write("Fruit types:\n")
            for ft, cnt in fruit_sub["fruit_type"].value_counts().items():
                unique_fruits = fruit_sub.loc[fruit_sub["fruit_type"] == ft, "fruit_id"].nunique()
                f.write(f"  {ft}: {cnt} subsample CSVs, {unique_fruits} unique fruit IDs\n")
            f.write(f"\nReadings per fruit file (value counts):\n")
            for n_r, cnt in fruit_sub["n_rows"].value_counts().items():
                f.write(f"  {n_r} rows: {cnt} files\n")

        f.write(f"\nAnomalies / Observations ({len(anomalies)}):\n")
        if anomalies:
            for a in anomalies:
                f.write(f"  - {a}\n")
        else:
            f.write("  None\n")

        f.write("\nAssumptions & Clarifications:\n")
        f.write("  - Channel letters A..L map non-alphabetically to 410..940 nm as configured.\n")
        f.write("  - Timestamp column 'received_at' is ISO-8601 (+05:30) and represents acquisition/upload time.\n")
        f.write("  - Fruit IDs overlap numerically between Guava and Mango (e.g. fruit_0003); fruit_group_id prefixes fruit_type.\n")
        f.write("  - Indian__fruit_0160 (2 subsamples) predates all white references (2026-07-30 < 2026-08-01).\n")
        f.write("  - white_2026-08-01_device_1_channel_1.csv has variant='Dark' in CSV but sub_sample_notes='White ref' and filename 'white_*'.\n")

    logger.info(
        "Inspection complete: %d total files (%d fruit, %d white ref, %d dark ref, %d unknown)",
        len(inv_df), n_fruit, n_white, n_dark, n_unknown,
    )
    return {
        "total_files": len(inv_df),
        "fruit_files": n_fruit,
        "white_refs": n_white,
        "dark_refs": n_dark,
        "unknown_files": n_unknown,
        "inventory_path": str(inv_path),
    }


def _inspect_single_file(
    fpath: Path,
    source_group: str,
    fruit_re: re.Pattern[str],
    ref_re: re.Pattern[str],
    expected_cols: list[str],
    spectral_cols: list[str],
    is_ref_dir: bool,
) -> dict[str, Any]:
    """Inspect a single file without modifying it."""
    base: dict[str, Any] = {
        "filename": fpath.name,
        "filepath": str(fpath.resolve()),
        "file_type": fpath.suffix.lower().lstrip("."),
        "fruit_type": None,
        "variety": None,
        "fruit_id": None,
        "subsample_id": None,
        "device_id": None,
        "channel_id": None,
        "acquisition_timestamp": None,
        "n_rows": None,
        "n_columns": None,
        "file_classification": "unknown",
        "classification_reason": "",
        "missing_non_note_values": 0,
        "duplicate_reading_ids": 0,
        "anomaly_notes": "",
        "_col_signature": "",
    }

    if fpath.suffix.lower() != ".csv":
        base["classification_reason"] = f"Non-CSV extension: {fpath.suffix}"
        base["anomaly_notes"] = base["classification_reason"]
        return base

    try:
        df = pd.read_csv(fpath)
    except Exception as exc:
        base["classification_reason"] = f"Malformed CSV: {exc}"
        base["anomaly_notes"] = base["classification_reason"]
        return base

    base["n_rows"] = int(len(df))
    base["n_columns"] = int(len(df.columns))
    base["_col_signature"] = ",".join(df.columns)

    missing_cols = [c for c in expected_cols if c not in df.columns]
    notes: list[str] = []
    if missing_cols:
        notes.append(f"Missing expected columns: {missing_cols}")

    if "device_id" in df.columns and len(df) > 0:
        base["device_id"] = int(df["device_id"].iloc[0])
    if "channel_id" in df.columns and len(df) > 0:
        base["channel_id"] = int(df["channel_id"].iloc[0])
    if "received_at" in df.columns and len(df) > 0:
        base["acquisition_timestamp"] = str(df["received_at"].iloc[0])

    non_note_cols = [c for c in df.columns if c != "sub_sample_notes"]
    missing_non_note = int(df[non_note_cols].isna().sum().sum())
    base["missing_non_note_values"] = missing_non_note
    if missing_non_note > 0:
        notes.append(f"Missing non-note values: {missing_non_note}")

    if "reading_id" in df.columns:
        dup_rids = int(df["reading_id"].duplicated().sum())
        base["duplicate_reading_ids"] = dup_rids
        if dup_rids > 0:
            notes.append(f"Duplicate reading_id count: {dup_rids}")

    # Check non-positive spectral values
    present_spec = [c for c in spectral_cols if c in df.columns]
    if present_spec:
        spec_num = df[present_spec].apply(pd.to_numeric, errors="coerce")
        non_pos = int((spec_num <= 0).sum().sum())
        if non_pos > 0 and not is_ref_dir:
            notes.append(f"Non-positive spectral values: {non_pos}")

    if is_ref_dir:
        m = ref_re.match(fpath.name)
        if m:
            rtype = m.group("ref_type")
            base["file_classification"] = f"{rtype}_reference"
            base["classification_reason"] = f"Matched reference filename pattern ({rtype})"
            base["fruit_type"] = "Reference"
            if len(df) > 0 and "variant" in df.columns:
                var_val = str(df["variant"].iloc[0])
                if rtype == "white" and var_val.lower() == "dark":
                    notes.append("CSV variant='Dark' on white_* file (sub_sample_notes confirms White ref)")
        else:
            base["classification_reason"] = "In reference dir but filename does not match reference pattern"
            notes.append(base["classification_reason"])
    else:
        m = fruit_re.match(fpath.name)
        if m:
            base["file_classification"] = "fruit_sample"
            base["classification_reason"] = f"Matched fruit filename pattern in {source_group} directory"
            base["fruit_type"] = source_group
            base["variety"] = str(df["variant"].iloc[0]) if ("variant" in df.columns and len(df) > 0) else m.group("variety")
            base["fruit_id"] = m.group("fruit_id")
            base["subsample_id"] = m.group("subsample_id")
            if len(df) != 30:
                notes.append(f"Row count {len(df)} != 30")
        else:
            base["classification_reason"] = f"In {source_group} dir but filename does not match fruit pattern"
            notes.append(base["classification_reason"])

    base["anomaly_notes"] = "; ".join(notes)
    return base


if __name__ == "__main__":
    inspect_dataset()
