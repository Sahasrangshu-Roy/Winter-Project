"""Stage 6: Comprehensive quality checks and audit reporting on master_sample_table.csv."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, resolve_path, setup_logger


def quality_checks(config_path: str | Path | None = None) -> dict[str, Any]:
    """Run all integrity checks and write data_quality_report.csv and data_quality_report.txt."""
    cfg, root = load_config(config_path)
    logs_dir = resolve_path(cfg["paths"]["logs_dir"], root)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"], root)
    reports_dir = resolve_path(cfg["paths"]["reports_dir"], root)
    reports_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("quality_checks", logs_dir)

    master = pd.read_csv(processed_dir / "master_sample_table.csv")
    fruit_qc = pd.read_csv(processed_dir / "fruit_level_qc.csv")
    ref_df = pd.read_csv(processed_dir / "reference_summary.csv")
    wavelengths: list[int] = cfg["wavelengths"]
    use_dark = bool(cfg["reference_matching"]["dark_reference"].get("enabled", False))

    metrics: list[dict[str, Any]] = []

    def add_metric(section: str, name: str, value: Any, notes: str = "") -> None:
        metrics.append({"section": section, "metric": name, "value": value, "notes": notes})

    # A. Dataset integrity
    n_rows = int(len(master))
    n_fruits = int(master["fruit_group_id"].nunique())
    n_unique_subsamples = int(master["sample_row_id"].nunique())
    dup_row_ids = int(master["sample_row_id"].duplicated().sum())
    dup_filenames = int(master["source_filename"].duplicated().sum())
    missing_ids = int(master[["sample_row_id", "fruit_group_id", "fruit_id", "subsample_id"]].isna().sum().sum())
    missing_brix = int(master["brix_value"].isna().sum())
    invalid_brix = int((master["brix_value"] <= 0).sum()) if missing_brix < n_rows else 0

    add_metric("dataset_integrity", "master_table_rows", n_rows)
    add_metric("dataset_integrity", "unique_physical_fruits", n_fruits)
    add_metric("dataset_integrity", "unique_subsamples", n_unique_subsamples)
    add_metric("dataset_integrity", "duplicate_sample_row_id", dup_row_ids)
    add_metric("dataset_integrity", "duplicate_source_filenames", dup_filenames)
    add_metric("dataset_integrity", "missing_identifiers", missing_ids)
    add_metric("dataset_integrity", "missing_brix_values", missing_brix)
    add_metric("dataset_integrity", "non_positive_brix_values", invalid_brix)

    # B. Spectral integrity (per channel)
    channel_lines: list[str] = []
    for wl in wavelengths:
        raw_col = f"raw_{wl}"
        wod_col = f"white_od_{wl}"
        raw_s = master[raw_col]
        wod_s = master[wod_col]
        n_raw_miss = int(raw_s.isna().sum())
        n_raw_zero = int((raw_s == 0).sum())
        n_raw_neg = int((raw_s < 0).sum())
        n_wod_miss = int(wod_s.isna().sum())
        n_wod_neg = int((wod_s < 0).sum())

        add_metric("spectral_integrity", f"raw_{wl}_missing", n_raw_miss)
        add_metric("spectral_integrity", f"raw_{wl}_zero", n_raw_zero)
        add_metric("spectral_integrity", f"raw_{wl}_negative", n_raw_neg)
        add_metric("spectral_integrity", f"white_od_{wl}_missing", n_wod_miss)
        add_metric("spectral_integrity", f"white_od_{wl}_negative_valid", n_wod_neg)

        dod_info = ""
        if use_dark and f"dark_white_od_{wl}" in master.columns:
            n_dod_miss = int(master[f"dark_white_od_{wl}"].isna().sum())
            add_metric("spectral_integrity", f"dark_white_od_{wl}_missing", n_dod_miss)
            dod_info = f", dark_od_na={n_dod_miss}"

        channel_lines.append(
            f"  {wl} nm: raw_na={n_raw_miss}, raw<=0={n_raw_zero + n_raw_neg}, "
            f"white_od_na={n_wod_miss}, white_od<0(valid)={n_wod_neg}{dod_info}"
        )

    # C. Reference integrity
    matched_mask = master["white_ref_matched"].astype(bool)
    n_matched = int(matched_mask.sum())
    n_unmatched = int((~matched_mask).sum())
    pct_matched = round(100.0 * n_matched / n_rows, 2) if n_rows else 0.0
    n_refs_used = int(master.loc[matched_mask, "white_ref_id"].nunique())

    m_ts = pd.to_datetime(master.loc[matched_mask, "received_at"])
    r_ts = pd.to_datetime(master.loc[matched_mask, "white_ref_datetime"])
    n_future_refs = int((r_ts > m_ts).sum())
    n_dev_mismatch = int(
        (master.loc[matched_mask, "device_id"] != master.loc[matched_mask, "white_ref_device_id"]).sum()
    )
    n_ch_mismatch = int(
        (master.loc[matched_mask, "channel_id"] != master.loc[matched_mask, "white_ref_channel_id"]).sum()
    )

    white_refs_all = ref_df[ref_df["reference_type"] == "white"]
    n_invalid_ref_int = int((white_refs_all[[f"ref_mean_{wl}" for wl in wavelengths]] <= 0).any(axis=1).sum())

    add_metric("reference_integrity", "white_ref_matched_count", n_matched)
    add_metric("reference_integrity", "white_ref_unmatched_count", n_unmatched)
    add_metric("reference_integrity", "white_ref_matched_pct", pct_matched)
    add_metric("reference_integrity", "white_refs_used_count", n_refs_used)
    add_metric("reference_integrity", "future_white_refs_matched", n_future_refs)
    add_metric("reference_integrity", "device_mismatches", n_dev_mismatch)
    add_metric("reference_integrity", "channel_mismatches", n_ch_mismatch)
    add_metric("reference_integrity", "white_refs_with_nonpos_intensity", n_invalid_ref_int)

    # D. Brix integrity
    n_inconsistent_brix = int((~master["brix_consistent"].astype(bool)).sum())
    n_fruit_brix_conflict = int((~fruit_qc["brix_consistent_across_subsamples"].astype(bool)).sum())
    add_metric("brix_integrity", "brix_min_overall", float(master["brix_value"].min()))
    add_metric("brix_integrity", "brix_max_overall", float(master["brix_value"].max()))
    add_metric("brix_integrity", "subsamples_inconsistent_brix", n_inconsistent_brix)
    add_metric("brix_integrity", "physical_fruits_brix_conflict", n_fruit_brix_conflict)

    # E. Variety integrity
    n_unmapped_var = int((~master["variety_mapped"].astype(bool)).sum())
    add_metric("variety_integrity", "unmapped_variety_rows", n_unmapped_var)
    add_metric("variety_integrity", "unique_original_varieties", int(master["variety_original"].nunique()))
    add_metric("variety_integrity", "unique_harmonised_varieties", int(master["variety_harmonised"].nunique()))

    # F. Reference time-gap analysis
    gaps = master.loc[matched_mask, "white_ref_gap_hours"].dropna()
    gap_stats = {
        "min": float(gaps.min()),
        "p25": float(gaps.quantile(0.25)),
        "median": float(gaps.median()),
        "mean": float(gaps.mean()),
        "p75": float(gaps.quantile(0.75)),
        "p95": float(gaps.quantile(0.95)),
        "max": float(gaps.max()),
        "sd": float(gaps.std(ddof=1)),
    }
    for k, v in gap_stats.items():
        add_metric("reference_time_gap_hours", f"gap_{k}", round(v, 4))

    # Save CSV report
    report_csv_path = reports_dir / "data_quality_report.csv"
    pd.DataFrame(metrics).to_csv(report_csv_path, index=False)

    # Save human-readable TXT report
    report_txt_path = reports_dir / "data_quality_report.txt"
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write("DATA QUALITY ASSURANCE REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write("A. DATASET INTEGRITY\n")
        f.write(f"  Master table rows (subsamples): {n_rows}\n")
        f.write(f"  Unique physical fruits (fruit_group_id): {n_fruits}\n")
        f.write(f"  Duplicate sample_row_id: {dup_row_ids}\n")
        f.write(f"  Duplicate source_filename: {dup_filenames}\n")
        f.write(f"  Missing identifiers: {missing_ids}\n")
        f.write(f"  Missing Brix values: {missing_brix}\n\n")

        f.write("B. REFERENCE INTEGRITY\n")
        f.write(f"  White-ref matched: {n_matched} / {n_rows} ({pct_matched}%)\n")
        f.write(f"  White-ref unmatched: {n_unmatched}\n")
        f.write(f"  Unique white references used: {n_refs_used}\n")
        f.write(f"  Future white refs matched: {n_future_refs} (must be 0)\n")
        f.write(f"  Device mismatches: {n_dev_mismatch} (must be 0)\n")
        f.write(f"  Channel mismatches: {n_ch_mismatch} (must be 0)\n")
        if n_unmatched > 0:
            unm_ids = master.loc[~matched_mask, "sample_row_id"].tolist()
            f.write(f"  Unmatched sample_row_ids: {unm_ids}\n")
        f.write("\n")

        f.write("C. BRIX INTEGRITY BY FRUIT TYPE & HARMONISED VARIETY\n")
        f.write(f"  Subsamples with inconsistent Brix: {n_inconsistent_brix}\n")
        f.write(f"  Physical fruits with conflicting Brix across subsamples: {n_fruit_brix_conflict}\n")
        brix_grp = master.groupby(["fruit_type", "variety_harmonised"], dropna=False)["brix_value"].agg(
            ["count", "min", "median", "mean", "max"]
        )
        f.write(brix_grp.to_string() + "\n\n")

        f.write("D. VARIETY INTEGRITY\n")
        f.write(f"  Unmapped variety rows: {n_unmapped_var}\n")
        var_counts = master.groupby(["fruit_type", "variety_original", "variety_harmonised"], dropna=False).size()
        f.write(var_counts.to_string() + "\n\n")

        f.write("E. REFERENCE TIME-GAP DISTRIBUTION (HOURS)\n")
        for k, v in gap_stats.items():
            f.write(f"  {k}: {v:.4f} h\n")
        f.write("\n")

        f.write("F. SPECTRAL INTEGRITY BY WAVELENGTH\n")
        for line in channel_lines:
            f.write(line + "\n")

    if n_future_refs > 0 or n_dev_mismatch > 0 or n_ch_mismatch > 0 or dup_row_ids > 0:
        raise RuntimeError("Critical integrity check failed! See data_quality_report.txt")

    logger.info(
        "Quality checks passed: %d rows, %d fruits, %d/%d white-matched, 0 critical violations",
        n_rows, n_fruits, n_matched, n_rows,
    )
    return {
        "n_rows": n_rows,
        "n_fruits": n_fruits,
        "n_matched": n_matched,
        "n_unmatched": n_unmatched,
        "n_inconsistent_brix": n_inconsistent_brix,
        "n_future_refs": n_future_refs,
        "n_dev_mismatch": n_dev_mismatch,
        "n_ch_mismatch": n_ch_mismatch,
        "n_unmapped_var": n_unmapped_var,
        "report_txt": str(report_txt_path),
        "report_csv": str(report_csv_path),
    }


if __name__ == "__main__":
    quality_checks()
