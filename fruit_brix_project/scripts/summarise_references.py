"""Stage 3: Process and summarise every white and dark reference scan independently."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, resolve_path, setup_logger


def summarise_references(config_path: str | Path | None = None) -> dict[str, Any]:
    """Process all reference CSVs independently and write reference_summary.csv."""
    cfg, root = load_config(config_path)
    logs_dir = resolve_path(cfg["paths"]["logs_dir"], root)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"], root)
    processed_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("summarise_references", logs_dir)

    ref_dir = resolve_path(cfg["paths"]["raw_reference_dir"], root)
    ref_re = re.compile(cfg["parsing"]["reference_filename_regex"])
    ts_col = cfg["parsing"]["timestamp_column"]
    ch_to_wl: dict[str, int] = cfg["channel_to_wavelength"]
    wavelengths: list[int] = cfg["wavelengths"]
    wl_to_ch = {wl: ch for ch, wl in ch_to_wl.items()}
    expected_cols = cfg["schema"]["metadata_columns"] + cfg["schema"]["spectral_channels"]

    rows: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}

    for fpath in sorted(ref_dir.glob("*.csv")):
        m = ref_re.match(fpath.name)
        if not m:
            logger.error("Reference file did not match pattern: %s", fpath.name)
            raise ValueError(f"Unrecognised reference filename: {fpath.name}")

        ref_type = m.group("ref_type")  # 'white' or 'dark'
        ref_date = m.group("date")
        fn_dev = int(m.group("device_id"))
        fn_ch = int(m.group("channel_id"))

        df = pd.read_csv(fpath)
        missing_cols = [c for c in expected_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Reference {fpath.name} missing columns: {missing_cols}")

        n_readings = int(len(df))
        csv_dev = int(df["device_id"].iloc[0])
        csv_ch = int(df["channel_id"].iloc[0])
        ref_datetime = str(df[ts_col].iloc[0])

        qc_issues: list[str] = []
        if csv_dev != fn_dev or csv_ch != fn_ch:
            qc_issues.append(f"filename dev/ch ({fn_dev},{fn_ch}) != csv ({csv_dev},{csv_ch})")

        base_id = f"{ref_type}__{ref_date}__dev{csv_dev}__ch{csv_ch}"
        seen_ids[base_id] = seen_ids.get(base_id, 0) + 1
        ref_id = base_id if seen_ids[base_id] == 1 else f"{base_id}__{seen_ids[base_id]}"

        row_out: dict[str, Any] = {
            "reference_id": ref_id,
            "reference_type": ref_type,
            "reference_filename": fpath.name,
            "reference_filepath": str(fpath.resolve()),
            "reference_date": ref_date,
            "reference_datetime": ref_datetime,
            "device_id": csv_dev,
            "channel_id": csv_ch,
            "n_readings": n_readings,
            "reference_qc_status": "ok",
        }

        for wl in wavelengths:
            ch = wl_to_ch[wl]
            vals = pd.to_numeric(df[ch], errors="coerce")
            valid_vals = vals[np.isfinite(vals)]
            n_valid = int(len(valid_vals))
            if n_valid == 0:
                mean_val = np.nan
                sd_val = np.nan
                qc_issues.append(f"no valid readings at {wl}nm")
            elif n_valid == 1:
                mean_val = float(valid_vals.iloc[0])
                sd_val = 0.0
            else:
                mean_val = float(valid_vals.mean())
                sd_val = float(valid_vals.std(ddof=1))

            if ref_type == "white" and (np.isnan(mean_val) or mean_val <= 0):
                qc_issues.append(f"non-positive white mean at {wl}nm")

            row_out[f"ref_mean_{wl}"] = mean_val
            row_out[f"ref_sd_{wl}"] = sd_val
            row_out[f"ref_n_valid_{wl}"] = n_valid

        if qc_issues:
            row_out["reference_qc_status"] = "; ".join(qc_issues)
            logger.warning("Reference QC issue for %s: %s", fpath.name, row_out["reference_qc_status"])

        rows.append(row_out)

    base_cols = [
        "reference_id", "reference_type", "reference_filename", "reference_filepath",
        "reference_date", "reference_datetime", "device_id", "channel_id",
        "n_readings", "reference_qc_status",
    ] + [
        col
        for wl in wavelengths
        for col in (f"ref_mean_{wl}", f"ref_sd_{wl}", f"ref_n_valid_{wl}")
    ]
    if rows:
        ref_df = pd.DataFrame(rows).sort_values(["reference_type", "reference_datetime", "reference_id"]).reset_index(drop=True)
    else:
        ref_df = pd.DataFrame(columns=base_cols)
    out_path = processed_dir / "reference_summary.csv"
    ref_df.to_csv(out_path, index=False)

    n_white = int((ref_df["reference_type"] == "white").sum())
    n_dark = int((ref_df["reference_type"] == "dark").sum())
    logger.info("Reference summaries complete: %d total (%d white, %d dark)", len(ref_df), n_white, n_dark)
    return {
        "n_references": len(ref_df),
        "n_white": n_white,
        "n_dark": n_dark,
        "output_path": str(out_path),
    }


if __name__ == "__main__":
    summarise_references()
