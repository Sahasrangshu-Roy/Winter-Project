"""Stage 2: Validate each fruit subsample CSV and summarise spectral readings & Brix."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, resolve_path, setup_logger


def summarise_samples(config_path: str | Path | None = None) -> dict[str, Any]:
    """Process every fruit subsample CSV independently and write sample_spectral_summary.csv."""
    cfg, root = load_config(config_path)
    logs_dir = resolve_path(cfg["paths"]["logs_dir"], root)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"], root)
    logger = setup_logger("summarise_samples", logs_dir)

    meta_path = processed_dir / "sample_metadata.csv"
    meta_df = pd.read_csv(meta_path)

    ch_to_wl: dict[str, int] = cfg["channel_to_wavelength"]
    wavelengths: list[int] = cfg["wavelengths"]
    wl_to_ch = {wl: ch for ch, wl in ch_to_wl.items()}
    expected_cols = cfg["schema"]["metadata_columns"] + cfg["schema"]["spectral_channels"]
    brix_atol = float(cfg["tolerances"]["brix_consistency_atol"])

    summary_rows: list[dict[str, Any]] = []
    inconsistent_brix_ids: list[str] = []
    invalid_spectral_ids: list[str] = []

    for _, mrow in meta_df.iterrows():
        sample_row_id = mrow["sample_row_id"]
        fpath = Path(mrow["source_filepath"])
        df = pd.read_csv(fpath)

        missing_cols = [c for c in expected_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"File {fpath.name} missing expected columns: {missing_cols}")

        n_readings = int(len(df))
        n_dup_reading_id = int(df["reading_id"].duplicated().sum()) if "reading_id" in df.columns else 0
        spec_cols = cfg["schema"]["spectral_channels"]
        n_dup_spectral_rows = int(df[spec_cols].duplicated().sum())

        # Brix validation (never blindly pick first or silently average inconsistent values)
        brix_series = pd.to_numeric(df["brix_value"], errors="coerce")
        brix_valid = brix_series.dropna()
        n_brix_missing = int(brix_series.isna().sum())
        n_brix_unique = int(brix_valid.nunique())

        if len(brix_valid) == 0:
            brix_min = np.nan
            brix_max = np.nan
            brix_consistent = False
            brix_value = np.nan
            inconsistent_brix_ids.append(sample_row_id)
        else:
            brix_min = float(brix_valid.min())
            brix_max = float(brix_valid.max())
            brix_consistent = bool((brix_max - brix_min) <= brix_atol and n_brix_missing == 0)
            if brix_consistent:
                brix_value = float(brix_valid.iloc[0])
            else:
                brix_value = np.nan
                inconsistent_brix_ids.append(sample_row_id)
                logger.warning(
                    "Inconsistent or missing Brix in %s: min=%s, max=%s, unique=%d, missing=%d",
                    sample_row_id, brix_min, brix_max, n_brix_unique, n_brix_missing,
                )

        row_out: dict[str, Any] = {
            "sample_row_id": sample_row_id,
            "brix_value": brix_value,
            "n_readings": n_readings,
            "n_brix_unique": n_brix_unique,
            "brix_min": brix_min,
            "brix_max": brix_max,
            "brix_consistent": brix_consistent,
            "n_brix_missing": n_brix_missing,
            "n_dup_reading_id": n_dup_reading_id,
            "n_dup_spectral_rows": n_dup_spectral_rows,
        }

        has_invalid_channel = False
        for wl in wavelengths:
            ch = wl_to_ch[wl]
            vals = pd.to_numeric(df[ch], errors="coerce")
            valid_vals = vals[np.isfinite(vals)]
            n_valid = int(len(valid_vals))
            n_nonpos = int((valid_vals <= 0).sum())
            n_missing = int(n_readings - n_valid)

            if n_valid == 0:
                mean_val = np.nan
                sd_val = np.nan
                has_invalid_channel = True
            elif n_valid == 1:
                mean_val = float(valid_vals.iloc[0])
                sd_val = 0.0
            else:
                mean_val = float(valid_vals.mean())
                sd_val = float(valid_vals.std(ddof=1))

            if np.isnan(mean_val) or mean_val <= 0 or n_missing > 0 or n_nonpos > 0:
                has_invalid_channel = True

            row_out[f"raw_{wl}"] = mean_val
            row_out[f"sd_{wl}"] = sd_val
            row_out[f"n_valid_{wl}"] = n_valid
            row_out[f"n_nonpos_{wl}"] = n_nonpos

        if has_invalid_channel:
            invalid_spectral_ids.append(sample_row_id)

        summary_rows.append(row_out)

    out_df = pd.DataFrame(summary_rows)
    out_path = processed_dir / "sample_spectral_summary.csv"
    out_df.to_csv(out_path, index=False)

    logger.info(
        "Sample summaries complete: %d rows, %d inconsistent Brix, %d samples with >=1 non-positive/missing spectral reading",
        len(out_df), len(inconsistent_brix_ids), len(invalid_spectral_ids),
    )
    return {
        "n_samples": len(out_df),
        "inconsistent_brix_ids": inconsistent_brix_ids,
        "invalid_spectral_ids": invalid_spectral_ids,
        "output_path": str(out_path),
    }


if __name__ == "__main__":
    summarise_samples()
