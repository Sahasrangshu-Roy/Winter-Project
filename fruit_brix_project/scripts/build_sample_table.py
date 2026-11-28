"""Stage 5: Build the subsample-level master_sample_table.csv and fruit_level_qc.csv."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, resolve_path, setup_logger


def build_sample_table(config_path: str | Path | None = None) -> dict[str, Any]:
    """Combine metadata, spectral summaries, and references into master_sample_table.csv & fruit_level_qc.csv."""
    cfg, root = load_config(config_path)
    logs_dir = resolve_path(cfg["paths"]["logs_dir"], root)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"], root)
    logger = setup_logger("build_sample_table", logs_dir)

    meta_df = pd.read_csv(processed_dir / "sample_metadata.csv")
    spec_df = pd.read_csv(processed_dir / "sample_spectral_summary.csv")
    ref_df = pd.read_csv(processed_dir / "reference_summary.csv")
    match_df = pd.read_csv(processed_dir / "sample_reference_matches.csv")

    wavelengths: list[int] = cfg["wavelengths"]
    use_dark = bool(cfg["reference_matching"]["dark_reference"].get("enabled", False))

    # Merge 1-to-1 on sample_row_id (never aggregate subsamples)
    master = meta_df.merge(spec_df, on="sample_row_id", how="inner", validate="one_to_one")
    match_cols = [c for c in match_df.columns if c not in ("fruit_group_id", "device_id", "channel_id", "received_at")]
    master = master.merge(match_df[match_cols], on="sample_row_id", how="inner", validate="one_to_one")

    if len(master) != len(meta_df):
        raise RuntimeError(f"Row count mismatch after merging: {len(master)} != {len(meta_df)}")

    # Lookup reference intensities by reference_id
    ref_lookup = ref_df.set_index("reference_id")

    white_od_cols: dict[str, list[float]] = {f"white_od_{wl}": [] for wl in wavelengths}
    n_valid_wod: list[int] = []
    n_invalid_wod: list[int] = []
    wod_complete: list[bool] = []

    dark_od_cols: dict[str, list[float]] = {f"dark_white_od_{wl}": [] for wl in wavelengths}
    n_valid_dod: list[int] = []
    n_invalid_dod: list[int] = []
    dod_complete: list[bool] = []

    for _, row in master.iterrows():
        w_matched = bool(row["white_ref_matched"])
        w_id = row["white_ref_id"] if w_matched else None

        w_valid_cnt = 0
        for wl in wavelengths:
            i_val = row[f"raw_{wl}"]
            if w_matched and pd.notna(w_id) and w_id in ref_lookup.index:
                w_val = ref_lookup.at[w_id, f"ref_mean_{wl}"]
                if pd.notna(i_val) and pd.notna(w_val) and i_val > 0 and w_val > 0:
                    # Negative OD is mathematically valid when I > W
                    white_od_cols[f"white_od_{wl}"].append(float(-np.log10(i_val / w_val)))
                    w_valid_cnt += 1
                else:
                    white_od_cols[f"white_od_{wl}"].append(np.nan)
            else:
                white_od_cols[f"white_od_{wl}"].append(np.nan)

        n_valid_wod.append(w_valid_cnt)
        n_invalid_wod.append(len(wavelengths) - w_valid_cnt)
        wod_complete.append(w_valid_cnt == len(wavelengths))

        if use_dark:
            d_matched = bool(row.get("dark_ref_matched", False))
            d_id = row.get("dark_ref_id") if d_matched else None
            d_valid_cnt = 0
            for wl in wavelengths:
                i_val = row[f"raw_{wl}"]
                if (
                    w_matched
                    and d_matched
                    and pd.notna(w_id)
                    and pd.notna(d_id)
                    and w_id in ref_lookup.index
                    and d_id in ref_lookup.index
                ):
                    w_val = ref_lookup.at[w_id, f"ref_mean_{wl}"]
                    d_val = ref_lookup.at[d_id, f"ref_mean_{wl}"]
                    num = i_val - d_val
                    den = w_val - d_val
                    if pd.notna(num) and pd.notna(den) and num > 0 and den > 0:
                        dark_od_cols[f"dark_white_od_{wl}"].append(float(-np.log10(num / den)))
                        d_valid_cnt += 1
                    else:
                        dark_od_cols[f"dark_white_od_{wl}"].append(np.nan)
                else:
                    dark_od_cols[f"dark_white_od_{wl}"].append(np.nan)

            n_valid_dod.append(d_valid_cnt)
            n_invalid_dod.append(len(wavelengths) - d_valid_cnt)
            dod_complete.append(d_valid_cnt == len(wavelengths))

    for col, vals in white_od_cols.items():
        master[col] = vals
    master["n_valid_white_od_channels"] = n_valid_wod
    master["n_invalid_white_od_channels"] = n_invalid_wod
    master["white_od_complete"] = wod_complete

    if use_dark:
        for col, vals in dark_od_cols.items():
            master[col] = vals
        master["n_valid_dark_od_channels"] = n_valid_dod
        master["n_invalid_dark_od_channels"] = n_invalid_dod
        master["dark_od_complete"] = dod_complete

    master_path = processed_dir / "master_sample_table.csv"
    master.to_csv(master_path, index=False)

    # Build fruit-level QC table (1 row per physical fruit_group_id)
    fruit_qc_df = _build_fruit_level_qc(master, wavelengths, float(cfg["tolerances"]["brix_consistency_atol"]))
    fruit_qc_path = processed_dir / "fruit_level_qc.csv"
    fruit_qc_df.to_csv(fruit_qc_path, index=False)

    logger.info(
        "Master sample table built: %d rows (%d unique fruit_group_ids), %d white_od_complete",
        len(master), master["fruit_group_id"].nunique(), int(master["white_od_complete"].sum()),
    )
    return {
        "n_master_rows": len(master),
        "n_unique_fruits": int(master["fruit_group_id"].nunique()),
        "n_white_od_complete": int(master["white_od_complete"].sum()),
        "master_path": str(master_path),
        "fruit_qc_path": str(fruit_qc_path),
    }


def _build_fruit_level_qc(
    master: pd.DataFrame,
    wavelengths: list[int],
    brix_atol: float,
) -> pd.DataFrame:
    """Aggregate QC diagnostics per physical fruit_group_id without altering master table."""
    raw_cols = [f"raw_{wl}" for wl in wavelengths]
    qc_rows: list[dict[str, Any]] = []

    master_ts = pd.to_datetime(master["received_at"])
    work = master.copy()
    work["_ts"] = master_ts

    for fg_id, grp in work.groupby("fruit_group_id", sort=True):
        n_sub = int(len(grp))
        brix_vals = grp["brix_value"].dropna()
        if len(brix_vals) == 0:
            brix_min = np.nan
            brix_max = np.nan
            brix_span = np.nan
            brix_consistent = False
        else:
            brix_min = float(brix_vals.min())
            brix_max = float(brix_vals.max())
            brix_span = float(brix_max - brix_min)
            brix_consistent = bool(brix_span <= brix_atol and len(brix_vals) == n_sub)

        variety_consistent = bool(grp["variety_harmonised"].nunique(dropna=False) == 1)
        fruit_type_consistent = bool(grp["fruit_type"].nunique(dropna=False) == 1)
        dev_ch_consistent = bool(grp[["device_id", "channel_id"]].drop_duplicates().shape[0] == 1)
        white_status_consistent = bool(grp["white_ref_matched"].nunique() == 1)
        span_hours = float((grp["_ts"].max() - grp["_ts"].min()).total_seconds() / 3600.0)

        # Measure max relative spread across subsamples for raw spectral channels
        if n_sub >= 2:
            means = grp[raw_cols].mean(axis=0)
            stds = grp[raw_cols].std(axis=0, ddof=1)
            cv = (stds / means.replace(0, np.nan)).abs()
            max_raw_cv = float(cv.max()) if cv.notna().any() else np.nan
        else:
            max_raw_cv = 0.0

        flags: list[str] = []
        if not brix_consistent:
            flags.append("brix_conflict")
        if not variety_consistent:
            flags.append("variety_conflict")
        if not fruit_type_consistent:
            flags.append("fruit_type_conflict")
        if not dev_ch_consistent:
            flags.append("device_or_channel_differs")
        if not white_status_consistent:
            flags.append("white_ref_status_differs")
        if span_hours > 24.0:
            flags.append("acquisition_span_gt_24h")

        qc_rows.append({
            "fruit_group_id": fg_id,
            "fruit_type": str(grp["fruit_type"].iloc[0]),
            "fruit_id": str(grp["fruit_id"].iloc[0]),
            "variety_harmonised": grp["variety_harmonised"].iloc[0],
            "n_subsamples": n_sub,
            "subsample_ids": ";".join(sorted(grp["subsample_id"].astype(str))),
            "brix_consistent_across_subsamples": brix_consistent,
            "brix_min": brix_min,
            "brix_max": brix_max,
            "brix_span": round(brix_span, 6) if pd.notna(brix_span) else np.nan,
            "variety_consistent": variety_consistent,
            "fruit_type_consistent": fruit_type_consistent,
            "device_channel_consistent": dev_ch_consistent,
            "white_ref_status_consistent": white_status_consistent,
            "acquisition_span_hours": round(span_hours, 4),
            "max_raw_spectral_cv": round(max_raw_cv, 6) if pd.notna(max_raw_cv) else np.nan,
            "qc_flags": ";".join(flags) if flags else "ok",
        })

    return pd.DataFrame(qc_rows)


if __name__ == "__main__":
    build_sample_table()
