"""Stage 4: Match each fruit subsample to the latest preceding same-device same-channel reference."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, resolve_path, setup_logger


def _match_single_type(
    sample_ts: pd.Timestamp,
    sample_dev: int,
    sample_ch: int,
    refs_df: pd.DataFrame,
    ref_type: str,
    require_same_device: bool,
    require_same_channel: bool,
    allow_future: bool,
    unmatched_status: str,
) -> dict[str, Any]:
    """Select latest preceding eligible reference of `ref_type` for one subsample."""
    prefix = f"{ref_type}_ref"
    cand = refs_df[refs_df["reference_type"] == ref_type]
    if require_same_device:
        cand = cand[cand["device_id"] == sample_dev]
    if require_same_channel:
        cand = cand[cand["channel_id"] == sample_ch]
    if not allow_future and not cand.empty:
        cand = cand[cand["_ts"] <= sample_ts]

    if cand.empty:
        return {
            f"{prefix}_matched": False,
            f"{prefix}_id": None,
            f"{prefix}_filename": None,
            f"{prefix}_datetime": None,
            f"{prefix}_device_id": None,
            f"{prefix}_channel_id": None,
            f"{prefix}_gap_hours": np.nan,
            f"{prefix}_status": unmatched_status,
        }

    # Latest eligible preceding reference (argmax t_r subject to t_r <= t_s)
    best = cand.sort_values(["_ts", "reference_id"]).iloc[-1]
    gap_hours = (sample_ts - best["_ts"]).total_seconds() / 3600.0
    return {
        f"{prefix}_matched": True,
        f"{prefix}_id": best["reference_id"],
        f"{prefix}_filename": best["reference_filename"],
        f"{prefix}_datetime": best["reference_datetime"],
        f"{prefix}_device_id": int(best["device_id"]),
        f"{prefix}_channel_id": int(best["channel_id"]),
        f"{prefix}_gap_hours": round(float(gap_hours), 6),
        f"{prefix}_status": "matched",
    }


def match_references(config_path: str | Path | None = None) -> dict[str, Any]:
    """Match white (and optionally dark) references at the subsample level."""
    cfg, root = load_config(config_path)
    logs_dir = resolve_path(cfg["paths"]["logs_dir"], root)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"], root)
    logger = setup_logger("match_references", logs_dir)

    meta_df = pd.read_csv(processed_dir / "sample_metadata.csv")
    ref_df = pd.read_csv(processed_dir / "reference_summary.csv")

    meta_df["_ts"] = pd.to_datetime(meta_df["received_at"], utc=True)
    ref_df["_ts"] = pd.to_datetime(ref_df["reference_datetime"], utc=True)

    w_cfg = cfg["reference_matching"]["white_reference"]
    d_cfg = cfg["reference_matching"]["dark_reference"]
    use_dark = bool(d_cfg.get("enabled", False))

    rows: list[dict[str, Any]] = []
    for _, srow in meta_df.iterrows():
        rec: dict[str, Any] = {
            "sample_row_id": srow["sample_row_id"],
            "fruit_group_id": srow["fruit_group_id"],
            "device_id": int(srow["device_id"]),
            "channel_id": int(srow["channel_id"]),
            "received_at": srow["received_at"],
        }
        rec.update(
            _match_single_type(
                sample_ts=srow["_ts"],
                sample_dev=int(srow["device_id"]),
                sample_ch=int(srow["channel_id"]),
                refs_df=ref_df,
                ref_type="white",
                require_same_device=bool(w_cfg["require_same_device"]),
                require_same_channel=bool(w_cfg["require_same_channel"]),
                allow_future=bool(w_cfg["allow_future_reference"]),
                unmatched_status=str(w_cfg["unmatched_status"]),
            )
        )
        if use_dark:
            rec.update(
                _match_single_type(
                    sample_ts=srow["_ts"],
                    sample_dev=int(srow["device_id"]),
                    sample_ch=int(srow["channel_id"]),
                    refs_df=ref_df,
                    ref_type="dark",
                    require_same_device=bool(d_cfg["require_same_device"]),
                    require_same_channel=bool(d_cfg["require_same_channel"]),
                    allow_future=bool(d_cfg["allow_future_reference"]),
                    unmatched_status=str(d_cfg["unmatched_status"]),
                )
            )
        rows.append(rec)

    match_df = pd.DataFrame(rows)
    out_path = processed_dir / "sample_reference_matches.csv"
    match_df.to_csv(out_path, index=False)

    n_white_matched = int(match_df["white_ref_matched"].sum())
    n_white_unmatched = int((~match_df["white_ref_matched"]).sum())
    logger.info(
        "Reference matching complete: %d subsamples (%d white-matched, %d unmatched)",
        len(match_df), n_white_matched, n_white_unmatched,
    )
    return {
        "n_subsamples": len(match_df),
        "n_white_matched": n_white_matched,
        "n_white_unmatched": n_white_unmatched,
        "output_path": str(out_path),
    }


if __name__ == "__main__":
    match_references()
