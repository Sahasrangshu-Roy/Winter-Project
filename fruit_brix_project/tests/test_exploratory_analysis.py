"""Lean automated tests for Exploratory Data Analysis (EDA)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from common import load_config
from exploratory_analysis import run_exploratory_analysis

EXPECTED_WAVELENGTHS = [
    410, 435, 460, 485, 510, 535, 560, 585, 610,
    645, 680, 705, 730, 760, 810, 860, 900, 940,
]

EXPECTED_PLOTS = [
    "01_brix_by_variety.png",
    "02_raw_spectra_by_variety.png",
    "03_white_od_spectra_by_variety.png",
    "04_od_audit_negative_and_dark.png",
    "05_reference_spectra_and_gaps.png",
    "06_within_fruit_variation.png",
]

EXPECTED_TABLES = [
    "brix_by_variety.csv",
    "wavelength_audit.csv",
    "reference_gap_summary.csv",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Minimal synthetic master & reference CSVs covering all key edge cases."""
    ref_rows = []
    for rtype, val in [("white", 1000.0), ("dark", 50.0)]:
        row = {
            "reference_type": rtype,
            "reference_date": "2026-08-01",
            "reference_datetime": "2026-08-01T10:00:00+05:30",
            "device_id": 1,
            "channel_id": 1,
            **{f"ref_mean_{wl}": val for wl in EXPECTED_WAVELENGTHS},
        }
        ref_rows.append(row)
    ref_path = tmp_path / "reference_summary.csv"
    pd.DataFrame(ref_rows).to_csv(ref_path, index=False)

    # 4 rows:
    # - 2 subsamples of Guava_fruit_0003 (negative white_od at 900 nm; NaN dark_od at 410 nm on sub2)
    # - 1 subsample of Mango_fruit_0003 (same numeric fruit_id, distinct fruit_group_id)
    # - 1 unmatched Guava_fruit_0160 (NaN white_od & dark_white_od across all channels)
    specs = [
        ("Guava__fruit_0003__sub1", "Guava", "White", "White guava", "Guava_fruit_0003", "2026-08-01T12:00:00+05:30", 10.0, True, 2.0, 500.0, {900: -0.25}, {}),
        ("Guava__fruit_0003__sub2", "Guava", "White guava", "White guava", "Guava_fruit_0003", "2026-08-01T12:10:00+05:30", 11.0, True, 2.2, 600.0, {900: -0.10}, {410: np.nan}),
        ("Mango__fruit_0003__sub1", "Mango", "Neelam", "Neelam", "Mango_fruit_0003", "2026-08-02T10:00:00+05:30", 25.0, True, 24.0, 800.0, {}, {}),
        ("Guava__fruit_0160__sub1", "Guava", "Indian", "Indian", "Guava_fruit_0160", "2026-07-30T10:00:00+05:30", 6.0, False, np.nan, 400.0, {w: np.nan for w in EXPECTED_WAVELENGTHS}, {w: np.nan for w in EXPECTED_WAVELENGTHS}),
    ]
    rows = []
    for sid, ft, v_orig, v_harm, fg, dt, brix, matched, gap, raw_v, wod_ov, dod_ov in specs:
        r = {
            "sample_row_id": sid,
            "fruit_type": ft,
            "variety_original": v_orig,
            "variety_harmonised": v_harm,
            "fruit_group_id": fg,
            "device_id": 1,
            "channel_id": 1,
            "received_at": dt,
            "brix_value": brix,
            "white_ref_matched": matched,
            "white_ref_gap_hours": gap,
        }
        for wl in EXPECTED_WAVELENGTHS:
            r[f"raw_{wl}"] = raw_v
            r[f"white_od_{wl}"] = wod_ov.get(wl, 0.25)
            r[f"dark_white_od_{wl}"] = dod_ov.get(wl, 0.30)
        rows.append(r)

    master_path = tmp_path / "master_sample_table.csv"
    pd.DataFrame(rows).to_csv(master_path, index=False)
    return master_path, ref_path


def test_synthetic_eda_invariants_and_artifacts(tmp_path: Path) -> None:
    master_path, ref_path = _make_synthetic_inputs(tmp_path)
    out_root, rep_path = tmp_path / "eda_out", tmp_path / "eda_report.md"

    m_hash, r_hash = _sha256(master_path), _sha256(ref_path)
    res = run_exploratory_analysis(
        master_path=master_path,
        reference_path=ref_path,
        output_root=out_root,
        report_path=rep_path,
    )

    # Inputs untouched
    assert _sha256(master_path) == m_hash
    assert _sha256(ref_path) == r_hash

    # Wavelength order, negative white-OD retention, no zero-imputation, dark-OD exclusions
    wl_tbl = pd.read_csv(out_root / "tables" / "wavelength_audit.csv")
    assert wl_tbl["wavelength_nm"].tolist() == EXPECTED_WAVELENGTHS
    row_900 = wl_tbl.loc[wl_tbl["wavelength_nm"] == 900].iloc[0]
    assert int(row_900["n_neg_white_od"]) == 2
    assert np.isclose(row_900["white_od_mean"], (-0.25 - 0.10 + 0.25) / 3.0, atol=1e-4)
    row_410 = wl_tbl.loc[wl_tbl["wavelength_nm"] == 410].iloc[0]
    assert int(row_410["n_valid_dark_od"]) == 2
    assert int(row_410["n_excluded_dark_od"]) == 2

    # Physical fruit count & Brix summary accuracy (Guava_fruit_0003 != Mango_fruit_0003)
    brix_tbl = pd.read_csv(out_root / "tables" / "brix_by_variety.csv")
    ov = brix_tbl.loc[brix_tbl["variety_harmonised"] == "Overall"].iloc[0]
    assert int(ov["n_subsamples"]) == 4
    assert int(ov["n_fruits"]) == 3
    assert np.isclose(ov["mean"], 13.0)
    assert np.isclose(ov["median"], 10.5)

    # Gap matching counts
    gap_ov = pd.read_csv(out_root / "tables" / "reference_gap_summary.csv")
    gap_ov = gap_ov.loc[gap_ov["group"] == "Overall"].iloc[0]
    assert int(gap_ov["n_matched"]) == 3
    assert int(gap_ov["n_unmatched"]) == 1

    # All 3 tables, 6 PNGs, and report generated
    for name in EXPECTED_TABLES:
        assert (out_root / "tables" / name).stat().st_size > 0
    for name in EXPECTED_PLOTS:
        assert (out_root / "figures" / name).stat().st_size > 1000
    assert rep_path.stat().st_size > 200
    assert len(res["plots"]) == 6


def test_real_inputs_unchanged_and_config_wavelengths(tmp_path: Path) -> None:
    cfg, root = load_config()
    assert [int(w) for w in cfg["wavelengths"]] == EXPECTED_WAVELENGTHS

    real_m = root / "data" / "processed" / "master_sample_table.csv"
    real_r = root / "data" / "processed" / "reference_summary.csv"
    before_m, before_r = _sha256(real_m), _sha256(real_r)

    run_exploratory_analysis(
        output_root=tmp_path / "eda_real",
        report_path=tmp_path / "rep.md",
    )
    assert _sha256(real_m) == before_m
    assert _sha256(real_r) == before_r


def test_missing_column_raises_value_error(tmp_path: Path) -> None:
    master_path, ref_path = _make_synthetic_inputs(tmp_path)
    pd.read_csv(master_path).drop(columns=["white_od_410"]).to_csv(master_path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        run_exploratory_analysis(
            master_path=master_path,
            reference_path=ref_path,
            output_root=tmp_path / "err",
            report_path=tmp_path / "err.md",
        )