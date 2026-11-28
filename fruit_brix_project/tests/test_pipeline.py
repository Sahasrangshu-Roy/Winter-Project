"""Automated tests for the Fruit Brix data-processing pipeline (12+ required cases)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from run_pipeline import run_pipeline

CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]
WAVELENGTHS = [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940]


def _make_csv(
    path: Path,
    variant: str = "Red guava",
    brix_values: list[float] | None = None,
    device_id: int = 1,
    channel_id: int = 1,
    received_at: str = "2026-08-10T12:00:00+05:30",
    n_rows: int = 5,
    channel_overrides: dict[str, list[float]] | None = None,
    notes: str = "",
) -> None:
    """Create a synthetic raw CSV matching the exact instrument schema."""
    if brix_values is None:
        brix_values = [10.0] * n_rows
    data: dict[str, list[object]] = {
        "sample_id": ["test-001"] * n_rows,
        "sample_name": ["TestSample"] * n_rows,
        "variant": [variant] * n_rows,
        "status": ["submitted"] * n_rows,
        "submitted_by": ["tester"] * n_rows,
        "sub_sample_number": [1] * n_rows,
        "brix_value": brix_values,
        "sub_sample_notes": [notes] * n_rows,
        "row_number": list(range(1, n_rows + 1)),
        "reading_id": list(range(100, 100 + n_rows)),
        "received_at": [received_at] * n_rows,
        "channel_id": [channel_id] * n_rows,
        "device_id": [device_id] * n_rows,
    }
    for ch in CHANNELS:
        if channel_overrides and ch in channel_overrides:
            data[ch] = channel_overrides[ch]
        else:
            data[ch] = [500.0] * n_rows
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(path, index=False)


def _setup_workspace(tmp_path: Path, dark_enabled: bool = False) -> Path:
    """Create an isolated temporary project workspace with config and variety mapping."""
    base_cfg_path = PROJECT_ROOT / "config" / "project_config.yaml"
    with open(base_cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    (tmp_path / "raw" / "Guava").mkdir(parents=True)
    (tmp_path / "raw" / "Mango").mkdir(parents=True)
    (tmp_path / "raw" / "reference").mkdir(parents=True)
    (tmp_path / "config").mkdir(parents=True)
    shutil.copy2(PROJECT_ROOT / "config" / "variety_mapping.csv", tmp_path / "config" / "variety_mapping.csv")

    cfg["paths"]["raw_fruit_dirs"] = {
        "Guava": str(tmp_path / "raw" / "Guava"),
        "Mango": str(tmp_path / "raw" / "Mango"),
    }
    cfg["paths"]["raw_reference_dir"] = str(tmp_path / "raw" / "reference")
    cfg["paths"]["processed_dir"] = str(tmp_path / "processed")
    cfg["paths"]["reports_dir"] = str(tmp_path / "reports")
    cfg["paths"]["logs_dir"] = str(tmp_path / "logs")
    cfg["paths"]["variety_mapping_file"] = str(tmp_path / "config" / "variety_mapping.csv")
    cfg["reference_matching"]["dark_reference"]["enabled"] = dark_enabled

    cfg_path = tmp_path / "config" / "project_config.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return cfg_path


def _run_and_read(cfg_path: Path) -> pd.DataFrame:
    run_pipeline(cfg_path)
    return pd.read_csv(cfg_path.parent.parent / "processed" / "master_sample_table.csv")


def test_1_normal_sample_with_valid_white_reference(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    _make_csv(
        tmp_path / "raw" / "reference" / "white_2026-08-10_device_1_channel_1.csv",
        variant="Dark", brix_values=[0.0] * 5, received_at="2026-08-10T10:00:00+05:30",
        channel_overrides={ch: [1000.0] * 5 for ch in CHANNELS}, notes="White ref",
    )
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0001__subsample_01.csv",
        received_at="2026-08-10T12:00:00+05:30",
        channel_overrides={ch: [500.0] * 5 for ch in CHANNELS},
    )
    df = _run_and_read(cfg)
    assert len(df) == 1
    row = df.iloc[0]
    assert bool(row["white_ref_matched"]) is True
    assert bool(row["white_od_complete"]) is True
    assert np.isclose(row["white_od_410"], -np.log10(500.0 / 1000.0))


def test_2_sample_with_no_matching_white_reference(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0001__subsample_01.csv",
        received_at="2026-08-10T12:00:00+05:30",
    )
    df = _run_and_read(cfg)
    assert len(df) == 1
    row = df.iloc[0]
    assert bool(row["white_ref_matched"]) is False
    assert row["white_ref_status"] == "no_matching_preceding_reference"
    assert all(pd.isna(row[f"white_od_{wl}"]) for wl in WAVELENGTHS)
    assert np.isclose(row["raw_410"], 500.0)


def test_3_future_only_white_reference_never_matched(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    _make_csv(
        tmp_path / "raw" / "reference" / "white_2026-08-12_device_1_channel_1.csv",
        brix_values=[0.0] * 5, received_at="2026-08-12T10:00:00+05:30",
        channel_overrides={ch: [1000.0] * 5 for ch in CHANNELS},
    )
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0001__subsample_01.csv",
        received_at="2026-08-10T12:00:00+05:30",
    )
    df = _run_and_read(cfg)
    assert bool(df.iloc[0]["white_ref_matched"]) is False
    assert pd.isna(df.iloc[0]["white_od_410"])


def test_4_different_device_reference_never_matched(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    _make_csv(
        tmp_path / "raw" / "reference" / "white_2026-08-10_device_2_channel_1.csv",
        brix_values=[0.0] * 5, device_id=2, channel_id=1,
        received_at="2026-08-10T09:00:00+05:30",
    )
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0001__subsample_01.csv",
        device_id=1, channel_id=1, received_at="2026-08-10T12:00:00+05:30",
    )
    df = _run_and_read(cfg)
    assert bool(df.iloc[0]["white_ref_matched"]) is False


def test_5_different_channel_reference_never_matched(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    _make_csv(
        tmp_path / "raw" / "reference" / "white_2026-08-10_device_1_channel_2.csv",
        brix_values=[0.0] * 5, device_id=1, channel_id=2,
        received_at="2026-08-10T09:00:00+05:30",
    )
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0001__subsample_01.csv",
        device_id=1, channel_id=1, received_at="2026-08-10T12:00:00+05:30",
    )
    df = _run_and_read(cfg)
    assert bool(df.iloc[0]["white_ref_matched"]) is False


def test_6_zero_fruit_intensity_in_one_wavelength(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    _make_csv(
        tmp_path / "raw" / "reference" / "white_2026-08-10_device_1_channel_1.csv",
        brix_values=[0.0] * 5, received_at="2026-08-10T09:00:00+05:30",
        channel_overrides={ch: [1000.0] * 5 for ch in CHANNELS},
    )
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0001__subsample_01.csv",
        received_at="2026-08-10T12:00:00+05:30",
        channel_overrides={"A": [0.0] * 5},
    )
    df = _run_and_read(cfg)
    row = df.iloc[0]
    assert pd.isna(row["white_od_410"])
    assert pd.notna(row["white_od_435"])
    assert int(row["n_valid_white_od_channels"]) == 17
    assert bool(row["white_od_complete"]) is False


def test_7_negative_fruit_intensity_in_one_wavelength(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    _make_csv(
        tmp_path / "raw" / "reference" / "white_2026-08-10_device_1_channel_1.csv",
        brix_values=[0.0] * 5, received_at="2026-08-10T09:00:00+05:30",
        channel_overrides={ch: [1000.0] * 5 for ch in CHANNELS},
    )
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0001__subsample_01.csv",
        received_at="2026-08-10T12:00:00+05:30",
        channel_overrides={"D": [-5.0] * 5},  # D = 485 nm
    )
    df = _run_and_read(cfg)
    row = df.iloc[0]
    assert pd.isna(row["white_od_485"])
    assert pd.notna(row["white_od_410"])
    assert int(row["n_valid_white_od_channels"]) == 17


def test_8_zero_white_reference_intensity_in_one_wavelength(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    _make_csv(
        tmp_path / "raw" / "reference" / "white_2026-08-10_device_1_channel_1.csv",
        brix_values=[0.0] * 5, received_at="2026-08-10T09:00:00+05:30",
        channel_overrides={"B": [0.0] * 5},  # B = 435 nm
    )
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0001__subsample_01.csv",
        received_at="2026-08-10T12:00:00+05:30",
    )
    df = _run_and_read(cfg)
    row = df.iloc[0]
    assert pd.isna(row["white_od_435"])
    assert pd.notna(row["white_od_410"])
    assert int(row["n_valid_white_od_channels"]) == 17


def test_9_negative_optical_density_accepted_when_valid(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    _make_csv(
        tmp_path / "raw" / "reference" / "white_2026-08-10_device_1_channel_1.csv",
        brix_values=[0.0] * 5, received_at="2026-08-10T09:00:00+05:30",
        channel_overrides={ch: [1000.0] * 5 for ch in CHANNELS},
    )
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0001__subsample_01.csv",
        received_at="2026-08-10T12:00:00+05:30",
        channel_overrides={ch: [1200.0] * 5 for ch in CHANNELS},
    )
    df = _run_and_read(cfg)
    row = df.iloc[0]
    expected_od = -np.log10(1200.0 / 1000.0)
    assert expected_od < 0
    assert np.isclose(row["white_od_410"], expected_od)
    assert bool(row["white_od_complete"]) is True


def test_10_inconsistent_brix_flagged_not_averaged(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0001__subsample_01.csv",
        brix_values=[8.0, 8.0, 12.0, 8.0, 8.0],
        received_at="2026-08-10T12:00:00+05:30",
    )
    df = _run_and_read(cfg)
    row = df.iloc[0]
    assert bool(row["brix_consistent"]) is False
    assert pd.isna(row["brix_value"])
    assert int(row["n_brix_unique"]) == 2
    assert np.isclose(row["brix_min"], 8.0)
    assert np.isclose(row["brix_max"], 12.0)


def test_11_missing_spectral_readings_handled_without_zero_imputation(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0001__subsample_01.csv",
        received_at="2026-08-10T12:00:00+05:30",
        channel_overrides={
            "A": [100.0, np.nan, 200.0, np.nan, 300.0],
            "B": [np.nan, np.nan, np.nan, np.nan, np.nan],
        },
    )
    df = _run_and_read(cfg)
    row = df.iloc[0]
    assert int(row["n_valid_410"]) == 3
    assert np.isclose(row["raw_410"], 200.0)
    assert int(row["n_valid_435"]) == 0
    assert pd.isna(row["raw_435"])


def test_12_multiple_subsamples_same_fruit_remain_separate_rows(tmp_path: Path) -> None:
    cfg = _setup_workspace(tmp_path)
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0003__subsample_01.csv",
        brix_values=[9.1] * 5, received_at="2026-08-10T12:00:00+05:30",
    )
    _make_csv(
        tmp_path / "raw" / "Guava" / "Red_guava__fruit_0003__subsample_02.csv",
        brix_values=[9.5] * 5, received_at="2026-08-10T12:05:00+05:30",
    )
    # Same numeric fruit_0003 in Mango must get a distinct fruit_group_id
    _make_csv(
        tmp_path / "raw" / "Mango" / "Neelam__fruit_0003__subsample_01.csv",
        variant="Neelam", brix_values=[22.0] * 5, received_at="2026-08-10T12:10:00+05:30",
    )
    df = _run_and_read(cfg)
    assert len(df) == 3
    guava_rows = df[df["fruit_type"] == "Guava"]
    assert len(guava_rows) == 2
    assert guava_rows["fruit_group_id"].nunique() == 1
    assert guava_rows["fruit_group_id"].iloc[0] == "Guava_fruit_0003"
    assert guava_rows["sample_row_id"].nunique() == 2
    assert df.loc[df["fruit_type"] == "Mango", "fruit_group_id"].iloc[0] == "Mango_fruit_0003"
