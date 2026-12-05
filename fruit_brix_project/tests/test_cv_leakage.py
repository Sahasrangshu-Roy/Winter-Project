"""Targeted cross-validation leakage and baseline correctness tests."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from cv_baselines import build_outer_folds, get_inner_group_cv, run_baselines, run_cv_baselines

MASTER_PATH = PROJECT_ROOT / "data" / "processed" / "master_sample_table.csv"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_outer_folds_zero_overlap_and_id_collisions() -> None:
    master = pd.read_csv(MASTER_PATH)
    folds = build_outer_folds(master, n_splits=5, random_state=42)

    assert len(folds) == 442
    assert folds["fruit_group_id"].nunique() == 213
    assert master["fruit_id"].nunique() < folds["fruit_group_id"].nunique()
    assert {"Guava_fruit_0003", "Mango_fruit_0003"}.issubset(set(folds["fruit_group_id"]))

    for k in range(5):
        train_g = set(folds.loc[folds["outer_fold"] != k, "fruit_group_id"])
        test_g = set(folds.loc[folds["outer_fold"] == k, "fruit_group_id"])
        assert train_g.isdisjoint(test_g)


def test_subsamples_share_exact_outer_fold() -> None:
    master = pd.read_csv(MASTER_PATH)
    folds = build_outer_folds(master, n_splits=5, random_state=42)
    per_fruit_folds = folds.groupby("fruit_group_id")["outer_fold"].nunique()
    assert (per_fruit_folds == 1).all()


def test_inner_group_cv_zero_overlap() -> None:
    master = pd.read_csv(MASTER_PATH)
    folds = build_outer_folds(master, n_splits=5, random_state=42)
    outer_train = folds[folds["outer_fold"] != 0].reset_index(drop=True)

    inner_cv = get_inner_group_cv(n_splits=5)
    splits = list(inner_cv.split(outer_train, outer_train["brix_value"], groups=outer_train["fruit_group_id"]))
    assert len(splits) == 5
    for tr_idx, va_idx in splits:
        tr_g = set(outer_train.iloc[tr_idx]["fruit_group_id"])
        va_g = set(outer_train.iloc[va_idx]["fruit_group_id"])
        assert tr_g.isdisjoint(va_g)


def test_synthetic_no_target_leakage_and_unseen_variety_fallback() -> None:
    rows = []
    # Fold 0 test: 1 seen variety fruit + 1 unseen ("Indian") variety fruit
    # Fold 1 train: White guava (10.0, 12.0), Red guava (8.0, 8.0) -> Guava mean = 9.5
    specs = [
        ("s1", "Guava_f1", "Guava", "White guava", "White guava", 10.0, 1),
        ("s2", "Guava_f2", "Guava", "White guava", "White guava", 12.0, 1),
        ("s3", "Guava_f3", "Guava", "Red guava", "Red guava", 8.0, 1),
        ("s4", "Guava_f4", "Guava", "Red guava", "Red guava", 8.0, 1),
        ("s5", "Guava_f5", "Guava", "White guava", "White guava", 15.0, 0),
        ("s6", "Guava_f6", "Guava", "Indian", "Indian", 6.0, 0),
    ]
    for sid, fg, ft, vh, vo, brix, fold in specs:
        rows.append({
            "sample_row_id": sid, "fruit_group_id": fg, "fruit_type": ft,
            "variety_harmonised": vh, "variety_original": vo,
            "brix_value": brix, "white_od_complete": True, "outer_fold": fold,
        })
    df_orig = pd.DataFrame(rows)
    df_pert = df_orig.copy()
    df_pert.loc[df_pert["outer_fold"] == 0, "brix_value"] = 999.0

    preds_orig = run_baselines(df_orig)
    preds_pert = run_baselines(df_pert)

    # Test-fold predictions must be invariant to test-fold target perturbation
    for model in ("baseline_fruit_type_mean", "baseline_variety_mean"):
        m0 = preds_orig[(preds_orig["model_name"] == model) & (preds_orig["outer_fold"] == 0)]
        m1 = preds_pert[(preds_pert["model_name"] == model) & (preds_pert["outer_fold"] == 0)]
        assert np.allclose(m0["brix_pred"].to_numpy(), m1["brix_pred"].to_numpy())

    # Unseen test variety ("Indian") falls back to Guava training mean (9.5)
    ind = preds_orig[(preds_orig["model_name"] == "baseline_variety_mean") & (preds_orig["variety_harmonised"] == "Indian")].iloc[0]
    assert bool(ind["fallback_used"]) is True
    assert np.isclose(ind["brix_pred"], 9.5)


def test_master_table_strictly_read_only(tmp_path: Path) -> None:
    before = _sha256(MASTER_PATH)
    run_cv_baselines(
        master_path=MASTER_PATH,
        output_dir=tmp_path / "baselines",
        report_path=tmp_path / "week_02_cv_baselines.md",
    )
    assert _sha256(MASTER_PATH) == before
