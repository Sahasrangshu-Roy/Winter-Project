"""Targeted cross-validation leakage and baseline correctness tests."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from common import load_config
from cv_baselines import build_outer_folds, compute_metrics, get_inner_group_cv, run_baselines, run_cv_baselines
from train_evaluate import _run_model_nested_cv, run_train_evaluate

MASTER_PATH = PROJECT_ROOT / "data" / "processed" / "master_sample_table.csv"
FOLDS_PATH = PROJECT_ROOT / "outputs" / "baselines" / "cv_folds.csv"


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


def _make_synthetic_spectral_df(wavelengths: list[int]) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    specs = [
        ("Guava_f01", "Guava", "Red guava", "Red guava", True, 0),
        ("Guava_f02", "Guava", "White guava", "White", True, 0),
        ("Guava_f03", "Guava", "Red guava", "Red guava", True, 1),
        ("Guava_f04", "Guava", "White guava", "White guava", True, 1),
        ("Guava_f05", "Guava", "Indian", "Indian", False, 2),
        ("Guava_f06", "Guava", "Red guava", "Red guava", True, 2),
        ("Guava_f07", "Guava", "White guava", "White guava", True, 3),
        ("Mango_f08", "Mango", "Neelam", "Neelam", True, 3),
        ("Mango_f09", "Mango", "Neelam", "Neelam", True, 4),
        ("Mango_f10", "Mango", "Totapuri", "Totapuri", True, 4),
    ]
    rows = []
    for fg, ft, vh, vo, wod_ok, fold in specs:
        for sub in (1, 2):
            brix = (14.0 if ft == "Mango" else 9.0) + float(rng.normal(0, 0.8))
            row = {
                "sample_row_id": f"{fg}_s{sub}", "fruit_group_id": fg, "fruit_type": ft,
                "variety_harmonised": vh, "variety_original": vo, "brix_value": brix,
                "white_od_complete": wod_ok, "outer_fold": fold, "device_id": 1, "channel_id": 1,
                "white_ref_id": "w1" if wod_ok else "", "white_ref_datetime": "2026-09-09T14:30:20+05:30" if wod_ok else "",
                "white_ref_gap_hours": 1.0 if wod_ok else np.nan,
            }
            for idx, wl in enumerate(wavelengths):
                row[f"raw_{wl}"] = 1000.0 + 50.0 * brix + idx + float(rng.normal(0, 5.0))
                row[f"white_od_{wl}"] = (0.02 * brix + 0.001 * idx + float(rng.normal(0, 0.005))) if wod_ok else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def test_nested_cv_pipeline_no_leakage_and_unseen_variety() -> None:
    cfg, _ = load_config()
    wls = [int(w) for w in cfg["wavelengths"]]
    df = _make_synthetic_spectral_df(wls)
    spec_cols = [f"raw_{w}" for w in wls]

    # Perturb other test-fold rows (spectra + target + unseen variety) on outer_fold == 0
    df_pert = df.copy()
    mask_other_test = (df_pert["outer_fold"] == 0) & (df_pert["sample_row_id"] != "Guava_f01_s1")
    df_pert.loc[mask_other_test, "brix_value"] = 999.0
    df_pert.loc[mask_other_test, "variety_harmonised"] = "BrandNewUnseen"
    df_pert.loc[mask_other_test, spec_cols] = 1e6

    for fam in ("pls", "ridge"):
        p_orig, _ = _run_model_nested_cv(df, fam, "raw", "spectra_plus_variety", spec_cols)
        p_pert, _ = _run_model_nested_cv(df_pert, fam, "raw", "spectra_plus_variety", spec_cols)
        assert np.isfinite(p_pert["brix_pred"]).all()
        s_orig = p_orig.loc[p_orig["sample_row_id"] == "Guava_f01_s1", "brix_pred"].to_numpy()
        s_pert = p_pert.loc[p_pert["sample_row_id"] == "Guava_f01_s1", "brix_pred"].to_numpy()
        assert np.allclose(s_orig, s_pert, atol=1e-10)


def test_synthetic_run_train_evaluate_e2e(tmp_path: Path) -> None:
    cfg, _ = load_config()
    df = _make_synthetic_spectral_df([int(w) for w in cfg["wavelengths"]])
    master_p, folds_p = tmp_path / "master.csv", tmp_path / "baselines" / "cv_folds.csv"
    base_dir, out_dir, rep_p = tmp_path / "baselines", tmp_path / "modeling", tmp_path / "week_03.md"
    base_dir.mkdir(parents=True)

    df.drop(columns=["outer_fold"]).to_csv(master_p, index=False)
    folds_df = df[["sample_row_id", "fruit_group_id", "fruit_type", "variety_harmonised", "variety_original", "brix_value", "white_od_complete", "outer_fold"]]
    folds_df.to_csv(folds_p, index=False)
    bf, bv = compute_metrics(run_baselines(folds_df))
    bf.to_csv(base_dir / "baseline_metrics_by_fruit.csv", index=False)
    bv.to_csv(base_dir / "baseline_metrics_by_variety.csv", index=False)

    paths = run_train_evaluate(master_p, folds_p, base_dir, out_dir, rep_p, models=["pls", "ridge"])
    assert all(p.exists() for p in paths.values())

    preds = pd.read_csv(paths["held_out_predictions"])
    params = pd.read_csv(paths["best_params_by_fold"])
    m_fruit = pd.read_csv(paths["metrics_by_fruit"])
    m_var = pd.read_csv(paths["metrics_by_variety"])

    assert not preds["brix_pred"].isna().any() and not preds["residual"].isna().any()
    assert len(params) == 8 * 5
    for mname, grp in preds.groupby("model_name"):
        assert len(grp) == (18 if "_white_od_" in mname else 20)
        if "_white_od_" in mname:
            assert grp["white_od_complete"].astype(bool).all()

    raw_cohorts = set(m_fruit.loc[m_fruit["model_name"] == "ridge_raw_spectra_only", "cohort"])
    assert raw_cohorts == {"all_442", "white_od_440"}
    wod_cohorts = set(m_fruit.loc[m_fruit["model_name"] == "ridge_white_od_spectra_only", "cohort"])
    assert wod_cohorts == {"white_od_440"}

    vb_map = bv[bv["model_name"] == "baseline_variety_mean"].set_index(["cohort", "variety_label"])["rmse"].to_dict()
    row = m_var[(m_var["model_name"] == "ridge_raw_spectra_only") & (m_var["cohort"] == "all_442") & (m_var["variety_label"] == "Red guava")].iloc[0]
    assert np.isclose(row["delta_rmse_vs_variety_baseline"], row["rmse"] - vb_map[("all_442", "Red guava")])


def test_week3_inputs_strictly_read_only(tmp_path: Path) -> None:
    m_before, f_before = _sha256(MASTER_PATH), _sha256(FOLDS_PATH)
    run_train_evaluate(output_dir=tmp_path / "modeling", report_path=tmp_path / "week_03_modeling.md", models=["ridge"])
    assert _sha256(MASTER_PATH) == m_before
    assert _sha256(FOLDS_PATH) == f_before
