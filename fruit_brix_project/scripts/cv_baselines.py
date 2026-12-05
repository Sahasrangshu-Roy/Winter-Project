"""Deterministic 5-fold fruit-grouped CV split and non-spectral Brix baselines.

Reads `data/processed/master_sample_table.csv` strictly read-only, builds a
deterministic outer 5-fold split grouped by `fruit_group_id` and stratified on
`variety_harmonised`, exposes `get_inner_group_cv` for Week 3, and evaluates
out-of-fold fruit-type mean and harmonised-variety mean baselines.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, resolve_path, setup_logger

FOLD_COLS = [
    "sample_row_id", "fruit_group_id", "fruit_type", "variety_harmonised",
    "variety_original", "brix_value", "white_od_complete", "outer_fold",
]
PRED_COLS = [
    "sample_row_id", "fruit_group_id", "fruit_type", "variety_harmonised",
    "variety_original", "white_od_complete", "outer_fold", "model_name",
    "brix_value", "brix_pred", "residual", "fallback_used",
]
UNCERTAIN_GROUPS = {"Indian", "Thai guava", "White"}
MODELS = ("baseline_fruit_type_mean", "baseline_variety_mean")


def get_inner_group_cv(n_splits: int = 5) -> GroupKFold:
    """Return a reusable fruit-grouped inner splitter for Week 3 tuning."""
    return GroupKFold(n_splits=n_splits)


def build_outer_folds(df: pd.DataFrame, n_splits: int = 5, random_state: int = 42) -> pd.DataFrame:
    """Assign deterministic 5-fold outer CV labels grouped by `fruit_group_id`."""
    req = [c for c in FOLD_COLS if c != "outer_fold"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Input table missing required columns: {missing}")

    folds = df[req].copy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    outer_fold = np.full(len(folds), -1, dtype=int)
    for k, (_, test_idx) in enumerate(sgkf.split(folds, folds["variety_harmonised"], groups=folds["fruit_group_id"])):
        outer_fold[test_idx] = k
    folds["outer_fold"] = outer_fold

    assert folds["outer_fold"].between(0, n_splits - 1).all(), "Unassigned outer fold rows."
    assert (folds.groupby("fruit_group_id")["outer_fold"].nunique() == 1).all(), "Fruit split across folds."
    for k in range(n_splits):
        tr = set(folds.loc[folds["outer_fold"] != k, "fruit_group_id"])
        te = set(folds.loc[folds["outer_fold"] == k, "fruit_group_id"])
        assert tr.isdisjoint(te), f"fruit_group_id overlap detected in outer fold {k}."
    return folds[FOLD_COLS].copy()


def run_baselines(folds_df: pd.DataFrame) -> pd.DataFrame:
    """Fit and predict non-spectral mean baselines strictly out-of-fold."""
    parts: list[pd.DataFrame] = []
    fold_ids = sorted(folds_df["outer_fold"].unique())

    for model_name in MODELS:
        model_preds: list[pd.DataFrame] = []
        for k in fold_ids:
            train = folds_df[folds_df["outer_fold"] != k]
            test = folds_df[folds_df["outer_fold"] == k].copy()
            global_mean = float(train["brix_value"].mean())
            ft_means = train.groupby("fruit_type")["brix_value"].mean().to_dict()

            if model_name == "baseline_fruit_type_mean":
                mapped = test["fruit_type"].map(ft_means)
                fb = mapped.isna()
                pred = mapped.fillna(global_mean)
            else:
                var_means = train.groupby("variety_harmonised")["brix_value"].mean().to_dict()
                mapped = test["variety_harmonised"].map(var_means)
                fb = mapped.isna()
                ft_fb = test["fruit_type"].map(ft_means).fillna(global_mean)
                pred = mapped.fillna(ft_fb)

            test["model_name"] = model_name
            test["brix_pred"] = pred.astype(float)
            test["residual"] = test["brix_value"].astype(float) - test["brix_pred"]
            test["fallback_used"] = fb.astype(bool)
            model_preds.append(test)

        parts.append(pd.concat(model_preds, axis=0).sort_index())

    out = pd.concat(parts, axis=0, ignore_index=True)
    return out[PRED_COLS].copy()


def _calc_metrics(sub: pd.DataFrame) -> dict[str, float | int]:
    y_true = sub["brix_value"].to_numpy(dtype=float)
    y_pred = sub["brix_pred"].to_numpy(dtype=float)
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / sst) if len(y_true) >= 2 and sst > 0.0 else float("nan")
    return {
        "rmse": rmse, "mae": mae, "r2": r2,
        "n_subsamples": int(len(sub)), "n_fruits": int(sub["fruit_group_id"].nunique()),
    }


def compute_metrics(preds_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute fruit-level and variety-level OOF metrics for all_442 and white_od_440."""
    fruit_rows, var_rows = [], []
    cohorts = [("all_442", preds_df), ("white_od_440", preds_df[preds_df["white_od_complete"].astype(bool)])]

    for cohort, cdf in cohorts:
        for model_name in MODELS:
            mdf = cdf[cdf["model_name"] == model_name]
            for ft in sorted(mdf["fruit_type"].unique()) + ["Pooled"]:
                sub = mdf if ft == "Pooled" else mdf[mdf["fruit_type"] == ft]
                fruit_rows.append({"cohort": cohort, "model_name": model_name, "fruit_type": ft, **_calc_metrics(sub)})
            for (ft, var), sub in mdf.groupby(["fruit_type", "variety_harmonised"], sort=True):
                var_rows.append({
                    "cohort": cohort, "model_name": model_name, "fruit_type": ft,
                    "variety_label": var, **_calc_metrics(sub), "uncertain_small_group": var in UNCERTAIN_GROUPS,
                })
            wsub = mdf[mdf["variety_original"] == "White"]
            if not wsub.empty:
                var_rows.append({
                    "cohort": cohort, "model_name": model_name, "fruit_type": str(wsub["fruit_type"].iloc[0]),
                    "variety_label": "White", **_calc_metrics(wsub), "uncertain_small_group": True,
                })

    return pd.DataFrame(fruit_rows), pd.DataFrame(var_rows)


def _df_to_md(df: pd.DataFrame, float_cols: set[str] = frozenset({"rmse", "mae", "r2"})) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = [("NaN" if pd.isna(row[c]) else f"{float(row[c]):.4f}") if c in float_cols else str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _write_report(folds_df: pd.DataFrame, preds_df: pd.DataFrame, by_fruit: pd.DataFrame, by_variety: pd.DataFrame, report_path: Path) -> None:
    fold_dist = (
        folds_df.groupby(["outer_fold", "fruit_type", "variety_harmonised"], sort=True)
        .agg(n_fruits=("fruit_group_id", "nunique"), n_subsamples=("sample_row_id", "count"))
        .reset_index()
    )
    fb_rows = preds_df[preds_df["fallback_used"]]
    fb_note = f"{len(fb_rows)} fallback predictions occurred (varieties: {sorted(fb_rows['variety_harmonised'].unique())})." if not fb_rows.empty else "No fallbacks triggered."
    text = "\n".join([
        "# Week 2 — Outer Grouped CV Split & Non-Spectral Baselines", "",
        "## 1. Outer 5-Fold Fruit-Grouped CV Distribution",
        f"- Total subsamples: **{len(folds_df)}** across **{folds_df['fruit_group_id'].nunique()}** unique `fruit_group_id`s.",
        "- Splitter: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `fruit_group_id` and stratified on `variety_harmonised`.",
        "", _df_to_md(fold_dist), "",
        "## 2. Out-of-Fold Fruit-Level Baseline Metrics", _df_to_md(by_fruit), "",
        "## 3. Out-of-Fold Variety-Level Baseline Metrics",
        "> Small groups (`Indian`, `Thai guava`, and original label `White`) are flagged with `uncertain_small_group = True`.",
        "", _df_to_md(by_variety), "",
        "## 4. Verification & Week 3 Reuse Note",
        "- Runtime assertions verified a strict 1-to-1 `fruit_group_id` to `outer_fold` mapping and zero train/test `fruit_group_id` overlap across all 5 folds.",
        f"- Variety-mean fallback check: {fb_note}",
        "- **Week 3 Reuse:** Spectral models must read `outputs/baselines/cv_folds.csv` unchanged for outer fold evaluation and import `get_inner_group_cv` from `scripts/cv_baselines.py` for fold-internal preprocessing and hyperparameter tuning.", "",
    ])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")


def run_cv_baselines(
    master_path: Path | None = None,
    output_dir: Path | None = None,
    report_path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Path]:
    """Run deterministic grouped CV splitting and out-of-fold baseline evaluation."""
    cfg, root = load_config(config_path)
    logger = setup_logger("cv_baselines", resolve_path(cfg["paths"]["logs_dir"], root))
    m_path = master_path or (resolve_path(cfg["paths"]["processed_dir"], root) / "master_sample_table.csv")
    out_dir = output_dir or (root / "outputs" / "baselines")
    rep_path = report_path or (root / "reports" / "week_02_cv_baselines.md")
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_df = build_outer_folds(pd.read_csv(m_path), n_splits=5, random_state=42)
    preds_df = run_baselines(folds_df)
    by_fruit, by_variety = compute_metrics(preds_df)

    paths = {
        "cv_folds": out_dir / "cv_folds.csv",
        "baseline_predictions": out_dir / "baseline_predictions.csv",
        "baseline_metrics_by_fruit": out_dir / "baseline_metrics_by_fruit.csv",
        "baseline_metrics_by_variety": out_dir / "baseline_metrics_by_variety.csv",
        "report": rep_path,
    }
    folds_df.to_csv(paths["cv_folds"], index=False)
    preds_df.to_csv(paths["baseline_predictions"], index=False)
    by_fruit.to_csv(paths["baseline_metrics_by_fruit"], index=False)
    by_variety.to_csv(paths["baseline_metrics_by_variety"], index=False)
    _write_report(folds_df, preds_df, by_fruit, by_variety, rep_path)
    logger.info("Saved CV folds (%d rows, %d fruits) and baseline outputs to %s", len(folds_df), folds_df["fruit_group_id"].nunique(), out_dir)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 5-fold grouped CV and evaluate baselines.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to project_config.yaml.")
    run_cv_baselines(config_path=parser.parse_args().config)


if __name__ == "__main__":
    main()
