"""Nested fruit-grouped spectral modeling (PLS & Ridge) on locked outer folds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, resolve_path, setup_logger
from cv_baselines import UNCERTAIN_GROUPS, _calc_metrics, _df_to_md, get_inner_group_cv

FEATURE_SETS = ("white_od", "raw")
COVARIATE_SETS = ("spectra_only", "spectra_plus_variety")
PROVENANCE_COLS = ["device_id", "channel_id", "white_ref_id", "white_ref_datetime", "white_ref_gap_hours"]
PRED_COLS = [
    "sample_row_id", "fruit_group_id", "fruit_type", "variety_harmonised", "variety_original",
    "white_od_complete", "outer_fold", "model_family", "feature_set", "covariate_set",
    "model_name", "brix_value", "brix_pred", "residual", *PROVENANCE_COLS,
]
FRUIT_METRIC_COLS = ["cohort", "model_name", "fruit_type", "rmse", "mae", "r2", "n_subsamples", "n_fruits"]
VAR_METRIC_COLS = [
    "cohort", "model_name", "fruit_type", "variety_label", "rmse", "mae", "r2",
    "n_subsamples", "n_fruits", "uncertain_small_group", "delta_rmse_vs_variety_baseline",
]
PARAM_COLS = [
    "model_name", "outer_fold", "best_param_name", "best_param_value", "inner_cv_rmse",
    "n_train_subsamples", "n_train_fruits", "n_test_subsamples", "n_test_fruits",
]

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "pls": {
        "factory": lambda: PLSRegression(scale=False),
        "param_grid": lambda n_features, min_inner_rows: {
            "model__n_components": list(range(1, max(1, min(15, n_features, min_inner_rows - 1)) + 1))
        },
        "grid_desc": "`model__n_components`: `1..15` (capped at `min(15, n_features, min_inner_train_rows - 1)`)",
    },
    "ridge": {
        "factory": lambda: Ridge(),
        "param_grid": lambda _nf, _mr: {"model__alpha": [float(a) for a in np.logspace(-3, 4, 29)]},
        "grid_desc": "`model__alpha`: `np.logspace(-3, 4, 29)`",
    },
}


def load_and_validate_inputs(master_path: Path, folds_path: Path) -> pd.DataFrame:
    """Merge master sample table with locked outer folds 1-to-1 and verify invariants."""
    master, folds = pd.read_csv(master_path), pd.read_csv(folds_path)
    if len(master) != len(folds) or not master["sample_row_id"].is_unique or not folds["sample_row_id"].is_unique:
        raise ValueError(f"Invalid or mismatched inputs: master={len(master)} vs folds={len(folds)}")

    df = master.merge(folds, on="sample_row_id", how="inner", suffixes=("", "_fdup"), validate="one_to_one")
    if len(df) != len(master):
        raise ValueError(f"1-to-1 merge on sample_row_id failed: {len(df)} != {len(master)}")
    if not (df["fruit_group_id"] == df["fruit_group_id_fdup"]).all():
        raise ValueError("fruit_group_id mismatch between master table and cv_folds.")
    if not np.allclose(df["brix_value"].astype(float), df["brix_value_fdup"].astype(float), atol=1e-12):
        raise ValueError("brix_value mismatch between master table and cv_folds.")
    if not (df["white_od_complete"].astype(bool) == df["white_od_complete_fdup"].astype(bool)).all():
        raise ValueError("white_od_complete mismatch between master table and cv_folds.")

    df = df.drop(columns=[c for c in df.columns if c.endswith("_fdup")])
    assert (df.groupby("fruit_group_id")["outer_fold"].nunique() == 1).all(), "Fruit split across outer folds."
    for k in sorted(df["outer_fold"].unique()):
        tr_g = set(df.loc[df["outer_fold"] != k, "fruit_group_id"])
        te_g = set(df.loc[df["outer_fold"] == k, "fruit_group_id"])
        assert tr_g.isdisjoint(te_g), f"fruit_group_id overlap in outer fold {k}."
    return df


def build_pipeline(estimator: Any, spectral_cols: list[str], covariate_set: str) -> Pipeline:
    """Build leakage-free preprocessing + estimator pipeline."""
    transformers: list[tuple[str, Any, list[str]]] = [("num", StandardScaler(), spectral_cols)]
    if covariate_set == "spectra_plus_variety":
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["variety_harmonised"]))
    return Pipeline([("prep", ColumnTransformer(transformers=transformers, remainder="drop")), ("model", estimator)])


def _run_model_nested_cv(
    df: pd.DataFrame, model_family: str, feature_set: str, covariate_set: str, spectral_cols: list[str]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fit and tune one model variant across locked outer folds via inner GroupKFold CV."""
    model_name = f"{model_family}_{feature_set}_{covariate_set}"
    spec = MODEL_REGISTRY[model_family]
    cohort_df = df[df["white_od_complete"].astype(bool)].copy() if feature_set == "white_od" else df.copy()
    if cohort_df[spectral_cols].isna().any().any():
        raise ValueError(f"NaN spectral features encountered for {model_name} (zero-imputation policy violated).")

    input_cols = [*spectral_cols, "variety_harmonised"] if covariate_set == "spectra_plus_variety" else spectral_cols
    pred_parts: list[pd.DataFrame] = []
    param_rows: list[dict[str, Any]] = []

    for k in sorted(int(x) for x in cohort_df["outer_fold"].unique()):
        train = cohort_df[cohort_df["outer_fold"] != k]
        test = cohort_df[cohort_df["outer_fold"] == k].copy()
        assert set(train["fruit_group_id"]).isdisjoint(set(test["fruit_group_id"])), f"Leakage in fold {k}."

        X_tr, y_tr = train[input_cols], train["brix_value"].to_numpy(dtype=float)
        g_tr = train["fruit_group_id"]
        inner_cv = get_inner_group_cv(min(5, int(g_tr.nunique())))
        min_inner_rows = min(len(tr_i) for tr_i, _ in inner_cv.split(X_tr, y_tr, groups=g_tr))
        raw_grid = spec["param_grid"]
        param_grid = raw_grid(len(spectral_cols), min_inner_rows) if callable(raw_grid) else raw_grid

        grid = GridSearchCV(
            build_pipeline(spec["factory"](), spectral_cols, covariate_set),
            param_grid, cv=inner_cv, scoring="neg_root_mean_squared_error", refit=True,
        )
        grid.fit(X_tr, y_tr, groups=g_tr)

        y_pred = np.asarray(grid.predict(test[input_cols]), dtype=float).ravel()
        test["model_family"], test["feature_set"], test["covariate_set"] = model_family, feature_set, covariate_set
        test["model_name"], test["brix_pred"] = model_name, y_pred
        test["residual"] = test["brix_value"].astype(float) - y_pred
        pred_parts.append(test[PRED_COLS])

        best_k = next(iter(grid.best_params_))
        param_rows.append({
            "model_name": model_name, "outer_fold": k, "best_param_name": best_k,
            "best_param_value": grid.best_params_[best_k], "inner_cv_rmse": float(-grid.best_score_),
            "n_train_subsamples": int(len(train)), "n_train_fruits": int(g_tr.nunique()),
            "n_test_subsamples": int(len(test)), "n_test_fruits": int(test["fruit_group_id"].nunique()),
        })

    return pd.concat(pred_parts, axis=0).sort_index(), param_rows


def evaluate_predictions(
    preds_df: pd.DataFrame, model_order: list[str], base_fruit: pd.DataFrame, base_var: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute fruit- and variety-level OOF metrics and combine with Week 2 baselines."""
    fruit_rows, var_rows = [], []
    for model_name in model_order:
        mdf = preds_df[preds_df["model_name"] == model_name]
        fset = str(mdf["feature_set"].iloc[0])
        cohorts = [("white_od_440", mdf[mdf["white_od_complete"].astype(bool)])]
        if fset == "raw":
            cohorts = [("all_442", mdf), *cohorts]

        for cohort, cdf in cohorts:
            for ft in [*sorted(cdf["fruit_type"].unique()), "Pooled"]:
                sub = cdf if ft == "Pooled" else cdf[cdf["fruit_type"] == ft]
                fruit_rows.append({"cohort": cohort, "model_name": model_name, "fruit_type": ft, **_calc_metrics(sub)})
            for (ft, var), sub in cdf.groupby(["fruit_type", "variety_harmonised"], sort=True):
                var_rows.append({
                    "cohort": cohort, "model_name": model_name, "fruit_type": ft,
                    "variety_label": var, **_calc_metrics(sub), "uncertain_small_group": var in UNCERTAIN_GROUPS,
                })
            wsub = cdf[cdf["variety_original"] == "White"]
            if not wsub.empty:
                var_rows.append({
                    "cohort": cohort, "model_name": model_name, "fruit_type": str(wsub["fruit_type"].iloc[0]),
                    "variety_label": "White", **_calc_metrics(wsub), "uncertain_small_group": True,
                })

    all_fruit = pd.concat([base_fruit[FRUIT_METRIC_COLS], pd.DataFrame(fruit_rows)[FRUIT_METRIC_COLS]], ignore_index=True)
    all_var = pd.concat([base_var, pd.DataFrame(var_rows)], ignore_index=True)
    vb_lookup = base_var[base_var["model_name"] == "baseline_variety_mean"].set_index(["cohort", "variety_label"])["rmse"].to_dict()
    all_var["delta_rmse_vs_variety_baseline"] = [
        float(r["rmse"]) - float(vb_lookup[(r["cohort"], r["variety_label"])])
        if (r["cohort"], r["variety_label"]) in vb_lookup else np.nan
        for _, r in all_var.iterrows()
    ]
    return all_fruit[FRUIT_METRIC_COLS], all_var[VAR_METRIC_COLS]


def _write_report(
    by_fruit: pd.DataFrame, by_variety: pd.DataFrame, params_df: pd.DataFrame,
    selected_families: list[str], report_path: Path,
) -> None:
    """Write dependency-free Week 3 modeling summary report."""
    fcols_fruit = {"rmse", "mae", "r2"}
    fcols_var = {"rmse", "mae", "r2", "delta_rmse_vs_variety_baseline"}
    fcols_param = {"inner_cv_rmse"}

    spectral_w = by_fruit[(by_fruit["cohort"] == "white_od_440") & (by_fruit["fruit_type"] == "Pooled")
                          & (~by_fruit["model_name"].str.startswith("baseline_"))].sort_values("rmse")
    vb_pooled_df = by_fruit[(by_fruit["cohort"] == "white_od_440") & (by_fruit["fruit_type"] == "Pooled")
                            & (by_fruit["model_name"] == "baseline_variety_mean")]
    summary_lines = []
    if not spectral_w.empty and not vb_pooled_df.empty:
        best_row = spectral_w.iloc[0]
        vb_pooled = vb_pooled_df.iloc[0]
        best_var_rows = by_variety[(by_variety["cohort"] == "white_od_440") & (by_variety["model_name"] == best_row["model_name"])]
        reg_total = best_var_rows[~best_var_rows["uncertain_small_group"]]
        reg_beats = reg_total[reg_total["delta_rmse_vs_variety_baseline"] < 0]
        summary_lines = [
            f"- Best `white_od_440` pooled model: **`{best_row['model_name']}`** (Pooled RMSE = **{best_row['rmse']:.4f}**, MAE = **{best_row['mae']:.4f}**, R² = **{best_row['r2']:.4f}**) vs. `baseline_variety_mean` (Pooled RMSE = **{vb_pooled['rmse']:.4f}**).",
            f"- Within-variety check for `{best_row['model_name']}` on `white_od_440`: beats `baseline_variety_mean` in **{len(reg_beats)}/{len(reg_total)}** non-small varieties (`delta_rmse_vs_variety_baseline < 0`).",
        ]

    lines = [
        "# Week 3 — Nested Fruit-Grouped Spectral Modeling (PLS & Ridge)", "",
        "## 1. Modeling Setup & Hyperparameter Search Grids",
        "- Locked outer CV: `outputs/baselines/cv_folds.csv` (5-fold `StratifiedGroupKFold` on `fruit_group_id`).",
        "- Inner CV: `GroupKFold(n_splits=5)` on `fruit_group_id` inside `GridSearchCV(scoring='neg_root_mean_squared_error', refit=True)`.",
        "- Preprocessing inside `Pipeline`: `StandardScaler()` on the 18 spectral channels (`410..940` nm), plus `OneHotEncoder(handle_unknown='ignore')` on `variety_harmonised` for `spectra_plus_variety`.",
        "- Feature cohorts: `white_od` (`white_od_complete == True`, zero imputation) and `raw` (all rows, scored on both `all_442` and `white_od_440`).",
        *[f"- `{fam}`: {MODEL_REGISTRY[fam]['grid_desc']}" for fam in selected_families],
        "", "## 2. Inner-CV Selected Hyperparameters by Outer Fold",
        _df_to_md(params_df, float_cols=fcols_param), "",
        "## 3. Out-of-Fold Fruit-Level Metrics vs. Week 2 Baselines",
        _df_to_md(by_fruit, float_cols=fcols_fruit), "",
        "## 4. Out-of-Fold Variety-Level Metrics vs. Variety-Mean Baseline",
        "> `delta_rmse_vs_variety_baseline = model_rmse - baseline_variety_mean_rmse` (negative = beats variety-mean baseline). Small groups (`Indian`, `Thai guava`, `White`) are flagged `uncertain_small_group = True`.",
        "", _df_to_md(by_variety, float_cols=fcols_var), "",
        "## 5. Within-Variety Performance & Small-Group Caveats",
        *summary_lines,
        "- Small-group caveats: `Indian` (n=2, 1 fruit) has missing white references (`white_od_complete == False`) and is unseen in training on its outer fold; `Thai guava` (n=11, 4 fruits) and original `White` (n=7, 3 fruits) remain high-variance slices and should not drive model selection.", "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_train_evaluate(
    master_path: Path | None = None,
    folds_path: Path | None = None,
    baseline_dir: Path | None = None,
    output_dir: Path | None = None,
    report_path: Path | None = None,
    config_path: Path | None = None,
    models: list[str] | None = None,
) -> dict[str, Path]:
    """Run nested fruit-grouped spectral modeling and write Week 3 artifacts."""
    cfg, root = load_config(config_path)
    logger = setup_logger("train_evaluate", resolve_path(cfg["paths"]["logs_dir"], root))
    wavelengths = [int(w) for w in cfg["wavelengths"]]

    m_path = master_path or (resolve_path(cfg["paths"]["processed_dir"], root) / "master_sample_table.csv")
    b_dir = baseline_dir or (root / "outputs" / "baselines")
    f_path = folds_path or (b_dir / "cv_folds.csv")
    out_dir = output_dir or (root / "outputs" / "modeling")
    rep_path = report_path or (root / "reports" / "week_03_modeling.md")
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = list(MODEL_REGISTRY) if not models else list(models)
    unknown = [m for m in selected if m not in MODEL_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown model families: {unknown}. Available: {list(MODEL_REGISTRY)}")

    df = load_and_validate_inputs(m_path, f_path)
    base_fruit = pd.read_csv(b_dir / "baseline_metrics_by_fruit.csv")
    base_var = pd.read_csv(b_dir / "baseline_metrics_by_variety.csv")

    pred_frames, param_rows, model_order = [], [], []
    for fam in selected:
        for fset in FEATURE_SETS:
            spec_cols = [f"{fset}_{w}" for w in wavelengths]
            for cset in COVARIATE_SETS:
                mname = f"{fam}_{fset}_{cset}"
                logger.info("Running nested CV for %s ...", mname)
                preds, p_rows = _run_model_nested_cv(df, fam, fset, cset, spec_cols)
                pred_frames.append(preds)
                param_rows.extend(p_rows)
                model_order.append(mname)

    preds_df = pd.concat(pred_frames, axis=0, ignore_index=True)[PRED_COLS]
    params_df = pd.DataFrame(param_rows)[PARAM_COLS]
    by_fruit, by_variety = evaluate_predictions(preds_df, model_order, base_fruit, base_var)

    paths = {
        "held_out_predictions": out_dir / "held_out_predictions.csv",
        "metrics_by_fruit": out_dir / "metrics_by_fruit.csv",
        "metrics_by_variety": out_dir / "metrics_by_variety.csv",
        "best_params_by_fold": out_dir / "best_params_by_fold.csv",
        "report": rep_path,
    }
    preds_df.to_csv(paths["held_out_predictions"], index=False)
    by_fruit.to_csv(paths["metrics_by_fruit"], index=False)
    by_variety.to_csv(paths["metrics_by_variety"], index=False)
    params_df.to_csv(paths["best_params_by_fold"], index=False)
    _write_report(by_fruit, by_variety, params_df, selected, rep_path)
    logger.info("Saved %d model evaluations (%d prediction rows) to %s", len(model_order), len(preds_df), out_dir)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Nested grouped CV spectral modeling (PLS & Ridge).")
    parser.add_argument("--model", choices=["all", *MODEL_REGISTRY.keys()], default="all", help="Model family or 'all'.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to project_config.yaml.")
    args = parser.parse_args()
    run_train_evaluate(config_path=args.config, models=None if args.model == "all" else [args.model])


if __name__ == "__main__":
    main()
