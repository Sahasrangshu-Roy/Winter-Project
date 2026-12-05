"""Lean Exploratory Data Analysis (EDA) for Fruit Brix Prediction.

Reads `data/processed/master_sample_table.csv` and `data/processed/reference_summary.csv`
(read-only) and produces 3 summary CSV tables, 6 publication-grade PNG figures, and a
concise Markdown report at `reports/exploratory_data_analysis.md`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, resolve_path, setup_logger

DPI = 300
FRUIT_COLORS = {"Guava": "#2ca02c", "Mango": "#ff7f0e"}
VARIETY_COLORS = {
    "White guava": "#1b9e77",
    "Red guava": "#d95f02",
    "Thai guava": "#7570b3",
    "Indian": "#e7298a",
    "Totapuri": "#66a61e",
    "Neelam": "#e6ab02",
}


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _validate_columns(
    master: pd.DataFrame,
    refs: pd.DataFrame,
    wavelengths: list[int],
) -> None:
    req_m = [
        "sample_row_id", "fruit_type", "variety_original", "variety_harmonised",
        "fruit_group_id", "device_id", "channel_id", "received_at",
        "brix_value", "white_ref_matched", "white_ref_gap_hours",
    ] + [f"{p}{wl}" for p in ("raw_", "white_od_", "dark_white_od_") for wl in wavelengths]

    req_r = [
        "reference_type", "reference_date", "reference_datetime",
        "device_id", "channel_id",
    ] + [f"ref_mean_{wl}" for wl in wavelengths]

    missing_m = [c for c in req_m if c not in master.columns]
    missing_r = [c for c in req_r if c not in refs.columns]
    if missing_m:
        raise ValueError(f"master_sample_table.csv missing required columns: {missing_m[:5]}")
    if missing_r:
        raise ValueError(f"reference_summary.csv missing required columns: {missing_r[:5]}")


# ---------------------------------------------------------------------------
# 1. Summary Tables (3 consolidated CSVs)
# ---------------------------------------------------------------------------

def build_tables(
    master: pd.DataFrame,
    wavelengths: list[int],
    out_dir: Path,
) -> dict[str, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Table 1: Brix summary by fruit type and harmonised variety (+ overall row)
    rows = []
    for (ft, var), g in master.groupby(["fruit_type", "variety_harmonised"], sort=True):
        b = pd.to_numeric(g["brix_value"], errors="coerce").dropna()
        rows.append({
            "fruit_type": ft,
            "variety_harmonised": var,
            "original_labels": "; ".join(sorted(g["variety_original"].dropna().unique())),
            "n_subsamples": len(g),
            "n_fruits": g["fruit_group_id"].nunique(),
            "mean": round(float(b.mean()), 3) if len(b) else np.nan,
            "sd": round(float(b.std(ddof=1)), 3) if len(b) >= 2 else np.nan,
            "min": round(float(b.min()), 3) if len(b) else np.nan,
            "median": round(float(b.median()), 3) if len(b) else np.nan,
            "max": round(float(b.max()), 3) if len(b) else np.nan,
        })
    brix_tbl = pd.DataFrame(rows).sort_values(["fruit_type", "median"]).reset_index(drop=True)
    b_all = pd.to_numeric(master["brix_value"], errors="coerce").dropna()
    brix_tbl.loc[len(brix_tbl)] = {
        "fruit_type": "All",
        "variety_harmonised": "Overall",
        "original_labels": "-",
        "n_subsamples": len(master),
        "n_fruits": master["fruit_group_id"].nunique(),
        "mean": round(float(b_all.mean()), 3) if len(b_all) else np.nan,
        "sd": round(float(b_all.std(ddof=1)), 3) if len(b_all) >= 2 else np.nan,
        "min": round(float(b_all.min()), 3) if len(b_all) else np.nan,
        "median": round(float(b_all.median()), 3) if len(b_all) else np.nan,
        "max": round(float(b_all.max()), 3) if len(b_all) else np.nan,
    }
    brix_tbl.to_csv(out_dir / "brix_by_variety.csv", index=False)

    # Table 2: Per-wavelength spectral, negative white-OD, and dark-white-OD audit
    wl_rows = []
    n_total = len(master)
    for wl in wavelengths:
        raw = pd.to_numeric(master[f"raw_{wl}"], errors="coerce").dropna()
        wod = pd.to_numeric(master[f"white_od_{wl}"], errors="coerce").dropna()
        dod_valid = int(master[f"dark_white_od_{wl}"].notna().sum())
        n_neg = int((wod < 0).sum())
        wl_rows.append({
            "wavelength_nm": wl,
            "raw_mean": round(float(raw.mean()), 2) if len(raw) else np.nan,
            "raw_sd": round(float(raw.std(ddof=1)), 2) if len(raw) >= 2 else np.nan,
            "white_od_mean": round(float(wod.mean()), 4) if len(wod) else np.nan,
            "white_od_sd": round(float(wod.std(ddof=1)), 4) if len(wod) >= 2 else np.nan,
            "n_neg_white_od": n_neg,
            "pct_neg_white_od": round(100.0 * n_neg / len(wod), 1) if len(wod) else np.nan,
            "n_valid_dark_od": dod_valid,
            "n_excluded_dark_od": n_total - dod_valid,
            "pct_valid_dark_od": round(100.0 * dod_valid / n_total, 1) if n_total else 0.0,
        })
    wl_tbl = pd.DataFrame(wl_rows)
    wl_tbl.to_csv(out_dir / "wavelength_audit.csv", index=False)

    # Table 3: White-reference matching & calibration gap summary
    gap_rows = []
    groups = [("Overall", master)] + [(ft, g) for ft, g in master.groupby("fruit_type", sort=True)]
    for label, g in groups:
        gaps_h = pd.to_numeric(g["white_ref_gap_hours"], errors="coerce").dropna()
        matched = int(g["white_ref_matched"].astype(bool).sum())
        gap_rows.append({
            "group": label,
            "n_subsamples": len(g),
            "n_matched": matched,
            "n_unmatched": len(g) - matched,
            "min_h": round(float(gaps_h.min()), 2) if len(gaps_h) else np.nan,
            "median_h": round(float(gaps_h.median()), 2) if len(gaps_h) else np.nan,
            "p95_h": round(float(gaps_h.quantile(0.95)), 2) if len(gaps_h) else np.nan,
            "max_h": round(float(gaps_h.max()), 2) if len(gaps_h) else np.nan,
            "median_days": round(float(gaps_h.median()) / 24.0, 2) if len(gaps_h) else np.nan,
            "max_days": round(float(gaps_h.max()) / 24.0, 2) if len(gaps_h) else np.nan,
        })
    gap_tbl = pd.DataFrame(gap_rows)
    gap_tbl.to_csv(out_dir / "reference_gap_summary.csv", index=False)

    return {"brix": brix_tbl, "wavelength": wl_tbl, "gap": gap_tbl}


# ---------------------------------------------------------------------------
# 2. Focused Plots (6 figures)
# ---------------------------------------------------------------------------

def plot_brix_by_variety(master: pd.DataFrame, fig_dir: Path) -> Path:
    order = (
        master.groupby(["fruit_type", "variety_harmonised"])["brix_value"]
        .median()
        .reset_index()
        .sort_values(["fruit_type", "brix_value"])["variety_harmonised"]
        .tolist()
    )
    palette = {v: VARIETY_COLORS.get(v, "#4c72b0") for v in order}

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.boxplot(
        data=master, x="variety_harmonised", y="brix_value", hue="variety_harmonised",
        order=order, palette=palette, width=0.5, boxprops={"alpha": 0.45},
        showfliers=False, legend=False, ax=ax,
    )
    sns.stripplot(
        data=master, x="variety_harmonised", y="brix_value", hue="variety_harmonised",
        order=order, palette=palette, jitter=0.22, alpha=0.7, size=3.8,
        legend=False, ax=ax,
    )
    labels = []
    for v in order:
        sub = master[master["variety_harmonised"] == v]
        flag = " *" if len(sub) < 15 else ""
        labels.append(f"{v}{flag}\n(n={len(sub)}, f={sub['fruit_group_id'].nunique()})")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_title("Brix Distribution by Fruit Type & Harmonised Variety (* small group: n < 15)")
    ax.set_xlabel("Harmonised Variety (n = subsamples, f = physical fruits)")
    ax.set_ylabel("Total Soluble Solids (°Brix)")
    return _save(fig, fig_dir / "01_brix_by_variety.png")


def plot_spectra_panels(
    master: pd.DataFrame,
    wavelengths: list[int],
    prefix: str,
    ylabel: str,
    title: str,
    out_path: Path,
    zero_line: bool = False,
) -> Path:
    wls = np.array(wavelengths)
    cols = [f"{prefix}{wl}" for wl in wavelengths]
    fruits = sorted(master["fruit_type"].dropna().unique())
    fig, axes = plt.subplots(1, len(fruits), figsize=(6.0 * len(fruits), 4.6), sharey=True)
    axes = [axes] if len(fruits) == 1 else list(axes)

    for ax, ft in zip(axes, fruits):
        sub_ft = master[master["fruit_type"] == ft]
        # Deterministic subset of up to 40 individual spectra in light grey
        sample_bg = sub_ft[cols].dropna(how="all").iloc[:: max(1, len(sub_ft) // 40)]
        for _, row in sample_bg.iterrows():
            ax.plot(wls, row.to_numpy(dtype=float), color="#999999", alpha=0.14, linewidth=0.8)

        if zero_line:
            ax.axhline(0.0, color="#222222", linestyle=":", linewidth=1.1)

        for var, sub_v in sub_ft.groupby("variety_harmonised", sort=True):
            mean_curve = sub_v[cols].mean(axis=0).to_numpy(dtype=float)
            n_val = int(sub_v[cols[0]].notna().sum())
            ls = "--" if len(sub_v) < 15 else "-"
            ax.plot(
                wls, mean_curve, linestyle=ls, marker="o", markersize=3.5, linewidth=2.0,
                color=VARIETY_COLORS.get(var, "#333333"),
                label=f"{var} (n={n_val})",
            )
        ax.set_xticks(wls)
        ax.set_xticklabels([str(w) for w in wls], rotation=45, fontsize=8)
        ax.set_title(f"{ft} (n={len(sub_ft)} subsamples)")
        ax.set_xlabel("Wavelength (nm)")
        ax.legend(loc="best", fontsize=8)

    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, y=1.02, fontsize=11.5, fontweight="bold")
    return _save(fig, out_path)


def plot_od_audit(wl_tbl: pd.DataFrame, fig_dir: Path) -> Path:
    wls = wl_tbl["wavelength_nm"].astype(str).tolist()
    x = np.arange(len(wls))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel A: Valid negative white-OD percentage
    pct_neg = wl_tbl["pct_neg_white_od"].fillna(0.0)
    bars1 = ax1.bar(x, pct_neg, color="#d95f02", edgecolor="#333333", linewidth=0.5)
    for b, pct in zip(bars1, pct_neg):
        if pct >= 1.0:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{pct:.0f}%", ha="center", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(wls, rotation=45, fontsize=8)
    ax1.set_ylim(0, 108)
    ax1.set_title("Valid Negative White-OD ($I_\\lambda > W_\\lambda$)")
    ax1.set_xlabel("Wavelength (nm)")
    ax1.set_ylabel("Matched Subsamples with $A^{(W)}_\\lambda < 0$ (%)")

    # Panel B: Dark-white OD completeness
    pct_dod = wl_tbl["pct_valid_dark_od"].fillna(0.0)
    colors2 = ["#d73027" if p < 70 else "#4575b4" for p in pct_dod]
    bars2 = ax2.bar(x, pct_dod, color=colors2, edgecolor="#333333", linewidth=0.5)
    for b, pct in zip(bars2, pct_dod):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{pct:.0f}%", ha="center", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(wls, rotation=45, fontsize=8)
    ax2.set_ylim(0, 112)
    ax2.set_title("Dark-White OD Completeness ($I_\\lambda - D_\\lambda > 0$)")
    ax2.set_xlabel("Wavelength (nm)")
    ax2.set_ylabel("Valid Subsamples (%)")

    return _save(fig, fig_dir / "04_od_audit_negative_and_dark.png")


def plot_reference_and_gaps(
    master: pd.DataFrame,
    refs: pd.DataFrame,
    wavelengths: list[int],
    fig_dir: Path,
) -> Path:
    wls = np.array(wavelengths)
    ref_cols = [f"ref_mean_{wl}" for wl in wavelengths]
    white_refs = refs[refs["reference_type"] == "white"].sort_values("reference_datetime")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # Panel A: White reference spectra across dates & hardware
    cmap = plt.get_cmap("tab10")
    for idx, (_, row) in enumerate(white_refs.iterrows()):
        ls = "-" if int(row["device_id"]) == 1 else "--"
        ax1.plot(
            wls, row[ref_cols].to_numpy(dtype=float), linestyle=ls, marker="o",
            markersize=3, linewidth=1.4, color=cmap(idx % 10),
            label=f"{row['reference_date']} (D{int(row['device_id'])}/C{int(row['channel_id'])})",
        )
    ax1.set_xticks(wls)
    ax1.set_xticklabels([str(w) for w in wls], rotation=45, fontsize=8)
    ax1.set_title(f"White Reference Spectra (m={len(white_refs)} scans)")
    ax1.set_xlabel("Wavelength (nm)")
    ax1.set_ylabel("Mean White Intensity (a.u.)")
    if len(white_refs) > 0:
        ax1.legend(fontsize=7.2, ncol=2, loc="upper right")

    # Panel B: Reference age over acquisition timeline
    matched = master[master["white_ref_matched"].astype(bool)].copy()
    if not matched.empty:
        matched["acq_dt"] = pd.to_datetime(matched["received_at"], utc=True).dt.tz_localize(None)
        matched["gap_days"] = pd.to_numeric(matched["white_ref_gap_hours"], errors="coerce") / 24.0
        for ft, g in matched.groupby("fruit_type", sort=True):
            ax2.scatter(
                g["acq_dt"], g["gap_days"],
                color=FRUIT_COLORS.get(ft, "#4c72b0"), alpha=0.72, s=24,
                label=f"{ft} (n={len(g)})",
            )
        ax2.legend(loc="upper left")
    ax2.set_title("Matched White-Reference Age Over Time")
    ax2.set_xlabel("Sample Acquisition Date")
    ax2.set_ylabel("Elapsed Time Since Matched Reference (Days)")
    ax2.tick_params(axis="x", rotation=25)

    return _save(fig, fig_dir / "05_reference_spectra_and_gaps.png")


def plot_within_fruit_variation(
    master: pd.DataFrame,
    wavelengths: list[int],
    fig_dir: Path,
) -> Path:
    raw_cols = [f"raw_{wl}" for wl in wavelengths]
    wls = np.array(wavelengths)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel A: Side-to-side Brix range per physical fruit
    fb = master.groupby(["fruit_group_id", "fruit_type"])["brix_value"].agg(["count", "min", "max"]).reset_index()
    multi = fb[fb["count"] >= 2].assign(brix_range=lambda d: d["max"] - d["min"])
    if not multi.empty:
        for ft, g in multi.groupby("fruit_type", sort=True):
            ax1.hist(
                g["brix_range"].dropna(), bins=18, alpha=0.65, edgecolor="white",
                color=FRUIT_COLORS.get(ft, "#4c72b0"), label=f"{ft} (fruits={len(g)})",
            )
        n_nz = int((multi["brix_range"] > 1e-6).sum())
        ax1.set_title(f"Within-Fruit Brix Range ({n_nz}/{len(multi)} Multi-Side Fruits Vary)")
        ax1.legend()
    else:
        ax1.set_title("Within-Fruit Brix Range (No Multi-Side Fruits)")
    ax1.set_xlabel("Max − Min °Brix Within Same Physical Fruit")
    ax1.set_ylabel("Physical Fruit Count")

    # Panel B: Side-to-side raw spectral CV%
    cv_records = []
    for (_, ft), g in master.groupby(["fruit_group_id", "fruit_type"]):
        if len(g) < 2:
            continue
        cv = (100.0 * g[raw_cols].std(ddof=1) / g[raw_cols].mean().replace(0, np.nan)).abs()
        for wl, val in zip(wavelengths, cv.to_numpy()):
            if pd.notna(val):
                cv_records.append({"fruit_type": ft, "wl": wl, "cv_pct": float(val)})
    cv_df = pd.DataFrame(cv_records)
    if not cv_df.empty:
        for ft, g in cv_df.groupby("fruit_type", sort=True):
            med = g.groupby("wl")["cv_pct"].median().reindex(wavelengths)
            ax2.plot(
                wls, med, "-o", markersize=3.8, linewidth=2.0,
                color=FRUIT_COLORS.get(ft, "#4c72b0"), label=f"{ft} Median CV%",
            )
        ax2.legend()
    ax2.set_xticks(wls)
    ax2.set_xticklabels([str(w) for w in wls], rotation=45, fontsize=8)
    ax2.set_title("Within-Fruit (Side-to-Side) Raw Spectral Variability")
    ax2.set_xlabel("Wavelength (nm)")
    ax2.set_ylabel("Median Within-Fruit CV (%)")

    return _save(fig, fig_dir / "06_within_fruit_variation.png")


# ---------------------------------------------------------------------------
# 3. Concise Markdown Report
# ---------------------------------------------------------------------------

def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(lines)


def write_report(
    master: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    wavelengths: list[int],
    path: Path,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    wl_tbl, gap_tbl = tables["wavelength"], tables["gap"]
    ov_gap = gap_tbl.loc[gap_tbl["group"] == "Overall"].iloc[0]
    wod_complete = int(master[[f"white_od_{w}" for w in wavelengths]].notna().all(axis=1).sum())
    dod_complete = int(master[[f"dark_white_od_{w}" for w in wavelengths]].notna().all(axis=1).sum())
    worst_dod = wl_tbl.sort_values("pct_valid_dark_od").iloc[0]
    peak_neg = wl_tbl.sort_values("n_neg_white_od", ascending=False).iloc[0]

    text = f"""# Exploratory Data Analysis (EDA) Summary

## 1. Cohort & Target Overview (`01_brix_by_variety.png`)
- **Dataset:** `{len(master)}` subsamples across `{master['fruit_group_id'].nunique()}` unique physical fruits (`fruit_group_id`).
- **Small groups requiring caution in evaluation:** `Indian` (`n=2`, `1` fruit), `Thai guava` (`n=11`, `4` fruits), and original label `White` (`n=7`, harmonised into `White guava`).

{_md_table(tables['brix'])}

## 2. Spectra & Optical Density Findings (`02`–`04`)
- **White-OD completeness:** `{wod_complete}/{len(master)}` subsamples have full 18-channel `white_od_*`; the remaining `{len(master) - wod_complete}` early `Indian` subsamples predate the earliest white reference.
- **Negative white-OD ($A^{{(W)}}_\\lambda < 0$):** `{int(wl_tbl['n_neg_white_od'].sum())}` valid negative entries occur across the dataset, peaking at `{int(peak_neg['wavelength_nm'])} nm` (`{int(peak_neg['n_neg_white_od'])}` subsamples, `{peak_neg['pct_neg_white_od']}%`). These represent $I_\\lambda > W_\\lambda$ and are retained unclipped.
- **Dark-white OD exclusions:** Only `{dod_complete}/{len(master)}` subsamples have complete 18-channel `dark_white_od_*`. Worst channel is `{int(worst_dod['wavelength_nm'])} nm` (`{int(worst_dod['n_excluded_dark_od'])}` excluded / `{worst_dod['pct_valid_dark_od']}%` valid) due to $\\bar{{I}}_\\lambda - \\bar{{D}}_\\lambda \\le 0$.

## 3. Calibration Gaps & Within-Fruit Variation (`05`–`06`)
- **Reference gaps:** `{int(ov_gap['n_matched'])}/{int(ov_gap['n_subsamples'])}` matched; median gap `{ov_gap['median_h']} h` (`{ov_gap['median_days']} days`), max `{ov_gap['max_h']} h` (`{ov_gap['max_days']} days`) during late-September Guava scans.
- **Modeling implications:** Group all outer/inner CV folds strictly by `fruit_group_id`, benchmark against fruit-type and variety-mean baselines, prioritize `white_od_*` vs. `raw_*` over incomplete `dark_white_od_*`, and inspect residuals against `white_ref_gap_hours` and `device_id`.
"""
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def run_exploratory_analysis(
    config_path: str | Path | None = None,
    master_path: str | Path | None = None,
    reference_path: str | Path | None = None,
    output_root: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, list[str] | str]:
    cfg, root = load_config(config_path)
    logger = setup_logger("exploratory_analysis", resolve_path(cfg["paths"]["logs_dir"], root))

    processed = resolve_path(cfg["paths"]["processed_dir"], root)
    master = pd.read_csv(Path(master_path) if master_path else processed / "master_sample_table.csv")
    refs = pd.read_csv(Path(reference_path) if reference_path else processed / "reference_summary.csv")
    wavelengths = [int(w) for w in cfg["wavelengths"]]
    _validate_columns(master, refs, wavelengths)

    out_root = Path(output_root) if output_root else root / "outputs" / "exploratory_analysis"
    rep_path = Path(report_path) if report_path else root / "reports" / "exploratory_data_analysis.md"
    fig_dir, tbl_dir = out_root / "figures", out_root / "tables"

    _setup_style()
    tables = build_tables(master, wavelengths, tbl_dir)

    plots = [
        plot_brix_by_variety(master, fig_dir),
        plot_spectra_panels(
            master, wavelengths, "raw_", "Mean Raw Intensity (a.u.)",
            "Raw Spectra by Fruit Type & Harmonised Variety (Grey = Individual Subsamples)",
            fig_dir / "02_raw_spectra_by_variety.png",
        ),
        plot_spectra_panels(
            master, wavelengths, "white_od_", r"White Optical Density $A^{(W)}_\lambda$",
            "White-Referenced OD Spectra by Variety (Grey = Individual Subsamples)",
            fig_dir / "03_white_od_spectra_by_variety.png", zero_line=True,
        ),
        plot_od_audit(tables["wavelength"], fig_dir),
        plot_reference_and_gaps(master, refs, wavelengths, fig_dir),
        plot_within_fruit_variation(master, wavelengths, fig_dir),
    ]

    written = write_report(master, tables, wavelengths, rep_path)
    logger.info("EDA complete: %d tables, %d figures in %s", len(tables), len(plots), out_root)
    return {
        "tables": [str(tbl_dir / f) for f in ("brix_by_variety.csv", "wavelength_audit.csv", "reference_gap_summary.csv")],
        "plots": [str(p) for p in plots],
        "report_path": str(written),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lean EDA on master_sample_table.csv.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to project_config.yaml")
    run_exploratory_analysis(parser.parse_args().config)


if __name__ == "__main__":
    main()