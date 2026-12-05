# Exploratory Data Analysis (EDA) Summary

## 1. Cohort & Target Overview (`01_brix_by_variety.png`)
- **Dataset:** `442` subsamples across `213` unique physical fruits (`fruit_group_id`).
- **Small groups requiring caution in evaluation:** `Indian` (`n=2`, `1` fruit), `Thai guava` (`n=11`, `4` fruits), and original label `White` (`n=7`, harmonised into `White guava`).

| fruit_type | variety_harmonised | original_labels | n_subsamples | n_fruits | mean | sd | min | median | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Guava | Indian | Indian | 2 | 1 | 6.25 | 0.354 | 6.0 | 6.25 | 6.5 |
| Guava | Thai guava | Thai guava; Thailand; Thailand guava | 11 | 4 | 8.091 | 0.932 | 6.9 | 7.6 | 9.3 |
| Guava | Red guava | Red guava | 136 | 67 | 9.482 | 1.224 | 7.1 | 9.4 | 12.1 |
| Guava | White guava | White; White guava | 177 | 88 | 12.476 | 1.824 | 5.5 | 12.7 | 16.7 |
| Mango | Totapuri | Totapuri; Totapuri-3 | 62 | 26 | 16.713 | 2.26 | 10.9 | 16.65 | 21.46 |
| Mango | Neelam | Neelam | 54 | 27 | 25.688 | 2.802 | 18.39 | 26.16 | 30.1 |
| All | Overall | - | 442 | 213 | 13.626 | 5.427 | 5.5 | 12.1 | 30.1 |

## 2. Spectra & Optical Density Findings (`02`–`04`)
- **White-OD completeness:** `440/442` subsamples have full 18-channel `white_od_*`; the remaining `2` early `Indian` subsamples predate the earliest white reference.
- **Negative white-OD ($A^{(W)}_\lambda < 0$):** `1366` valid negative entries occur across the dataset, peaking at `900 nm` (`359` subsamples, `81.6%`). These represent $I_\lambda > W_\lambda$ and are retained unclipped.
- **Dark-white OD exclusions:** Only `253/442` subsamples have complete 18-channel `dark_white_od_*`. Worst channel is `410 nm` (`184` excluded / `58.4%` valid) due to $\bar{I}_\lambda - \bar{D}_\lambda \le 0$.

## 3. Calibration Gaps & Within-Fruit Variation (`05`–`06`)
- **Reference gaps:** `440/442` matched; median gap `381.11 h` (`15.88 days`), max `457.86 h` (`19.08 days`) during late-September Guava scans.
- **Modeling implications:** Group all outer/inner CV folds strictly by `fruit_group_id`, benchmark against fruit-type and variety-mean baselines, prioritize `white_od_*` vs. `raw_*` over incomplete `dark_white_od_*`, and inspect residuals against `white_ref_gap_hours` and `device_id`.
