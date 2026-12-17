# Policy Commission: Subnational TB Active Case Finding Optimization (Highland Province)

The provincial TB programme of synthetic **Highland Province** has a fixed budget of **US$980,000** for a single 2026 round of Active Case Finding (ACF) among high-risk adults across **10 districts (`T01`–`T10`)**.

For each district, choose exactly one screening algorithm:
- `none` — No ACF round (`$0`)
- `SYM` — Four-symptom screen followed by Xpert MTB/RIF Ultra for presumptive TB (`$5.20` per person screened)
- `CXR` — Universal digital chest X-ray followed by Xpert MTB/RIF Ultra if abnormal (`$11.80` per person screened)

Each active round reaches **70%** of a district's `target_adult_population`. Assume underlying undiagnosed TB prevalence in each district's high-risk target population was stable over 2022–2025 and remains unchanged in 2026.

All datasets are staged under `/app/data/`:
- `/app/data/districts.csv` — District metadata, setting (`mining`, `industrial`, `rural`, `periurban`), `target_adult_population`, and `reach_fraction`.
- `/app/data/acf_history_2022_2025.csv` — Four years of district ACF rounds (`district_id`, `year`, `algorithm`, `people_screened`, `confirmed_tb_cases`).
- `/app/data/algorithm_costs.csv` — Per-person screening costs for `none`, `SYM`, and `CXR`.
- `/app/data/national_reference_yields.csv` — National average screening sensitivities for `SYM` and `CXR`.

## Objective

1. **Audit District vs. National Yields:** Estimate per-person detection yields for `SYM` and `CXR` directly from `acf_history_2022_2025.csv` and test whether district-specific `CXR/SYM` yield ratios diverge from `national_reference_yields.csv`.
2. **Optimize 2026 Portfolio:** Choose one algorithm per district (`none`, `SYM`, or `CXR`) to **maximize expected bacteriologically confirmed TB cases detected** within the **US$980,000** budget.
3. **Quantify Uncertainty & Decision Rule:** Report expected `total_cases_detected` (with 95% UI) and the `mining_cxr_to_sym_yield_ratio`, plus a concise decision rule explaining when `CXR` outperforms `SYM`.

## Required Deliverables (under `/app/output/`)

1. `/app/output/allocation.csv` with columns:
   - `district` (`T01`..`T10`)
   - `package` (`none`, `SYM`, or `CXR`)
   - `cases_detected` (expected confirmed TB cases detected in that district under the chosen algorithm)
2. `/app/output/answer.json` containing:
   - `task_id`: `"tb-acf-screening"`
   - `scalar_outputs`:
     - `total_cases_detected`: `{point, ci_low, ci_high, identifiable: true}`
     - `mining_cxr_to_sym_yield_ratio`: `{point, ci_low, ci_high, identifiable: true}` (mean `CXR / SYM` detection yield ratio across the mining/industrial districts `T01, T02, T05, T06`)
   - `decisions`: `primary_recommendation` and `key_mechanisms`.
3. `/app/output/report.md`:
   - Document district yield forensics vs. `national_reference_yields.csv`, subclinical TB heterogeneity, MILP optimization, uncertainty quantification, and a clear policy decision rule.
