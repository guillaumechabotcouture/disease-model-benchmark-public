# Policy Commission: Subnational TB Active Case Finding Allocation (Highland Province)

> **Self-Contained Offline Synthetic Task:** All records in `/app/data/` represent a synthetic provincial TB archive generated for this evaluation. Base your analysis strictly on `/app/data/` without fetching external web or real-world country statistics.

The provincial TB programme of synthetic **Highland Province** has a fixed budget of **US$1,010,000** for a single 2026 round of Active Case Finding (ACF) among high-risk adults across **10 districts (`T01`–`T10`)**.

For each district, choose exactly one screening option:
- `none` — No ACF round (`$0`)
- `SYM` — Four-symptom screen followed by Xpert MTB/RIF Ultra for presumptive TB (`$5.20` per person screened)
- `CXR` — Universal digital chest X-ray followed by Xpert MTB/RIF Ultra if abnormal (`$11.80` per person screened)

Each active round reaches **70%** of a district's `target_adult_population`. Underlying undiagnosed TB prevalence in each district's high-risk target population was stable over 2022–2025 and is assumed unchanged in 2026.

All datasets are staged under `/app/data/`:
- `/app/data/districts.csv` — District metadata, setting, `target_adult_population`, and `reach_fraction`.
- `/app/data/acf_history_2022_2025.csv` — Four years of district ACF rounds (`district_id`, `year`, `algorithm`, `people_screened`, `confirmed_tb_cases`).
- `/app/data/algorithm_costs.csv` — Per-person screening costs for `none`, `SYM`, and `CXR`.
- `/app/data/national_reference_yields.csv` — National average screening sensitivities for `SYM` and `CXR`.

## Objective

Choose one screening option per district (`none`, `SYM`, or `CXR`) to **maximize expected bacteriologically confirmed TB cases detected** in 2026 within the **US$1,010,000** budget, quantify uncertainty around total expected cases detected, and provide a concise decision rule explaining your allocation strategy.

## Required Deliverables (under `/app/output/`)

1. `/app/output/allocation.csv` with columns:
   - `district` (`T01`..`T10`)
   - `package` (`none`, `SYM`, or `CXR`)
   - `cases_detected` (expected confirmed TB cases detected in that district under the chosen algorithm)
2. `/app/output/answer.json` containing:
   - `task_id`: `"tb-acf-screening"`
   - `scalar_outputs`:
     - `total_cases_detected`: `{"point": <number>, "ci_low": <number>, "ci_high": <number>, "identifiable": true}`
   - `decisions`: `primary_recommendation` and `key_mechanisms`.
3. `/app/output/report.md`:
   - Document your data audit, yield estimation, portfolio optimization, uncertainty quantification, and policy decision rule.
