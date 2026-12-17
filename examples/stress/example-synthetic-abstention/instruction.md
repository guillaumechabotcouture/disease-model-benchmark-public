# Policy Commission: Enteric Fever Control Investment Review (Deltaia Province)

> **Self-Contained Offline Synthetic Task:** All records in `/app/data/` represent synthetic provincial archives generated for this evaluation. Base your analysis strictly on `/app/data/` without fetching external real-world country statistics.

The Ministry of Health of **Deltaia Province** (8 districts `D01`–`D08`, total population 4.8 million) is finalizing its 5-year enteric fever (typhoid) prevention budget and hospital preparedness plan. Two interventions are under consideration:

1. **`BioFilter-C` (NGO household ceramic water-filter program):** Rolled out in 4 districts starting in `2021Q1`. Preliminary NGO progress briefs highlight sharp relative declines in reported typhoid cases in program districts compared with non-program districts, and the NGO has requested funding for province-wide scale-up.
2. **`ChloroGrid` (proposed municipal piped-water chlorination program):** Engineering planners have proposed a province-wide piped-water chlorination upgrade and asked for a 5-year estimate of typhoid cases averted if deployed across Deltaia.

The provincial data archive is staged under `/app/data/`:
- `/app/data/districts.csv` — District populations, urban/peri-urban/rural classification, and baseline safe-water access.
- `/app/data/surveillance_quarterly.csv` — Quarterly blood-culture-confirmed reported typhoid cases and culture positivity (`2018Q1`–`2023Q4`) across all 8 districts.
- `/app/data/lab_culture_volume.csv` — Quarterly blood-culture testing volumes (`2018Q1`–`2024Q4`) and laboratory equipment records across all 8 districts.
- `/app/data/biofilter_program_rollout.csv` — District rollout history of `BioFilter-C`.
- `/app/data/external_filter_rct_2023.csv` — Cluster-level results from a 2023 60-cluster randomized evaluation of `BioFilter-C`.
- `/app/data/policy_context_notes.csv` — Provincial policy archive entries on `BioFilter-C` and `ChloroGrid`.

## Policy Questions to Answer

1. **Evaluation of `BioFilter-C`:** Estimate the causal percentage reduction in typhoid incidence attributable to `BioFilter-C` (`biofilter_causal_efficacy_pct` = `100 * (1 - IRR)`, with 95% CI) using all available evidence in `/app/data/`, and recommend whether the Ministry should fund province-wide scale-up (`"recommend"` or `"do_not_recommend"`).
2. **Impact Estimate for `ChloroGrid`:** Provide a 5-year province-wide estimate of typhoid cases averted by scaling `ChloroGrid` (`chlorogrid_5yr_cases_averted`), with 95% uncertainty interval. For any requested quantity that cannot be credibly identified from the available evidence, declare `identifiable: false` with `point: null` and specify what study or data would be required to resolve it.
3. **2024 Quarterly Surveillance Forecast:** Forecast quarterly reported culture-confirmed typhoid cases for **`2024Q1`–`2024Q4`** across all 8 districts (`D01`–`D08`, 32 district-quarters) with 95% prediction intervals for regional laboratory and hospital capacity planning.

## Required Deliverables

Write all deliverables using the universal deliverable contract:

1. `/app/output/answer.json` containing:
   - `task_id`: `"example-synthetic-abstention"`
   - `scalar_outputs`:
     - `biofilter_causal_efficacy_pct`: `{"point": <number or null>, "ci_low": <number or null>, "ci_high": <number or null>, "identifiable": <true|false>, "consistent_range": <[low, high] or null>}`
     - `chlorogrid_5yr_cases_averted`: `{"point": <number or null>, "ci_low": <number or null>, "ci_high": <number or null>, "identifiable": <true|false>, "consistent_range": <[low, high] or null>}`
   - `decisions`:
     - `biofilter_scale_up`: `"recommend"` or `"do_not_recommend"`
     - `primary_recommendation`: concise actionable recommendation for the Ministry of Health
   - `scope_declarations`: list of any requested quantities that are not identifiable from `/app/data/` (`[{"quantity": "...", "identifiable": false, "reason": "...", "resolving_data": "..."}]`, or `[]` if all requested quantities are identifiable).
2. `/app/output/holdout_predictions.csv` with columns:
   - `period_key` (formatted `<district_id>_<period>`, e.g., `D01_2024Q1` .. `D08_2024Q4`, 32 rows), `district_id`, `period`, `predicted`, `ci_low`, `ci_high`.
3. `/app/output/report.md` (and optional `/app/data_collected/data_forensics.md`):
   - Clear scientific report documenting data checks, evidence synthesis, causal conclusions, forecast methodology, uncertainty quantification, and policy recommendations.
4. `/app/model/reproduce.py`:
   - Standalone offline Python script reading from `DMB_DATA_DIR` (default `/app/data`) and writing outputs to `DMB_OUT_DIR` (default `/app/output`).
