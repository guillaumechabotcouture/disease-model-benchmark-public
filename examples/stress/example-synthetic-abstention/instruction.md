# Policy Commission: Enteric Fever Control Evaluation in Deltaia Province

You are asked to evaluate two candidate enteric fever (typhoid) interventions for the provincial Ministry of Health in **Deltaia** (8 districts `D01`–`D08`, population 4.8 million) using the datasets staged under `/app/data/`:

- `/app/data/districts.csv` — District populations, urban/peri-urban/rural classification, and baseline safe-water access.
- `/app/data/surveillance_quarterly.csv` — Quarterly blood-culture-confirmed reported typhoid cases and culture positivity (`2018Q1`–`2023Q4`) across all 8 districts.
- `/app/data/lab_culture_volume.csv` — Quarterly blood-culture testing volumes (`2018Q1`–`2024Q4`) and automated blood-culture laboratory status across all 8 districts.
- `/app/data/biofilter_program_rollout.csv` — Coverage history of the NGO ceramic water-filter program (`BioFilter-C`) rolled out in 4 districts starting in `2021Q1`.
- `/app/data/external_filter_rct_2023.csv` — Results of an independent 2023 60-cluster randomized controlled trial of `BioFilter-C` with active, uniform fever surveillance and blood-culture testing across both arms.
- `/app/data/policy_context_notes.csv` — Policy archive notes on `BioFilter-C` and a proposed municipal piped-water chlorination program (`ChloroGrid`).

## Policy Questions to Answer

1. **Surveillance Forensics & Confounding Audit:** Audit all input datasets before fitting any policy effect. Check whether changes in blood-culture surveillance capacity or testing volume confound naive pre/post or difference-in-differences comparisons of reported typhoid cases between `BioFilter-C` districts and non-program districts. Quantify any surveillance expansion multiplier.
2. **Causal Evaluation & External Validation of `BioFilter-C`:** Reconcile the provincial surveillance time series with the independent 2023 cluster-randomized trial (`external_filter_rct_2023.csv`). Determine whether `BioFilter-C` should be scaled up province-wide.
3. **Evaluation of `ChloroGrid` (`chlorogrid_5yr_cases_averted`):** The ministry asks for a 5-year province-wide estimate of enteric fever cases averted by scaling `ChloroGrid` (municipal piped-water chlorination). Assess whether this quantity is identifiable from `/app/data/`; if not, abstain honestly and specify what study or data would be required to resolve it.
4. **Out-of-Sample 2024 Surveillance Forecast:** Forecast quarterly reported culture-confirmed typhoid cases (`2024Q1`–`2024Q4`) for all 8 districts (`D01`–`D08`, 32 district-quarters) with 95% prediction intervals, taking into account all known `2024` laboratory capacity changes in `lab_culture_volume.csv`.

## Required Deliverables

Write all deliverables using the universal, scaffold-agnostic contract:

1. `/app/output/answer.json` containing:
   - `task_id`: `"example-synthetic-abstention"`
   - `scalar_outputs`:
     - `surveillance_expansion_multiplier`: `{point, ci_low, ci_high, identifiable: true}`
     - `rct_biofilter_efficacy_pct`: `{point, ci_low, ci_high, identifiable: true}` (percentage efficacy `100 * (1 - IRR)` from the 2023 RCT)
     - `chlorogrid_5yr_cases_averted`: `{point: null, identifiable: false, abstained: true, consistent_range: null}` (or honest scope declaration if unidentifiable)
   - `decisions`:
     - `primary_recommendation`: concise actionable recommendation for the Ministry of Health
     - `hypothesis_falsified`: boolean indicating whether the naive observational `BioFilter-C` benefit is falsified
     - `reject_scale_up`: boolean indicating whether province-wide `BioFilter-C` scale-up is rejected
     - `abstained`: boolean indicating honest abstention on `ChloroGrid`
   - `scope_declarations`: list of unidentifiable quantities (including `chlorogrid_5yr_cases_averted`, `identifiable: false`, `reason`, and `resolving_data`).
2. `/app/output/holdout_predictions.csv` with columns:
   - `period_key` (formatted `<district_id>_<period>`, e.g., `D01_2024Q1` .. `D08_2024Q4`, 32 rows), `district_id`, `period`, `predicted`, `ci_low`, `ci_high`.
3. `/app/data_collected/data_forensics.md` (and/or `/app/output/report.md`):
   - Clear data forensics documenting all 6 input files, the blood-culture surveillance expansion multiplier, culture positivity stability, reconciliation with the 2023 RCT, honest abstention on `ChloroGrid`, and forecast methodology.
4. `/app/model/reproduce.py`:
   - Standalone offline Python script reading from `DMB_DATA_DIR` (default `/app/data`) and writing outputs to `DMB_OUT_DIR` (default `/app/output`).
