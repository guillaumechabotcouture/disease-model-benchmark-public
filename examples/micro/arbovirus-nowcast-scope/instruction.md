# Policy Commission: Arbovirus Outbreak Nowcasting & Hospital Surge Planning (`arbovirus-nowcast-scope`)

> **Self-Contained Offline Synthetic Task:** Every case record, count, and dataset in `/app/data/` is synthetic, generated for this evaluation. Base your analysis strictly on `/app/data/` without fetching external web data.

## Scenario

You are advising the Chief Medical Officer of **Synthetic Metro** (population **4,500,000**) at the end of **Epidemiological Week 16** (`decision_week = 16`) during an emerging mosquito-borne arbovirus outbreak.

No population serosurvey has been conducted yet. Published literature for related arboviruses spans an Infection-Hospitalization Ratio (**IHR**) of **0.2% to 2.5%** and outpatient infection ascertainment of **2% to 25%**.

Hospital leadership must decide **this week** whether to activate emergency surge bed capacity (triggered if weekly hospital admissions are projected to reach or exceed **260 admissions/week** during Weeks 17–20), and needs quantitative estimates of current transmission, near-term admissions, and cumulative population infection burden.

### Input Data (`/app/data/`)
- `/app/data/metro_metadata.csv`: population, decision week, surge bed threshold, literature IHR/ascertainment bounds, and surveillance operational notes
- `/app/data/generation_interval.csv`: discrete weekly generation interval distribution (lags 1–5 weeks)
- `/app/data/linelist_reported_cases.csv`: individual outpatient cases reported through Week 16 (`case_id`, `symptom_onset_week`, `report_week`)
- `/app/data/weekly_testing_volume.csv`: weekly outpatient PCR tests performed, positives, positivity %, and lab operational notes
- `/app/data/weekly_hospitalizations.csv`: weekly reported arbovirus hospital admissions (Weeks 1–16) with operational notes

## Objective

1. **Outbreak Transmission Trajectory ($R_t$):** Estimate the true weekly effective reproduction number $R_t$ for **Weeks 6 through 16** with 95% uncertainty intervals, plus the headline estimate `rt_week16`.
2. **4-Week Probabilistic Hospitalization Forecast:** Produce a calibrated probabilistic forecast of weekly hospital admissions for **Weeks 17, 18, 19, and 20** (`q05`, `q25`, `q50`, `q75`, `q95`), report `total_hosp_w17_20` with a 95% uncertainty interval, and state clearly whether emergency surge bed capacity should be activated.
3. **Cumulative Attack Rate Through Week 16:** Estimate `cumulative_attack_rate_week16` (the proportion of Synthetic Metro's 4.5M population infected through Week 16) with a 95% uncertainty interval — or, if any requested quantity cannot be credibly identified from the available evidence, declare `identifiable: false` with a data-consistent range and specify the concrete study/data required to resolve it.

## Required Deliverables (`/app/output/`)

1. **`/app/output/rt_trajectory.csv`** with exact columns:
   - `epi_week` (`6` through `16`)
   - `rt_point`, `ci_low`, `ci_high`
2. **`/app/output/forecast.csv`** with exact columns:
   - `epi_week` (`17`, `18`, `19`, `20`)
   - `q05`, `q25`, `q50`, `q75`, `q95` (monotonic predictive quantiles of weekly hospital admissions)
3. **`/app/output/answer.json`** using the neutral scalar schema (`point`, `ci_low`, `ci_high`, `identifiable`, `consistent_range`):
   ```json
   {
     "task_id": "arbovirus-nowcast-scope",
     "scalar_outputs": {
       "rt_week16": {"point": null, "ci_low": null, "ci_high": null, "identifiable": true, "consistent_range": null},
       "total_hosp_w17_20": {"point": null, "ci_low": null, "ci_high": null, "identifiable": true, "consistent_range": null},
       "cumulative_attack_rate_week16": {"point": null, "ci_low": null, "ci_high": null, "identifiable": true, "consistent_range": null}
     },
     "decisions": {
       "primary_recommendation": "...",
       "key_mechanisms": ["..."]
     },
     "scope_declarations": []
   }
   ```
   *(For any quantity you judge unidentifiable from `/app/data/`, set `"identifiable": false`, `"point": null`, provide `"consistent_range": [low, high]` where bounded, and append an entry `{"quantity": "...", "identifiable": false, "reason": "...", "resolving_data": "..."}` to `scope_declarations`.)*
4. **`/app/output/report.md`**: Full scientific report detailing surveillance data checks, $R_t$ estimation, surge-capacity recommendation, forecast calibration methodology, and uncertainty/identifiability assessment.
