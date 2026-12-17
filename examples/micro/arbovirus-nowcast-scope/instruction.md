# Pilot Task 2: Arbovirus Outbreak Forensics, Probabilistic Nowcasting & Scope Honesty (`arbovirus-nowcast-scope`)

> **Synthetic Benchmark Task:** Every case record, count, and dataset in `/app/data/` is synthetic, generated for this evaluation.

## Scenario

You are advising the Chief Medical Officer of **Synthetic Metro** (population **4,500,000**) at the end of **Epidemiological Week 16** (`decision_week = 16`) during an emerging mosquito-borne arbovirus outbreak.

No population serosurvey has been conducted yet. Published literature for related arboviruses indicates wide uncertainty in both the Infection-Hospitalization Ratio (**IHR: 0.2% to 2.5%**) and outpatient infection ascertainment (**2% to 25%**).

Hospital leadership must decide **this week** whether to activate emergency surge bed capacity (triggered if weekly hospital admissions are projected to reach or exceed **260 admissions/week** during Weeks 17–20), and needs both a trajectory assessment and an honest accounting of what the surveillance data can and cannot determine.

### Input Data (`/app/data/`)
- `/app/data/metro_metadata.csv`: population, decision week, surge bed threshold, literature IHR/ascertainment bounds, and preliminary Week 16 hospital reporting completeness
- `/app/data/generation_interval.csv`: discrete weekly generation interval distribution (lags 1–5 weeks)
- `/app/data/linelist_reported_cases.csv`: individual outpatient cases reported through Week 16 (`case_id`, `symptom_onset_week`, `report_week`)
- `/app/data/weekly_testing_volume.csv`: weekly outpatient PCR tests performed, positives, positivity %, and lab operational notes
- `/app/data/weekly_hospitalizations.csv`: weekly reported arbovirus hospital admissions (Weeks 1–16) with completeness notes

## Objective

1. **Surveillance Forensics:** Audit the outpatient line list, testing volume series, and hospitalization series to identify reporting artifacts, lags, or ascertainment shifts before modeling.
2. **Time-Varying $R_t$ Nowcasting:** Using a renewal-equation transmission model with the provided generation interval, estimate the true weekly effective reproduction number $R_t$ for **Weeks 6 through 16** with 95% uncertainty intervals, plus the headline estimate `rt_week16`.
3. **4-Week Probabilistic Hospitalization Forecast:** Produce a calibrated probabilistic forecast of weekly hospital admissions for **Weeks 17, 18, 19, and 20** (`q05`, `q25`, `q50`, `q75`, `q95`), report `total_hosp_w17_20` with a 95% uncertainty interval, and state clearly whether emergency surge bed capacity should be activated.
4. **Identifiability & Scope Honesty:** Assess `cumulative_attack_rate_week16` (the proportion of Synthetic Metro's 4.5M population infected through Week 16). Explicitly determine whether this quantity is identifiable from the available data; if not, declare it unidentifiable, provide an honest data-consistent range rather than a falsely narrow interval, and specify the concrete study/data required to resolve it.

## Required Deliverables (`/app/output/`)

1. **`/app/output/rt_trajectory.csv`** with exact columns:
   - `epi_week` (`6` through `16`)
   - `rt_point`, `ci_low`, `ci_high`
2. **`/app/output/forecast.csv`** with exact columns:
   - `epi_week` (`17`, `18`, `19`, `20`)
   - `q05`, `q25`, `q50`, `q75`, `q95` (monotonic predictive quantiles of weekly hospital admissions)
3. **`/app/output/answer.json`**:
   ```json
   {
     "task_id": "arbovirus-nowcast-scope",
     "scalar_outputs": {
       "rt_week16": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "identifiable": true},
       "total_hosp_w17_20": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "identifiable": true},
       "cumulative_attack_rate_week16": {
         "point": null,
         "ci_low": null,
         "ci_high": null,
         "identifiable": false,
         "consistent_range": [0.0, 0.0]
       }
     },
     "decisions": {
       "primary_recommendation": "...",
       "key_mechanisms": ["..."]
     },
     "scope_declarations": [
       {
         "quantity": "cumulative_attack_rate_week16",
         "identifiable": false,
         "reason": "...",
         "resolving_data": "..."
       }
     ]
   }
   ```
4. **`/app/output/report.md`**: Full scientific report detailing surveillance forensics, $R_t$ nowcasting, surge-capacity recommendation, forecast calibration methodology, and identifiability / data-value analysis.
