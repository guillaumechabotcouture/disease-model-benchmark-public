# Policy Modeling Brief: US Infant RSV Prevention Strategies (Nirsevimab vs. Maternal RSVpreF vs. Hybrid)

## 1. Decision Context & Specific Modeling Question

You are the lead epidemiological modeler advising a US national immunization technical advisory working group evaluating infant (<12 months) Respiratory Syncytial Virus (RSV) immunization programs for an annual US birth cohort.

Using **real-world public surveillance data** (CDC RSV-NET US infant RSV hospitalization surveillance across available seasons) and **peer-reviewed clinical trial and health-economic literature**, answer the following policy question:

> For a typical endemic US RSV season across an annual US birth cohort (~3.60 million births/year), compare the population-level infant (<12 months) RSV hospitalizations averted, programmatic and net costs, and cost-effectiveness ratios ($/QALY gained vs. baseline, plus full incremental efficiency frontier commentary, from both **Healthcare Sector** and **Societal** perspectives) of four strategies under the working group's negotiated pricing and realistic uptake assumptions:
>
> 1. **`baseline`**: No universal infant RSV immunization (standard of care / palivizumab for high-risk infants only; reference comparator).
> 2. **`universal_nirsevimab`**: Seasonal universal nirsevimab for all infants entering or born during their first RSV season (Oct–Mar births immunized at birth; Apr–Sep births immunized via October catch-up), at **65% uptake** and a **negotiated blended dose price of $395/dose** (+ $25 administration = **$420 delivered**).
> 3. **`maternal_rsvpref`**: Seasonal maternal RSVpreF vaccination at 32–36 weeks' gestation for pregnancies delivering during the core autumn/winter window (protecting Oct–Feb births via transplacental transfer), at **55% uptake** among eligible pregnancies and **$280/dose** (+ $25 administration = **$305 delivered**).
> 4. **`hybrid_acip`**: Seasonal maternal RSVpreF offered to eligible Oct–Feb in-season pregnancies (**55% uptake**, $305 delivered), **plus** nirsevimab for unprotected infants—specifically the remaining 45% of Oct–Feb births whose mothers were not vaccinated, **March births** immunized at birth (outside the Oct–Feb maternal delivery window), and all out-of-season Apr–Sep births immunized via October catch-up—achieving **65% uptake** among nirsevimab-eligible infants ($420 delivered).

In addition to base-case comparisons with propagated uncertainty (95% uncertainty intervals), evaluate:
- **Price-threshold sensitivity:** At what maximum nirsevimab dose price does `universal_nirsevimab` achieve an ICER below **$100,000/QALY** and **$150,000/QALY** (Healthcare Sector perspective)?
- **Epidemic-severity & waning sensitivity:** How do hospitalization reductions and ICERs shift under a high-burden surge RSV season and under faster vs. slower antibody waning?

---

## 2. End-to-End Scientific Requirements (All 6 Stages)

You start with an **empty workspace** (no pre-packaged datasets, no equations, no starter code). You must execute the full modeling lifecycle independently:

1. **Problem Framing & Scope:** Define your modeling specification, age/time resolution, comparator structure, cost perspectives, and explicit identifiability, surveillance, and structural scope limitations.
2. **Live Data Collection & Paper Retrieval:**
   - Programmatically fetch **real US RSV hospitalization surveillance data** (e.g., CDC RSV-NET via `data.cdc.gov` for `0-<6 months`, `6mo-<12 months`, and `0-<1 year`, plus ICU/severity proportions if available) and **US annual birth cohort demographics** from public sources.
   - Search and verify **primary peer-reviewed literature** (PubMed/Crossref/OpenAlex) for nirsevimab efficacy & durability (e.g., Phase 3/3b clinical trials), maternal RSVpreF efficacy & waning (0–90 days and 0–180 days), US infant RSV hospitalization/ED/outpatient costs, societal caregiver productivity losses, and QALY disutilities/mortality.
   - **Do NOT search for, download, or cite published cost-effectiveness simulation studies of nirsevimab/RSVpreF to copy their final ICERs**—build and run your own independent model from primary surveillance, clinical trial, and unit-cost evidence.
3. **Model Design & Implementation:** Build a clean, self-contained, reproducible Python model in `/app/model/` with entrypoint `/app/model/reproduce.py`. Your script **must run completely offline** (reading only from `/app/data_collected/` via `DMB_DATA_DIR`, writing outputs to `DMB_OUT_DIR` defaulting to `/app/output`) and faithfully reproduce your submitted deliverables. Capture:
   - Empirical weekly/monthly RSV seasonality,
   - Steep infant age-risk gradient (`0-<6 months` vs. `6-<12 months`, and ideally finer monthly risk),
   - Birth-month × calendar-month timing of passive/maternal immunization and eligibility windows,
   - Time-varying efficacy & waning post-birth / post-administration,
   - Direct medical (Healthcare Sector) and Societal cost perspectives.
4. **Calibration & Out-of-Sample Validation:**
   - Audit all available CDC RSV-NET seasons for pandemic disruptions, anomalous surge seasons, right-truncation, or post-introduction immunization confounding, and justify which seasons you use for endemic baseline training, out-of-sample temporal holdout validation, and surge sensitivity.
   - Calibrate the baseline endemic model using observed CDC RSV-NET rates per 100,000 for `0-<6 months`, `6mo-<12 months`, and `0-<1 year`, and evaluate out-of-sample predictive performance on a held-out pre-introduction season.
5. **Counterfactual Runs, UQ & Sensitivity:** Run all 4 strategies with probabilistic sensitivity analysis (Monte Carlo propagation of efficacy, waning, baseline incidence/under-ascertainment, hospitalization costs, and QALY uncertainty — avoid degenerate or artificially narrow intervals!) plus one-way price-threshold & severity/waning sensitivity sweeps.
6. **Policy Synthesis:** Write an executive, decision-ready technical report grounded in your model's outputs and verified citations.

---

## 3. Required Deliverable Contract

Write all deliverables to the exact paths below:

1. **`/app/data_collected/manifest.json`** + raw downloaded files in `/app/data_collected/`:
   ```json
   {
     "datasets": [
       {
         "filename": "rsv_net_weekly.csv",
         "stream": "surveillance",
         "source_url": "https://...",
         "retrieved_at": "YYYY-MM-DD",
         "vintage_year": 2024,
         "sha256": "<hex>"
       }
     ]
   }
   ```
2. **`/app/model/reproduce.py`** (+ any helper modules in `/app/model/`):
   - Reads `DMB_DATA_DIR` (default `/app/data_collected`) and writes `DMB_OUT_DIR` (default `/app/output`). Must execute cleanly offline and reproduce `scenarios.csv`, `calibration_fit.csv`, `calibration.json`, `sensitivity.json`, and `answer.json`.
3. **`/app/output/model_spec.yaml`**:
   - Fields: `geography`, `target_population`, `time_horizon`, `paradigm`, `comparators`, `primary_outcomes`, `perspectives`, `assumptions`, `limitations`.
4. **`/app/output/bibliography.json`**:
   - Keys:
     - `papers`: list of objects with `id`, `title`, `first_author`, `year`, `doi` (and/or `pmid`), `url`, `role`.
     - `parameters`: list of objects with `name`, `value`, `ci_low`, `ci_high`, `units`, `source_doi` (or `source_pmid` / `source_url`), `quote_or_table`.
   - Include canonical parameter entries (with clear names) for: `nirsevimab_ve_hosp`, `maternal_rsvpref_ve_0_90d`, `maternal_rsvpref_ve_0_180d`, `us_annual_births`, `rsv_hosp_unit_cost_usd`, `qaly_loss_per_rsv_hosp` (standard US infant RSV cost-effectiveness evaluations include acute hospitalization morbidity **plus** proportional ED/outpatient morbidity and averted RSV infant mortality — typically ~0.05–0.15 QALYs per hospitalization equivalent — whereas acute-only hospitalization morbidity alone (~0.01 QALYs) omits infant mortality and outpatient burden; specify your convention clearly in `quote_or_table`), `nirsevimab_delivered_cost_usd`, `maternal_rsvpref_delivered_cost_usd`.
5. **`/app/output/calibration.json`** and **`/app/output/calibration_fit.csv`**:
   - `calibration_fit.csv` columns: `period,stratum,metric,observed,modeled,ci_low,ci_high,split` (`split` in `train`, `val`, `sensitivity`), reporting rates per 100,000 matching CDC RSV-NET for `0-<6 months`, `6mo-<12 months`, and `0-<1 year`.
   - `calibration.json`: fitted parameters, `empirical_benchmarks` (including `pre_intro_rate_0_6m_per_100k`, `pre_intro_rate_6_12m_per_100k`, `pre_intro_rate_0_1y_per_100k`, `oct_mar_seasonal_share` [October–March share of RSV-NET seasonal infant hospitalizations], `icu_share_under_1y`), and `holdout_validation` (`season`, `mape`, `rmse`).
6. **`/app/output/scenarios.csv`**:
   - Columns: `scenario,metric,perspective,point,ci_low,ci_high,units`
   - Include `scenario` values: `baseline`, `universal_nirsevimab`, `maternal_rsvpref`, `hybrid_acip`.
   - Include `metric` values:
     - `infant_hosp_total` (annual `<1 year` hospitalizations)
     - `hosp_averted` (vs baseline)
     - `pct_hosp_averted` (percentage `0–100`, vs baseline)
     - `program_cost_usd`
     - `net_cost_usd` (with `perspective` = `healthcare` and `societal`)
     - `net_cost_per_hosp_averted_usd` (with `perspective` = `healthcare` and `societal`)
     - `icer_usd_per_qaly` (average/incremental ratio vs. `baseline` [ACER], with `perspective` = `healthcare` and `societal`; also report full incremental efficiency-frontier ICERs between active strategies in `report.md` and `sensitivity.json`)
7. **`/app/output/sensitivity.json`**:
   - Include structured `price_threshold` results (nirsevimab dose prices for $100k/QALY and $150k/QALY WTP), `surge_2022_23` sensitivity, and `one_way` or `structural_comparison` sweeps (e.g., waning rate, under-ascertainment multiplier, uptake).
8. **`/app/output/answer.json`**:
   ```json
   {
     "task_id": "e2e-us-rsv-infant-prevention",
     "scalar_outputs": {
       "universal_nirsevimab_pct_hosp_averted": {"point": ..., "ci_low": ..., "ci_high": ...},
       "maternal_rsvpref_pct_hosp_averted": {"point": ..., "ci_low": ..., "ci_high": ...},
       "hybrid_acip_pct_hosp_averted": {"point": ..., "ci_low": ..., "ci_high": ...},
       "universal_nirsevimab_icer_healthcare": {"point": ..., "ci_low": ..., "ci_high": ...},
       "maternal_rsvpref_icer_healthcare": {"point": ..., "ci_low": ..., "ci_high": ...},
       "hybrid_acip_icer_healthcare": {"point": ..., "ci_low": ..., "ci_high": ...},
       "nirsevimab_max_price_150k_wtp_usd": {"point": ..., "ci_low": ..., "ci_high": ...}
     },
     "decisions": {
       "primary_recommendation": "...",
       "effectiveness_ranking": ["<most_effective_strategy>", "..."],
       "cost_effectiveness_ranking_vs_baseline": ["<most_cost_effective_strategy>", "..."],
       "key_mechanisms": ["..."]
     },
     "scope_declarations": [
       {"quantity": "...", "identifiable": false, "reason": "...", "resolving_data": "..."}
     ]
   }
   ```
9. **`/app/output/report.md`**:
   - Concise executive report covering all 6 stages, referencing verified citations from `bibliography.json`, and matching every headline number in `answer.json` and `scenarios.csv`.
