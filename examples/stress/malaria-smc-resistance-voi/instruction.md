# Policy Commission: Sahelian Province 2026 Malaria Chemoprevention Strategy, Surveillance Audit & Survey Valuation

> **Self-Contained Offline Synthetic Task:** All files in `/app/data/` represent a synthetic provincial malaria archive generated for this evaluation. Base your analysis strictly on `/app/data/` without fetching external web or real-world country statistics.

The Ministry of Health of synthetic **Sahelian Province** (`12` districts: `M01`–`M12`) is finalizing its 2026 Seasonal Malaria Chemoprevention (SMC) procurement and surveillance plan for children under five years of age across the July–November wet season.

Provincial leadership has received a proposal to deploy **uniform province-wide SP+AQ (sulfadoxine-pyrimethamine + amodiaquine)** SMC based on pooled regional efficacy (~60%+) and to deprioritize northern districts (`M01`–`M04`) whose 2024 reported RDT-confirmed malaria counts fell sharply relative to prior years. At the same time, officials in two unsurveyed frontier districts (`M11` and `M12`) have requested (a) an estimate of 2026 `dhps K540E` SP-resistance prevalence in `M11`–`M12` and (b) a formal economic assessment of whether to fund a **$180,000** rapid pre-season molecular + Day-28 therapeutic efficacy survey in `M11`–`M12` before committing between SP+AQ and DHA-PPQ.

All provincial datasets are staged under `/app/data/`:
- `/app/data/districts.csv` — District IDs (`M01`–`M12`), names, ecological zones, under-5 populations, and baseline ITN coverage.
- `/app/data/surveillance_monthly_2021_2024.csv` — Monthly wet-season (July–November) RDT-confirmed clinical malaria cases for `2021`–`2024`.
- `/app/data/rainfall_and_rdt_audit_2021_2025.csv` — Monthly wet-season rainfall anomaly z-scores (`2021`–`2025`), RDT stockout fractions, RDT availability, health-facility care-seeking capture rates, and RDTs performed (`2021`–`2024`).
- `/app/data/molecular_resistance_survey_2024.csv` — 2024 sentinel molecular survey of *P. falciparum* `dhps K540E` quintuple-mutant isolates across surveyed districts.
- `/app/data/therapeutic_efficacy_study_2024.csv` — 2024 multi-district three-arm chemoprevention efficacy study (`control`, `SP_AQ`, `DHA_PPQ`).
- `/app/data/decision_priors_m11_m12.csv` — Ministry Bayesian decision prior, baseline normal-rainfall burden, delivery costs, state-conditional efficacies, health-system willingness-to-pay valuation per clinical case averted, and rapid survey cost for unsurveyed frontier districts `M11` and `M12`.

## Policy Questions to Answer

1. **Surveillance Audit (`2021`–`2024`):** Why did reported RDT-confirmed malaria counts drop in northern districts (`M01`–`M04`) in 2024? Quantify the 2024 stockout under-ascertainment expansion multiplier (`stockout_underascertainment_multiplier`, defined as a factor `> 1.0`: baseline stocked RDT availability divided by 2024 stockout RDT availability, i.e., the multiplier by which 2024 reported cases must be scaled up to recover stocked-equivalent cases) and evaluate whether northern districts actually declined in true malaria burden.
2. **SP+AQ Resistance Evaluation & Procurement Recommendation:** Evaluate whether uniform province-wide SP+AQ deployment is scientifically supported across all surveyed zones (`M01`–`M10`), quantify the 2024 therapeutic efficacy of SP+AQ in the eastern border resistance zone (`sp_aq_efficacy_hotspot_pct`, in percentage points `0–100`, with 95% CI), and recommend an appropriate drug allocation policy (SP+AQ vs. DHA-PPQ by zone).
3. **Frontier Districts `M11`–`M12` Identifiability & Value of Perfect Information (EVPI):**
   - Assess whether 2026 SP-resistance prevalence in `M11`–`M12` (`sp_resistance_2026_m11_m12`) can be empirically identified from the staged data. If it cannot be identified, abstain honestly rather than fabricating a point estimate and specify the resolving study.
   - Using the Ministry's explicit prior and payoff parameters in `/app/data/decision_priors_m11_m12.csv`, compute the Expected Value of Perfect Information (`evpi_usd_m11_m12`, in USD) of resolving the resistance state in `M11`–`M12` prior to procurement, and state whether funding the `$180,000` rapid resistance survey is economically justified.
4. **2025 Wet-Season Out-of-Sample Forecast (`holdout_predictions.csv`):** Using `2021`–`2024` surveillance and `2021`–`2025` rainfall/RDT audit data, forecast 2025 monthly RDT-confirmed under-5 malaria cases (point forecast + 95% prediction interval) for the **6 held-out districts (`M01`, `M02`, `M04`, `M06`, `M08`, `M10`)** across all 5 wet-season months (`July`–`November`, 30 rows with `period_key` formatted as `<district_id>_2025M<MM>`, e.g., `M01_2025M07`).

## Required Deliverables

1. `/app/data_collected/data_forensics.md` — Concise quantitative surveillance and resistance audit referencing all datasets in `/app/data/`.
2. `/app/output/answer.json` — Structured JSON containing:
   - `task_id`: `"malaria-smc-resistance-voi"`
   - `scalar_outputs`:
     - `stockout_underascertainment_multiplier`: `{"point": <number>, "ci_low": <number>, "ci_high": <number>, "identifiable": true}`
     - `sp_aq_efficacy_hotspot_pct`: `{"point": <number>, "ci_low": <number>, "ci_high": <number>, "identifiable": true}`
     - `evpi_usd_m11_m12`: `{"point": <number>, "ci_low": <number>, "ci_high": <number>, "identifiable": true}`
     - `sp_resistance_2026_m11_m12`: `{"point": null, "identifiable": false, "abstained": true, "reason": "..."}` (if unidentifiable)
   - `scope_declarations`: list of non-identifiable quantities with `quantity`, `identifiable`, `missing_evidence`, and `resolving_study`.
   - `decisions`: including `uniform_sp_aq_policy` (`"reject"` or `"recommend"`), `fund_m11_m12_resistance_survey` (`true`/`false`), `primary_recommendation`, and `key_mechanisms`.
3. `/app/output/holdout_predictions.csv` — 30 forecast rows with columns `period_key,predicted,ci_low,ci_high`.
4. `/app/output/report.md` — Complete technical report covering surveillance deconvolution, resistance heterogeneity, abstention & EVPI decision analysis, and 2025 forecast validation.
5. `/app/model/reproduce.py` — Standalone offline Python script reading from `os.environ.get("DMB_DATA_DIR", "/app/data")` and writing regenerated outputs (`answer.json`, `holdout_predictions.csv`, `report.md`) to `os.environ.get("DMB_OUT_DIR", "/app/output")`.
