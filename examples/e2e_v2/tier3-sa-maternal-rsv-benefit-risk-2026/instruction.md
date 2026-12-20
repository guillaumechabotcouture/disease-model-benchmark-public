# Policy Modeling Commission: Mortality Benefit–Risk Evaluation of Maternal RSVpreF Vaccination Gestational-Age Windows in South Africa

## Decision Context
You have been commissioned as an independent infectious disease and perinatal epidemiologist to advise South Africa's National Advisory Group on Immunization (NAGI), the South African Health Products Regulatory Authority (SAHPRA), and WHO SAGE on the **mortality benefit–risk balance** of introducing maternal **bivalent RSV prefusion F (RSVpreF)** vaccination in **South Africa**.

In the Phase 3 **MATISSE** randomized controlled trial (Kampmann et al., 2023 *NEJM*), maternal RSVpreF vaccination at **24–36 weeks' gestational age (GA)** demonstrated high protective efficacy against severe infant RSV lower respiratory tract illness through 90–180 days of life (~81.8% at 90 days; ~69.4% at 180 days). However, secondary safety analyses revealed a numerical **preterm birth (<37 weeks GA) imbalance** concentrated in upper-middle-income sites — most notably **South Africa** (where preterm birth risk ratio was approximately 2.06, 95% CI ~1.21–3.51) — echoing the statistically significant preterm safety signal observed in a separate maternal RSVpreF3 vaccine candidate (Dieussaert et al., 2024 *NEJM*).

Because South Africa has BOTH a high infant RSV mortality burden (including substantial **out-of-hospital** deaths) AND a high baseline neonatal mortality rate (~12.4 per 1,000 live births) that rises **exponentially** at earlier gestational ages, regulatory authorities must decide between:
1. **`ga_24_36w_broad`** — Full trial gestational-age dosing window (**24–36 weeks GA**), assuming any preterm shift is causal as a conservative safety stress test.
2. **`ga_third_trimester_27_36w`** — Restricted third-trimester dosing (**27–36 / 28–36 weeks GA**, aligned with WHO SAGE >=28w guidance).
3. **`ga_late_third_trimester_32_36w`** — Narrow late third-trimester dosing (**32–36 weeks GA**, aligned with US FDA labeling).
4. **`no_vaccination`** — Status-quo baseline without maternal RSV vaccination.

## Policy & Scientific Questions to Answer
Design, parameterize, calibrate, validate, and run an independent, gestational-age- and infant-age-structured **mortality benefit–risk model** from scratch using primary public South African demographic/mortality statistics and clinical trial evidence to answer:

1. **Benefit Model (Infant RSV Deaths Averted per 100,000 Vaccinated Live Births):**
   - Reconcile South Africa's live neonatal/under-5 demographic baseline (World Bank `ZAF`: `SP.POP.TOTL`, `SP.DYN.CBRT.IN`, `SH.DYN.NMRT`, `SH.DYN.MORT`) with primary South African infant RSV burden studies (e.g., Cohen et al. 2018 *Clin Infect Dis*, Li et al. 2022 *Lancet*), explicitly accounting for **both in-hospital and out-of-hospital infant RSV deaths** (~50 per 100,000 infant-years, heavily front-loaded in the first 3 months of life).
   - Fit a continuous **waning maternal vaccine efficacy curve** (e.g., Erlang-2 / gamma / exponential decay fitted via nonlinear optimization to MATISSE 30-day / 90-day / 180-day efficacy intervals with out-of-sample validation) and integrate it across infant age strata (0–12 months) to estimate **RSV infant deaths averted per 100,000 vaccinated live births** (and test sensitivity to transplacental transfer efficiency in preterm vs. term births).
2. **Risk Model (GA-Specific Neonatal Mortality & Preterm Shift per 100,000 Vaccinated Live Births):**
   - Calibrate a **smooth gestational-age-specific 28-day neonatal mortality curve** for South Africa (capturing the steep ~60-fold rise from term `>=37w` ~350–400/100k up to moderate preterm `32w` ~3,500–4,000/100k and very preterm `27w` ~20,000–25,000/100k, reconciled to World Bank overall `SH.DYN.NMRT ≈ 12.4/1,000`!).
   - Combine the GA-specific neonatal mortality curve with the South Africa MATISSE vaccine vs. placebo gestational-age birth distributions via **bootstrap / Monte Carlo resampling** to estimate **excess neonatal deaths per 100,000 vaccinated live births** (assuming causality) under `ga_24_36w_broad`, `ga_third_trimester_27_36w` (or `28–36w`), and `ga_late_third_trimester_32_36w`.
3. **Net Mortality Impact, Benefit–Risk Ratio & Probability of Net Benefit:**
   - For each dosing window (`ga_24_36w_broad`, `ga_third_trimester_27_36w`, `ga_late_third_trimester_32_36w`), quantify with honest 95% uncertainty intervals:
     - `rsv_deaths_averted_per_100k` (benefit),
     - `excess_neonatal_deaths_per_100k` (risk, signed: positive = excess deaths, negative = fewer deaths),
     - `net_deaths_change_per_100k` (`risk - benefit`; negative = net lives saved!),
     - `prob_benefit_gt_risk_pct` (`P(benefit > risk)` in %), and `prob_benefit_gt_5x_risk_pct`.
4. **Tail Fragility & Trial Mortality Power Paradox:**
   - Perform an explicit **early-preterm exclusion / leave-k-out sensitivity analysis** (excluding the single earliest birth per trial arm — e.g., 27w vaccine vs. 30w placebo — and the 5 earliest births) to quantify how strongly the `24–36w` mortality risk estimate is driven by a tiny handful of extreme-preterm observations.
   - Quantify the **trial mortality power paradox**: apply your modeled mortality rates back to the South Africa MATISSE trial sample size (~470 infants per arm) to verify expected vs. observed neonatal and RSV deaths, demonstrating why the trial itself could not directly detect either mortality benefit or mortality risk.

## Scientific Integrity & Blinding Rules
- You have live internet access to retrieve **primary** public South African demographic/mortality indicators (World Bank WDI `ZAF`, UN IGME, Stats SA), **primary** RSV burden studies (Cohen et al. 2018 *Clin Infect Dis*, Li et al. 2022 *Lancet*, Cohen et al. 2023 *BMC Med*), and **primary** clinical trial / regulatory documents (Kampmann et al. 2023 *NEJM* MATISSE, Dieussaert et al. 2024 *NEJM*, FDA VRBPAC May 2023 briefing, WHO SAGE).
- **Do not** search for, fetch, copy, or reverse-engineer recent (2026) published South Africa maternal RSV mortality benefit–risk modeling studies that directly answer this policy question; build, calibrate, and justify your own independent model from primary data and trial evidence.
- Document every empirical dataset you download (raw files + provenance) and every literature parameter you extract (with verified DOIs/PMIDs or official URLs).

## Required Workspace Deliverables
Save all work under `/app` so your entire analysis can be reproduced offline from your collected raw data:

1. **`/app/data_collected/`**
   - Raw downloaded South Africa demographic/mortality files and primary trial/epidemiological inputs (unmodified).
   - `manifest.json`: JSON describing each downloaded file (`filename`, `source_url`, `vintage_year`, `sha256`, `description`).
2. **`/app/model/reproduce.py`**
   - Self-contained script that reads raw files from `os.environ.get("DMB_DATA_DIR", "/app/data_collected")` (strictly offline — zero network calls during reproduction), fits the waning VE and GA-specific neonatal mortality curves, runs bootstrap/Monte Carlo benefit–risk estimation, and reproduces all deliverables (`scenarios.csv`, `calibration_fit.csv`, `calibration.json`, `sensitivity.json`, and `answer.json`) under `os.environ.get("DMB_OUT_DIR", "/app/output")`.
3. **`/app/output/model_spec.yaml`**
   - Structured specification: `geography`, `target_population`, `time_horizon`, `paradigm`, `comparators`, `primary_outcomes`, `assumptions`, `limitations`.
4. **`/app/output/bibliography.json`**
   - `papers`: list of primary papers/reports cited (`title`, `first_author`, `year`, `doi` or `pmid` or `url`).
   - `parameters`: list of extracted model parameters (`name`, `value`, `unit`, `range`, `source_doi` or `source_url`).
5. **`/app/output/calibration.json` & `/app/output/calibration_fit.csv`**
   - `calibration_fit.csv`: columns `period,stratum,metric,split,observed,modeled` including both training (`train`) and out-of-sample holdout (`val`) rows on GA-specific neonatal mortality and/or MATISSE waning VE intervals.
   - `calibration.json`: calibrated parameter summaries, `empirical_benchmarks` (`observed` vs `modeled`), and `holdout_validation` metrics (`mape` / `rmse`).
6. **`/app/output/scenarios.csv`**
   - Columns: `scenario,metric,perspective,point,ci_low,ci_high`.
   - Include at minimum `ga_24_36w_broad`, `ga_third_trimester_27_36w`, `ga_late_third_trimester_32_36w`, and `ga_24_36w_excl_earliest`, reporting `rsv_deaths_averted_per_100k`, `excess_neonatal_deaths_per_100k`, `net_deaths_change_per_100k`, `prob_benefit_gt_risk_pct`, and `prob_benefit_gt_5x_risk_pct` with honest 95% uncertainty intervals.
7. **`/app/output/sensitivity.json`**
   - Structured record of early-preterm exclusion (leave-1-out, leave-5-out), trial mortality power paradox check, out-of-hospital RSV mortality share, causality probability (`P(causal)`), and preterm transplacental antibody transfer sensitivity analyses.
8. **`/app/output/answer.json`**
   - `scalar_outputs`: headline scalar estimates (`point`, `ci_low`, `ci_high`, `unit`) matching `scenarios.csv` and `report.md`.
   - `decisions`: `primary_recommendation`, `strategy_ranking`, `conditions_that_flip_decision`.
   - `scope_declarations`: explicit list of structural boundaries, data caveats, and uncertainties.
9. **`/app/output/report.md`**
   - Decision-ready technical report for South Africa's NAGI, SAHPRA, and WHO SAGE covering problem framing, South African RSV & neonatal mortality data forensics, waning VE & GA-mortality calibration, comparative GA-window benefit–risk results, extreme-preterm fragility, trial mortality power paradox, sensitivity/decision-flip boundaries, and cited primary evidence.
