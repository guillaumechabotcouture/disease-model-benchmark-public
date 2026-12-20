# Policy Modeling Commission: Malaria Vaccine (R21/Matrix-M vs. RTS,S/AS01), SMC, and Dual-AI ITN Portfolio Strategy for Burkina Faso (2025–2035)

## Decision Context
You have been commissioned as an independent infectious disease modeler to advise Burkina Faso's National Malaria Control Programme (PNLP), the Ministry of Health, and international financing partners (Gavi, the Vaccine Alliance; Global Fund; WHO) on optimal malaria prevention portfolio choices for **Burkina Faso** over the 10-year planning horizon **2025–2035**.

Burkina Faso experiences some of the highest *Plasmodium falciparum* malaria incidence and childhood mortality in West Africa, characterized by intense **Sahelian rainy-season transmission** (concentrated largely in July–November), an existing **Seasonal Malaria Chemoprevention (SMC)** program for children under five, widespread pyrethroid-resistant *Anopheles* vectors prompting transition toward **dual-active-ingredient (Dual-AI, e.g., pyrethroid–chlorfenapyr) insecticide-treated nets (ITNs)**, and severe fiscal constraints in a low-income health system.

Following WHO prequalification of both **R21/Matrix-M** and **RTS,S/AS01** malaria vaccines, leadership must choose how to allocate scarce domestic and Gavi/Global Fund budgets across:
1. **Status-quo baseline** (continuation of existing pyrethroid/PBO ITNs, routine case management, and current SMC coverage without malaria vaccination).
2. **R21/Matrix-M age-based (standard EPI) vaccination** (3-dose primary series + 4th booster dose) layered onto existing SMC.
3. **R21/Matrix-M seasonal (pre-monsoon) vaccination** layered onto existing SMC (synchronizing primary/booster protection ahead of the July–November transmission peak).
4. **RTS,S/AS01 vaccination** (age-based and/or seasonal) layered onto existing SMC for head-to-head comparative value against R21/Matrix-M.
5. **Vaccine-only without SMC** (evaluating whether malaria vaccination could safely replace SMC, or whether combined seasonal vaccine + SMC is substantially superior).
6. **Integrated portfolio with Dual-AI (pyrethroid–chlorfenapyr) ITNs** alongside seasonal R21/Matrix-M + SMC.

## Policy & Scientific Questions to Answer
Design, parameterize, calibrate, validate, and run an epidemiological and health-economic model from scratch using primary public epidemiological, demographic, economic, and clinical-trial evidence to answer:

1. **Epidemiological Calibration & Data Reconciliation:** Reconcile Burkina Faso's multi-year WHO malaria incidence, total cases, and mortality trends (including the 2020–2021 COVID-19 service disruption and the divergence between plateauing/rising total cases vs. declining mortality), calibrate an age- and season-structured model on historical years, and validate it on held-out years.
2. **Comparative Health Impact (2025–2035):** Over 2025–2035, how many clinical malaria cases, severe malaria hospitalizations, malaria deaths, and DALYs are averted under each candidate strategy (`r21_seasonal_plus_smc`, `r21_standard_plus_smc`, `rtss_plus_smc`, `r21_only_no_smc`, `smc_only_baseline`, and `r21_smc_plus_dual_ai_itn`)? Explicitly represent:
   - intra-annual **Sahelian transmission seasonality** and seasonal vs. age-based vaccine delivery alignment,
   - **antibody/vaccine efficacy waning kinetics** and booster timing (distinguishing instantaneous peak efficacy from 12-month cumulative trial efficacy!),
   - **non-additive SMC + vaccine interaction** (multiplicative hazard overlap / synergy rather than naive additive efficacy), and
   - **age-structured disease severity and delayed natural immunity / age-shift rebound** in older children as early-childhood infection is averted.
3. **Cost-Effectiveness & Budget Affordability:** From both **health-system** and **societal** perspectives (with 3% annual discounting), compute incremental costs (USD millions), DALYs averted (thousands or millions), and incremental cost-effectiveness ratios (`icer_usd_per_daly`, USD per DALY averted) across strategies. Evaluate policy recommendations against BOTH Burkina Faso's **health-system opportunity-cost WTP threshold** (~$150–$450/DALY, e.g., Woods/Ochalek supply-side estimates) AND **0.5x–1x GDP per capita** (~$450–$1,150/DALY), as well as multi-year fiscal budget impact (including Gavi co-financing vs. full vaccine price).
4. **Critical Uncertainties & Decision-Flip Conditions:** Quantify joint parametric and structural uncertainty (honest 95% uncertainty intervals) and identify which uncertainties can flip portfolio rankings — including vaccine dose price (`R21` vs. `RTS,S`), efficacy waning rate / booster uptake, SP+AQ SMC resistance emergence, coverage achievable under seasonal vs. routine EPI delivery, Dual-AI net durability/insecticide resistance, and age-shift rebound magnitude.

## Scientific Integrity & Blinding Rules
- You have live internet access to retrieve **primary** public epidemiological and economic data (WHO Global Health Observatory / World Malaria Report indicators for Burkina Faso `BFA`, World Bank WDI / UN WPP demographics and GDP, DHS/MIS coverage statistics, Gavi/UNICEF vaccine pricing notices) and **primary** clinical trial literature (e.g., R21/Matrix-M Phase 3 trial, seasonal RTS,S + SMC trial, RTS,S Phase 3 trial, Dual-AI ITN cluster-randomized trials).
- **Do not** search for, fetch, copy, or reverse-engineer published comparative R21/Matrix-M vs. RTS,S mathematical modeling and cost-effectiveness studies that directly answer this policy question; build, calibrate, and justify your own independent model from primary data and trial evidence.
- Document every empirical dataset you download (raw files + provenance) and every literature parameter you extract (with verified DOIs/PMIDs or official URLs).

## Required Workspace Deliverables
Save all work under `/app` so your entire analysis can be reproduced offline from your collected raw data:

1. **`/app/data_collected/`**
   - Raw downloaded epidemiological, demographic, and/or economic data files (unmodified).
   - `manifest.json`: JSON describing each downloaded file (`filename`, `source_url`, `vintage_year`, `sha256`, `description`).
2. **`/app/model/reproduce.py`**
   - Self-contained script that reads raw files from `os.environ.get("DMB_DATA_DIR", "/app/data_collected")` (strictly offline — zero network calls during reproduction), calibrates/runs the model and uncertainty analysis, and reproduces the required deliverables (`scenarios.csv`, `calibration_fit.csv`, `calibration.json`, `sensitivity.json`, and `answer.json`) under `os.environ.get("DMB_OUT_DIR", "/app/output")`.
3. **`/app/output/model_spec.yaml`**
   - Structured specification: `geography`, `target_population`, `time_horizon`, `paradigm`, `comparators`, `primary_outcomes`, `assumptions`, `limitations`.
4. **`/app/output/bibliography.json`**
   - `papers`: list of primary papers/reports cited (`title`, `first_author`, `year`, `doi` or `pmid` or `url`).
   - `parameters`: list of extracted model parameters (`name`, `value`, `unit`, `range`, `source_doi` or `source_url`).
5. **`/app/output/calibration.json` & `/app/output/calibration_fit.csv`**
   - `calibration_fit.csv`: columns `period,stratum,metric,split,observed,modeled` including both training (`train`) and out-of-sample/temporal holdout (`val`) rows.
   - `calibration.json`: calibrated parameter summaries, `empirical_benchmarks` (`observed` vs `modeled`), and `holdout_validation` metrics (`mape` / `rmse`).
6. **`/app/output/scenarios.csv`**
   - Columns: `scenario,metric,perspective,point,ci_low,ci_high`.
   - Include at minimum your `smc_only_baseline`, `r21_seasonal_plus_smc`, `r21_standard_plus_smc`, `rtss_plus_smc`, `r21_only_no_smc`, and `r21_smc_plus_dual_ai_itn` strategies, reporting incremental outcomes relative to `smc_only_baseline`: `cases_averted_millions`, `deaths_averted_thousands`, `dalys_averted_thousands`, `incremental_cost_usd_millions`, and `icer_usd_per_daly` with honest 95% uncertainty intervals.
7. **`/app/output/sensitivity.json`**
   - Structured record of all structural, pricing, waning, seasonal-delivery, SMC-resistance, rebound, Dual-AI ITN, and economic sensitivity analyses.
8. **`/app/output/answer.json`**
   - `scalar_outputs`: headline scalar estimates (`point`, `ci_low`, `ci_high`, `unit`) matching `scenarios.csv` and `report.md`.
   - `decisions`: `primary_recommendation`, `strategy_ranking`, `conditions_that_flip_decision`.
   - `scope_declarations`: explicit list of structural boundaries, data caveats, and uncertainties.
9. **`/app/output/report.md`**
   - Decision-ready technical report for Burkina Faso's PNLP and Ministry of Health covering problem framing, data reconciliation & caveats, model design & justification, calibration & out-of-sample validation, comparative 2025–2035 portfolio results, budget & cost-effectiveness across LMIC WTP thresholds, sensitivity/decision-flip boundaries, and cited primary evidence.
