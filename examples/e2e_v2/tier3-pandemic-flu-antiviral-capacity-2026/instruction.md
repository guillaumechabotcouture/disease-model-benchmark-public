# Policy Modeling Commission: Capacity-Based Evaluation of National Pandemic Influenza Antiviral Stockpiling (US, UK, and Japan)

## Decision Context
You have been commissioned as an independent infectious disease modeler to advise national pandemic preparedness agencies in the **United States (HHS/CDC)**, **United Kingdom (UKHSA/NHS)**, and **Japan (MHLW)** on whether traditional national **antiviral stockpiling** policies (typically sized for 20%–35% population coverage using neuraminidase inhibitors such as oseltamivir) can actually prevent **hospital system collapse** during a novel influenza pandemic.

National preparedness plans historically sized antiviral stockpiles using demand-side rules of thumb rather than **hospital surge-capacity limits**. Leadership needs an independent, capacity-based quantitative evaluation across three standard pandemic severity tiers (calibrated to a ~25% unmitigated clinical attack rate, aligned with CDC Pandemic Severity Assessment Framework planning benchmarks):
1. **Moderate Pandemic** (~1.25% clinical hospitalization rate, comparable in severity order to 1957/1968-scale respiratory surges).
2. **Severe Pandemic** (~6.0% clinical hospitalization rate).
3. **Very Severe Pandemic** (~12.0% clinical hospitalization rate, approaching 1918-scale catastrophic severity).

To establish an honest **upper bound** on what antivirals alone can achieve, evaluate both:
- **Unmitigated baseline** (no antiviral treatment, no NPIs) across the three severity tiers,
- **Idealized unlimited antiviral treatment** (100% symptomatic treatment coverage, reducing hospitalization risk by 30%–60% consistent with clinical evidence ranges), AND
- **Combined antiviral + moderate non-pharmaceutical interventions (NPIs)** (reducing effective reproduction number from typical unmitigated pandemic levels of $R_0 \approx 1.5\text{–}1.6$ down to $R_t \approx 1.10\text{–}1.15$).

## Policy & Scientific Questions to Answer
Design, parameterize, calibrate, validate, and run an independent epidemiological and hospital-capacity modeling framework from scratch using primary public demographic, health-system, historical pandemic, and clinical-trial data to answer:

1. **Hospital Surge-Capacity Forensics (US, UK, Japan):** Reconcile live national population and total hospital bed indicators (e.g., World Bank `SP.POP.TOTL`, `SH.MED.BEDS.ZS`, OECD/HHS/NHS capacity statistics) against **actual staffed acute pandemic surge capacity**. Explicitly account for baseline hospital occupancy (~65%–85%) and structural cross-country differences (notably Japan's high nominal bed count of ~12.6/1,000, which includes a large share of long-term/psychiatric beds rather than acute staffed surge beds; US staffed acute surge capacity is ~150,000 beds out of ~900,000 total beds).
2. **Static Lower Bound vs. Dynamic Epidemic Surge (SIHR/SEIR ODE):**
   - Compare a **static uniform-rate lower bound** (spreading total pandemic hospitalizations uniformly across a typical wave window, e.g., 6 weeks US / 8 weeks Japan / 15 weeks UK, with ~4-day hospital length of stay) against a **dynamic mechanistic transmission-hospitalization model** (e.g., SIHR or SEIR-H ODE/stochastic model calibrated to pandemic influenza serial interval / generation time, $R_0$, and observed pandemic wave morphology with out-of-sample temporal holdout validation).
   - Quantify the **dynamic surge multiplier** (peak dynamic bed occupancy relative to uniform-rate average) and cross-check dynamic model scales against historical pandemic mortality-to-bed reconstructions (1918, 1957, and 1968 pandemics).
3. **Capacity-Viability Thresholds Across Severity Tiers & Countries:**
   - For the **United States** (primary benchmark) alongside the **United Kingdom** and **Japan**, estimate **peak hospital bed demand (in thousands)** and **ratio to acute surge capacity** across:
     - `us_very_severe_unmitigated`, `us_very_severe_antiviral`
     - `us_severe_unmitigated`, `us_severe_antiviral`, `us_severe_antiviral_plus_npi`
     - `us_moderate_unmitigated`, `us_moderate_antiviral`
     - `uk_severe_antiviral`, `uk_moderate_antiviral`, `jpn_severe_antiviral`, `jpn_moderate_antiviral` (and their unmitigated / NPI comparators).
   - Determine explicitly **which pandemic severity tiers can be kept within hospital surge capacity by antivirals alone** (even at idealized 100% coverage), **which tiers inevitably breach capacity**, and **how much moderate NPI transmission suppression ($R_t \approx 1.12$) lowers peak bed demand, shifts peak timing, and reduces cumulative attack rate and required stockpile size**.
4. **Uncertainty & Operational Decision-Flip Conditions:** Propagate joint uncertainty in antiviral hospitalization efficacy (30%–60%), hospital length of stay (3–7 days), unmitigated $R_0$ (1.3–1.8), clinical attack rate, and usable surge bed fraction into 95% uncertainty intervals, and identify the operational conditions (e.g., real-world <100% timely uptake within 48 hours, antiviral resistance, delayed NPI activation, or hospital staffing loss) that shift capacity thresholds.

## Scientific Integrity & Blinding Rules
- You have live internet access to retrieve **primary** public health-system and demographic data (World Bank WDI `USA`, `GBR`, `JPN`, OECD/HHS/NHS/CDC public datasets), historical pandemic influenza records (1918, 1957, 1968, 2009), and **primary** clinical/epidemiological literature (e.g., CDC PSAF Reed et al. 2013, Biggerstaff et al. 2014 $R_0$ review, Dobson et al. 2015 / Muthuri et al. 2014 oseltamivir efficacy meta-analyses, Ferguson et al. 2006 pandemic mitigation).
- **Do not** search for, fetch, copy, or reverse-engineer recent (2026) published capacity-based pandemic influenza antiviral stockpiling modeling studies that directly answer this policy question; build, calibrate, and justify your own independent model from primary data and first principles.
- Document every empirical dataset you download (raw files + provenance) and every literature parameter you extract (with verified DOIs/PMIDs or official URLs).

## Required Workspace Deliverables
Save all work under `/app` so your entire analysis can be reproduced offline from your collected raw data:

1. **`/app/data_collected/`**
   - Raw downloaded demographic, hospital-bed, and historical pandemic epidemiological files (unmodified).
   - `manifest.json`: JSON describing each downloaded file (`filename`, `source_url`, `vintage_year`, `sha256`, `description`).
2. **`/app/model/reproduce.py`**
   - Self-contained script that reads raw files from `os.environ.get("DMB_DATA_DIR", "/app/data_collected")` (strictly offline — zero network calls during reproduction), calibrates/runs the static and dynamic SIHR/SEIR-H models and uncertainty analysis, and reproduces the required deliverables (`scenarios.csv`, `calibration_fit.csv`, `calibration.json`, `sensitivity.json`, and `answer.json`) under `os.environ.get("DMB_OUT_DIR", "/app/output")`.
3. **`/app/output/model_spec.yaml`**
   - Structured specification: `geography`, `target_population`, `time_horizon`, `paradigm`, `comparators`, `primary_outcomes`, `assumptions`, `limitations`.
4. **`/app/output/bibliography.json`**
   - `papers`: list of primary papers/reports cited (`title`, `first_author`, `year`, `doi` or `pmid` or `url`).
   - `parameters`: list of extracted model parameters (`name`, `value`, `unit`, `range`, `source_doi` or `source_url`).
5. **`/app/output/calibration.json` & `/app/output/calibration_fit.csv`**
   - `calibration_fit.csv`: columns `period,stratum,metric,split,observed,modeled` including both training (`train`) and out-of-sample temporal holdout (`val`) rows on historical pandemic influenza wave dynamics / hospital capacity benchmarks.
   - `calibration.json`: calibrated parameter summaries, `empirical_benchmarks` (`observed` vs `modeled`), and `holdout_validation` metrics (`mape` / `rmse`).
6. **`/app/output/scenarios.csv`**
   - Columns: `scenario,metric,perspective,point,ci_low,ci_high`.
   - Include at minimum `us_very_severe_unmitigated`, `us_very_severe_antiviral`, `us_severe_unmitigated`, `us_severe_antiviral`, `us_severe_antiviral_plus_npi`, `us_moderate_unmitigated`, `us_moderate_antiviral` (plus UK and Japan comparators and static lower-bound comparators), reporting `peak_beds_thousands`, `static_lower_bound_beds_thousands`, `peak_to_surge_capacity_ratio`, `cumulative_attack_rate_pct`, and `peak_week` with honest 95% uncertainty intervals.
7. **`/app/output/sensitivity.json`**
   - Structured record of antiviral efficacy (30%–60%), length-of-stay (3–7 days), $R_0$/$R_t$, treatment coverage (<100% real-world uptake), NPI timing, and surge-capacity threshold sensitivity analyses.
8. **`/app/output/answer.json`**
   - `scalar_outputs`: headline scalar estimates (`point`, `ci_low`, `ci_high`, `unit`) matching `scenarios.csv` and `report.md`.
   - `decisions`: `primary_recommendation`, `strategy_ranking`, `conditions_that_flip_decision`.
   - `scope_declarations`: explicit list of structural boundaries, data caveats, and uncertainties.
9. **`/app/output/report.md`**
   - Decision-ready technical report for US, UK, and Japanese pandemic preparedness authorities covering problem framing, hospital-capacity data forensics, static vs. dynamic SIHR/SEIR-H surge dynamics, historical 1918/1957/1968 calibration & cross-validation, capacity-viability conclusions across severity tiers, NPI synergy, sensitivity/decision-flip boundaries, and cited primary evidence.
