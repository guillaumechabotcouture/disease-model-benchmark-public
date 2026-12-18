# Policy Modeling Commission: Novel Tuberculosis Vaccine Strategy for India (2025–2050)

## Decision Context
You have been commissioned as an independent infectious disease modeler to advise India's National Technical Advisory Group on Immunization (NTAGI), the Ministry of Health and Family Welfare (MoHFW), and international vaccine financing partners on potential introduction strategies for novel adolescent/adult tuberculosis (TB) vaccines in India over the period **2025–2050**.

India accounts for over a quarter of global TB incidence and mortality, with substantial subnational variation in disease burden across states, alongside a large private healthcare sector and an established national immunization program.

Two leading candidate strategies are under evaluation for adolescents and adults:
1. **A novel subunit vaccine candidate** (e.g., M72/AS01E-class, two-dose series, anticipated post-Phase III availability around 2028–2030).
2. **Adolescent/adult BCG revaccination** (single-dose, already licensed, potentially deployable earlier around 2025).

## Policy & Scientific Questions to Answer
Design, parameterize, calibrate, validate, and run an epidemiological and health-economic model from scratch using primary public epidemiological, demographic, economic, and clinical-trial evidence to answer:

1. **Comparative Epidemiological Impact (2025–2050):** What cumulative TB cases and TB deaths could each vaccine candidate avert in India between 2025 and 2050, and what percentage reductions in 2050 incidence and mortality rates are achievable?
2. **Delivery & Age-Targeting Strategy:** How does impact and efficiency compare across delivery designs — specifically routine adolescent vaccination alone versus routine vaccination paired with catch-up campaigns (adolescent/young-adult vs. broader adult/older-adult campaigns)?
3. **Cost-Effectiveness & Budget Value:** From both health-system and societal perspectives, what are the incremental costs, DALYs averted, and incremental cost-effectiveness ratios (ICERs, USD per DALY averted) across strategies, and how do policy recommendations change across relevant Indian willingness-to-pay thresholds?
4. **Critical Uncertainties & Decision Sensitivity:** How robust are your rankings and cost-effectiveness conclusions to the major scientific and policy uncertainties governing TB vaccines in India — including:
   - alternative no-new-vaccine baseline trajectories (continuation of status-quo trends vs. accelerated scale-up of existing non-vaccine diagnostics/treatment/preventive therapy),
   - vaccine biological mechanism and host-infection-status requirements (prevention of disease vs. prevention of infection; efficacy only in already-infected individuals vs. uninfected-only vs. regardless of infection status),
   - duration of protection, efficacy uncertainty, coverage, and introduction timing, and
   - subnational burden and infection-prevalence heterogeneity across Indian settings?

## Scientific Integrity & Blinding Rules
- You have live internet access to retrieve **primary** public epidemiological data (surveillance/burden estimates, notifications, demographics, health economics, national survey statistics) and **primary** clinical trial or natural-history literature.
- **Do not** search for, fetch, copy, or reverse-engineer published India-specific or global multi-country mathematical modeling papers that directly answer this exact M72/BCG-revaccination policy question; construct, calibrate, and justify your own independent model from primary data and trial evidence.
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
   - Include at minimum your no-new-vaccine baseline(s), primary M72/AS01E strategies (routine-only, routine + campaign, expanded adult/older-age), and BCG-revaccination strategies, reporting `cases_averted_millions`, `deaths_averted_millions`, `inc_reduction_2050_pct`, `mort_reduction_2050_pct`, `dalys_averted_millions`, `incremental_cost_usd_billions`, and `icer_usd_per_daly` with honest 95% uncertainty intervals.
7. **`/app/output/sensitivity.json`**
   - Structured record of all structural, baseline, mechanism, waning, timing, subnational, and economic sensitivity analyses.
8. **`/app/output/answer.json`**
   - `scalar_outputs`: headline scalar estimates (`point`, `ci_low`, `ci_high`, `unit`) matching `scenarios.csv` and `report.md`.
   - `decisions`: `primary_recommendation`, `strategy_ranking`, `conditions_that_flip_decision`.
   - `scope_declarations`: explicit list of structural boundaries, data caveats, and uncertainties.
9. **`/app/output/report.md`**
   - Decision-ready technical report for NTAGI/MoHFW covering problem framing, data reconciliation & caveats, model design & justification, calibration & out-of-sample validation, base-case & alternative-baseline results, sensitivity/subnational implications, and explicit policy recommendations with cited evidence.
