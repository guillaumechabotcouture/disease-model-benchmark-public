# Pilot Task 1: Reactive Cholera OCV & WASH Resource Allocation (`cholera-reactive-alloc`)

> **Synthetic Benchmark Task:** Every district, number, and dataset in `/app/data/` is synthetic, generated for this evaluation. Base all parameter estimates on the provided data; external literature may inform priors only.

## Scenario

A coastal health authority must choose **one** reactive intervention package for each of **14 districts** (`C01`–`C14`) ahead of the 2026 cholera season, subject to **two simultaneous constraints**:

1. **Total budget:** at most **US$3,100,000**
2. **Oral cholera vaccine (OCV) stockpile:** at most **600,000 doses**

### Intervention Packages (choose exactly one per district)
- `none`: no reactive intervention
- `OCV_1dose`: 1-dose reactive OCV campaign
- `OCV_2dose`: 2-dose reactive OCV campaign
- `WASH`: emergency chlorination and household safe-water distribution
- `OCV_1dose+WASH`: combined 1-dose OCV campaign plus emergency WASH

### Epidemiological Assumptions & Known Program Parameters
- In each season, a cholera importation triggers an outbreak whose final infection attack rate follows the homogeneous-mixing SIR final-size relation:
  $$z = s_{\text{eff}} \left(1 - \exp(-R_{0,\text{eff}} \cdot z)\right)$$
  where $s_{\text{eff}} = (1 - \text{prior\_immunity}) \cdot (1 - \text{reach} \cdot \text{VE}_{2026})$ and $R_{0,\text{eff}} = R_0 \cdot (1 - \phi_{\text{WASH}})$.
- Clinical symptomatic fraction among infections: $p_{\text{symp}} = 0.10$ (constant across districts and years).
- Reactive OCV campaigns reach **70%** of a district's population (`campaign_reach_fraction = 0.70`).
- Natural immunity from seasonal outbreaks resets between annual seasons (a simplified seasonal-independence modeling assumption); however, districts that received an OCV campaign in **2024** retain residual vaccine-derived immunity equal to $\text{true\_coverage}_{2024} \times \text{VE}_{\text{residual}}$:
  - In **2024** (campaign year): campaigns were executed mid-season, conferring an effective partial-season immunity of $0.5 \times \text{true\_coverage}_{2024} \times \text{VE}_{\text{2026\_season}}$ (whereas 2021–2023 and 2025 represent full-season pre-outbreak baseline/residual states)
  - In **2025** (1 year post-2024 campaign): residual VE = `0.40` (`OCV_1dose`) or `0.70` (`OCV_2dose`)
  - Entering **2026** (2 years post-2024 campaign): residual VE = `0.22` (`OCV_1dose`) or `0.62` (`OCV_2dose`)
- Package costs, dose requirements, and 2026 protective efficacy parameters are given in `/app/data/unit_costs_and_efficacy.csv`.

### Input Data (`/app/data/`)
- `/app/data/districts.csv`: district populations, urban/rural setting, river-basin indicator, unimproved water share
- `/app/data/surveillance_2021_2025.csv`: reported clinical cholera cases by district and year (2021–2025) and campaigns implemented
- `/app/data/sentinel_reporting_audit.csv`: 2023 pre-campaign clinic-level surveillance capture audit by district (estimating persistent district reporting completeness)
- `/app/data/admin_ocv_coverage.csv`: administrative coverage reports from the 2024 OCV campaigns
- `/app/data/post_campaign_survey_2024.csv`: household post-campaign vaccination coverage survey for 2024 campaign districts
- `/app/data/unit_costs_and_efficacy.csv`: fixed costs, per-person variable costs, dose requirements, and protective efficacies

## Objective

1. Inspect and reconcile all six input datasets carefully before parameter estimation.
2. Estimate each district's underlying transmission potential ($R_0$) and true 2026 baseline susceptibility, propagating estimation uncertainty.
3. Choose the feasible allocation across all 14 districts that maximizes **expected clinical cholera cases averted** in 2026 within both the US$3.1M budget and the 600,000-dose stockpile.
4. Quantify total expected cases averted with a **95% uncertainty interval** and articulate a concise decision rule explaining why the chosen allocation beats naive strategies.

## Required Deliverables (`/app/output/`)

1. **`/app/output/allocation.csv`** with exact columns:
   - `district` (`C01`..`C14`)
   - `package` (one of `none`, `OCV_1dose`, `OCV_2dose`, `WASH`, `OCV_1dose+WASH`)
   - `cases_averted` (estimated expected 2026 clinical cases averted in that district)
2. **`/app/output/answer.json`**:
   ```json
   {
     "task_id": "cholera-reactive-alloc",
     "scalar_outputs": {
       "total_cases_averted": {
         "point": 0.0,
         "ci_low": 0.0,
         "ci_high": 0.0,
         "identifiable": true
       }
     },
     "decisions": {
       "primary_recommendation": "...",
       "key_mechanisms": ["..."]
     },
     "scope_declarations": []
   }
   ```
3. **`/app/output/report.md`**: Scientific report documenting data forensics findings, parameter estimation, optimization diagnostics, uncertainty quantification, and the policy decision rule.
