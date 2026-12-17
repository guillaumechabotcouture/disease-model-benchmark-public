# Policy Commission: Age-Structured Seasonal Influenza Vaccine Allocation (Nordland)

The Ministry of Health of synthetic nation **Nordland** (population 5.2 million across 5 age groups: `0-4`, `5-17`, `18-49`, `50-64`, `65+`) will receive **960,000 influenza vaccine doses** — packaged as **12 whole distribution blocks of 80,000 doses each** — prior to the upcoming influenza season.

All datasets are staged under `/app/data/`:
- `/app/data/population.csv` — Population size and 70% maximum uptake cap (`max_doses_cap`) per age group.
- `/app/data/contact_matrix.csv` — Empirical mean daily contacts $C_{ij}$ of a person in row age group $i$ with persons in column age group $j$.
- `/app/data/serosurvey_last_season.csv` — Unvaccinated last-season paired serological survey (`n_sampled`, `n_preseason_susceptible`, `n_seroconverted`, `observed_attack_rate`).
- `/app/data/hospitalizations_last_season.csv` — Last-season observed influenza hospitalizations per age group.
- `/app/data/vaccine_effectiveness.csv` — Age-specific all-or-nothing vaccine effectiveness against infection (`ve_infection` with 95% CI).

## Scientific Assumptions & Constraints

1. **Transmission Model:** Assume next season's baseline pre-season susceptibility and transmissibility match last season's, vaccination provides pre-season all-or-nothing protection against infection (`s_vax_i = s0_i * (1 - coverage_i * VE_i)`), and epidemic dynamics follow an **age-structured SIR model** governed by `contact_matrix.csv` (final-size relation $z_i = s_i (1 - \exp(-\tau \sum_j C_{ij} z_j))$).
2. **Feasibility Constraints:**
   - Allocate **all 12 blocks (960,000 doses)** as whole multiples of **80,000 doses** (`0, 80000, 160000, ...`).
   - Do not exceed `70%` uptake (`max_doses_cap`) in any age group.
3. **Objective:** Maximize **total expected influenza hospitalizations averted** across the entire population compared to no vaccination, accounting for both **direct** and **indirect (herd) transmission protection**.

## Required Deliverables (under `/app/output/`)

1. `/app/output/allocation.csv` with columns:
   - `age_group` (`0-4`, `5-17`, `18-49`, `50-64`, `65+`)
   - `doses` (whole multiple of `80000`, summing to `960000`, within `max_doses_cap`)
   - `hospitalizations_averted` (expected hospitalizations averted in that age group under the chosen plan)
2. `/app/output/answer.json` containing:
   - `task_id`: `"flu-vaccine-indirect"`
   - `scalar_outputs`:
     - `hospitalizations_averted`: `{point, ci_low, ci_high, identifiable: true}` (total expected hospitalizations averted by your reported plan)
     - `baseline_r_eff`: `{point, ci_low, ci_high, identifiable: true}` (unvaccinated baseline effective reproduction number)
   - `decisions`: `primary_recommendation` and `key_mechanisms`.
3. `/app/output/report.md`:
   - Document calibration of $\tau$ and age-specific IHR from `/app/data/`, comparison of direct-only vs. indirect transmission allocation, uncertainty quantification, and a concise policy decision rule.
