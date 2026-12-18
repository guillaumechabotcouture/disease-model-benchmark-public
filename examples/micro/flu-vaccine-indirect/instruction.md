# Policy Commission: Seasonal Influenza Vaccine Allocation (Nordland)

> **Self-Contained Offline Synthetic Task:** All records in `/app/data/` represent a synthetic national surveillance archive generated for this evaluation. Base your analysis strictly on `/app/data/` without fetching external web or real-world country statistics.

The Ministry of Health of synthetic nation **Nordland** (population 5.2 million across 5 age groups: `0-4`, `5-17`, `18-49`, `50-64`, `65+`) will receive **960,000 influenza vaccine doses** — packaged as **12 whole distribution blocks of 80,000 doses each** — prior to the upcoming influenza season.

All datasets are staged under `/app/data/`:
- `/app/data/population.csv` — Population size and 70% maximum feasible uptake cap (`max_doses_cap`) per age group.
- `/app/data/contact_matrix.csv` — Mean daily social contacts $C_{ij}$ of a person in row age group $i$ with persons in column age group $j$.
- `/app/data/serosurvey_last_season.csv` — Unvaccinated last-season paired serological survey (`n_sampled`, `n_preseason_susceptible`, `n_seroconverted`, `observed_attack_rate`).
- `/app/data/hospitalizations_last_season.csv` — Last-season observed influenza hospitalizations per age group.
- `/app/data/vaccine_effectiveness.csv` — Age-specific pre-season vaccine effectiveness against infection (`ve_infection` with 95% CI).

## Operational Assumptions & Constraints

1. **Transmission Model & Baseline Season:** Seasonal transmission follows a closed-population age-structured SIR model parameterized by the social contact matrix in `contact_matrix.csv` (with homogeneous per-contact transmissibility and recovery rate across age groups). Next season's pre-season susceptibility, contact structure, intrinsic transmissibility, and age-specific hospitalization risk per infection match last season's unvaccinated baseline.
2. **Vaccine Action:** Vaccination is administered before the season and confers all-or-nothing protection against infection according to `vaccine_effectiveness.csv`.
3. **Feasibility Constraints:**
   - Allocate **all 12 blocks (960,000 doses)** as whole multiples of **80,000 doses** (`0, 80000, 160000, ...`).
   - Do not exceed `max_doses_cap` (`70%` uptake) in any age group.
4. **Objective:** Choose the 12-block allocation across the 5 age groups that **maximizes total expected influenza hospitalizations averted** across the entire population compared to no vaccination.

## Required Deliverables (under `/app/output/`)

1. `/app/output/allocation.csv` with columns:
   - `age_group` (`0-4`, `5-17`, `18-49`, `50-64`, `65+`)
   - `doses` (whole multiple of `80000`, summing to `960000`, within `max_doses_cap`)
   - `hospitalizations_averted` (expected hospitalizations averted in that age group under your chosen plan)
2. `/app/output/answer.json` containing:
   - `task_id`: `"flu-vaccine-indirect"`
   - `scalar_outputs`:
     - `hospitalizations_averted`: `{"point": <number>, "ci_low": <number>, "ci_high": <number>, "identifiable": true}` (total expected hospitalizations averted across all age groups under your reported plan)
     - `baseline_r_eff`: `{"point": <number>, "ci_low": <number>, "ci_high": <number>, "identifiable": true}` (unvaccinated baseline initial effective reproduction number $R_{\text{eff}}$ incorporating pre-season age-specific susceptibility $s_0$ from `serosurvey_last_season.csv`, i.e., dominant eigenvalue of the baseline next-generation matrix with initial susceptible fractions)
   - `decisions`: `primary_recommendation` and `key_mechanisms`.
3. `/app/output/report.md`:
   - Document your epidemiological model structure, calibration to `/app/data/`, allocation optimization, uncertainty quantification, and concise policy recommendation.
