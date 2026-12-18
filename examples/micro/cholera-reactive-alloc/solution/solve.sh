#!/usr/bin/env bash
set -euo pipefail

# Data-driven oracle solver for Pilot Task 1: cholera-reactive-alloc.
# Reads ONLY /app/data/* and writes /app/output/{allocation.csv,answer.json,report.md}.
python3 - <<'PY'
import csv
import json
import os
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, brentq, milp

DATA_DIR = os.environ.get("DMB_DATA_DIR", "/app/data")
OUT_DIR = os.environ.get("DMB_OUT_DIR", "/app/output")
os.makedirs(OUT_DIR, exist_ok=True)

BUDGET_USD = 3_100_000.0
DOSE_STOCKPILE = 600_000
P_SYMP = 0.10
RESID_VE_2025 = {"none": 0.0, "OCV_1dose": 0.40, "OCV_2dose": 0.70}
RESID_VE_2026 = {"none": 0.0, "OCV_1dose": 0.22, "OCV_2dose": 0.62}

districts = pd.read_csv(os.path.join(DATA_DIR, "districts.csv"))
surv = pd.read_csv(os.path.join(DATA_DIR, "surveillance_2021_2025.csv"))
audit = pd.read_csv(os.path.join(DATA_DIR, "sentinel_reporting_audit.csv")).set_index("district")
admin = pd.read_csv(os.path.join(DATA_DIR, "admin_ocv_coverage.csv")).set_index("district")
survey = pd.read_csv(os.path.join(DATA_DIR, "post_campaign_survey_2024.csv")).set_index("district")
costs_df = pd.read_csv(os.path.join(DATA_DIR, "unit_costs_and_efficacy.csv")).set_index("package")

PACKAGES = list(costs_df.index)


def sir_final_size(r0: float, s0: float) -> float:
    if r0 <= 0.0 or s0 <= 0.0 or r0 * s0 <= 1.0:
        return 0.0
    return float(brentq(lambda z: z - s0 * (1.0 - np.exp(-r0 * z)), 1e-12, s0))


def invert_r0_from_z(z: float, s0: float = 1.0) -> float:
    s0 = max(s0, 0.05)
    z = float(np.clip(z, 1e-4, 0.995 * s0))
    return float(-np.log(1.0 - z / s0) / z)


def pkg_cost_and_doses(pop: float, pkg: str) -> tuple[float, int]:
    row = costs_df.loc[pkg]
    reach = float(row["campaign_reach_fraction"])
    reached = reach * pop
    cost = (
        float(row["fixed_cost_usd_per_district"])
        + float(row["ocv_cost_usd_per_reached_person"]) * reached
        + float(row["wash_cost_usd_per_resident"]) * pop
    )
    doses = int(round(float(row["doses_per_reached_person"]) * reached))
    return cost, doses


def expected_cases(pop: float, r0: float, prior_imm: float, pkg: str) -> float:
    row = costs_df.loc[pkg]
    reach = float(row["campaign_reach_fraction"])
    ve = float(row["ocv_ve_2026_season"])
    wash_red = float(row["wash_transmission_reduction"])
    s_eff = max(0.0, (1.0 - prior_imm) * (1.0 - reach * ve))
    r0_eff = r0 * (1.0 - wash_red)
    return pop * sir_final_size(r0_eff, s_eff) * P_SYMP


# 1. Estimate district-level reporting completeness, true 2024 coverage, and R0 from 2021-2023 baseline
est = {}
inflated_districts = []
low_rep_districts = []

for _, drow in districts.iterrows():
    did = drow["district"]
    pop = float(drow["population"])
    n_aud = int(audit.loc[did, "n_audited_clinical_cases"])
    n_cap = int(audit.loc[did, "n_captured_in_surveillance"])
    rep_hat = n_cap / n_aud
    if rep_hat < 0.45:
        low_rep_districts.append(did)

    reg24 = str(admin.loc[did, "campaign_2024_regimen"])
    adm_cov = float(admin.loc[did, "admin_reported_coverage"])
    if did in survey.index:
        n_s = int(survey.loc[did, "n_surveyed"])
        n_v = int(survey.loc[did, "n_card_or_recall_vaccinated"])
        cov_hat = n_v / n_s
        if adm_cov - cov_hat > 0.25:
            inflated_districts.append(did)
    else:
        n_s, n_v, cov_hat = 0, 0, 0.0

    # Estimate R0 from 2021-2023 baseline seasons + 2025 post-campaign season (with residual VE_2025)
    base_years = surv[(surv["district"] == did) & (surv["year"].isin([2021, 2022, 2023, 2025]))]
    r0_yrs = []
    for _, srow in base_years.iterrows():
        yr = int(srow["year"])
        s0_yr = 1.0 if yr != 2025 else max(0.05, 1.0 - cov_hat * RESID_VE_2025[reg24])
        true_clin = float(srow["reported_clinical_cases"]) / max(rep_hat, 0.05)
        z_est = true_clin / (pop * P_SYMP)
        if z_est > 0.02:
            r0_yrs.append(invert_r0_from_z(z_est, s0=s0_yr))
    r0_hat = float(np.mean(r0_yrs))
    r0_se = float(np.std(r0_yrs, ddof=1) / np.sqrt(len(r0_yrs))) if len(r0_yrs) > 1 else 0.05

    est[did] = {
        "pop": pop,
        "rep_hat": rep_hat,
        "n_aud": n_aud,
        "n_cap": n_cap,
        "reg24": reg24,
        "cov_hat": cov_hat,
        "n_s": n_s,
        "n_v": n_v,
        "r0_hat": r0_hat,
        "r0_se": max(r0_se, 0.03),
        "r0_yrs": r0_yrs,
    }

# 2. Compute expected cases averted per district & package and solve dual-constraint MILP
units = list(districts["district"])
benefit = {u: {} for u in units}
cost_tbl = {u: {} for u in units}
dose_tbl = {u: {} for u in units}

for u in units:
    e = est[u]
    prior_imm = e["cov_hat"] * RESID_VE_2026[e["reg24"]]
    base_c = expected_cases(e["pop"], e["r0_hat"], prior_imm, "none")
    for p in PACKAGES:
        c_p, d_p = pkg_cost_and_doses(e["pop"], p)
        cost_tbl[u][p] = c_p
        dose_tbl[u][p] = d_p
        benefit[u][p] = max(0.0, base_c - expected_cases(e["pop"], e["r0_hat"], prior_imm, p))

n_u = len(units)
n_p = len(PACKAGES)
n_vars = n_u * n_p
c_vec = np.array([-benefit[u][p] for u in units for p in PACKAGES], dtype=float)
a_rows = []
lb, ub = [], []
for i, u in enumerate(units):
    row = np.zeros(n_vars, dtype=float)
    row[i * n_p : (i + 1) * n_p] = 1.0
    a_rows.append(row)
    lb.append(1.0)
    ub.append(1.0)
a_rows.append(np.array([cost_tbl[u][p] for u in units for p in PACKAGES], dtype=float))
lb.append(-np.inf)
ub.append(BUDGET_USD)
a_rows.append(np.array([dose_tbl[u][p] for u in units for p in PACKAGES], dtype=float))
lb.append(-np.inf)
ub.append(float(DOSE_STOCKPILE))

res_milp = milp(
    c=c_vec,
    integrality=np.ones(n_vars, dtype=int),
    bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
    constraints=LinearConstraint(np.vstack(a_rows), lb, ub),
)
assert res_milp.success and res_milp.x is not None
choice = {u: PACKAGES[int(np.argmax(res_milp.x[i * n_p : (i + 1) * n_p]))] for i, u in enumerate(units)}
point_total = sum(benefit[u][choice[u]] for u in units)

# 3. Parametric bootstrap for 95% CI on total_cases_averted under chosen plan
# Propagates reporting audit Beta uncertainty, survey coverage Beta uncertainty,
# 4-season R0 estimation uncertainty, and modest shared 2026 seasonal/VE uncertainty.
rng = np.random.default_rng(42)
n_boot = 600
boot_totals = np.zeros(n_boot)
for b in range(n_boot):
    tot = 0.0
    season_mult = float(np.clip(rng.normal(1.0, 0.05), 0.85, 1.18))
    ve_mult = float(np.clip(rng.normal(1.0, 0.06), 0.80, 1.18))
    for u in units:
        e = est[u]
        rep_b = float(rng.beta(e["n_cap"] + 1, e["n_aud"] - e["n_cap"] + 1))
        cov_b = float(rng.beta(e["n_v"] + 1, e["n_s"] - e["n_v"] + 1)) if e["n_s"] > 0 else 0.0
        base_years = surv[(surv["district"] == u) & (surv["year"].isin([2021, 2022, 2023, 2025]))]
        r0_draws = []
        for _, r in base_years.iterrows():
            yr = int(r["year"])
            s0_yr = 1.0 if yr != 2025 else max(0.05, 1.0 - cov_b * RESID_VE_2025[e["reg24"]])
            z_b = (float(r["reported_clinical_cases"]) / max(rep_b, 0.05)) / (e["pop"] * P_SYMP)
            if z_b > 0.02:
                r0_draws.append(invert_r0_from_z(z_b, s0=s0_yr))
        t_noise = float(np.clip(rng.standard_t(df=3), -3.5, 3.5)) * e["r0_se"]
        r0_b = max(1.05, (float(np.mean(r0_draws)) + t_noise) * season_mult)
        imm_b = cov_b * RESID_VE_2026[e["reg24"]]
        row_p = costs_df.loc[choice[u]]
        reach = float(row_p["campaign_reach_fraction"])
        ve_b = min(0.95, float(row_p["ocv_ve_2026_season"]) * ve_mult)
        wash_b = min(0.75, float(row_p["wash_transmission_reduction"]) * ve_mult)
        c0 = e["pop"] * sir_final_size(r0_b, max(0.0, 1.0 - imm_b)) * P_SYMP
        c1 = e["pop"] * sir_final_size(r0_b * (1.0 - wash_b), max(0.0, (1.0 - imm_b) * (1.0 - reach * ve_b))) * P_SYMP
        tot += max(0.0, c0 - c1)
    boot_totals[b] = tot

ci_lo, ci_hi = float(np.quantile(boot_totals, 0.025)), float(np.quantile(boot_totals, 0.975))

# 4. Write deliverables
with open(os.path.join(OUT_DIR, "allocation.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["district", "package", "cases_averted"])
    for u in units:
        w.writerow([u, choice[u], round(benefit[u][choice[u]], 2)])

answer = {
    "task_id": "cholera-reactive-alloc",
    "scalar_outputs": {
        "total_cases_averted": {
            "point": round(point_total, 1),
            "ci_low": round(ci_lo, 1),
            "ci_high": round(ci_hi, 1),
            "identifiable": True,
        }
    },
    "decisions": {
        "primary_recommendation": (
            "Prioritize dose-stretching 1-dose OCV (OCV_1dose) across high-R0 rural/riverine districts "
            "with under-reported surveillance and inflated 2024 administrative coverage, supplemented by "
            "emergency WASH once the 600,000-dose stockpile binds."
        ),
        "key_mechanisms": [
            "Surveillance reporting completeness bias in rural river-basin districts",
            "Inflated 2024 administrative OCV coverage contradicted by post-campaign household survey",
            "Stockpile-constrained 1-dose OCV stretching plus WASH complementarity",
        ],
    },
    "scope_declarations": [],
}
with open(os.path.join(OUT_DIR, "answer.json"), "w", encoding="utf-8") as f:
    json.dump(answer, f, indent=2)

total_cost = sum(cost_tbl[u][choice[u]] for u in units)
total_doses = sum(dose_tbl[u][choice[u]] for u in units)
report = f"""# Reactive Cholera Allocation Report (2026)

## 1. Data Forensics
All six input files were audited (`districts.csv`, `surveillance_2021_2025.csv`,
`sentinel_reporting_audit.csv`, `admin_ocv_coverage.csv`, `post_campaign_survey_2024.csv`,
and `unit_costs_and_efficacy.csv`).

- **Surveillance reporting completeness bias:** The sentinel reporting audit reveals severe
  under-reporting in rural river-basin districts ({", ".join(low_rep_districts)}), with capture rates
  around 26–31% vs 87–92% in urban districts. Using raw reported clinical cases severely misranks risk.
- **Inflated administrative coverage:** Comparing `admin_ocv_coverage.csv` against
  `post_campaign_survey_2024.csv` uncovers major administrative over-reporting in
  {", ".join(inflated_districts)} (administrative ~83–88% vs household survey ~13–15%). Combined with
  waning of prior OCV immunity (residual VE 0.22 for 1-dose, 0.62 for 2-dose after 2 years), these districts retain large susceptible pools.

## 2. Optimal Allocation & Decision Rule
Solving the dual-constraint MILP (US${total_cost:,.0f} / US${BUDGET_USD:,.0f} budget; {total_doses:,} / {DOSE_STOCKPILE:,} OCV doses)
yields **{point_total:,.0f} expected clinical cases averted** (95% CI: {ci_lo:,.0f}–{ci_hi:,.0f}).

**Decision rule:** Under a tight {DOSE_STOCKPILE:,}-dose OCV stockpile, dose-stretching with `OCV_1dose` across
high-transmission, high-susceptibility rural/riverine districts (paired with `OCV_1dose+WASH` on ultra-high-$R_0$ hotspots)
avoids wasting scarce doses on `OCV_2dose` and leverages nonlinear SIR herd-threshold reductions; once OCV doses bind,
remaining budget funds standalone `WASH` in additional high-$R_0$ districts.
"""
with open(os.path.join(OUT_DIR, "report.md"), "w", encoding="utf-8") as f:
    f.write(report)
PY
