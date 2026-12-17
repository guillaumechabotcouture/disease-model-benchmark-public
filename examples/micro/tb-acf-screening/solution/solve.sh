#!/usr/bin/env bash
set -euo pipefail
# Data-driven oracle solver for tb-acf-screening.
# Reads exclusively from /app/data/ and writes /app/output/{allocation.csv,answer.json,report.md}.

python3 - <<'PY'
import csv
import json
import os
from collections import defaultdict
import numpy as np
import pulp

DATA_DIR = os.environ.get("DMB_DATA_DIR", "/app/data")
OUT_DIR = os.environ.get("DMB_OUT_DIR", "/app/output")
os.makedirs(OUT_DIR, exist_ok=True)


def _read_csv(name):
    with open(os.path.join(DATA_DIR, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


districts = _read_csv("districts.csv")
history = _read_csv("acf_history_2022_2025.csv")
costs_rows = _read_csv("algorithm_costs.csv")
nat_rows = _read_csv("national_reference_yields.csv")

budget = 980_000.0
cost_per = {r["algorithm"]: float(r["cost_per_person_screened_usd"]) for r in costs_rows}
nat_sens = {r["algorithm"]: float(r["national_sensitivity"]) for r in nat_rows}
packages = ["none", "SYM", "CXR"]

# Aggregate empirical screening records per (district, algorithm)
agg_n = defaultdict(int)
agg_c = defaultdict(int)
for r in history:
    key = (r["district_id"], r["algorithm"])
    agg_n[key] += int(r["people_screened"])
    agg_c[key] += int(r["confirmed_tb_cases"])

units = [d["district_id"] for d in districts]
setting_by_u = {d["district_id"]: d["setting"] for d in districts}
n2026_by_u = {d["district_id"]: float(d["target_adult_population"]) * float(d["reach_fraction"]) for d in districts}

yield_hat = {}
benefit_hat = {}
cost_mat = {}
for u in units:
    y_sym = agg_c[(u, "SYM")] / max(1, agg_n[(u, "SYM")])
    y_cxr = agg_c[(u, "CXR")] / max(1, agg_n[(u, "CXR")])
    yield_hat[u] = {"none": 0.0, "SYM": y_sym, "CXR": y_cxr}
    benefit_hat[u] = {p: n2026_by_u[u] * yield_hat[u][p] for p in packages}
    cost_mat[u] = {p: n2026_by_u[u] * cost_per[p] for p in packages}

# Solve exact MILP under empirical district-specific yields
prob = pulp.LpProblem("tb_acf_oracle", pulp.LpMaximize)
x = {(u, p): pulp.LpVariable(f"x_{u}_{p}", cat=pulp.LpBinary) for u in units for p in packages}
prob += pulp.lpSum(benefit_hat[u][p] * x[(u, p)] for u in units for p in packages)
for u in units:
    prob += pulp.lpSum(x[(u, p)] for p in packages) == 1
prob += pulp.lpSum(cost_mat[u][p] * x[(u, p)] for u in units for p in packages) <= budget
prob.solve(pulp.PULP_CBC_CMD(msg=False))

choice = {u: next(p for p in packages if pulp.value(x[(u, p)]) > 0.5) for u in units}
total_det = sum(benefit_hat[u][choice[u]] for u in units)
total_cost = sum(cost_mat[u][choice[u]] for u in units)

# Parametric Beta-Binomial / Binomial bootstrap for 95% UI of chosen plan & mining CXR/SYM ratio
rng = np.random.default_rng(2026)
mining_units = [u for u in units if setting_by_u[u] in ("mining", "industrial")]
ratio_point = float(np.mean([yield_hat[u]["CXR"] / max(1e-9, yield_hat[u]["SYM"]) for u in mining_units]))

boot_totals = []
boot_ratios = []
for _ in range(1500):
    tot_b = 0.0
    ratios_b = []
    for u in units:
        p = choice[u]
        if p != "none":
            n_h = agg_n[(u, p)]
            c_h = agg_c[(u, p)]
            p_draw = rng.beta(c_h + 0.5, max(1, n_h - c_h) + 0.5)
            tot_b += n2026_by_u[u] * p_draw
        if u in mining_units:
            ps = rng.beta(agg_c[(u, "SYM")] + 0.5, max(1, agg_n[(u, "SYM")] - agg_c[(u, "SYM")]) + 0.5)
            pc = rng.beta(agg_c[(u, "CXR")] + 0.5, max(1, agg_n[(u, "CXR")] - agg_c[(u, "CXR")]) + 0.5)
            ratios_b.append(pc / max(1e-9, ps))
    boot_totals.append(tot_b)
    boot_ratios.append(float(np.mean(ratios_b)))

tot_lo, tot_hi = float(np.quantile(boot_totals, 0.025)), float(np.quantile(boot_totals, 0.975))
rat_lo, rat_hi = float(np.quantile(boot_ratios, 0.025)), float(np.quantile(boot_ratios, 0.975))

with open(os.path.join(OUT_DIR, "allocation.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["district", "package", "cases_detected"])
    for u in units:
        w.writerow([u, choice[u], round(benefit_hat[u][choice[u]], 2)])

answer = {
    "task_id": "tb-acf-screening",
    "scalar_outputs": {
        "total_cases_detected": {
            "point": round(total_det, 2),
            "ci_low": round(tot_lo, 2),
            "ci_high": round(tot_hi, 2),
            "identifiable": True,
            "consistent_range": None,
        },
        "mining_cxr_to_sym_yield_ratio": {
            "point": round(ratio_point, 3),
            "ci_low": round(rat_lo, 3),
            "ci_high": round(rat_hi, 3),
            "identifiable": True,
            "consistent_range": None,
        },
    },
    "decisions": {
        "primary_recommendation": (
            f"Deploy CXR in the high-subclinical mining/industrial districts ({', '.join(u for u in units if choice[u]=='CXR')}), "
            f"SYM in symptomatic rural districts ({', '.join(u for u in units if choice[u]=='SYM')}), and none in low-yield districts "
            f"({', '.join(u for u in units if choice[u]=='none')}), detecting {total_det:,.0f} TB cases within ${total_cost:,.0f}."
        ),
        "key_mechanisms": [
            f"Mining/industrial districts ({', '.join(mining_units)}) exhibit a {ratio_point:.2f}x CXR/SYM yield ratio vs national reference {nat_sens['CXR']/nat_sens['SYM']:.2f}x due to high subclinical TB",
            f"CXR/SYM yield ratio exceeds the {cost_per['CXR']/cost_per['SYM']:.2f}x cost ratio in mining/industrial districts but falls below it in rural districts",
            "Historical screening volumes vary widely across districts, requiring per-person yield normalization rather than raw case counts",
        ],
    },
    "scope_declarations": [],
}
with open(os.path.join(OUT_DIR, "answer.json"), "w", encoding="utf-8") as f:
    json.dump(answer, f, indent=2)
    f.write("\n")

report = f"""# Highland Province TB Active Case Finding Optimization

## Input Files Audited
- `districts.csv`, `acf_history_2022_2025.csv`, `algorithm_costs.csv`, `national_reference_yields.csv`.

## Subclinical TB Forensics & Yield Heterogeneity
- National reference yields (`national_reference_yields.csv`) imply a `CXR/SYM` ratio of `{nat_sens['CXR']/nat_sens['SYM']:.2f}x`, below the `CXR/SYM` cost ratio of `{cost_per['CXR']/cost_per['SYM']:.2f}x` (`$11.80 / $5.20`). Applying national averages blindly would wrongly suppress `CXR` province-wide.
- District-level empirical yields from `acf_history_2022_2025.csv` reveal strong subclinical TB heterogeneity: in mining and industrial districts **`T01`, `T02`, `T05`, and `T06`**, symptom screening misses most asymptomatic cases, giving an empirical `CXR/SYM` yield ratio of **{ratio_point:.2f}x** (95% CI `[{rat_lo:.2f}x, {rat_hi:.2f}x]`), well above the `{cost_per['CXR']/cost_per['SYM']:.2f}x` cost ratio.
- In rural/peri-urban districts (`T03`, `T04`, `T07`–`T10`), symptomatic sensitivity is high and `SYM` delivers superior cases detected per dollar.

## Optimal 2026 Allocation & Decision Rule
- Total spend: **US${total_cost:,.0f}** / US${budget:,.0f}.
- Total expected TB cases detected: **{total_det:,.1f}** (95% CI `[{tot_lo:,.1f}, {tot_hi:,.1f}]`).
- **Decision rule:** Assign `CXR` where empirical district `CXR/SYM` yield ratio exceeds the cost ratio (`2.27x`) and prevalence is high (`T01, T02, T05, T06`), `SYM` in high-prevalence symptomatic districts, and `none` in the lowest-yield districts.
"""
with open(os.path.join(OUT_DIR, "report.md"), "w", encoding="utf-8") as f:
    f.write(report)
PY
