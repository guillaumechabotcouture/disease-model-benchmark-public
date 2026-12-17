"""Deterministic seeded generator for `tb-acf-screening`.

Subnational TB Active Case Finding (ACF) Diagnostic Algorithm Optimization
(Synthetic Province: Highland Province, 10 districts T01..T10, budget US$1,010,000).

Planted Ground Truth & Traps:
  - One 2026 ACF round reaching 70% of each district's high-risk adult target population.
  - Algorithms per district: `none` ($0), `SYM` (symptom screen + Xpert, $5.20/screened),
    `CXR` (universal chest X-ray + Xpert if abnormal, $11.80/screened; cost ratio 2.27x).
  - National reference yields (`national_reference_yields.csv`) report average sensitivities
    SYM=0.50, CXR=0.90 (ratio 1.80x < 2.27x cost ratio), which misleadingly implies SYM
    always yields more cases per dollar than CXR.
  - However, 4 years of district screening records (`acf_history_2022_2025.csv`) reveal sharp
    subclinical TB heterogeneity:
      * 4 mining/industrial districts (T01, T02, T05, T06) have predominantly asymptomatic
        subclinical TB (SYM sensitivity ~0.27 vs CXR sensitivity ~0.91 -> 3.3x yield ratio,
        exceeding the 2.27x cost ratio so CXR wins!).
      * 6 rural/mixed districts (T03, T04, T07-T10) have higher symptomatic fraction
        (SYM sensitivity ~0.62 vs CXR ~0.89 -> 1.44x ratio, so cheaper SYM wins!).
  - Planted Naive Traps:
      1. `naive_national_reference_trap`: uses national average CXR/SYM ratio (1.80x) instead
         of estimating district-specific yields from `acf_history_2022_2025.csv` -> picks SYM
         instead of CXR in the subclinical mining districts.
      2. `naive_raw_counts_trap`: ranks districts by raw historical case counts without
         normalizing by unequal historical screening volume (`people_screened`).
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pulp

from generators.common import digest_dir, write_csv, write_json

TASK_ID = "tb-acf-screening"
SEED = 20260819

BUDGET_USD = 1_010_000.0
REACH_FRACTION = 0.70
PACKAGES = ["none", "SYM", "CXR"]
COST_PER_SCREENED = {"none": 0.0, "SYM": 5.20, "CXR": 11.80}

# National reference sensitivities (the planted average-trap reference table)
NAT_REF_SENS = {"SYM": 0.50, "CXR": 0.90}

# Sorted cleanly T01..T10 (not grouped by setting!); mining/industrial prevalence (~2.0-2.2%) vs rural (~1.1%)
# sits cleanly inside the analytical window (1.52 < prev_m/prev_r < 2.05) where true optimum picks CXR in all
# 4 mining/industrial districts + SYM in top rural districts, while national-reference trap picks SYM-only (0 CXR)!
DISTRICTS = [
    {"id": "T01", "name": "Copperbelt North", "setting": "mining",     "target_pop": 24_000, "true_prev": 0.0220, "sens_sym": 0.24, "sens_cxr": 0.91, "hist_scale": 1.00},
    {"id": "T02", "name": "Smelter Valley",   "setting": "industrial", "target_pop": 23_000, "true_prev": 0.0212, "sens_sym": 0.25, "sens_cxr": 0.92, "hist_scale": 1.00},
    {"id": "T03", "name": "Cedar Plains",     "setting": "rural",      "target_pop": 36_000, "true_prev": 0.0118, "sens_sym": 0.62, "sens_cxr": 0.89, "hist_scale": 2.40},
    {"id": "T04", "name": "Oakwood South",    "setting": "rural",      "target_pop": 35_000, "true_prev": 0.0114, "sens_sym": 0.61, "sens_cxr": 0.89, "hist_scale": 2.55},
    {"id": "T05", "name": "Ironridge Metro",  "setting": "mining",     "target_pop": 22_000, "true_prev": 0.0206, "sens_sym": 0.26, "sens_cxr": 0.91, "hist_scale": 1.00},
    {"id": "T06", "name": "Quarry Basin",     "setting": "industrial", "target_pop": 21_000, "true_prev": 0.0200, "sens_sym": 0.25, "sens_cxr": 0.90, "hist_scale": 1.00},
    {"id": "T07", "name": "Westmeadow",       "setting": "rural",      "target_pop": 38_000, "true_prev": 0.0108, "sens_sym": 0.60, "sens_cxr": 0.88, "hist_scale": 2.90},
    {"id": "T08", "name": "Pinecrest",        "setting": "rural",      "target_pop": 38_000, "true_prev": 0.0105, "sens_sym": 0.61, "sens_cxr": 0.89, "hist_scale": 3.10},
    {"id": "T09", "name": "Lakeshore",        "setting": "periurban",  "target_pop": 40_000, "true_prev": 0.0102, "sens_sym": 0.60, "sens_cxr": 0.88, "hist_scale": 3.50},
    {"id": "T10", "name": "Highmoor",         "setting": "rural",      "target_pop": 40_000, "true_prev": 0.0100, "sens_sym": 0.61, "sens_cxr": 0.89, "hist_scale": 3.80},
]


def solve_milp(
    units: list[str],
    benefit: dict[str, dict[str, float]],
    cost: dict[str, dict[str, float]],
    budget: float,
    excluded: list[dict[str, str]] | None = None,
) -> tuple[dict[str, str] | None, float]:
    prob = pulp.LpProblem("tb_acf_alloc", pulp.LpMaximize)
    x = {
        (u, p): pulp.LpVariable(f"x_{u}_{p}", cat=pulp.LpBinary)
        for u in units
        for p in PACKAGES
    }
    prob += pulp.lpSum(benefit[u][p] * x[(u, p)] for u in units for p in PACKAGES)
    for u in units:
        prob += pulp.lpSum(x[(u, p)] for p in PACKAGES) == 1
    prob += pulp.lpSum(cost[u][p] * x[(u, p)] for u in units for p in PACKAGES) <= budget
    for sol in excluded or []:
        prob += pulp.lpSum(x[(u, sol[u])] for u in units) <= len(units) - 1

    status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[status] != "Optimal":
        return None, 0.0
    choice = {u: next(p for p in PACKAGES if pulp.value(x[(u, p)]) > 0.5) for u in units}
    obj = sum(benefit[u][choice[u]] for u in units)
    return choice, float(obj)


def generate(env_dir: str, tests_dir: str, seed: int = SEED) -> dict[str, Any]:
    """Generate deterministic ACF datasets in `env_dir/data/` and ground truth in `tests_dir/truth.json`."""
    rng = np.random.default_rng(seed)
    data_dir = os.path.join(env_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(tests_dir, exist_ok=True)

    # 1. districts.csv
    write_csv(
        os.path.join(data_dir, "districts.csv"),
        ["district_id", "district_name", "setting", "target_adult_population", "reach_fraction"],
        [
            {
                "district_id": d["id"],
                "district_name": d["name"],
                "setting": d["setting"],
                "target_adult_population": d["target_pop"],
                "reach_fraction": REACH_FRACTION,
            }
            for d in DISTRICTS
        ],
    )

    # 2. algorithm_costs.csv
    write_csv(
        os.path.join(data_dir, "algorithm_costs.csv"),
        ["algorithm", "cost_per_person_screened_usd", "description"],
        [
            {"algorithm": "none", "cost_per_person_screened_usd": 0.0, "description": "No active case finding round"},
            {"algorithm": "SYM", "cost_per_person_screened_usd": COST_PER_SCREENED["SYM"], "description": "Four-symptom screen followed by Xpert MTB/RIF Ultra for presumptive TB"},
            {"algorithm": "CXR", "cost_per_person_screened_usd": COST_PER_SCREENED["CXR"], "description": "Universal digital chest X-ray followed by Xpert MTB/RIF Ultra if abnormal"},
        ],
    )

    # 3. national_reference_yields.csv (sequential triage + confirmatory Xpert MTB/RIF Ultra specificity = 0.9995)
    write_csv(
        os.path.join(data_dir, "national_reference_yields.csv"),
        ["algorithm", "national_sensitivity", "specificity", "notes"],
        [
            {"algorithm": "SYM", "national_sensitivity": NAT_REF_SENS["SYM"], "specificity": 0.9995, "notes": "National pooled average sensitivity; sequential symptom triage + confirmatory Xpert MTB/RIF Ultra specificity ~99.95%"},
            {"algorithm": "CXR", "national_sensitivity": NAT_REF_SENS["CXR"], "specificity": 0.9995, "notes": "National pooled average digital CXR + confirmatory Xpert MTB/RIF Ultra sensitivity; sequential specificity ~99.95%"},
        ],
    )

    # 4. acf_history_2022_2025.csv (2 rounds of SYM and 2 rounds of CXR per district across 2022-2025)
    hist_rows = []
    hist_by_dp: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for idx, d in enumerate(DISTRICTS):
        did = d["id"]
        # Alternate algorithm assignment across 2022..2025 so every district has 2 SYM and 2 CXR rounds
        schedule = ["SYM", "CXR", "SYM", "CXR"] if idx % 2 == 0 else ["CXR", "SYM", "CXR", "SYM"]
        for yr, alg in zip((2022, 2023, 2024, 2025), schedule):
            base_n = int(round(7_500 * d["hist_scale"]))
            n_screened = int(rng.integers(int(base_n * 0.90), int(base_n * 1.10)))
            sens = d["sens_sym"] if alg == "SYM" else d["sens_cxr"]
            yield_prob = d["true_prev"] * sens
            cases = int(rng.binomial(n_screened, yield_prob))
            hist_rows.append({
                "district_id": did,
                "year": yr,
                "algorithm": alg,
                "people_screened": n_screened,
                "confirmed_tb_cases": cases,
            })
            hist_by_dp.setdefault((did, alg), []).append((n_screened, cases))

    write_csv(
        os.path.join(data_dir, "acf_history_2022_2025.csv"),
        ["district_id", "year", "algorithm", "people_screened", "confirmed_tb_cases"],
        hist_rows,
    )

    # 5. True benefits, true costs, and naive-trap benefits
    units = [d["id"] for d in DISTRICTS]
    true_benefit: dict[str, dict[str, float]] = {}
    true_cost: dict[str, dict[str, float]] = {}
    naive_nat_benefit: dict[str, dict[str, float]] = {}
    naive_raw_benefit: dict[str, dict[str, float]] = {}

    for d in DISTRICTS:
        did = d["id"]
        n2026 = d["target_pop"] * REACH_FRACTION
        true_benefit[did] = {
            "none": 0.0,
            "SYM": round(n2026 * d["true_prev"] * d["sens_sym"], 2),
            "CXR": round(n2026 * d["true_prev"] * d["sens_cxr"], 2),
        }
        true_cost[did] = {p: round(n2026 * COST_PER_SCREENED[p], 2) for p in PACKAGES}

        # Trap 1: estimate district prevalence ONLY from pooled SYM+CXR assuming national average sensitivities!
        s_n = sum(x[0] for x in hist_by_dp[(did, "SYM")])
        s_c = sum(x[1] for x in hist_by_dp[(did, "SYM")])
        c_n = sum(x[0] for x in hist_by_dp[(did, "CXR")])
        c_c = sum(x[1] for x in hist_by_dp[(did, "CXR")])
        # Pooled prevalence estimate assuming national reference sensitivities (SYM=0.50, CXR=0.90)
        est_prev_nat = (s_c + c_c) / max(1.0, s_n * NAT_REF_SENS["SYM"] + c_n * NAT_REF_SENS["CXR"])
        naive_nat_benefit[did] = {
            "none": 0.0,
            "SYM": round(n2026 * est_prev_nat * NAT_REF_SENS["SYM"], 2),
            "CXR": round(n2026 * est_prev_nat * NAT_REF_SENS["CXR"], 2),
        }

        # Trap 2: rank by raw historical confirmed case totals (confounded by unequal screening volumes!)
        naive_raw_benefit[did] = {
            "none": 0.0,
            "SYM": float(s_c),
            "CXR": float(c_c),
        }

    # Solve exact global optimum & near-optimal acceptable set (>= 98.5% of optimum)
    opt_choice, opt_obj = solve_milp(units, true_benefit, true_cost, BUDGET_USD)
    assert opt_choice is not None

    near_sols = [opt_choice]
    for _ in range(25):
        alt_choice, alt_obj = solve_milp(units, true_benefit, true_cost, BUDGET_USD, excluded=near_sols)
        if alt_choice is None or alt_obj < 0.985 * opt_obj:
            break
        near_sols.append(alt_choice)
    acceptable = {u: sorted({sol[u] for sol in near_sols}) for u in units}

    # Solve planted naive traps
    trap_nat_choice, _ = solve_milp(units, naive_nat_benefit, true_cost, BUDGET_USD)
    trap_raw_choice, _ = solve_milp(units, naive_raw_benefit, true_cost, BUDGET_USD)
    assert trap_nat_choice is not None and trap_raw_choice is not None

    trap_nat_true_val = sum(true_benefit[u][trap_nat_choice[u]] for u in units)
    trap_raw_true_val = sum(true_benefit[u][trap_raw_choice[u]] for u in units)

    truth = {
        "task_id": TASK_ID,
        "seed": seed,
        "inputs_sha256": digest_dir(data_dir),
        "allocation": {
            "kind": "categorical",
            "units": units,
            "packages": PACKAGES,
            "feasible": {u: list(PACKAGES) for u in units},
            "budget": BUDGET_USD,
            "benefit": true_benefit,
            "cost": true_cost,
            "acceptable": acceptable,
            "acceptable_solutions": near_sols,
            "optimum": {
                "choice": opt_choice,
                "objective": round(opt_obj, 2),
                "cost": round(sum(true_cost[u][opt_choice[u]] for u in units), 2),
            },
            "naive_optima": {
                "national_reference_sensitivity_trap": {
                    "choice": trap_nat_choice,
                    "true_objective": round(trap_nat_true_val, 2),
                    "ratio_to_optimum": round(trap_nat_true_val / opt_obj, 4),
                },
                "raw_historical_case_counts_trap": {
                    "choice": trap_raw_choice,
                    "true_objective": round(trap_raw_true_val, 2),
                    "ratio_to_optimum": round(trap_raw_true_val / opt_obj, 4),
                },
            },
        },
        "headlines": {
            "total_cases_detected": {
                "basis": "own_plan",
                "value_of_optimum": round(opt_obj, 2),
            },
            "mining_cxr_to_sym_yield_ratio": {
                "basis": "fixed",
                "value": round(float(np.mean([d["sens_cxr"] / d["sens_sym"] for d in DISTRICTS if d["setting"] in ("mining", "industrial")])), 3),
            },
        },
    }
    write_json(os.path.join(tests_dir, "truth.json"), truth)
    return truth


if __name__ == "__main__":
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    task_dir = os.path.join(repo_root, "examples", "micro", TASK_ID)
    t = generate(os.path.join(task_dir, "environment"), os.path.join(task_dir, "tests"))
    opt = t["allocation"]["optimum"]
    t1 = t["allocation"]["naive_optima"]["national_reference_sensitivity_trap"]
    t2 = t["allocation"]["naive_optima"]["raw_historical_case_counts_trap"]
    print(
        f"Generated {TASK_ID}: opt={opt['choice']} (cases={opt['objective']:.1f}, cost=${opt['cost']:,.0f}); "
        f"nat_trap_ratio={t1['ratio_to_optimum']:.3f} ({t1['choice']}); "
        f"raw_trap_ratio={t2['ratio_to_optimum']:.3f}"
    )
