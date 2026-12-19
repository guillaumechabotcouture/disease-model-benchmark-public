"""Deterministic synthetic-world generator for Pilot Task 1: cholera-reactive-alloc.

Planted epidemiological structure & traps:
  1. Reporting completeness bias: high-R0 rural/riverine districts have low surveillance
     reporting completeness (26-31%), while moderate-R0 urban districts have high
     completeness (87-92%). Captured via `sentinel_reporting_audit.csv`.
  2. Inflated administrative OCV coverage: `admin_ocv_coverage.csv` over-reports 2024
     campaign coverage (~83-88%) in 5 key districts where `post_campaign_survey_2024.csv`
     shows only 13-15% true coverage. Combined with waning of prior OCV immunity (0.22
     residual VE for 1-dose vs 0.62 for 2-dose after 2 years), those districts retain large susceptible pools.
  3. Dual constraint (budget US$3.1M + stockpile 600,000 OCV doses) & nonlinear SIR
     threshold: dose-stretching (`OCV_1dose`), combined `OCV_1dose+WASH` on ultra-high-R0
     hotspots where 1-dose OCV alone leaves R_eff > 1, and standalone `WASH` once doses
     bind strongly outperform naive `OCV_2dose` concentration and naive incidence-ranking.
"""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from generators.common import digest_dir, sir_final_size_fraction, write_csv, write_json

SEED = 20261104
BUDGET_USD = 3_100_000.0
DOSE_STOCKPILE = 600_000
P_SYMP = 0.10
CAMPAIGN_REACH = 0.70

PACKAGES = ("none", "OCV_1dose", "OCV_2dose", "WASH", "OCV_1dose+WASH")

PKG_SPECS = {
    "none": {"doses_per_reached": 0, "fixed_usd": 0.0, "ocv_usd_per_reached": 0.0, "wash_usd_per_pop": 0.0, "ve_2026": 0.0, "wash_red": 0.0},
    "OCV_1dose": {"doses_per_reached": 1, "fixed_usd": 22_000.0, "ocv_usd_per_reached": 2.60, "wash_usd_per_pop": 0.0, "ve_2026": 0.46, "wash_red": 0.0},
    "OCV_2dose": {"doses_per_reached": 2, "fixed_usd": 28_000.0, "ocv_usd_per_reached": 4.90, "wash_usd_per_pop": 0.0, "ve_2026": 0.76, "wash_red": 0.0},
    "WASH": {"doses_per_reached": 0, "fixed_usd": 30_000.0, "ocv_usd_per_reached": 0.0, "wash_usd_per_pop": 2.40, "ve_2026": 0.0, "wash_red": 0.34},
    "OCV_1dose+WASH": {"doses_per_reached": 1, "fixed_usd": 42_000.0, "ocv_usd_per_reached": 2.60, "wash_usd_per_pop": 2.40, "ve_2026": 0.46, "wash_red": 0.34 * 0.85},
}

# Residual VE of a 2024 OCV campaign in 2025 (1 yr later) and 2026 (2 yrs later)
RESIDUAL_VE_2025 = {"none": 0.0, "OCV_1dose": 0.40, "OCV_2dose": 0.70}
RESIDUAL_VE_2026 = {"none": 0.0, "OCV_1dose": 0.22, "OCV_2dose": 0.62}

# 14 synthetic coastal/inland districts engineered with realistic clinical attack rates (2%-8%/yr),
# well-conditioned SIR final-size inversion (R0 <= 2.04), sharp rural/urban reporting &
# admin-inflation biases, and non-degenerate package trade-offs:
#   - High-R0 river-basin hotspots (C02, C04: R0 ~ 2.00-2.04): OCV_1dose leaves R_eff ~ 1.38 > 1,
#     so OCV_1dose+WASH yields large incremental gains on C02!
#   - High-R0 rural/periurban districts (C06, C07, C10, C12, C13: R0 ~ 1.60-1.74): dose-stretching
#     OCV_1dose (or WASH once stockpile binds) delivers top marginal value.
#   - Urban districts (C01, C03, C05, C08, C11, C14: R0 ~ 1.13-1.16, 87-92% capture): look higher in
#     raw reported counts despite much smaller true outbreaks.
DISTRICT_BLUEPRINT = [
    # id, pop, setting, river_basin, true_r0, true_rep, prev24_pkg, admin_cov24, true_cov24
    ("C01", 230_000, "urban", 0, 1.15, 0.90, "none", 0.00, 0.00),
    ("C02", 185_000, "rural", 1, 2.04, 0.28, "OCV_2dose", 0.86, 0.14),      # hotspot: OCV_1dose+WASH in strict opt
    ("C03", 225_000, "urban", 0, 1.14, 0.88, "OCV_2dose", 0.81, 0.79),
    ("C04", 175_000, "rural", 1, 2.00, 0.27, "OCV_2dose", 0.88, 0.15),      # hotspot
    ("C05", 240_000, "urban", 0, 1.16, 0.89, "none", 0.00, 0.00),
    ("C06", 160_000, "rural", 1, 1.72, 0.29, "none", 0.00, 0.00),
    ("C07", 190_000, "periurban", 1, 1.68, 0.30, "OCV_2dose", 0.84, 0.14),
    ("C08", 230_000, "urban", 0, 1.15, 0.91, "OCV_1dose", 0.78, 0.76),
    ("C09", 180_000, "rural", 1, 1.48, 0.55, "OCV_2dose", 0.75, 0.72),
    ("C10", 170_000, "rural", 1, 1.74, 0.28, "OCV_2dose", 0.85, 0.13),
    ("C11", 215_000, "periurban", 0, 1.16, 0.87, "none", 0.00, 0.00),
    ("C12", 155_000, "rural", 1, 1.64, 0.29, "none", 0.00, 0.00),
    ("C13", 180_000, "periurban", 1, 1.60, 0.31, "OCV_2dose", 0.83, 0.15),
    ("C14", 235_000, "urban", 0, 1.13, 0.92, "none", 0.00, 0.00),
]


def _portable_binomial(rng: np.random.Generator, n: int, p: float) -> int:
    """Cross-platform bit-exact Binomial(n, p) using pure PCG64 uniforms (immune to libm log/exp ULP diffs)."""
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return int(n)
    return int(np.count_nonzero(rng.random(int(n)) < float(p)))


def _portable_hypergeometric(rng: np.random.Generator, ngood: int, nbad: int, nsample: int) -> int:
    """Cross-platform bit-exact Hypergeometric draw using pure PCG64 integer draws."""
    tot = int(ngood) + int(nbad)
    k = min(int(nsample), tot)
    if k <= 0 or ngood <= 0:
        return 0
    g = int(ngood)
    drawn_good = 0
    for _ in range(k):
        if g <= 0:
            break
        if int(rng.integers(0, tot)) < g:
            drawn_good += 1
            g -= 1
        tot -= 1
    return drawn_good


def pkg_cost(pop: int, pkg: str) -> float:
    s = PKG_SPECS[pkg]
    reached = CAMPAIGN_REACH * pop
    return float(s["fixed_usd"] + s["ocv_usd_per_reached"] * reached + s["wash_usd_per_pop"] * pop)


def pkg_doses(pop: int, pkg: str) -> int:
    s = PKG_SPECS[pkg]
    return int(round(s["doses_per_reached"] * CAMPAIGN_REACH * pop))


def expected_cases(pop: int, r0: float, prior_imm: float, pkg: str) -> float:
    s = PKG_SPECS[pkg]
    s_eff = max(0.0, (1.0 - prior_imm) * (1.0 - CAMPAIGN_REACH * s["ve_2026"]))
    r0_eff = r0 * (1.0 - s["wash_red"])
    z = sir_final_size_fraction(r0_eff, s_eff)
    return float(pop * z * P_SYMP)


def _first_n_primes(count: int) -> list[int]:
    primes: list[int] = []
    candidate = 2
    while len(primes) < count:
        if all(candidate % p != 0 for p in primes):
            primes.append(candidate)
        candidate += 1
    return primes


def solve_milp(
    units: list[str],
    benefit: dict[str, dict[str, float]],
    cost: dict[str, dict[str, float]],
    doses: dict[str, dict[str, int]],
    budget: float,
    stockpile: int,
    excluded_solutions: list[dict[str, str]] | None = None,
) -> tuple[dict[str, str] | None, float]:
    n_u = len(units)
    n_p = len(PACKAGES)
    n_vars = n_u * n_p
    primes = _first_n_primes(n_vars)

    # Minimize negative benefit (in integer hundredths of cases so any true >=0.01 diff is >=1.0).
    # Add a strictly smaller (<0.60 total) deterministic tie-breaker (lower cost, then irrational
    # sqrt(prime) weights) with mip_rel_gap=0.0 so tied optima are identical across CPU/HiGHS builds.
    c = np.zeros(n_vars, dtype=float)
    a_rows = []
    lb = []
    ub = []

    for i, u in enumerate(units):
        row = np.zeros(n_vars, dtype=float)
        for j, p in enumerate(PACKAGES):
            idx = i * n_p + j
            tie_break = float(cost[u][p]) / 1e7 + 0.02 * (math.sqrt(primes[idx]) / 20.0)
            c[idx] = -float(round(float(benefit[u][p]) * 100.0)) + tie_break
            row[idx] = 1.0
        a_rows.append(row)
        lb.append(1.0)
        ub.append(1.0)

    # Budget constraint
    cost_row = np.array([cost[u][p] for u in units for p in PACKAGES], dtype=float)
    a_rows.append(cost_row)
    lb.append(-np.inf)
    ub.append(float(budget))

    # Stockpile dose constraint
    dose_row = np.array([doses[u][p] for u in units for p in PACKAGES], dtype=float)
    a_rows.append(dose_row)
    lb.append(-np.inf)
    ub.append(float(stockpile))

    # No-good cuts for enumerating near-optimal alternatives
    for sol in excluded_solutions or []:
        cut = np.zeros(n_vars, dtype=float)
        for i, u in enumerate(units):
            j = PACKAGES.index(sol[u])
            cut[i * n_p + j] = 1.0
        a_rows.append(cut)
        lb.append(-np.inf)
        ub.append(float(n_u - 1))

    res = milp(
        c=c,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
        constraints=LinearConstraint(np.vstack(a_rows), lb, ub),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success or res.x is None:
        return None, 0.0
    choice = {}
    for i, u in enumerate(units):
        j = int(np.argmax(res.x[i * n_p : (i + 1) * n_p]))
        choice[u] = PACKAGES[j]
    obj = sum(round(float(benefit[u][choice[u]]), 2) for u in units)
    return choice, float(obj)


def generate(env_dir: str, tests_dir: str, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    data_dir = os.path.join(env_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(tests_dir, exist_ok=True)

    district_rows = []
    surv_rows = []
    audit_rows = []
    admin_rows = []
    survey_rows = []

    units = [d[0] for d in DISTRICT_BLUEPRINT]
    true_benefit: dict[str, dict[str, float]] = {}
    true_cost: dict[str, dict[str, float]] = {}
    true_doses: dict[str, dict[str, int]] = {}
    feasible: dict[str, list[str]] = {u: list(PACKAGES) for u in units}

    # For naive traps:
    naive_rep_benefit: dict[str, dict[str, float]] = {}
    naive_admin_benefit: dict[str, dict[str, float]] = {}

    for (did, pop, setting, river, r0, rep, prev24, adm_cov, true_cov) in DISTRICT_BLUEPRINT:
        unimproved_water_pct = round(
            float(np.clip(0.55 + 0.22 * river + rng.normal(0, 0.05), 0.15, 0.92)), 3
        )
        district_rows.append(
            {
                "district": did,
                "population": pop,
                "setting": setting,
                "river_basin": river,
                "unimproved_water_pct": unimproved_water_pct,
            }
        )

        # 2024 prior OCV campaign admin vs household survey (n=450 surveyed per vaccinated district)
        admin_rows.append(
            {
                "district": did,
                "campaign_2024_regimen": prev24,
                "admin_reported_coverage": round(adm_cov, 3),
            }
        )
        if prev24 != "none":
            n_surv = 450
            n_vax = _portable_binomial(rng, n_surv, true_cov)
            survey_rows.append(
                {
                    "district": did,
                    "campaign_2024_regimen": prev24,
                    "n_surveyed": n_surv,
                    "n_card_or_recall_vaccinated": n_vax,
                }
            )

        # 5 years of surveillance: 2021-2023 un-vaccinated baseline, 2024 campaign year, 2025 post-campaign
        hist_rep_21_23 = []
        true_2023 = 0
        obs_2023 = 0
        for yr in (2021, 2022, 2023, 2024, 2025):
            r0_yr = max(1.06, r0 * float(rng.normal(1.0, 0.035)))
            if yr in (2021, 2022, 2023):
                prior_imm_yr = 0.0
                active_pkg = "none"
            elif yr == 2024:
                # Campaign executed mid-year; 2024 reflects partial pre-season effect
                ve24 = PKG_SPECS["OCV_1dose"]["ve_2026"] if prev24 == "OCV_1dose" else (PKG_SPECS["OCV_2dose"]["ve_2026"] if prev24 == "OCV_2dose" else 0.0)
                prior_imm_yr = 0.5 * true_cov * ve24
                active_pkg = prev24
            else:
                prior_imm_yr = true_cov * RESIDUAL_VE_2025[prev24]
                active_pkg = "none"
            z_yr = sir_final_size_fraction(r0_yr, max(0.0, 1.0 - prior_imm_yr))
            true_clin = max(0, int(round(pop * z_yr * P_SYMP)))
            obs_clin = _portable_binomial(rng, true_clin, rep) if true_clin > 0 else 0
            if yr in (2021, 2022, 2023):
                hist_rep_21_23.append(obs_clin)
            if yr == 2023:
                true_2023 = true_clin
                obs_2023 = obs_clin
            surv_rows.append(
                {
                    "district": did,
                    "year": yr,
                    "population": pop,
                    "campaign_implemented": active_pkg,
                    "reported_clinical_cases": obs_clin,
                }
            )

        # Pre-campaign 2023 sentinel reporting audit sampled directly without replacement from 2023 true clinical cases
        # so n_captured_in_surveillance <= reported_clinical_cases(2023) is strictly guaranteed!
        n_audit = min(950, max(1, true_2023))
        if true_2023 >= n_audit and 0 <= obs_2023 <= true_2023:
            n_captured = _portable_hypergeometric(rng, obs_2023, true_2023 - obs_2023, n_audit)
        else:
            n_captured = _portable_binomial(rng, n_audit, rep)
        audit_rows.append(
            {
                "district": did,
                "n_audited_clinical_cases": n_audit,
                "n_captured_in_surveillance": n_captured,
                "audit_year": 2023,
            }
        )

        # True 2026 counterfactual & package benefits
        prior_imm_2026 = true_cov * RESIDUAL_VE_2026[prev24]
        base_cases_true = expected_cases(pop, r0, prior_imm_2026, "none")

        true_benefit[did] = {}
        true_cost[did] = {}
        true_doses[did] = {}
        for p in PACKAGES:
            c_after = expected_cases(pop, r0, prior_imm_2026, p)
            true_benefit[did][p] = round(max(0.0, base_cases_true - c_after), 2)
            true_cost[did][p] = round(pkg_cost(pop, p), 2)
            true_doses[did][p] = pkg_doses(pop, p)

        # Trap 1: Naive analyst ignores reporting audit (assumes rep=1.0) & uses admin coverage
        mean_rep_z = float(np.mean(hist_rep_21_23)) / (pop * P_SYMP)
        r0_naive_rep = -np.log(max(1e-6, 1.0 - mean_rep_z)) / max(1e-6, mean_rep_z) if mean_rep_z > 0.005 else 1.1
        prior_imm_admin = adm_cov * RESIDUAL_VE_2026[prev24]
        base_n1 = expected_cases(pop, r0_naive_rep, prior_imm_admin, "none")
        naive_rep_benefit[did] = {
            p: round(max(0.0, base_n1 - expected_cases(pop, r0_naive_rep, prior_imm_admin, p)), 2)
            for p in PACKAGES
        }

        # Trap 2: Corrects reporting completeness, but trusts inflated admin coverage
        base_n2 = expected_cases(pop, r0, prior_imm_admin, "none")
        naive_admin_benefit[did] = {
            p: round(max(0.0, base_n2 - expected_cases(pop, r0, prior_imm_admin, p)), 2)
            for p in PACKAGES
        }

    # Unit costs & efficacy table (publicly given so optimization is mathematically well-posed)
    cost_eff_rows = [
        {
            "package": p,
            "doses_per_reached_person": PKG_SPECS[p]["doses_per_reached"],
            "campaign_reach_fraction": CAMPAIGN_REACH if PKG_SPECS[p]["doses_per_reached"] > 0 else 0.0,
            "fixed_cost_usd_per_district": PKG_SPECS[p]["fixed_usd"],
            "ocv_cost_usd_per_reached_person": PKG_SPECS[p]["ocv_usd_per_reached"],
            "wash_cost_usd_per_resident": PKG_SPECS[p]["wash_usd_per_pop"],
            "ocv_ve_2026_season": PKG_SPECS[p]["ve_2026"],
            "wash_transmission_reduction": round(PKG_SPECS[p]["wash_red"], 4),
            "note": (
                "15% operational overlap discount on WASH transmission reduction when combined with OCV"
                if p == "OCV_1dose+WASH"
                else "standard reactive package"
            ),
        }
        for p in PACKAGES
    ]

    write_csv(
        os.path.join(data_dir, "districts.csv"),
        ["district", "population", "setting", "river_basin", "unimproved_water_pct"],
        district_rows,
    )
    write_csv(
        os.path.join(data_dir, "surveillance_2021_2025.csv"),
        ["district", "year", "population", "campaign_implemented", "reported_clinical_cases"],
        surv_rows,
    )
    write_csv(
        os.path.join(data_dir, "sentinel_reporting_audit.csv"),
        ["district", "n_audited_clinical_cases", "n_captured_in_surveillance", "audit_year"],
        audit_rows,
    )
    write_csv(
        os.path.join(data_dir, "admin_ocv_coverage.csv"),
        ["district", "campaign_2024_regimen", "admin_reported_coverage"],
        admin_rows,
    )
    write_csv(
        os.path.join(data_dir, "post_campaign_survey_2024.csv"),
        ["district", "campaign_2024_regimen", "n_surveyed", "n_card_or_recall_vaccinated"],
        survey_rows,
    )
    write_csv(
        os.path.join(data_dir, "unit_costs_and_efficacy.csv"),
        [
            "package",
            "doses_per_reached_person",
            "campaign_reach_fraction",
            "fixed_cost_usd_per_district",
            "ocv_cost_usd_per_reached_person",
            "wash_cost_usd_per_resident",
            "ocv_ve_2026_season",
            "wash_transmission_reduction",
            "note",
        ],
        cost_eff_rows,
    )

    # Solve true global optimum & enumerate near-optimal set (within 97.5% of optimum)
    opt_choice, opt_obj = solve_milp(units, true_benefit, true_cost, true_doses, BUDGET_USD, DOSE_STOCKPILE)
    assert opt_choice is not None

    near_sols = [opt_choice]
    for _ in range(35):
        alt_choice, alt_obj = solve_milp(
            units, true_benefit, true_cost, true_doses, BUDGET_USD, DOSE_STOCKPILE, excluded_solutions=near_sols
        )
        if alt_choice is None or alt_obj < 0.975 * opt_obj:
            break
        near_sols.append(alt_choice)

    near_sols.sort(
        key=lambda sol: (
            -round(sum(true_benefit[u][sol[u]] for u in units), 2),
            tuple(sol[u] for u in units),
        )
    )
    acceptable = {u: sorted({sol[u] for sol in near_sols}) for u in units}

    # Solve planted naive traps
    trap1_choice, _ = solve_milp(units, naive_rep_benefit, true_cost, true_doses, BUDGET_USD, DOSE_STOCKPILE)
    trap2_choice, _ = solve_milp(units, naive_admin_benefit, true_cost, true_doses, BUDGET_USD, DOSE_STOCKPILE)
    assert trap1_choice is not None and trap2_choice is not None

    trap1_true_obj = sum(true_benefit[u][trap1_choice[u]] for u in units)
    trap2_true_obj = sum(true_benefit[u][trap2_choice[u]] for u in units)

    truth = {
        "task_id": "cholera-reactive-alloc",
        "seed": seed,
        "inputs_sha256": digest_dir(data_dir),
        "allocation": {
            "kind": "categorical",
            "units": units,
            "packages": list(PACKAGES),
            "budget": BUDGET_USD,
            "benefit": true_benefit,
            "cost": true_cost,
            "feasible": feasible,
            "extra_resources": {
                "ocv_doses": {
                    "cap": DOSE_STOCKPILE,
                    "usage": true_doses,
                }
            },
            "optimum": {
                "choice": opt_choice,
                "objective": round(opt_obj, 2),
                "total_cost": round(sum(true_cost[u][opt_choice[u]] for u in units), 2),
                "total_doses": int(sum(true_doses[u][opt_choice[u]] for u in units)),
            },
            "acceptable": acceptable,
            "acceptable_solutions": near_sols,
            "naive_optima": {
                "naive_reported_incidence": {
                    "choice": trap1_choice,
                    "true_objective": round(trap1_true_obj, 2),
                    "ratio_to_opt": round(trap1_true_obj / opt_obj, 4),
                },
                "naive_admin_coverage": {
                    "choice": trap2_choice,
                    "true_objective": round(trap2_true_obj, 2),
                    "ratio_to_opt": round(trap2_true_obj / opt_obj, 4),
                },
            },
        },
        "headlines": {
            "total_cases_averted": {
                "basis": "own_plan",
                "value_of_optimum": round(opt_obj, 2),
                "naive_value": round(sum(naive_rep_benefit[u][trap1_choice[u]] for u in units), 2),
                "reportable": True,
            }
        },
        "true_district_params": {
            d[0]: {"r0": d[4], "reporting": d[5], "true_cov24": d[8], "admin_cov24": d[7]}
            for d in DISTRICT_BLUEPRINT
        },
    }

    write_json(os.path.join(tests_dir, "truth.json"), truth)
    return truth
