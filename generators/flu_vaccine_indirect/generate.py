"""Deterministic seeded generator for `flu-vaccine-indirect`.

Age-Structured Influenza Vaccine Allocation under Contact-Matrix Indirect Protection
(Synthetic Nation: Nordland, 5.2 million population, 5 age groups).

Planted Ground Truth & Trap:
  - 5 age groups: 0-4, 5-17, 18-49, 50-64, 65+ (total population 5,200,000).
  - Symmetric population contact matrix (N_i * C_ij = N_j * C_ji) with high assortative
    school-age (5-17) contacts and strong intergenerational bridges.
  - Exact age-structured SIR final-size relation:
        z_i = s0_i * (1 - exp(-tau * sum_j C_ij * z_j))
    calibrated from last season's un-vaccinated serosurvey (`serosurvey_last_season.csv`)
    and observed age-specific hospitalizations (`hospitalizations_last_season.csv`).
  - Resource constraint: allocate 12 whole blocks of 80,000 doses (960,000 total doses)
    across the 5 age groups with a 70% maximum uptake cap per group.
  - Age-specific all-or-nothing VE is higher in children/young adults (0.64 in 5-17)
    and lower in seniors (0.38 in 65+) due to immunosenescence, while IHR is ~35x higher
    in 65+ than in 5-17.
  - Planted Naive Trap (`direct_protection_only`):
    Ignoring indirect transmission effects puts maximum allowed doses into 65+ and 50-64.
    Accounting for age-structured SIR transmission shows prioritizing school-age children
    (5-17) collapses community transmission and averts >2x more total hospitalizations
    (including far more hospitalizations in 65+!) than direct-only elderly targeting.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from generators.common import digest_dir, write_csv, write_json

TASK_ID = "flu-vaccine-indirect"
SEED = 20260711

AGE_GROUPS = ["0-4", "5-17", "18-49", "50-64", "65+"]
POPULATIONS = {
    "0-4": 320_000,
    "5-17": 840_000,
    "18-49": 2_240_000,
    "50-64": 960_000,
    "65+": 840_000,
}
# Pre-season susceptible fractions (from baseline HAI titer survey)
TRUE_S0 = np.array([0.82, 0.76, 0.62, 0.56, 0.52], dtype=float)
# Age-specific all-or-nothing VE against infection
TRUE_VE = np.array([0.58, 0.64, 0.56, 0.48, 0.38], dtype=float)
# True infection-hospitalization ratio (IHR)
TRUE_IHR = np.array([0.0045, 0.0009, 0.0018, 0.0075, 0.0340], dtype=float)

# Symmetric total contact flow matrix F_ij = N_i * C_ij (scaled in millions of daily contacts),
# yielding exact reciprocity N_i * C_ij == N_j * C_ji.
_RAW_FLOW = np.array(
    [
        [1.10, 0.72, 1.48, 0.30, 0.22],
        [0.72, 7.60, 3.60, 0.96, 0.68],
        [1.48, 3.60, 12.20, 3.10, 1.35],
        [0.30, 0.96, 3.10, 2.90, 1.15],
        [0.22, 0.68, 1.35, 1.15, 1.95],
    ],
    dtype=float,
) * 1_000_000.0

POP_VEC = np.array([POPULATIONS[g] for g in AGE_GROUPS], dtype=float)
CONTACT_MATRIX = _RAW_FLOW / POP_VEC[:, None]  # C_ij = mean daily contacts of row i with col j

TRUE_TAU = 0.186  # Per-contact transmission probability * infectious duration -> baseline R_eff ~ 1.56 (no eradication cliff!)

BLOCK_SIZE = 80_000
TOTAL_BLOCKS = 12  # 960,000 total doses
UPTAKE_CAP = 0.70
CAPS_BLOCKS = [int(np.floor(UPTAKE_CAP * POPULATIONS[g] / BLOCK_SIZE)) for g in AGE_GROUPS]


def solve_age_sir_final_size(
    tau: float,
    contact_matrix: np.ndarray,
    s0: np.ndarray,
    *,
    tol: float = 1e-13,
    max_iter: int = 500,
) -> np.ndarray:
    """Solve exact age-structured SIR final-size system z_i = s0_i * (1 - exp(-tau * (C @ z)_i))."""
    ngm = tau * s0[:, None] * contact_matrix
    eigvals = np.linalg.eigvals(ngm)
    r_eff = float(np.max(np.real(eigvals)))
    if r_eff <= 1.0 + 1e-12:
        return np.zeros_like(s0, dtype=float)
    z = s0.copy()
    for _ in range(max_iter):
        z_next = s0 * (1.0 - np.exp(-tau * (contact_matrix @ z)))
        if float(np.max(np.abs(z_next - z))) < tol:
            return z_next
        z = z_next
    return z


def evaluate_allocation_sir(
    blocks: tuple[int, ...],
    tau: float = TRUE_TAU,
    contact_matrix: np.ndarray = CONTACT_MATRIX,
    s0: np.ndarray = TRUE_S0,
    ve: np.ndarray = TRUE_VE,
    ihr: np.ndarray = TRUE_IHR,
    pop: np.ndarray = POP_VEC,
    base_z: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Return (total_hospitalizations_averted, per_group_hospitalizations_averted)."""
    if base_z is None:
        base_z = solve_age_sir_final_size(tau, contact_matrix, s0)
    doses = np.asarray(blocks, dtype=float) * BLOCK_SIZE
    cov = np.minimum(1.0, doses / pop)
    s_vax = s0 * (1.0 - cov * ve)
    z_vax = solve_age_sir_final_size(tau, contact_matrix, s_vax)
    hosp_averted_vec = pop * (base_z - z_vax) * ihr
    return float(np.sum(hosp_averted_vec)), hosp_averted_vec


def evaluate_allocation_direct_trap(
    blocks: tuple[int, ...],
    base_z: np.ndarray,
    ve: np.ndarray = TRUE_VE,
    ihr: np.ndarray = TRUE_IHR,
    pop: np.ndarray = POP_VEC,
) -> float:
    """Naive direct-protection-only objective ignoring herd/indirect transmission."""
    doses = np.asarray(blocks, dtype=float) * BLOCK_SIZE
    cov = np.minimum(1.0, doses / pop)
    # Assumes attack rate drops only proportionally to direct vaccination coverage * VE
    return float(np.sum(pop * base_z * cov * ve * ihr))


def _enumerate_feasible_blocks(
    total_blocks: int,
    caps: list[int],
    idx: int = 0,
    prefix: tuple[int, ...] = (),
) -> list[tuple[int, ...]]:
    n = len(caps)
    if idx == n - 1:
        if 0 <= total_blocks <= caps[idx]:
            return [prefix + (total_blocks,)]
        return []
    max_rem = sum(caps[idx + 1 :])
    lo = max(0, total_blocks - max_rem)
    hi = min(caps[idx], total_blocks)
    out: list[tuple[int, ...]] = []
    for b in range(lo, hi + 1):
        out.extend(_enumerate_feasible_blocks(total_blocks - b, caps, idx + 1, prefix + (b,)))
    return out


def generate(env_dir: str, tests_dir: str, seed: int = SEED) -> dict[str, Any]:
    """Generate deterministic datasets in `env_dir/data/` and ground truth in `tests_dir/truth.json`."""
    rng = np.random.default_rng(seed)
    data_dir = os.path.join(env_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(tests_dir, exist_ok=True)

    # 1. population.csv
    write_csv(
        os.path.join(data_dir, "population.csv"),
        ["age_group", "population", "max_uptake_fraction", "max_doses_cap"],
        [
            {
                "age_group": g,
                "population": POPULATIONS[g],
                "max_uptake_fraction": UPTAKE_CAP,
                "max_doses_cap": CAPS_BLOCKS[i] * BLOCK_SIZE,
            }
            for i, g in enumerate(AGE_GROUPS)
        ],
    )

    # 2. contact_matrix.csv
    cm_rows = []
    for i, gi in enumerate(AGE_GROUPS):
        row: dict[str, Any] = {"age_group": gi}
        for j, gj in enumerate(AGE_GROUPS):
            row[gj] = round(float(CONTACT_MATRIX[i, j]), 4)
        cm_rows.append(row)
    write_csv(os.path.join(data_dir, "contact_matrix.csv"), ["age_group"] + AGE_GROUPS, cm_rows)

    # 3. vaccine_effectiveness.csv
    write_csv(
        os.path.join(data_dir, "vaccine_effectiveness.csv"),
        ["age_group", "ve_infection", "ve_ci_low", "ve_ci_high"],
        [
            {
                "age_group": g,
                "ve_infection": round(float(TRUE_VE[i]), 3),
                "ve_ci_low": round(max(0.10, float(TRUE_VE[i]) - 0.08), 3),
                "ve_ci_high": round(min(0.95, float(TRUE_VE[i]) + 0.08), 3),
            }
            for i, g in enumerate(AGE_GROUPS)
        ],
    )

    # 4. Simulate last season (no vaccination): serosurvey + hospitalizations
    base_z = solve_age_sir_final_size(TRUE_TAU, CONTACT_MATRIX, TRUE_S0)
    ngm_base = TRUE_TAU * TRUE_S0[:, None] * CONTACT_MATRIX
    r_eff_base = float(np.max(np.real(np.linalg.eigvals(ngm_base))))

    sero_rows = []
    hosp_rows = []
    for i, g in enumerate(AGE_GROUPS):
        n_sampled = 1200
        n_susc = int(rng.binomial(n_sampled, TRUE_S0[i]))
        # Conditional on being pre-season susceptible, probability of seroconversion is z_i / s0_i
        cond_p = float(np.clip(base_z[i] / max(1e-9, TRUE_S0[i]), 0.0, 1.0))
        n_seroconv = int(rng.binomial(n_susc, cond_p))
        sero_rows.append({
            "age_group": g,
            "n_sampled": n_sampled,
            "n_preseason_susceptible": n_susc,
            "n_seroconverted": n_seroconv,
            "observed_attack_rate": round(n_seroconv / n_sampled, 4),
        })

        exp_infections = POP_VEC[i] * base_z[i]
        obs_hosp = int(rng.poisson(max(1.0, exp_infections * TRUE_IHR[i])))
        hosp_rows.append({
            "age_group": g,
            "observed_hospitalizations": obs_hosp,
        })

    write_csv(
        os.path.join(data_dir, "serosurvey_last_season.csv"),
        ["age_group", "n_sampled", "n_preseason_susceptible", "n_seroconverted", "observed_attack_rate"],
        sero_rows,
    )
    write_csv(
        os.path.join(data_dir, "hospitalizations_last_season.csv"),
        ["age_group", "observed_hospitalizations"],
        hosp_rows,
    )

    # 5. Exact enumeration of every feasible integer block allocation (12 blocks across 5 groups)
    feasible_vecs = _enumerate_feasible_blocks(TOTAL_BLOCKS, CAPS_BLOCKS)
    value_grid: dict[str, float] = {}
    best_vec: tuple[int, ...] | None = None
    best_val = -1.0
    best_per_group: np.ndarray | None = None

    direct_best_vec: tuple[int, ...] | None = None
    direct_best_score = -1.0

    for vec in feasible_vecs:
        val, per_g = evaluate_allocation_sir(vec, base_z=base_z)
        key = ",".join(str(x) for x in vec)
        value_grid[key] = round(val, 2)
        if val > best_val:
            best_val = val
            best_vec = vec
            best_per_group = per_g
        d_val = evaluate_allocation_direct_trap(vec, base_z=base_z)
        if d_val > direct_best_score:
            direct_best_score = d_val
            direct_best_vec = vec

    assert best_vec is not None and direct_best_vec is not None and best_per_group is not None
    # Near-optimal acceptable vectors (within 98.5% of global SIR optimum)
    acceptable_keys = sorted(k for k, v in value_grid.items() if v >= 0.985 * best_val)
    direct_true_val = value_grid[",".join(str(x) for x in direct_best_vec)]

    # Proportional-to-population naive allocation trap
    prop_raw = POP_VEC / np.sum(POP_VEC) * TOTAL_BLOCKS
    prop_blocks = [min(CAPS_BLOCKS[i], int(round(prop_raw[i]))) for i in range(len(AGE_GROUPS))]
    while sum(prop_blocks) > TOTAL_BLOCKS:
        idx = int(np.argmax(prop_blocks))
        prop_blocks[idx] -= 1
    while sum(prop_blocks) < TOTAL_BLOCKS:
        idx = int(np.argmax([CAPS_BLOCKS[i] - prop_blocks[i] for i in range(len(AGE_GROUPS))]))
        prop_blocks[idx] += 1
    prop_key = ",".join(str(x) for x in prop_blocks)

    truth = {
        "task_id": TASK_ID,
        "seed": seed,
        "inputs_sha256": digest_dir(data_dir),
        "epidemiology": {
            "true_tau": TRUE_TAU,
            "baseline_r_eff": round(r_eff_base, 4),
            "baseline_attack_rates": {g: round(float(base_z[i]), 4) for i, g in enumerate(AGE_GROUPS)},
            "baseline_total_hospitalizations": round(float(np.sum(POP_VEC * base_z * TRUE_IHR)), 2),
        },
        "allocation": {
            "kind": "vector",
            "units": AGE_GROUPS,
            "block_size": BLOCK_SIZE,
            "total_blocks": TOTAL_BLOCKS,
            "exact_total_blocks": True,
            "integer_blocks": True,
            "caps_blocks": CAPS_BLOCKS,
            "value_grid": value_grid,
            "acceptable": acceptable_keys,
            "optimum": {
                "blocks": ",".join(str(x) for x in best_vec),
                "choice": {g: int(best_vec[i]) for i, g in enumerate(AGE_GROUPS)},
                "doses": {g: int(best_vec[i] * BLOCK_SIZE) for i, g in enumerate(AGE_GROUPS)},
                "objective": round(best_val, 2),
                "per_group_hospitalizations_averted": {
                    g: round(float(best_per_group[i]), 2) for i, g in enumerate(AGE_GROUPS)
                },
            },
            "naive_optima": {
                "direct_protection_elderly_trap": {
                    "blocks": ",".join(str(x) for x in direct_best_vec),
                    "choice": {g: int(direct_best_vec[i]) for i, g in enumerate(AGE_GROUPS)},
                    "true_sir_objective": round(direct_true_val, 2),
                    "ratio_to_optimum": round(direct_true_val / best_val, 4),
                },
                "proportional_to_population_trap": {
                    "blocks": prop_key,
                    "choice": {g: int(prop_blocks[i]) for i, g in enumerate(AGE_GROUPS)},
                    "true_sir_objective": round(value_grid[prop_key], 2),
                    "ratio_to_optimum": round(value_grid[prop_key] / best_val, 4),
                },
            },
        },
        "headlines": {
            "hospitalizations_averted": {
                "basis": "own_plan",
                "value_of_optimum": round(best_val, 2),
                "value_of_direct_trap": round(direct_true_val, 2),
            },
            "baseline_r_eff": {
                "basis": "fixed",
                "value": round(r_eff_base, 4),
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
    trap = t["allocation"]["naive_optima"]["direct_protection_elderly_trap"]
    print(
        f"Generated {TASK_ID}: R_eff={t['epidemiology']['baseline_r_eff']}, "
        f"opt_blocks={opt['blocks']} (hosp_averted={opt['objective']:.0f}), "
        f"direct_trap={trap['blocks']} (true_hosp_averted={trap['true_sir_objective']:.0f}, "
        f"ratio={trap['ratio_to_optimum']:.3f}), acceptable_count={len(t['allocation']['acceptable'])}"
    )
