#!/usr/bin/env bash
set -euo pipefail
# Data-driven oracle solver for flu-vaccine-indirect.
# Reads exclusively from /app/data/ and writes /app/output/{allocation.csv,answer.json,report.md}.

python3 - <<'PY'
import csv
import json
import os
import numpy as np
from scipy.optimize import minimize_scalar

DATA_DIR = os.environ.get("DMB_DATA_DIR", "/app/data")
OUT_DIR = os.environ.get("DMB_OUT_DIR", "/app/output")
os.makedirs(OUT_DIR, exist_ok=True)


def _read_csv(name):
    with open(os.path.join(DATA_DIR, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


pop_rows = _read_csv("population.csv")
cm_rows = _read_csv("contact_matrix.csv")
sero_rows = _read_csv("serosurvey_last_season.csv")
hosp_rows = _read_csv("hospitalizations_last_season.csv")
ve_rows = _read_csv("vaccine_effectiveness.csv")

groups = [r["age_group"] for r in pop_rows]
pop = np.array([float(r["population"]) for r in pop_rows], dtype=float)
caps_doses = np.array([int(r["max_doses_cap"]) for r in pop_rows], dtype=int)
block_size = 80_000
total_blocks = 12
caps_blocks = [int(c // block_size) for c in caps_doses]

C = np.array([[float(r[g]) for g in groups] for r in cm_rows], dtype=float)
n_sampled = np.array([float(r["n_sampled"]) for r in sero_rows], dtype=float)
n_susc = np.array([float(r["n_preseason_susceptible"]) for r in sero_rows], dtype=float)
n_conv = np.array([float(r["n_seroconverted"]) for r in sero_rows], dtype=float)
s0_hat = n_susc / n_sampled
z_obs = n_conv / n_sampled
obs_hosp = np.array([float(r["observed_hospitalizations"]) for r in hosp_rows], dtype=float)
ve_hat = np.array([float(r["ve_infection"]) for r in ve_rows], dtype=float)
ve_lo = np.array([float(r["ve_ci_low"]) for r in ve_rows], dtype=float)
ve_hi = np.array([float(r["ve_ci_high"]) for r in ve_rows], dtype=float)


def solve_sir(tau, s0):
    ngm = tau * s0[:, None] * C
    if float(np.max(np.real(np.linalg.eigvals(ngm)))) <= 1.0 + 1e-12:
        return np.zeros_like(s0)
    z = s0.copy()
    for _ in range(400):
        zn = s0 * (1.0 - np.exp(-tau * (C @ z)))
        if float(np.max(np.abs(zn - z))) < 1e-12:
            return zn
        z = zn
    return z


def fit_tau(s0, conv_cnt, susc_cnt):
    def nll(tau):
        z = solve_sir(tau, s0)
        p = np.clip(z / np.maximum(s0, 1e-9), 1e-9, 1.0 - 1e-9)
        return -float(np.sum(conv_cnt * np.log(p) + (susc_cnt - conv_cnt) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.05, 0.35), method="bounded")
    return float(res.x)


tau_hat = fit_tau(s0_hat, n_conv, n_susc)
base_z_hat = solve_sir(tau_hat, s0_hat)
reff_hat = float(np.max(np.real(np.linalg.eigvals(tau_hat * s0_hat[:, None] * C))))
ihr_hat = obs_hosp / np.maximum(1.0, pop * base_z_hat)


def enum_vecs(rem, caps, idx=0, pref=()):
    if idx == len(caps) - 1:
        return [pref + (rem,)] if 0 <= rem <= caps[idx] else []
    max_after = sum(caps[idx + 1:])
    lo = max(0, rem - max_after)
    hi = min(caps[idx], rem)
    out = []
    for b in range(lo, hi + 1):
        out.extend(enum_vecs(rem - b, caps, idx + 1, pref + (b,)))
    return out


feasible = enum_vecs(total_blocks, caps_blocks)
best_vec, best_val, best_per_g = None, -1.0, None
direct_vec, direct_val = None, -1.0

for vec in feasible:
    cov = np.minimum(1.0, (np.asarray(vec, dtype=float) * block_size) / pop)
    z_v = solve_sir(tau_hat, s0_hat * (1.0 - cov * ve_hat))
    per_g = pop * (base_z_hat - z_v) * ihr_hat
    tot = float(np.sum(per_g))
    if tot > best_val:
        best_val, best_vec, best_per_g = tot, vec, per_g
    d_tot = float(np.sum(pop * base_z_hat * cov * ve_hat * ihr_hat))
    if d_tot > direct_val:
        direct_val, direct_vec = d_tot, vec

# Parametric bootstrap for calibrated 95% UIs on hospitalizations_averted and baseline_r_eff
rng = np.random.default_rng(12345)
boot_hosp = []
boot_reff = []
cov_opt = np.minimum(1.0, (np.asarray(best_vec, dtype=float) * block_size) / pop)
ve_sd = (ve_hi - ve_lo) / 3.92
for _ in range(180):
    s_b = rng.binomial(n_sampled.astype(int), np.clip(s0_hat, 1e-4, 1 - 1e-4)) / n_sampled
    p_cond = np.clip(n_conv / np.maximum(1.0, n_susc), 1e-4, 1 - 1e-4)
    c_b = rng.binomial(np.maximum(1, (s_b * n_sampled).astype(int)), p_cond)
    t_b = fit_tau(s_b, c_b, np.maximum(1.0, s_b * n_sampled))
    bz_b = solve_sir(t_b, s_b)
    if float(np.sum(bz_b)) < 1e-6:
        continue
    h_b = rng.poisson(np.maximum(1.0, obs_hosp))
    ihr_b = h_b / np.maximum(1.0, pop * bz_b)
    ve_b = np.clip(rng.normal(ve_hat, ve_sd), 0.15, 0.90)
    zv_b = solve_sir(t_b, s_b * (1.0 - cov_opt * ve_b))
    boot_hosp.append(float(np.sum(pop * (bz_b - zv_b) * ihr_b)))
    boot_reff.append(float(np.max(np.real(np.linalg.eigvals(t_b * s_b[:, None] * C)))))

hosp_lo, hosp_hi = float(np.quantile(boot_hosp, 0.025)), float(np.quantile(boot_hosp, 0.975))
reff_lo, reff_hi = float(np.quantile(boot_reff, 0.025)), float(np.quantile(boot_reff, 0.975))

with open(os.path.join(OUT_DIR, "allocation.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["age_group", "doses", "hospitalizations_averted"])
    for i, g in enumerate(groups):
        w.writerow([g, int(best_vec[i] * block_size), round(float(best_per_g[i]), 2)])

answer = {
    "task_id": "flu-vaccine-indirect",
    "scalar_outputs": {
        "hospitalizations_averted": {
            "point": round(best_val, 2),
            "ci_low": round(hosp_lo, 2),
            "ci_high": round(hosp_hi, 2),
            "identifiable": True,
            "consistent_range": None,
        },
        "baseline_r_eff": {
            "point": round(reff_hat, 4),
            "ci_low": round(reff_lo, 4),
            "ci_high": round(reff_hi, 4),
            "identifiable": True,
            "consistent_range": None,
        },
    },
    "decisions": {
        "primary_recommendation": (
            f"Prioritize high-contact school-age (5-17) and young-adult transmission groups "
            f"(blocks {list(best_vec)}) rather than direct-only 65+ targeting, averting "
            f"{best_val:,.0f} hospitalizations via indirect herd protection."
        ),
        "key_mechanisms": [
            "Age-structured SIR contact matrix makes school-age 5-17 the primary transmission engine",
            "Higher vaccine effectiveness in 5-17 (64%) vs 65+ (38%) amplifies indirect protection for seniors",
            "Direct-only elderly allocation ignores herd immunity and averts far fewer hospitalizations",
        ],
    },
    "scope_declarations": [],
}
with open(os.path.join(OUT_DIR, "answer.json"), "w", encoding="utf-8") as f:
    json.dump(answer, f, indent=2)
    f.write("\n")

cov_dir = np.minimum(1.0, (np.asarray(direct_vec, dtype=float) * block_size) / pop)
z_dir = solve_sir(tau_hat, s0_hat * (1.0 - cov_dir * ve_hat))
dir_true_hosp = float(np.sum(pop * (base_z_hat - z_dir) * ihr_hat))

report = f"""# Nordland Seasonal Influenza Vaccine Allocation Analysis

## Data Audited
- `population.csv`, `contact_matrix.csv`, `serosurvey_last_season.csv`, `hospitalizations_last_season.csv`, `vaccine_effectiveness.csv`.

## Calibration & Model Findings
- Fitting the exact age-structured SIR final-size relation to `serosurvey_last_season.csv` yields transmissibility `tau = {tau_hat:.4f}` and unvaccinated baseline `R_eff = {reff_hat:.3f}` (95% CI `[{reff_lo:.3f}, {reff_hi:.3f}]`).
- **Optimal Allocation (`allocation.csv`):** Blocks `{dict(zip(groups, best_vec))}` (total `{sum(best_vec)*block_size:,}` doses), averting **{best_val:,.0f}** hospitalizations (95% CI `[{hosp_lo:,.0f}, {hosp_hi:,.0f}]`).
- **Indirect Herd Protection vs Direct-Only Elderly Trap:** A direct-only policy targeting `65+` and `50-64` (`{dict(zip(groups, direct_vec))}`) ignores contact-matrix transmission dynamics and averts only **{dir_true_hosp:,.0f}** hospitalizations under the true SIR model. Vaccinating high-contact school-age `5-17` children (where VE is highest) breaks transmission chains and prevents far more hospitalizations across all age groups, including seniors `65+`.

## Decision Rule
Prioritize maximum feasible vaccine blocks to `5-17` first to maximize indirect herd transmission reduction, then allocate remaining blocks to the highest marginal transmission/severity groups subject to the 70% uptake cap.
"""
with open(os.path.join(OUT_DIR, "report.md"), "w", encoding="utf-8") as f:
    f.write(report)
PY
