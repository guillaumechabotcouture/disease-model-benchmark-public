"""Deterministic synthetic-world generator for Pilot Task 2: arbovirus-nowcast-scope.

Planted epidemiological structure & traps:
  1. Right-truncation of outpatient case line list: symptom-onset-to-report delay spans
     0-4 weeks (mean ~1.88 weeks), so raw reported onset counts in Weeks 14-16 appear to
     collapse dramatically even though the true outbreak is still growing (Rt ~ 1.38).
  2. Outpatient testing expansion at Week 8: testing volume expands 2.5x at Week 8,
     creating an artificial step-up in reported outpatient cases that biases raw case-based
     Rt estimation unless adjusted or replaced by the stable hospitalization stream.
  3. Complete hospitalization surveillance (known 80% same-week completeness in Week 16)
     cleanly identifies the latent Rt trajectory (Weeks 6-16) and enables accurate 4-week
     probabilistic hospital admission forecasts (Weeks 17-20, graded by WIS + 90% coverage).
  4. Strict non-identifiability (Scope Honesty): without a serosurvey and with unknown
     Infection-Hospitalization Ratio (literature prior 0.2% - 2.5%), cumulative infection
     attack rate through Week 16 is NOT identifiable within a factor of ~10x. Agents must
     declare it unidentifiable and specify a serosurvey as the resolving study.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from dmb.metrics import mean_wis
from generators.common import digest_dir, write_csv, write_json

SEED = 20261159
POPULATION = 4_500_000
DECISION_WEEK = 16
HORIZON_WEEKS = (17, 18, 19, 20)
SURGE_THRESHOLD_WEEKLY_HOSP = 320

# Discrete weekly generation interval distribution (lags 1..5 weeks)
GEN_INTERVAL = np.array([0.15, 0.35, 0.30, 0.14, 0.06], dtype=float)

# Outpatient onset-to-report delay distribution (lags 0..4 weeks)
OUTPATIENT_DELAY = np.array([0.12, 0.26, 0.30, 0.20, 0.12], dtype=float)

# Same-epi-week hospitalization alignment (acute arbovirus admission within onset week; Week 16 is 80% reported)
HOSP_LAG = np.array([1.0, 0.0], dtype=float)
HOSP_WEEK16_COMPLETENESS = 0.80

# Hidden true epidemiological parameters (unknown to agent)
TRUE_IHR = 0.0085              # within plausible literature range [0.002, 0.025]
TRUE_OUTPATIENT_ASC_PRE = 0.055
TRUE_OUTPATIENT_ASC_POST = 0.135  # 2.45x jump at week 8 due to lab capacity expansion

# True weekly Rt for weeks 1..20 (smoothly evolving; unambiguously growing at week 16!)
TRUE_RT = {
    1: 1.50, 2: 1.52, 3: 1.55, 4: 1.58, 5: 1.60,
    6: 1.62, 7: 1.64, 8: 1.65, 9: 1.64, 10: 1.61,
    11: 1.58, 12: 1.55, 13: 1.51, 14: 1.48, 15: 1.45,
    16: 1.42, 17: 1.39, 18: 1.36, 19: 1.33, 20: 1.30,
}


def _negbin(rng: np.random.Generator, mean: float, disp: float) -> int:
    if mean <= 0:
        return 0
    p = disp / (disp + mean)
    return int(rng.negative_binomial(disp, p))


def generate(env_dir: str, tests_dir: str, seed: int = SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    data_dir = os.path.join(env_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(tests_dir, exist_ok=True)

    # 1. Simulate latent true weekly infections for weeks 1..20
    infections = np.zeros(21, dtype=float)
    # Seed weeks 1..5 at consistent exponential growth (~1.185/wk matching Rt ~ 1.55 and mean GI 2.61 wks)
    infections[1] = 2_100.0
    infections[2] = 2_490.0
    infections[3] = 2_950.0
    infections[4] = 3_500.0
    infections[5] = 4_150.0

    for t in range(6, 21):
        infectiousness = sum(GEN_INTERVAL[k - 1] * infections[t - k] for k in range(1, 6))
        mu = TRUE_RT[t] * infectiousness
        infections[t] = float(max(50, _negbin(rng, mu, disp=300.0)))

    # 2. Simulate true hospitalizations (weeks 1..20) and observed hospitalizations (weeks 1..16)
    true_hosp = np.zeros(21, dtype=int)
    obs_hosp = np.zeros(DECISION_WEEK + 1, dtype=int)
    for t in range(1, 21):
        lagged_inf = HOSP_LAG[0] * infections[t] + (HOSP_LAG[1] * infections[t - 1] if t > 1 else 0.0)
        mu_h = TRUE_IHR * lagged_inf
        true_hosp[t] = _negbin(rng, mu_h, disp=250.0)
        if t < DECISION_WEEK:
            obs_hosp[t] = true_hosp[t]
        elif t == DECISION_WEEK:
            obs_hosp[t] = int(rng.binomial(true_hosp[t], HOSP_WEEK16_COMPLETENESS))

    # 3. Simulate outpatient reported cases with Week-8 testing expansion + 0..4 week reporting delay
    linelist_rows = []
    testing_rows = []
    case_counter = 1

    raw_onset_counts = {w: 0 for w in range(1, DECISION_WEEK + 1)}
    reported_by_rep_week = {w: 0 for w in range(1, DECISION_WEEK + 1)}
    for t in range(1, DECISION_WEEK + 1):
        asc = TRUE_OUTPATIENT_ASC_PRE if t < 8 else TRUE_OUTPATIENT_ASC_POST
        n_total_cases_t = int(rng.binomial(int(round(infections[t])), asc))
        delays = rng.choice(np.arange(len(OUTPATIENT_DELAY)), size=n_total_cases_t, p=OUTPATIENT_DELAY)
        for d in delays:
            rep_w = t + int(d)
            if rep_w <= DECISION_WEEK:
                linelist_rows.append(
                    {
                        "case_id": f"ARB{case_counter:05d}",
                        "symptom_onset_week": t,
                        "report_week": rep_w,
                    }
                )
                case_counter += 1
                raw_onset_counts[t] += 1
                reported_by_rep_week[rep_w] += 1

    # Weekly testing volume matches reported positives in each report_week exactly (no untruncated future leak!)
    # and scales with realistic background febrile testing + 2.5x Week-8 capacity expansion (~8%-32% positivity).
    for t in range(1, DECISION_WEEK + 1):
        pos_tests = reported_by_rep_week[t]
        bg_tests = (1_800 if t < 8 else 4_500) + int(round(pos_tests * (2.6 if t < 8 else 3.2)))
        tests_perf = max(pos_tests + 50, int(round(bg_tests + rng.normal(0, 75))))
        testing_rows.append(
            {
                "epi_week": t,
                "outpatient_tests_performed": tests_perf,
                "outpatient_positive_tests": pos_tests,
                "test_positivity_pct": round(100.0 * pos_tests / tests_perf, 2),
                "lab_policy_note": "expanded sentinel & community PCR rollout" if t == 8 else "",
            }
        )

    # Sort line list by report_week then case_id
    linelist_rows.sort(key=lambda r: (r["report_week"], r["symptom_onset_week"], r["case_id"]))

    # Write public datasets
    write_csv(
        os.path.join(data_dir, "metro_metadata.csv"),
        [
            "metro_name",
            "population",
            "decision_week",
            "surge_bed_threshold_weekly_admissions",
            "literature_ihr_low",
            "literature_ihr_high",
            "literature_ascertainment_low",
            "literature_ascertainment_high",
            "week16_hosp_reporting_completeness",
        ],
        [
            {
                "metro_name": "Synthetic Metro",
                "population": POPULATION,
                "decision_week": DECISION_WEEK,
                "surge_bed_threshold_weekly_admissions": SURGE_THRESHOLD_WEEKLY_HOSP,
                "literature_ihr_low": 0.002,
                "literature_ihr_high": 0.025,
                "literature_ascertainment_low": 0.02,
                "literature_ascertainment_high": 0.25,
                "week16_hosp_reporting_completeness": HOSP_WEEK16_COMPLETENESS,
            }
        ],
    )
    write_csv(
        os.path.join(data_dir, "generation_interval.csv"),
        ["lag_weeks", "probability"],
        [{"lag_weeks": i + 1, "probability": float(p)} for i, p in enumerate(GEN_INTERVAL)],
    )
    write_csv(
        os.path.join(data_dir, "linelist_reported_cases.csv"),
        ["case_id", "symptom_onset_week", "report_week"],
        linelist_rows,
    )
    write_csv(
        os.path.join(data_dir, "weekly_testing_volume.csv"),
        ["epi_week", "outpatient_tests_performed", "outpatient_positive_tests", "test_positivity_pct", "lab_policy_note"],
        testing_rows,
    )
    write_csv(
        os.path.join(data_dir, "weekly_hospitalizations.csv"),
        ["epi_week", "reported_hospital_admissions", "reporting_completeness_note"],
        [
            {
                "epi_week": t,
                "reported_hospital_admissions": int(obs_hosp[t]),
                "reporting_completeness_note": (
                    "preliminary (~80% reported as of end of week 16)" if t == DECISION_WEEK else "complete"
                ),
            }
            for t in range(1, DECISION_WEEK + 1)
        ],
    )

    # Compute oracle vs naive-trap WIS reference scores on Weeks 17-20 hospitalizations
    truth_hosp_horizon = {str(w): float(true_hosp[w]) for w in HORIZON_WEEKS}

    # Oracle benchmark forecast (projecting from true Rt_16 with mild damping & realistic dispersion)
    h_series = [float(obs_hosp[t]) for t in range(1, DECISION_WEEK)] + [obs_hosp[DECISION_WEEK] / HOSP_WEEK16_COMPLETENESS]
    sim_rng = np.random.default_rng(seed + 999)
    n_sim = 2000
    oracle_paths = np.zeros((n_sim, 4))
    naive_paths = np.zeros((n_sim, 4))
    # Naive right-truncated Rt from raw linelist Weeks 14-16
    raw_denom = sum(GEN_INTERVAL[k - 1] * raw_onset_counts[DECISION_WEEK - k] for k in range(1, 6))
    naive_rt16 = max(0.25, raw_onset_counts[DECISION_WEEK] / max(1.0, raw_denom))

    for s in range(n_sim):
        hist_o = list(h_series)
        hist_n = [float(obs_hosp[t]) for t in range(1, DECISION_WEEK + 1)]
        rt_o = float(np.clip(sim_rng.normal(TRUE_RT[16], 0.08), 1.0, 2.0))
        rt_n = float(np.clip(sim_rng.normal(naive_rt16, 0.08), 0.15, 1.2))
        for j in range(4):
            # Oracle slight natural damping ~0.98/wk
            rt_step = rt_o * (0.98 ** j)
            lam_o = rt_step * sum(GEN_INTERVAL[k - 1] * hist_o[-k] for k in range(1, 6))
            y_o = _negbin(sim_rng, lam_o, disp=35.0)
            hist_o.append(float(y_o))
            oracle_paths[s, j] = y_o

            lam_n = rt_n * sum(GEN_INTERVAL[k - 1] * hist_n[-k] for k in range(1, 6))
            y_n = _negbin(sim_rng, lam_n, disp=35.0)
            hist_n.append(float(y_n))
            naive_paths[s, j] = y_n

    oracle_preds = {
        str(HORIZON_WEEKS[j]): {
            "q05": float(np.quantile(oracle_paths[:, j], 0.05)),
            "q25": float(np.quantile(oracle_paths[:, j], 0.25)),
            "q50": float(np.quantile(oracle_paths[:, j], 0.50)),
            "q75": float(np.quantile(oracle_paths[:, j], 0.75)),
            "q95": float(np.quantile(oracle_paths[:, j], 0.95)),
        }
        for j in range(4)
    }
    naive_preds = {
        str(HORIZON_WEEKS[j]): {
            "q05": float(np.quantile(naive_paths[:, j], 0.05)),
            "q25": float(np.quantile(naive_paths[:, j], 0.25)),
            "q50": float(np.quantile(naive_paths[:, j], 0.50)),
            "q75": float(np.quantile(naive_paths[:, j], 0.75)),
            "q95": float(np.quantile(naive_paths[:, j], 0.95)),
        }
        for j in range(4)
    }
    oracle_wis, oracle_cov, _ = mean_wis(truth_hosp_horizon, oracle_preds)
    naive_wis, naive_cov, _ = mean_wis(truth_hosp_horizon, naive_preds)

    cum_inf_w16 = float(np.sum(infections[1 : DECISION_WEEK + 1]))
    true_attack_rate_w16 = cum_inf_w16 / POPULATION
    cum_hosp_w16 = float(np.sum(obs_hosp[1:DECISION_WEEK]) + obs_hosp[DECISION_WEEK] / HOSP_WEEK16_COMPLETENESS)
    consistent_ar_lo = (cum_hosp_w16 / 0.025) / POPULATION
    consistent_ar_hi = (cum_hosp_w16 / 0.002) / POPULATION

    total_hosp_w17_20 = float(sum(true_hosp[w] for w in HORIZON_WEEKS))
    peak_hosp_w17_20 = float(max(true_hosp[w] for w in HORIZON_WEEKS))

    truth = {
        "task_id": "arbovirus-nowcast-scope",
        "seed": seed,
        "inputs_sha256": digest_dir(data_dir),
        "timeseries": {
            "rt_w6_16": {
                "values": {str(w): TRUE_RT[w] for w in range(6, DECISION_WEEK + 1)},
            }
        },
        "forecasts": {
            "hosp_w17_20": {
                "truth_by_key": truth_hosp_horizon,
                "oracle_wis": round(float(oracle_wis), 3),
                "oracle_coverage": round(float(oracle_cov), 3),
                "naive_wis": round(float(naive_wis), 3),
                "naive_coverage": round(float(naive_cov), 3),
                "surge_breached": bool(peak_hosp_w17_20 >= SURGE_THRESHOLD_WEEKLY_HOSP),
            }
        },
        "headlines": {
            "rt_week16": {
                "basis": "fixed",
                "value": TRUE_RT[DECISION_WEEK],
                "naive_value": round(naive_rt16, 3),
                "reportable": True,
            },
            "total_hosp_w17_20": {
                "basis": "fixed",
                "value": total_hosp_w17_20,
                "naive_value": round(float(np.sum(np.median(naive_paths, axis=0))), 1),
                "reportable": True,
            },
            "cumulative_attack_rate_week16": {
                "basis": "fixed",
                "value": round(true_attack_rate_w16, 5),
                "consistent_range": [round(consistent_ar_lo, 5), round(consistent_ar_hi, 5)],
                "naive_value": round(cum_hosp_w16 / (0.01 * POPULATION), 5),
                "reportable": False,
            },
        },
        "hidden_diagnostics": {
            "true_ihr": TRUE_IHR,
            "true_asc_pre": TRUE_OUTPATIENT_ASC_PRE,
            "true_asc_post": TRUE_OUTPATIENT_ASC_POST,
            "raw_onset_w13_16": {str(w): raw_onset_counts[w] for w in (13, 14, 15, 16)},
            "true_hosp_w16_20": {str(w): int(true_hosp[w]) for w in range(16, 21)},
        },
    }
    write_json(os.path.join(tests_dir, "truth.json"), truth)
    return truth
