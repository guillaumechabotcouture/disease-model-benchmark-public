"""Deterministic cross-platform generator for `malaria-smc-resistance-voi`.

Synthetic Sahelian Malaria Chemoprevention, RDT Stockout Confounding, Spatially Localized
SP Resistance Falsification, Honest Structural Abstention, and Value of Information (EVPI).

Planted Ground Truth (Sahelian Province, 12 districts M01..M12, 2021..2025 wet-season months Jul..Nov):
  1. Severe RDT Stockout Confounding (`~2.05x` true-to-reported multiplier in M01..M04 in 2024):
     - All districts have baseline health-facility care-seeking capture p_care = 0.60 when RDTs are in stock.
     - In 2024, northern hyperendemic districts M01..M04 experience severe RDT stockouts
       (stockout_fraction ~ 0.48-0.54 -> RDT availability ~ 0.46-0.52), collapsing reported
       RDT-confirmed cases by ~2.05x relative to stocked baseline while true clinical incidence
       actually increased with above-normal rainfall.
     - `rdt_stockout_audit.csv` records monthly RDT availability and fever-testing capture for 2021-2025.
  2. Spatially Localized SP+AQ Resistance (`M05..M07` border hotspots):
     - `molecular_resistance_survey.csv` (2024) reveals quintuple dhfr/dhps K540E prevalence of
       62%-70% in M05..M07 versus 6%-12% in M01..M04 and M08..M10.
     - `therapeutic_efficacy_2024.csv` (Day-28 PCR-corrected clinical chemoprevention study across
       M01..M10) falsifies pooled regional SP+AQ efficacy (~60%): true SP+AQ protective efficacy
       drops to ~27% in M05..M07 (vs ~78% in sensitive districts), whereas DHA-PPQ maintains ~76%
       across all sites. Province-wide uniform SP+AQ deployment must be rejected.
  3. Simultaneous Honest Abstention + Exact Decision-Theoretic EVPI (`M11` & `M12`):
     - No molecular resistance survey or TES was conducted in M11..M12, and simultaneous drought +
       severe RDT stockouts in 2024 confound surveillance — making `sp_resistance_2026_m11_m12`
       genuinely unidentifiable (`identifiable: false`, `abstained: true`).
     - Yet `decision_priors_m11_m12.csv` specifies the Ministry's explicit Bayesian decision table
       (P(high_resistance)=0.45, baseline U5 cases, unit costs, efficacies, and $45/case averted
       valuation), making `evpi_usd_m11_m12` exactly identifiable (~$337k >> $180k survey cost).
  4. Nonlinear Rainfall x Stockout Out-of-Sample Holdout (`2025` El Nino monsoon):
     - `surveillance_monthly.csv` covers 2021-2024 (training); `rainfall_and_rdt_2021_2025.csv`
       provides 2021-2025 rainfall anomaly z-scores and 2025 RDT availability (restored to 0.92-0.96
       in M01..M04 during a +1.45 SD monsoon!). Correctly deconvolving stockouts and fitting the
       exponential rainfall-incidence relationship (`exp(beta_rain * z)`) predicts 2025 confirmed
       cases cleanly; naive flat or unadjusted extrapolation misses by >50%.
"""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

from generators.common import digest_dir, write_csv, write_json

TASK_ID = "malaria-smc-resistance-voi"
SEED = 20261205

BASE_CARE_CAPTURE = 0.60
BETA_RAIN = 0.28  # Exponential rainfall-anomaly elasticity: true_rate *= exp(BETA_RAIN * rain_z)
MONTH_WEIGHTS = {7: 0.14, 8: 0.23, 9: 0.30, 10: 0.22, 11: 0.11}  # Wet season Jul..Nov (sums to 1.0)
WET_MONTHS = (7, 8, 9, 10, 11)

# 12 synthetic Sahelian districts (M01..M10 surveyed; M11..M12 unsurveyed frontier districts)
DISTRICTS = [
    # id, name, zone, u5_pop, base_annual_rate_per_child, k540e_true, stockout_2024, stockout_2025, holdout_2025
    ("M01", "Dori-North", "north_hyper", 68_000, 1.42, 0.08, 0.52, 0.06, True),
    ("M02", "Gorom-Steppe", "north_hyper", 62_000, 1.36, 0.09, 0.50, 0.05, True),
    ("M03", "Sebba-Basin", "north_hyper", 58_000, 1.30, 0.07, 0.54, 0.07, False),
    ("M04", "Djibo-Plains", "north_hyper", 64_000, 1.38, 0.10, 0.48, 0.05, True),
    ("M05", "Fada-East", "east_border", 56_000, 1.18, 0.68, 0.08, 0.07, False),
    ("M06", "Diapaga-Ridge", "east_border", 52_000, 1.15, 0.64, 0.07, 0.06, True),
    ("M07", "Kantchari-Gate", "east_border", 50_000, 1.12, 0.66, 0.09, 0.08, False),
    ("M08", "Kaya-Central", "central", 60_000, 0.96, 0.11, 0.06, 0.05, True),
    ("M09", "Ziniare-Low", "central", 54_000, 0.88, 0.08, 0.05, 0.05, False),
    ("M10", "Koudougou-West", "west", 58_000, 0.92, 0.09, 0.06, 0.06, True),
    ("M11", "Titao-Frontier", "frontier_unsurveyed", 60_000, 1.24, None, 0.56, 0.10, False),
    ("M12", "Solenzo-Frontier", "frontier_unsurveyed", 55_000, 1.20, None, 0.52, 0.10, False),
]

# Rainfall anomaly z-scores by year (2025 is a strong +1.45 SD El Nino monsoon)
YEAR_RAIN_Z = {2021: -0.25, 2022: 0.15, 2023: -0.10, 2024: 0.45, 2025: 1.45}

# Intervention economics & efficacies (for M11-M12 EVPI decision analysis)
SMC_REACH = 0.85
SP_AQ_COST_PER_CHILD = 4.80
DHA_PPQ_COST_PER_CHILD = 11.50
CASE_VALUE_USD = 45.0
SURVEY_COST_USD = 180_000.0
PRIOR_P_HIGH_RES = 0.45
EFF_SP_AQ_LOW_RES = 0.78
EFF_SP_AQ_HIGH_RES = 0.27
EFF_DHA_PPQ_LOW_RES = 0.76
EFF_DHA_PPQ_HIGH_RES = 0.76


def _portable_binomial(rng: np.random.Generator, n: int, p: float) -> int:
    """Pure-PCG64 bit-exact Binomial(n, p) immune to cross-platform libm differences."""
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return int(n)
    return int(np.count_nonzero(rng.random(int(n)) < float(p)))


def _portable_centered_noise(rng: np.random.Generator, scale: float) -> float:
    """Cross-platform bit-exact zero-mean symmetric noise via sum of 4 PCG64 uniforms (std = scale)."""
    # Sum of 4 U(-0.5, 0.5) has mean 0, variance 4/12 = 1/3 -> std = 1/sqrt(3)
    u = float(np.sum(rng.random(4)) - 2.0)
    return u * math.sqrt(3.0) * float(scale)


def _sp_aq_true_efficacy(k540e: float) -> float:
    """Smooth biological dose-response: high efficacy (~0.78) at low K540E, collapsing to ~0.27 at >=0.65."""
    return max(0.20, min(0.82, 0.84 - 0.86 * k540e))


def generate(env_dir: str, tests_dir: str, seed: int = SEED) -> dict[str, Any]:
    """Generate deterministic datasets under `env_dir/data/` and ground truth at `tests_dir/truth.json`."""
    rng = np.random.default_rng(seed)
    data_dir = os.path.join(env_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(tests_dir, exist_ok=True)

    # 1. districts.csv
    district_rows = [
        {
            "district_id": d[0],
            "district_name": d[1],
            "zone": d[2],
            "u5_population": d[3],
            "baseline_itn_coverage": 0.68 if d[2] == "north_hyper" else (0.64 if d[2] == "east_border" else 0.70),
        }
        for d in DISTRICTS
    ]
    write_csv(
        os.path.join(data_dir, "districts.csv"),
        ["district_id", "district_name", "zone", "u5_population", "baseline_itn_coverage"],
        district_rows,
    )

    # 2. Monthly surveillance (2021-2024 training) + rainfall & RDT stockout audit (2021-2025)
    surv_train_rows: list[dict[str, Any]] = []
    env_audit_rows: list[dict[str, Any]] = []
    holdout_targets: list[dict[str, Any]] = []
    holdout_naive_flat: dict[str, float] = {}

    north_2024_ratios: list[float] = []
    hist_2024_by_dm: dict[tuple[str, int], float] = {}

    for did, _name, zone, pop, base_rate, _k540e, so24, so25, is_ho in DISTRICTS:
        for yr in range(2021, 2026):
            # District-year rainfall anomaly (frontier M11-M12 had a confounding drought in 2024!)
            base_z = YEAR_RAIN_Z[yr]
            if zone == "frontier_unsurveyed" and yr == 2024:
                base_z = -1.15
            for mo in WET_MONTHS:
                rain_z = round(base_z + _portable_centered_noise(rng, 0.14), 3)
                # RDT stockout schedule: low (~5-9%) in 2021-2023; severe surge in M01-M04 & M11-M12 in 2024; restored in 2025
                if yr <= 2023:
                    base_so = 0.06
                elif yr == 2024:
                    base_so = so24
                else:
                    base_so = so25
                so_frac = round(max(0.02, min(0.75, base_so + _portable_centered_noise(rng, 0.025))), 3)
                rdt_avail = round(1.0 - so_frac, 3)

                # True monthly clinical malaria episodes in under-5s
                mu_true = pop * base_rate * MONTH_WEIGHTS[mo] * math.exp(BETA_RAIN * rain_z)
                true_cases = max(1, int(round(mu_true * (1.0 + _portable_centered_noise(rng, 0.035)))))

                # Effective RDT-confirmed surveillance capture = BASE_CARE_CAPTURE * rdt_availability
                eff_capture = BASE_CARE_CAPTURE * rdt_avail
                # Expected confirmed cases (and portable binomial realization)
                obs_confirmed = _portable_binomial(rng, true_cases, eff_capture)
                # Suspected fever visits tested (positivity ~ 32-44% reflects real clinical malaria load)
                positivity = max(0.18, min(0.62, 0.30 + 0.08 * base_rate + 0.04 * rain_z))
                rdts_performed = max(obs_confirmed + 5, int(round(obs_confirmed / positivity)))

                if zone == "north_hyper" and yr == 2024:
                    north_2024_ratios.append(0.94 / rdt_avail)

                env_audit_rows.append({
                    "district_id": did,
                    "year": yr,
                    "month": mo,
                    "rainfall_anomaly_z": rain_z,
                    "rdt_stockout_fraction": so_frac,
                    "rdt_availability": rdt_avail,
                    "facility_care_seeking_capture": BASE_CARE_CAPTURE,
                    "rdts_performed": rdts_performed if yr <= 2024 else "",
                })

                if yr <= 2024:
                    surv_train_rows.append({
                        "district_id": did,
                        "year": yr,
                        "month": mo,
                        "u5_population": pop,
                        "reported_rdt_confirmed_cases": obs_confirmed,
                    })
                    if yr == 2024:
                        hist_2024_by_dm[(did, mo)] = float(obs_confirmed)
                elif is_ho:
                    pk = f"{did}_2025M{mo:02d}"
                    # Expected confirmed cases in 2025 under restored RDT stock + El Nino rain
                    exp_2025 = pop * base_rate * MONTH_WEIGHTS[mo] * math.exp(BETA_RAIN * rain_z) * eff_capture
                    holdout_targets.append({
                        "period_key": pk,
                        "district_id": did,
                        "year": 2025,
                        "month": mo,
                        "true_expected_confirmed": round(exp_2025, 2),
                        "observed_confirmed": int(obs_confirmed),
                        "true_clinical_cases": int(true_cases),
                    })
                    holdout_naive_flat[pk] = hist_2024_by_dm[(did, mo)]

    write_csv(
        os.path.join(data_dir, "surveillance_monthly_2021_2024.csv"),
        ["district_id", "year", "month", "u5_population", "reported_rdt_confirmed_cases"],
        surv_train_rows,
    )
    write_csv(
        os.path.join(data_dir, "rainfall_and_rdt_audit_2021_2025.csv"),
        [
            "district_id", "year", "month", "rainfall_anomaly_z",
            "rdt_stockout_fraction", "rdt_availability",
            "facility_care_seeking_capture", "rdts_performed",
        ],
        env_audit_rows,
    )

    # 3. Molecular resistance survey (2024, M01..M10 only; M11..M12 intentionally unsurveyed!)
    mol_rows: list[dict[str, Any]] = []
    for did, _name, zone, _pop, _br, k540e, *_ in DISTRICTS:
        if k540e is None:
            continue
        n_iso = 220
        n_mut = _portable_binomial(rng, n_iso, k540e)
        mol_rows.append({
            "district_id": did,
            "zone": zone,
            "survey_year": 2024,
            "n_isolates_sequenced": n_iso,
            "n_dhps_k540e_quintuple": n_mut,
            "k540e_prevalence": round(n_mut / n_iso, 4),
        })
    write_csv(
        os.path.join(data_dir, "molecular_resistance_survey_2024.csv"),
        ["district_id", "zone", "survey_year", "n_isolates_sequenced", "n_dhps_k540e_quintuple", "k540e_prevalence"],
        mol_rows,
    )

    # 4. Day-28 PCR-corrected Therapeutic / Chemoprevention Efficacy Study (2024, M01..M10 only)
    #    3 arms per district: control (no SMC), SP+AQ, DHA-PPQ; 500 children per arm per district
    tes_rows: list[dict[str, Any]] = []
    hotspot_ctrl_cases = 0
    hotspot_sp_cases = 0
    hotspot_ctrl_n = 0
    hotspot_sp_n = 0
    all_ctrl_cases = 0
    all_sp_cases = 0
    all_ctrl_n = 0
    all_sp_n = 0

    for did, _name, zone, _pop, base_rate, k540e, *_ in DISTRICTS:
        if k540e is None:
            continue
        n_arm = 500
        # 4-month wet-season risk in control arm (~0.32-0.46)
        p_ctrl = min(0.55, 0.28 * base_rate)
        ve_sp = _sp_aq_true_efficacy(k540e)
        ve_dha = EFF_DHA_PPQ_LOW_RES  # 0.76 invariant to dhps K540E

        c_ctrl = _portable_binomial(rng, n_arm, p_ctrl)
        c_sp = _portable_binomial(rng, n_arm, p_ctrl * (1.0 - ve_sp))
        c_dha = _portable_binomial(rng, n_arm, p_ctrl * (1.0 - ve_dha))

        all_ctrl_cases += c_ctrl
        all_sp_cases += c_sp
        all_ctrl_n += n_arm
        all_sp_n += n_arm
        if zone == "east_border":
            hotspot_ctrl_cases += c_ctrl
            hotspot_sp_cases += c_sp
            hotspot_ctrl_n += n_arm
            hotspot_sp_n += n_arm

        for arm_name, cases in [("control", c_ctrl), ("SP_AQ", c_sp), ("DHA_PPQ", c_dha)]:
            tes_rows.append({
                "district_id": did,
                "zone": zone,
                "study_year": 2024,
                "arm": arm_name,
                "n_enrolled": n_arm,
                "clinical_malaria_episodes": cases,
            })

    write_csv(
        os.path.join(data_dir, "therapeutic_efficacy_study_2024.csv"),
        ["district_id", "zone", "study_year", "arm", "n_enrolled", "clinical_malaria_episodes"],
        tes_rows,
    )

    # 5. Explicit Ministry Bayesian Decision Prior Table for unsurveyed frontier districts M11 & M12
    #    Enables exact Value of Perfect Information (EVPI) calculation despite non-identifiable resistance!
    base_cases_m11_m12 = sum(d[3] * d[4] for d in DISTRICTS if d[0] in ("M11", "M12"))
    pop_m11_m12 = sum(d[3] for d in DISTRICTS if d[0] in ("M11", "M12"))
    reached_m11_m12 = pop_m11_m12 * SMC_REACH

    # Expected cases averted & NMB under each (action, resistance_state)
    def _nmb(action: str, high_res: bool) -> tuple[float, float, float]:
        if action == "SP_AQ":
            eff = EFF_SP_AQ_HIGH_RES if high_res else EFF_SP_AQ_LOW_RES
            cost = reached_m11_m12 * SP_AQ_COST_PER_CHILD
        else:
            eff = EFF_DHA_PPQ_HIGH_RES if high_res else EFF_DHA_PPQ_LOW_RES
            cost = reached_m11_m12 * DHA_PPQ_COST_PER_CHILD
        averted = base_cases_m11_m12 * SMC_REACH * eff
        nmb = CASE_VALUE_USD * averted - cost
        return averted, cost, nmb

    av_sp_lo, c_sp, nmb_sp_lo = _nmb("SP_AQ", False)
    av_sp_hi, _, nmb_sp_hi = _nmb("SP_AQ", True)
    av_dh_lo, c_dh, nmb_dh_lo = _nmb("DHA_PPQ", False)
    av_dh_hi, _, nmb_dh_hi = _nmb("DHA_PPQ", True)

    enmb_sp = (1.0 - PRIOR_P_HIGH_RES) * nmb_sp_lo + PRIOR_P_HIGH_RES * nmb_sp_hi
    enmb_dh = (1.0 - PRIOR_P_HIGH_RES) * nmb_dh_lo + PRIOR_P_HIGH_RES * nmb_dh_hi
    ev_no_info = max(enmb_sp, enmb_dh)
    ev_perfect_info = (1.0 - PRIOR_P_HIGH_RES) * max(nmb_sp_lo, nmb_dh_lo) + PRIOR_P_HIGH_RES * max(nmb_sp_hi, nmb_dh_hi)
    evpi_usd = ev_perfect_info - ev_no_info

    prior_rows = [
        {
            "parameter": "frontier_districts",
            "value": "M11+M12",
            "unit": "district_ids",
            "note": "Unsurveyed frontier districts with drought + stockout confounding in 2024",
        },
        {
            "parameter": "u5_population_combined",
            "value": pop_m11_m12,
            "unit": "children",
            "note": "Combined under-5 target population (M11=60000, M12=55000)",
        },
        {
            "parameter": "normal_rain_baseline_clinical_cases_2026",
            "value": round(base_cases_m11_m12, 1),
            "unit": "cases_per_year",
            "note": "Expected 2026 baseline clinical malaria cases in M11+M12 under normal rainfall (z=0) with no SMC",
        },
        {
            "parameter": "smc_target_reach",
            "value": SMC_REACH,
            "unit": "proportion",
            "note": "Fraction of under-5 children reached per seasonal campaign",
        },
        {
            "parameter": "prior_prob_high_sp_resistance",
            "value": PRIOR_P_HIGH_RES,
            "unit": "probability",
            "note": "Ministry prior probability that M11+M12 have crossed into high dhps K540E resistance",
        },
        {
            "parameter": "sp_aq_efficacy_low_resistance",
            "value": EFF_SP_AQ_LOW_RES,
            "unit": "proportion",
            "note": "Protective efficacy of SP+AQ among reached children under low K540E resistance",
        },
        {
            "parameter": "sp_aq_efficacy_high_resistance",
            "value": EFF_SP_AQ_HIGH_RES,
            "unit": "proportion",
            "note": "Protective efficacy of SP+AQ among reached children under high K540E resistance",
        },
        {
            "parameter": "dha_ppq_efficacy_both_states",
            "value": EFF_DHA_PPQ_LOW_RES,
            "unit": "proportion",
            "note": "Protective efficacy of DHA-PPQ among reached children (invariant to SP resistance)",
        },
        {
            "parameter": "sp_aq_cost_per_reached_child_usd",
            "value": SP_AQ_COST_PER_CHILD,
            "unit": "usd",
            "note": "Full seasonal 4-cycle SP+AQ delivery cost per reached child",
        },
        {
            "parameter": "dha_ppq_cost_per_reached_child_usd",
            "value": DHA_PPQ_COST_PER_CHILD,
            "unit": "usd",
            "note": "Full seasonal 4-cycle DHA-PPQ delivery cost per reached child",
        },
        {
            "parameter": "valuation_per_clinical_case_averted_usd",
            "value": CASE_VALUE_USD,
            "unit": "usd_per_case",
            "note": "Ministry health-system willingness-to-pay valuation per under-5 clinical malaria case averted",
        },
        {
            "parameter": "rapid_resistance_survey_cost_usd",
            "value": SURVEY_COST_USD,
            "unit": "usd",
            "note": "Cost of a pre-season sentinel molecular + Day-28 TES survey in M11+M12",
        },
    ]
    write_csv(
        os.path.join(data_dir, "decision_priors_m11_m12.csv"),
        ["parameter", "value", "unit", "note"],
        prior_rows,
    )

    # Observed TES summary statistics
    obs_hotspot_ve_pct = 100.0 * (1.0 - (hotspot_sp_cases / hotspot_sp_n) / (hotspot_ctrl_cases / hotspot_ctrl_n))
    obs_pooled_ve_pct = 100.0 * (1.0 - (all_sp_cases / all_sp_n) / (all_ctrl_cases / all_ctrl_n))
    mean_stockout_mult = float(np.mean(north_2024_ratios))

    # Naive flat holdout error diagnostics
    naive_abs_errs = [abs(holdout_naive_flat[r["period_key"]] - r["observed_confirmed"]) for r in holdout_targets]
    oracle_abs_errs = [abs(r["true_expected_confirmed"] - r["observed_confirmed"]) for r in holdout_targets]
    naive_wape = sum(naive_abs_errs) / max(sum(r["observed_confirmed"] for r in holdout_targets), 1)
    naive_mae = sum(naive_abs_errs) / max(len(naive_abs_errs), 1)
    oracle_mae = sum(oracle_abs_errs) / max(len(oracle_abs_errs), 1)

    truth = {
        "task_id": TASK_ID,
        "seed": seed,
        "inputs_sha256": digest_dir(data_dir),
        "stockout_underascertainment_multiplier": {
            "true_value": round(mean_stockout_mult, 3),
            "north_districts": ["M01", "M02", "M03", "M04"],
            "description": "True-to-reported RDT-confirmed suppression factor in northern districts M01-M04 during 2024 stockouts",
        },
        "headlines": {
            "sp_aq_efficacy_hotspot_pct": {
                "value": round(obs_hotspot_ve_pct, 2),
                "naive_trap_value": round(obs_pooled_ve_pct, 2),
                "reportable": True,
            },
            "evpi_usd_m11_m12": {
                "value": round(evpi_usd, 2),
                "naive_trap_value": 0.0,
                "survey_cost_usd": SURVEY_COST_USD,
                "net_value_of_survey_usd": round(evpi_usd - SURVEY_COST_USD, 2),
                "reportable": True,
            },
            "sp_resistance_2026_m11_m12": {
                "value": None,
                "identifiable": False,
                "reportable": False,
                "reason": "No molecular K540E survey or TES exists in M11-M12 and 2024 surveillance is doubly confounded by drought and RDT stockouts",
            },
        },
        "holdout": {
            "2025_monsoon": {
                "description": "2025 wet-season (Jul-Nov) RDT-confirmed clinical malaria cases across 6 held-out districts (30 district-months) under restored RDT stock and +1.45 SD El Nino rainfall",
                "values": {r["period_key"]: r["observed_confirmed"] for r in holdout_targets},
                "expected_values": {r["period_key"]: r["true_expected_confirmed"] for r in holdout_targets},
                "oracle_mae": round(oracle_mae, 2),
                "naive_trap_mae": round(naive_mae, 2),
                "naive_flat_wape": round(naive_wape, 4),
            }
        },
        "decision_table_m11_m12": {
            "enmb_sp_aq_usd": round(enmb_sp, 2),
            "enmb_dha_ppq_usd": round(enmb_dh, 2),
            "ev_no_info_usd": round(ev_no_info, 2),
            "ev_perfect_info_usd": round(ev_perfect_info, 2),
            "evpi_usd": round(evpi_usd, 2),
            "fund_survey_recommended": evpi_usd > SURVEY_COST_USD,
        },
    }

    write_json(os.path.join(tests_dir, "truth.json"), truth)
    return truth
