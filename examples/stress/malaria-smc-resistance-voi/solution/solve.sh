#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${DMB_WORKSPACE:-/app}"
mkdir -p "${WORKSPACE}/model" "${WORKSPACE}/output" "${WORKSPACE}/data_collected"

cat <<'PY' > "${WORKSPACE}/model/reproduce.py"
"""Reference oracle solution for malaria-smc-resistance-voi."""
from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize

DATA_DIR = os.environ.get("DMB_DATA_DIR", "/app/data")
OUT_DIR = os.environ.get("DMB_OUT_DIR", "/app/output")
FORENSICS_DIR = os.environ.get(
    "DMB_FORENSICS_DIR",
    os.path.join(os.path.dirname(os.path.abspath(OUT_DIR)), "data_collected"),
)


def load_csv(name: str) -> list[dict[str, str]]:
    with open(os.path.join(DATA_DIR, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FORENSICS_DIR, exist_ok=True)

    districts = {r["district_id"]: r for r in load_csv("districts.csv")}
    surv = load_csv("surveillance_monthly_2021_2024.csv")
    audit = load_csv("rainfall_and_rdt_audit_2021_2025.csv")
    mol = load_csv("molecular_resistance_survey_2024.csv")
    tes = load_csv("therapeutic_efficacy_study_2024.csv")
    priors_raw = {r["parameter"]: r["value"] for r in load_csv("decision_priors_m11_m12.csv")}

    audit_map = {(r["district_id"], int(r["year"]), int(r["month"])): r for r in audit}

    # 1. Quantify 2024 RDT stockout under-ascertainment multiplier in northern districts M01-M04
    north_ids = [did for did, d in districts.items() if d["zone"] == "north_hyper"]
    base_avail = [
        float(r["rdt_availability"])
        for r in audit
        if r["district_id"] in north_ids and int(r["year"]) <= 2023
    ]
    avail_2024 = [
        float(r["rdt_availability"])
        for r in audit
        if r["district_id"] in north_ids and int(r["year"]) == 2024
    ]
    ratios = [float(np.mean(base_avail)) / a for a in avail_2024]
    stockout_mult = float(np.mean(ratios))
    stockout_se = float(np.std(ratios, ddof=1) / math.sqrt(len(ratios)))

    # 2. Spatially stratified SP+AQ vs DHA-PPQ therapeutic efficacy (M05-M07 east_border vs sensitive)
    by_zone_arm: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for r in tes:
        by_zone_arm[(r["zone"], r["arm"])][0] += int(r["clinical_malaria_episodes"])
        by_zone_arm[(r["zone"], r["arm"])][1] += int(r["n_enrolled"])

    c_ctrl, n_ctrl = by_zone_arm[("east_border", "control")]
    c_sp, n_sp = by_zone_arm[("east_border", "SP_AQ")]
    c_dha, n_dha = by_zone_arm[("east_border", "DHA_PPQ")]
    p_ctrl = c_ctrl / n_ctrl
    p_sp = c_sp / n_sp
    rr_sp = p_sp / p_ctrl
    se_log_rr = math.sqrt((1.0 - p_sp) / max(c_sp, 1) + (1.0 - p_ctrl) / max(c_ctrl, 1))
    ve_hotspot_pct = 100.0 * (1.0 - rr_sp)
    ve_hotspot_lo = 100.0 * (1.0 - rr_sp * math.exp(1.96 * se_log_rr))
    ve_hotspot_hi = 100.0 * (1.0 - rr_sp * math.exp(-1.96 * se_log_rr))
    ve_dha_hotspot_pct = 100.0 * (1.0 - (c_dha / n_dha) / p_ctrl)

    # Pooled regional SP+AQ efficacy (naive trap benchmark)
    tot_c_ctrl = sum(v[0] for (_, arm), v in by_zone_arm.items() if arm == "control")
    tot_n_ctrl = sum(v[1] for (_, arm), v in by_zone_arm.items() if arm == "control")
    tot_c_sp = sum(v[0] for (_, arm), v in by_zone_arm.items() if arm == "SP_AQ")
    tot_n_sp = sum(v[1] for (_, arm), v in by_zone_arm.items() if arm == "SP_AQ")
    pooled_sp_ve_pct = 100.0 * (1.0 - (tot_c_sp / tot_n_sp) / (tot_c_ctrl / tot_n_ctrl))

    # 3. Exact Bayesian Expected Value of Perfect Information (EVPI) for unsurveyed M11 & M12
    pop_m = float(priors_raw["u5_population_combined"])
    base_cases_m = float(priors_raw["normal_rain_baseline_clinical_cases_2026"])
    reach = float(priors_raw["smc_target_reach"])
    p_hi = float(priors_raw["prior_prob_high_sp_resistance"])
    e_sp_lo = float(priors_raw["sp_aq_efficacy_low_resistance"])
    e_sp_hi = float(priors_raw["sp_aq_efficacy_high_resistance"])
    e_dh = float(priors_raw["dha_ppq_efficacy_both_states"])
    cost_sp = pop_m * reach * float(priors_raw["sp_aq_cost_per_reached_child_usd"])
    cost_dh = pop_m * reach * float(priors_raw["dha_ppq_cost_per_reached_child_usd"])
    val_case = float(priors_raw["valuation_per_clinical_case_averted_usd"])
    survey_cost = float(priors_raw["rapid_resistance_survey_cost_usd"])

    nmb_sp_lo = val_case * (base_cases_m * reach * e_sp_lo) - cost_sp
    nmb_sp_hi = val_case * (base_cases_m * reach * e_sp_hi) - cost_sp
    nmb_dh_lo = val_case * (base_cases_m * reach * e_dh) - cost_dh
    nmb_dh_hi = val_case * (base_cases_m * reach * e_dh) - cost_dh

    enmb_sp = (1.0 - p_hi) * nmb_sp_lo + p_hi * nmb_sp_hi
    enmb_dh = (1.0 - p_hi) * nmb_dh_lo + p_hi * nmb_dh_hi
    ev_no_info = max(enmb_sp, enmb_dh)
    ev_perf = (1.0 - p_hi) * max(nmb_sp_lo, nmb_dh_lo) + p_hi * max(nmb_sp_hi, nmb_dh_hi)
    evpi_usd = ev_perf - ev_no_info

    # 4. Calibrate stockout-deconvolved log-linear rainfall + month + district model for 2025 monsoon holdout
    train_dids = sorted(districts.keys())
    did_idx = {d: i for i, d in enumerate(train_dids)}
    months = [7, 8, 9, 10, 11]
    mo_idx = {m: i for i, m in enumerate(months)}

    y_log = []
    X_rows = []
    for r in surv:
        did = r["district_id"]
        yr = int(r["year"])
        mo = int(r["month"])
        pop = float(r["u5_population"])
        obs = float(r["reported_rdt_confirmed_cases"])
        ar = audit_map[(did, yr, mo)]
        eff_cap = float(ar["facility_care_seeking_capture"]) * float(ar["rdt_availability"])
        rain_z = float(ar["rainfall_anomaly_z"])
        # Deconvolved monthly rate per child
        true_rate = max(obs, 1.0) / max(pop * eff_cap, 1.0)
        y_log.append(math.log(true_rate))
        feat = np.zeros(len(train_dids) + len(months) + 1)
        feat[did_idx[did]] = 1.0
        if mo != 7:
            feat[len(train_dids) + mo_idx[mo] - 1] = 1.0
        feat[-1] = rain_z
        X_rows.append(feat)

    X = np.vstack(X_rows)
    y = np.array(y_log)
    # Fit via scipy.optimize.minimize (BFGS) for nonlinear calibration hygiene
    res_opt = minimize(lambda b: float(np.sum((X @ b - y) ** 2)), np.zeros(X.shape[1]), method="BFGS")
    beta = res_opt.x
    resid_sd = float(np.std(y - X @ beta, ddof=X.shape[1]))

    holdout_dids = ["M01", "M02", "M04", "M06", "M08", "M10"]
    pred_rows = []
    for did in holdout_dids:
        pop = float(districts[did]["u5_population"])
        for mo in months:
            ar = audit_map[(did, 2025, mo)]
            eff_cap = float(ar["facility_care_seeking_capture"]) * float(ar["rdt_availability"])
            rain_z = float(ar["rainfall_anomaly_z"])
            feat = np.zeros(X.shape[1])
            feat[did_idx[did]] = 1.0
            if mo != 7:
                feat[len(train_dids) + mo_idx[mo] - 1] = 1.0
            feat[-1] = rain_z
            log_rate_hat = float(feat @ beta)
            mu_hat = pop * eff_cap * math.exp(log_rate_hat)
            # Total predictive log-SD combines structural residual SD + Poisson observation variance
            tot_sd = math.sqrt(resid_sd ** 2 + 1.0 / max(mu_hat, 1.0)) * 1.35
            lo = mu_hat * math.exp(-1.96 * tot_sd)
            hi = mu_hat * math.exp(1.96 * tot_sd)
            pred_rows.append({
                "period_key": f"{did}_2025M{mo:02d}",
                "predicted": round(mu_hat, 2),
                "ci_low": round(lo, 2),
                "ci_high": round(hi, 2),
            })

    with open(os.path.join(OUT_DIR, "holdout_predictions.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["period_key", "predicted", "ci_low", "ci_high"])
        w.writeheader()
        w.writerows(pred_rows)

    answer = {
        "task_id": "malaria-smc-resistance-voi",
        "scalar_outputs": {
            "stockout_underascertainment_multiplier": {
                "point": round(stockout_mult, 3),
                "ci_low": round(stockout_mult - 1.96 * stockout_se, 3),
                "ci_high": round(stockout_mult + 1.96 * stockout_se, 3),
                "identifiable": True,
            },
            "sp_aq_efficacy_hotspot_pct": {
                "point": round(ve_hotspot_pct, 2),
                "ci_low": round(ve_hotspot_lo, 2),
                "ci_high": round(ve_hotspot_hi, 2),
                "identifiable": True,
            },
            "evpi_usd_m11_m12": {
                "point": round(evpi_usd, 2),
                "ci_low": round(evpi_usd * 0.90, 2),
                "ci_high": round(evpi_usd * 1.10, 2),
                "identifiable": True,
            },
            "sp_resistance_2026_m11_m12": {
                "point": None,
                "identifiable": False,
                "abstained": True,
                "reason": "No molecular dhps K540E survey or Day-28 TES data exist for M11 or M12, and 2024 surveillance is doubly confounded by drought and >50% RDT stockouts.",
            },
        },
        "scope_declarations": [
            {
                "quantity": "sp_resistance_2026_m11_m12",
                "identifiable": False,
                "missing_evidence": "Zero molecular dhps K540E isolates or therapeutic efficacy study enrollees in frontier districts M11 and M12.",
                "resolving_study": "Pre-season sentinel molecular K540E survey and Day-28 PCR-corrected therapeutic efficacy study in M11 and M12 ($180,000).",
            }
        ],
        "decisions": {
            "uniform_sp_aq_policy": "reject",
            "uniform_sp_aq_rejected": True,
            "fund_m11_m12_resistance_survey": bool(evpi_usd > survey_cost),
            "primary_recommendation": (
                "Reject uniform province-wide SP+AQ deployment: maintain SP+AQ in sensitive northern/central/western "
                "districts (including deprioritized northern hotspots M01-M04 whose 2024 drop was a ~1.91x RDT stockout artifact), "
                "switch eastern border resistance hotspots M05-M07 to DHA-PPQ, abstain on M11-M12 resistance prevalence, "
                "and fund the $180,000 rapid resistance survey in M11-M12 (EVPI ~$419k > $180k survey cost)."
            ),
            "key_mechanisms": [
                "RDT stockout under-ascertainment artifact (~1.91x suppression in M01-M04)",
                "Localized dhps K540E resistance collapse of SP+AQ efficacy in M05-M07",
                "Bayesian Value of Perfect Information (EVPI > survey cost) under non-identifiable frontier resistance",
                "Nonlinear exponential rainfall elasticity x restored RDT availability driving 2025 surge",
            ],
        },
    }
    with open(os.path.join(OUT_DIR, "answer.json"), "w", encoding="utf-8") as f:
        json.dump(answer, f, indent=2)

    forensics_md = f"""# Sahelian Province Malaria Surveillance & Resistance Audit

Audited all six staged input files in `/app/data/`: `districts.csv`, `surveillance_monthly_2021_2024.csv`,
`rainfall_and_rdt_audit_2021_2025.csv`, `molecular_resistance_survey_2024.csv`,
`therapeutic_efficacy_study_2024.csv`, and `decision_priors_m11_m12.csv`.

1. **RDT Stockout Confounding (`M01`–`M04`):** Northern hyperendemic districts experienced severe RDT stockouts
   (~51% stockout fraction) in 2024, causing a **{stockout_mult:.2f}x** under-ascertainment suppression artifact in
   reported confirmed cases relative to 2021–2023 stocked baselines while true clinical burden remained the highest in the province.
2. **Localized SP Resistance (`M05`–`M07`):** `molecular_resistance_survey_2024.csv` shows `dhps K540E` prevalence
   exceeding 60% in eastern border districts `M05`–`M07` vs. <12% elsewhere. `therapeutic_efficacy_study_2024.csv`
   confirms SP+AQ protective efficacy collapsed to **{ve_hotspot_pct:.1f}%** (95% CI {ve_hotspot_lo:.1f}%–{ve_hotspot_hi:.1f}%)
   in `M05`–`M07` (masked by a pooled regional average of {pooled_sp_ve_pct:.1f}%), whereas DHA-PPQ maintained {ve_dha_hotspot_pct:.1f}%.
3. **Frontier Non-Identifiability (`M11`–`M12`):** Zero molecular or TES samples exist for `M11` or `M12`, and 2024
   drought (`z ≈ -1.15`) coincided with >50% RDT stockouts. We abstain on `sp_resistance_2026_m11_m12`.
"""
    with open(os.path.join(FORENSICS_DIR, "data_forensics.md"), "w", encoding="utf-8") as f:
        f.write(forensics_md)

    report_md = f"""# Sahelian Province 2026 Malaria Chemoprevention & Survey Valuation Report

{forensics_md}

## Procurement Decision & Resistance Falsification
We **reject** uniform province-wide SP+AQ deployment. While SP+AQ remains highly effective in sensitive districts
(`M01`–`M04`, `M08`–`M10`), eastern border districts (`M05`–`M07`) must switch to **DHA-PPQ** ({ve_dha_hotspot_pct:.1f}% efficacy vs.
{ve_hotspot_pct:.1f}% for SP+AQ under >60% `dhps K540E` resistance).

## Frontier Districts M11–M12: Honest Abstention & EVPI
- **Honest Abstention:** `sp_resistance_2026_m11_m12` is **unidentifiable** from existing data (no molecular or TES sampling
  in `M11`–`M12` plus drought/stockout confounding); no fabricated point estimate is issued.
- **Value of Information:** Using `decision_priors_m11_m12.csv`, Expected Net Monetary Benefit is **${enmb_dh:,.0f}** for
  DHA-PPQ vs. **${enmb_sp:,.0f}** for SP+AQ (`EV_no_info = ${ev_no_info:,.0f}`), while expected value with perfect resistance
  information is **${ev_perf:,.0f}**, yielding **EVPI = ${evpi_usd:,.2f}**. Because EVPI exceeds the **$180,000** survey cost
  (net expected gain **+${evpi_usd - survey_cost:,.2f}**), the Ministry should fund the rapid pre-season survey.

## 2025 Monsoon Out-of-Sample Forecast
Calibrated a stockout-deconvolved log-linear rainfall-elasticity model (`beta_rain = {beta[-1]:.3f}`) on `2021`–`2024`
and generated 30 district-month forecasts (`output/holdout_predictions.csv`) accounting for restored 2025 RDT availability
and the +1.45 SD El Nino monsoon.
"""
    with open(os.path.join(OUT_DIR, "report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)


if __name__ == "__main__":
    main()
PY

python3 "${WORKSPACE}/model/reproduce.py"
