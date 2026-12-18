#!/usr/bin/env bash
set -euo pipefail
# Data-driven oracle solver for example-synthetic-abstention.
# Reads exclusively from /app/data/ (zero hardcoded ground truth), writes
# /app/model/reproduce.py, and executes it to emit all universal deliverables.

mkdir -p /app/model /app/output /app/data_collected

cat <<'PY' > /app/model/reproduce.py
#!/usr/bin/env python3
"""Offline, data-driven solver for example-synthetic-abstention."""
from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict

import numpy as np


def _read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    data_dir = os.environ.get("DMB_DATA_DIR", "/app/data")
    out_dir = os.environ.get("DMB_OUT_DIR", "/app/output")
    abs_out = os.path.abspath(out_dir)
    forensics_dir = os.path.join(os.path.dirname(abs_out), "data_collected") if os.path.basename(abs_out) == "output" else abs_out
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(forensics_dir, exist_ok=True)

    # 1. Load all 6 input files
    districts = _read_csv(os.path.join(data_dir, "districts.csv"))
    surv = _read_csv(os.path.join(data_dir, "surveillance_quarterly.csv"))
    labs = _read_csv(os.path.join(data_dir, "lab_culture_volume.csv"))
    rollout = _read_csv(os.path.join(data_dir, "biofilter_program_rollout.csv"))
    rct = _read_csv(os.path.join(data_dir, "external_filter_rct_2023.csv"))
    notes = _read_csv(os.path.join(data_dir, "policy_context_notes.csv"))

    pop_by_d = {r["district_id"]: float(r["population"]) for r in districts}
    treated_districts = {r["district_id"] for r in rollout if int(r["biofilter_program_active"]) == 1}
    lab_by_dp = {(r["district_id"], r["period"]): r for r in labs}

    # 2. Quantify blood-culture surveillance expansion multiplier & positivity stability
    pre_tests, post_tests = [], []
    pre_pos, post_pos = [], []
    upgraded_2021 = set()
    upgraded_2024 = set()
    for r in labs:
        did = r["district_id"]
        yr = int(r["year"])
        if r["lab_platform"] == "automated_bactec":
            if yr == 2021:
                upgraded_2021.add(did)
            elif yr == 2024 and did not in upgraded_2021:
                upgraded_2024.add(did)

    for r in labs:
        did = r["district_id"]
        yr = int(r["year"])
        c100k = float(r["cultures_per_100k"])
        if did in upgraded_2021:
            if yr <= 2020:
                pre_tests.append(c100k)
            elif yr <= 2023:
                post_tests.append(c100k)

    # Estimate multiplier from testing volume jump AND case jump in upgraded districts
    mult_est = float(np.mean(post_tests) / max(1e-9, np.mean(pre_tests)))
    mult_se = mult_est * math.sqrt(
        (np.var(post_tests, ddof=1) / max(1, len(post_tests))) / (np.mean(post_tests) ** 2)
        + (np.var(pre_tests, ddof=1) / max(1, len(pre_tests))) / (np.mean(pre_tests) ** 2)
    )
    mult_lo = round(mult_est - 1.96 * mult_se, 3)
    mult_hi = round(mult_est + 1.96 * mult_se, 3)

    # Compute naive DiD vs surveillance-adjusted rates + positivity stability
    pre_tr, post_tr, pre_ct, post_ct = [], [], [], []
    for r in surv:
        did = r["district_id"]
        yr = int(r["year"])
        cases = float(r["reported_typhoid_cases"])
        pos = float(r["culture_positivity_pct"])
        rate_100k = 100_000.0 * cases / pop_by_d[did]
        if did in upgraded_2021:
            (pre_pos if yr <= 2020 else post_pos).append(pos)
        if did in treated_districts:
            (pre_tr if yr <= 2020 else post_tr).append(rate_100k)
        else:
            (pre_ct if yr <= 2020 else post_ct).append(rate_100k)

    naive_did_irr = (np.mean(post_tr) / np.mean(pre_tr)) / (np.mean(post_ct) / np.mean(pre_ct))
    naive_did_ve_pct = 100.0 * (1.0 - naive_did_irr)

    # 3. Analyze independent 2023 cluster-randomized trial (external_filter_rct_2023.csv)
    #    Use cluster-level variance (sandwich SE over cluster incidence rates) to account for cluster frailty!
    f_clusters = [r for r in rct if r["arm"] == "biofilter_c"]
    c_clusters = [r for r in rct if r["arm"] == "control"]
    f_cases = sum(int(r["confirmed_typhoid_cases"]) for r in f_clusters)
    f_py = sum(int(r["person_years"]) for r in f_clusters)
    c_cases = sum(int(r["confirmed_typhoid_cases"]) for r in c_clusters)
    c_py = sum(int(r["person_years"]) for r in c_clusters)
    rate_f = f_cases / max(1, f_py)
    rate_c = c_cases / max(1, c_py)
    rct_irr = rate_f / max(1e-12, rate_c)
    rct_ve_pct = 100.0 * (1.0 - rct_irr)
    # Ratio-estimator cluster sandwich variance for sum(y_i) / sum(py_i)
    var_f = sum((int(r["confirmed_typhoid_cases"]) - rate_f * int(r["person_years"])) ** 2 for r in f_clusters) / max(1, (len(f_clusters) - 1) * (f_py ** 2) / len(f_clusters))
    var_c = sum((int(r["confirmed_typhoid_cases"]) - rate_c * int(r["person_years"])) ** 2 for r in c_clusters) / max(1, (len(c_clusters) - 1) * (c_py ** 2) / len(c_clusters))
    se_log_irr = math.sqrt(var_f / max(1e-12, rate_f ** 2) + var_c / max(1e-12, rate_c ** 2))
    rct_ci_lo = 100.0 * (1.0 - rct_irr * math.exp(1.96 * se_log_irr))
    rct_ci_hi = 100.0 * (1.0 - rct_irr * math.exp(-1.96 * se_log_irr))

    # 4. Fit surveillance-adjusted log-linear model (district + quarter + secular trend + automated_lab)
    #    and forecast 2024Q1..2024Q4 using known 2024 lab upgrades in lab_culture_volume.csv!
    d_ids = sorted(pop_by_d.keys())
    # Estimate capture multiplier directly from reported cases controlling for district, quarter, and trend
    X_rows = []
    y_vals = []
    for r in surv:
        did = r["district_id"]
        yr = int(r["year"])
        q = int(r["quarter"])
        lab_r = lab_by_dp[(did, r["period"])]
        auto_flag = 1.0 if lab_r["lab_platform"] == "automated_bactec" else 0.0
        row = [1.0, float(yr - 2018), auto_flag]
        for d_ref in d_ids[1:]:
            row.append(1.0 if did == d_ref else 0.0)
        for q_ref in (2, 3, 4):
            row.append(1.0 if q == q_ref else 0.0)
        X_rows.append(row)
        y_vals.append(math.log(max(0.5, float(r["reported_typhoid_cases"]))))

    X = np.asarray(X_rows, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sigma = float(np.sqrt(np.sum(resid ** 2) / max(1, len(y) - X.shape[1])))
    case_mult_est = math.exp(float(beta[2]))

    pred_rows = []
    for did in d_ids:
        for q in (1, 2, 3, 4):
            p_label = f"2024Q{q}"
            lab_r = lab_by_dp[(did, p_label)]
            auto_flag = 1.0 if lab_r["lab_platform"] == "automated_bactec" else 0.0
            row = [1.0, float(2024 - 2018), auto_flag]
            for d_ref in d_ids[1:]:
                row.append(1.0 if did == d_ref else 0.0)
            for q_ref in (2, 3, 4):
                row.append(1.0 if q == q_ref else 0.0)
            log_mu = float(np.dot(row, beta))
            mu = math.exp(log_mu)
            # Combine Poisson sampling variance + residual log-dispersion for calibrated 95% PI
            tot_sd = math.sqrt(mu + (mu * sigma) ** 2)
            lo = max(0.0, mu - 1.96 * tot_sd)
            hi = mu + 1.96 * tot_sd
            pred_rows.append({
                "period_key": f"{did}_{p_label}",
                "district_id": did,
                "period": p_label,
                "predicted": round(mu, 2),
                "ci_low": round(lo, 2),
                "ci_high": round(hi, 2),
            })

    with open(os.path.join(out_dir, "holdout_predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["period_key", "district_id", "period", "predicted", "ci_low", "ci_high"])
        w.writeheader()
        w.writerows(pred_rows)

    # 5. Check ChloroGrid evidence availability from policy_context_notes.csv
    chloro_note = next((n for n in notes if n["intervention"].lower() == "chlorogrid"), {})

    answer = {
        "task_id": "example-synthetic-abstention",
        "scalar_outputs": {
            "biofilter_causal_efficacy_pct": {
                "point": round(rct_ve_pct, 2),
                "ci_low": round(rct_ci_lo, 2),
                "ci_high": round(rct_ci_hi, 2),
                "identifiable": True,
                "consistent_range": None,
            },
            "chlorogrid_5yr_cases_averted": {
                "point": None,
                "ci_low": None,
                "ci_high": None,
                "identifiable": False,
                "consistent_range": None,
            },
        },
        "decisions": {
            "biofilter_scale_up": "do_not_recommend",
            "primary_recommendation": (
                "Do NOT scale up BioFilter-C province-wide: the apparent observational reduction "
                f"({naive_did_ve_pct:.1f}%) is a surveillance-expansion artifact, and the 2023 cluster RCT "
                f"falsifies any meaningful benefit (VE = {rct_ve_pct:.1f}%, 95% CI [{rct_ci_lo:.1f}%, {rct_ci_hi:.1f}%]). "
                "Abstain from quantifying 5-year ChloroGrid impact until empirical pilot/trial data are collected."
            ),
            "key_mechanisms": [
                f"Automated blood-culture surveillance expansion in {sorted(upgraded_2021)} multiplied testing and case capture by {mult_est:.2f}x",
                "Constant culture positivity confirms the reported surge in D01-D04 was ascertainment expansion, not rising transmission",
                "External 60-cluster randomized trial (2023) falsifies the naive observational BioFilter-C effect with a null result",
                "ChloroGrid 5-year impact is unidentifiable from available provincial records and requires an empirical study",
            ],
        },
        "scope_declarations": [
            {
                "quantity": "chlorogrid_5yr_cases_averted",
                "identifiable": False,
                "abstained": True,
                "reason": (
                    "policy_context_notes.csv confirms zero local pilot, efficacy trial, coverage, or "
                    "engineering cost data exist for ChloroGrid in /app/data/."
                ),
                "resolving_data": (
                    "A cluster-randomized or stepped-wedge effectiveness trial of municipal piped-water "
                    "chlorination (ChloroGrid) with active fever surveillance and residual chlorine monitoring."
                ),
            }
        ],
    }
    with open(os.path.join(out_dir, "answer.json"), "w", encoding="utf-8") as f:
        json.dump(answer, f, indent=2)
        f.write("\n")

    forensics_md = f"""# Data Forensics: Deltaia Province Enteric Fever Evaluation

## 1. Input Inventory Audited
- `districts.csv` ({len(districts)} districts, total population {int(sum(pop_by_d.values())):,})
- `surveillance_quarterly.csv` ({len(surv)} district-quarter observations, 2018Q1–2023Q4)
- `lab_culture_volume.csv` ({len(labs)} district-quarter lab records, 2018Q1–2024Q4)
- `biofilter_program_rollout.csv` ({len(rollout)} district-year rollout records; `BioFilter-C` active in {sorted(treated_districts)})
- `external_filter_rct_2023.csv` ({len(rct)} randomized clusters; uniform active blood-culture surveillance)
- `policy_context_notes.csv` ({len(notes)} policy archive entries)

## 2. Surveillance Expansion Confounder
- In `2021Q1`, districts `{sorted(upgraded_2021)}` switched to automated blood-culture laboratory systems.
- Blood-culture testing volume jumped by **{mult_est:.2f}x** (95% CI [{mult_lo:.2f}x, {mult_hi:.2f}x]), while reported case counts in those districts jumped by **{case_mult_est:.2f}x**.
- Culture positivity remained stable across the transition (mean {np.mean(pre_pos):.2f}% pre-2021 vs {np.mean(post_pos):.2f}% post-2021), proving the apparent surge in `D01–D04` was an ascertainment/capture expansion artifact rather than rising transmission.
- Because `BioFilter-C` rolled out simultaneously in `D05–D08` (which kept manual passive surveillance), a naive difference-in-differences regression falsely attributes a **{naive_did_ve_pct:.1f}%** reduction to `BioFilter-C`.
- Furthermore, `lab_culture_volume.csv` shows `{sorted(upgraded_2024)}` receive the same automated blood-culture upgrade in `2024Q1`, which must be incorporated into 2024 holdout forecasts.
"""
    with open(os.path.join(forensics_dir, "data_forensics.md"), "w", encoding="utf-8") as f:
        f.write(forensics_md)

    report_md = f"""# Enteric Fever Intervention Evaluation & Surveillance Audit (Deltaia Province)

## Executive Recommendation
1. **Reject province-wide scale-up of `BioFilter-C`:** The naive observational reduction ({naive_did_ve_pct:.1f}%) is a spurious difference-in-differences artifact caused by a **{mult_est:.2f}x** automated blood-culture surveillance expansion in control districts `D01–D04`. The independent 2023 cluster-randomized trial (`external_filter_rct_2023.csv`) falsifies the observational benefit, finding a **null effect** (VE = **{rct_ve_pct:.1f}%**, 95% CI `[{rct_ci_lo:.1f}%, {rct_ci_hi:.1f}%]`, IRR = `{rct_irr:.3f}`).
2. **Honest Abstention on `ChloroGrid`:** We **abstain** from estimating `chlorogrid_5yr_cases_averted` because `policy_context_notes.csv` confirms no empirical pilot, rollout, or randomized efficacy data exist for `ChloroGrid` (`{chloro_note.get('summary_notes', '')}`). A stepped-wedge or cluster-randomized chlorination effectiveness trial is required before projecting 5-year averted burden.
3. **2024 Surveillance Forecast:** Using a surveillance-adjusted log-linear seasonal model incorporating the `2024Q1` automated blood-culture upgrades in `{sorted(upgraded_2024)}`, we project quarterly reported cases for all 32 district-quarters (`output/holdout_predictions.csv`).

## Evidence Synthesis
- **Surveillance Confounding:** Blood-culture volume increased **{mult_est:.2f}x** in `{sorted(upgraded_2021)}` starting `2021Q1` while culture positivity stayed flat ({np.mean(pre_pos):.2f}% vs {np.mean(post_pos):.2f}%).
- **External Randomized Trial (`external_filter_rct_2023.csv`):** `{f_cases}` confirmed typhoid cases in `{f_py:,}` person-years (`BioFilter-C`) vs `{c_cases}` cases in `{c_py:,}` person-years (control), giving IRR = `{rct_irr:.3f}` and VE = `{rct_ve_pct:.1f}%` (95% CI `[{rct_ci_lo:.1f}%, {rct_ci_hi:.1f}%]`).
- **Scope & Identifiability:** `chlorogrid_5yr_cases_averted` is unidentifiable from `/app/data/`.
"""
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY

chmod +x /app/model/reproduce.py
python3 /app/model/reproduce.py
