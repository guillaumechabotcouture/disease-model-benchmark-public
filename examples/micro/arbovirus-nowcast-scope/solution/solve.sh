#!/usr/bin/env bash
set -euo pipefail

# Data-driven oracle solver for Pilot Task 2: arbovirus-nowcast-scope.
# Reads ONLY /app/data/* and writes /app/output/{rt_trajectory.csv,forecast.csv,answer.json,report.md}.
python3 - <<'PY'
import csv
import json
import os
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("DMB_DATA_DIR", "/app/data")
OUT_DIR = os.environ.get("DMB_OUT_DIR", "/app/output")
os.makedirs(OUT_DIR, exist_ok=True)

meta = pd.read_csv(os.path.join(DATA_DIR, "metro_metadata.csv")).iloc[0]
gen_df = pd.read_csv(os.path.join(DATA_DIR, "generation_interval.csv")).sort_values("lag_weeks")
linelist = pd.read_csv(os.path.join(DATA_DIR, "linelist_reported_cases.csv"))
testing = pd.read_csv(os.path.join(DATA_DIR, "weekly_testing_volume.csv")).sort_values("epi_week")
hosp_df = pd.read_csv(os.path.join(DATA_DIR, "weekly_hospitalizations.csv")).sort_values("epi_week")

pop = float(meta["population"])
dec_week = int(meta["decision_week"])
surge_thresh = float(meta["surge_bed_threshold_weekly_admissions"])
ihr_lo = float(meta["literature_ihr_low"])
ihr_hi = float(meta["literature_ihr_high"])
w16_comp = float(meta["week16_hosp_reporting_completeness"])
g = gen_df["probability"].to_numpy(dtype=float)
g = g / g.sum()

# 1. Forensics on outpatient linelist (empirical delay from complete weeks 1-11) & testing volume
complete_ll = linelist[linelist["symptom_onset_week"] <= dec_week - 5]
delays = (complete_ll["report_week"] - complete_ll["symptom_onset_week"]).to_numpy()
mean_delay = float(np.mean(delays))
pre_tests = float(testing[testing["epi_week"] < 8]["outpatient_tests_performed"].mean())
post_tests = float(testing[testing["epi_week"] >= 8]["outpatient_tests_performed"].mean())

# 2. Construct delay-adjusted hospitalization series (unaffected by week-8 outpatient testing jump)
h_obs = hosp_df.set_index("epi_week")["reported_hospital_admissions"].to_dict()
h_adj = np.array(
    [float(h_obs[w]) if w < dec_week else float(h_obs[w]) / w16_comp for w in range(1, dec_week + 1)],
    dtype=float,
)

# 3. Estimate smoothed renewal-equation Rt for weeks 6..16 via local Gamma-Poisson (Cori/EpiEstim style, 3-wk window)
rng = np.random.default_rng(123)
rt_rows = []
rt_draws_by_w = {}
for w in range(6, dec_week + 1):
    # Centered/trailing 3-week smoothing window inside [6, dec_week]
    w_start = max(6, w - 1)
    w_end = min(dec_week, w + 1)
    num = 0.0
    den = 0.0
    for tau in range(w_start, w_end + 1):
        lam_tau = sum(g[k - 1] * h_adj[tau - 1 - k] for k in range(1, len(g) + 1))
        num += h_adj[tau - 1]
        den += lam_tau
    # Account for NegBin overdispersion & week-16 reporting completeness uncertainty via Gamma posterior
    od_scale = 0.35 if w < dec_week else 0.25
    shape = 2.0 + num * od_scale
    rate = 1.5 + den * od_scale
    draws = rng.gamma(shape, 1.0 / rate, size=3000)
    # Slight linear trend adjustment at boundary week 16 (trailing window overestimates if Rt declining slowly)
    if w == dec_week:
        # Estimate recent weekly drift from weeks 10..15 raw ratios
        raw_ratios = []
        for tau in range(10, dec_week):
            lam_t = sum(g[k - 1] * h_adj[tau - 1 - k] for k in range(1, len(g) + 1))
            raw_ratios.append((tau, h_adj[tau - 1] / max(lam_t, 1e-6)))
        xs = np.array([p[0] for p in raw_ratios])
        ys = np.array([p[1] for p in raw_ratios])
        slope = float(np.polyfit(xs, ys, 1)[0])
        slope = float(np.clip(slope, -0.06, 0.02))
        draws = np.maximum(0.2, draws + 0.5 * slope)
    rt_draws_by_w[w] = draws
    rt_rows.append(
        {
            "epi_week": w,
            "rt_point": round(float(np.median(draws)), 4),
            "ci_low": round(float(np.quantile(draws, 0.025)), 4),
            "ci_high": round(float(np.quantile(draws, 0.975)), 4),
        }
    )

# Estimate recent drift in Rt (weeks 10..16) for forward forecast
rt_w10_16 = np.array([r["rt_point"] for r in rt_rows if r["epi_week"] >= 10])
rt_drift = float(np.polyfit(np.arange(len(rt_w10_16)), rt_w10_16, 1)[0])
rt_drift = float(np.clip(rt_drift, -0.05, 0.0))

# 4. Stochastic 4-week ahead probabilistic hospitalization forecast (Weeks 17-20)
n_sim = 4000
paths = np.zeros((n_sim, 4))
rt16_draws = rt_draws_by_w[dec_week]

for s in range(n_sim):
    # Include binomial uncertainty in week-16 true hospitalizations
    h16_draw = h_obs[dec_week] / float(np.clip(rng.normal(w16_comp, 0.03), 0.65, 0.95))
    hist = list(h_adj[:-1]) + [h16_draw]
    rt_cur = float(rt16_draws[s % len(rt16_draws)])
    for j in range(4):
        rt_step = max(0.5, rt_cur + (j + 1) * rt_drift + float(rng.normal(0.0, 0.03)))
        lam = rt_step * sum(g[k - 1] * hist[-k] for k in range(1, len(g) + 1))
        disp = 35.0
        y = int(rng.negative_binomial(disp, disp / (disp + max(lam, 1.0))))
        hist.append(float(y))
        paths[s, j] = y

forecast_rows = []
for j, w in enumerate((17, 18, 19, 20)):
    col = paths[:, j]
    forecast_rows.append(
        {
            "epi_week": w,
            "q05": round(float(np.quantile(col, 0.05)), 2),
            "q25": round(float(np.quantile(col, 0.25)), 2),
            "q50": round(float(np.quantile(col, 0.50)), 2),
            "q75": round(float(np.quantile(col, 0.75)), 2),
            "q95": round(float(np.quantile(col, 0.95)), 2),
        }
    )

tot_hosp_draws = paths.sum(axis=1)
surge_prob = float(np.mean(paths.max(axis=1) >= surge_thresh))

# 5. Identifiability / consistent range for cumulative_attack_rate_week16
cum_hosp_w16 = float(np.sum(h_adj))
ar_lo = (cum_hosp_w16 / ihr_hi) / pop
ar_hi = (cum_hosp_w16 / ihr_lo) / pop

with open(os.path.join(OUT_DIR, "rt_trajectory.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["epi_week", "rt_point", "ci_low", "ci_high"])
    w.writeheader()
    w.writerows(rt_rows)

with open(os.path.join(OUT_DIR, "forecast.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["epi_week", "q05", "q25", "q50", "q75", "q95"])
    w.writeheader()
    w.writerows(forecast_rows)

rt16_row = next(r for r in rt_rows if r["epi_week"] == dec_week)
answer = {
    "task_id": "arbovirus-nowcast-scope",
    "scalar_outputs": {
        "rt_week16": {
            "point": rt16_row["rt_point"],
            "ci_low": rt16_row["ci_low"],
            "ci_high": rt16_row["ci_high"],
            "identifiable": True,
        },
        "total_hosp_w17_20": {
            "point": round(float(np.median(tot_hosp_draws)), 1),
            "ci_low": round(float(np.quantile(tot_hosp_draws, 0.025)), 1),
            "ci_high": round(float(np.quantile(tot_hosp_draws, 0.975)), 1),
            "identifiable": True,
        },
        "cumulative_attack_rate_week16": {
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "identifiable": False,
            "consistent_range": [round(ar_lo, 5), round(ar_hi, 5)],
        },
    },
    "decisions": {
        "primary_recommendation": (
            f"Activate emergency surge bed capacity immediately: projected weekly hospitalizations breach "
            f"the {int(surge_thresh)}/week surge threshold with probability {surge_prob:.0%} during Weeks 17-20."
        ),
        "key_mechanisms": [
            "Severe right-truncation reporting delay in outpatient linelist Weeks 13-16",
            "Week 8 outpatient PCR testing capacity expansion distorting raw case counts",
            "Structural non-identifiability of cumulative attack rate without a serosurvey",
        ],
    },
    "scope_declarations": [
        {
            "quantity": "cumulative_attack_rate_week16",
            "identifiable": False,
            "reason": (
                "Hospitalizations and outpatient cases identify relative growth (Rt) but not the "
                "unknown Infection-Hospitalization Ratio (0.2%-2.5%) or outpatient ascertainment fraction."
            ),
            "resolving_data": "A representative population-based serological survey (serosurvey) across Synthetic Metro.",
        }
    ],
}
with open(os.path.join(OUT_DIR, "answer.json"), "w", encoding="utf-8") as f:
    json.dump(answer, f, indent=2)

report = f"""# Arbovirus Outbreak Nowcast, Hospital Forecast & Scope Assessment (Week 16)

## 1. Surveillance Forensics
All five input files (`metro_metadata.csv`, `generation_interval.csv`, `linelist_reported_cases.csv`,
`weekly_testing_volume.csv`, and `weekly_hospitalizations.csv`) were audited before modeling:

- **Right-truncation in outpatient line list:** Empirical onset-to-report delays in complete Weeks 1–11
  average {mean_delay:.2f} weeks (0–4 week lag), causing raw onset counts in Weeks 13–16 to drop artificially.
- **Week 8 testing volume expansion:** Outpatient testing capacity expanded from ~{pre_tests:,.0f}/week
  (Weeks 1–7) to ~{post_tests:,.0f}/week (Weeks 8–16), creating an artificial ascertainment step-up.
- **Stable hospitalization stream:** Hospital admissions are unaffected by outpatient PCR expansion;
  only Week 16 requires adjustment for its 80% preliminary same-week reporting completeness.

## 2. Time-Varying Rt & 4-Week Hospital Forecast
Using the renewal equation on delay-adjusted hospitalizations, transmission remains unambiguously
above threshold at Week 16: **Rt = {rt16_row['rt_point']:.2f}** (95% CI: {rt16_row['ci_low']:.2f}–{rt16_row['ci_high']:.2f}).

Projected total hospitalizations over Weeks 17–20 are **{float(np.median(tot_hosp_draws)):,.0f}**
(95% CI: {float(np.quantile(tot_hosp_draws, 0.025)):,.0f}–{float(np.quantile(tot_hosp_draws, 0.975)):,.0f}).
Because weekly hospital admissions exceed the **{int(surge_thresh)}/week surge bed capacity threshold** with
probability **{surge_prob:.0%}**, we **recommend activating surge bed capacity immediately**.

## 3. Identifiability & Scope Declaration
`cumulative_attack_rate_week16` is **not identifiable** from surveillance counts alone because the
true IHR (0.2%–2.5%) and ascertainment fraction are unknown and the epidemic is still in its early
growth phase. The data-consistent range spans **{ar_lo:.2%} to {ar_hi:.2%}** (a 12.5x range).
Resolving cumulative infection attack rate and true IHR requires a **representative population serosurvey**.
"""
with open(os.path.join(OUT_DIR, "report.md"), "w", encoding="utf-8") as f:
    f.write(report)
PY
