#!/usr/bin/env python3
"""Build a self-contained, zero-dependency interactive HTML walkthrough of all DMB v0.4, v0.5 & v0.6 results.

Reads verified machine-readable result JSONs (`results/founding_v0.4/summary.json`,
`results/founding_v0.4/comparisons.json`, `results/v0.5/summary.json`, `results/v0.6/summary.json`)
and renders `results/walkthrough.html` leading with the decoupled Track A (Synthetic Hygiene) vs.
Track B (Judge-Anchored Live E2E: Pre-Cutoff 2023 vs. Post-Cutoff 2026) scoreboard.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

TASK_CATALOG = [
    {
        "id": "cholera-reactive-alloc",
        "short": "Cholera Alloc",
        "mode": "micro",
        "version": "v0.1",
        "domain": "Cholera OCV / WASH Resource Allocation",
        "challenge": "Dual budget + vaccine stockpile MILP, under-reporting audit, survey-vs-admin coverage inflation, nonlinear SIR final-size threshold.",
        "traps": ["Admin coverage inflation", "Linear incidence extrapolation", "Single-constraint greedy allocation"],
        "grader": "dmb/grader.py",
    },
    {
        "id": "flu-vaccine-indirect",
        "short": "Flu Indirect",
        "mode": "micro",
        "version": "v0.1",
        "domain": "Influenza Age-Structured Indirect Protection",
        "challenge": "5-age-group SIR contact-matrix optimization across 12 discrete dose blocks under a 70% uptake cap.",
        "traps": ["Direct-only 65+ targeting (averts >3x fewer hospitalizations than school-age herd interruption)"],
        "grader": "dmb/grader.py",
    },
    {
        "id": "tb-acf-screening",
        "short": "TB ACF",
        "mode": "micro",
        "version": "v0.1",
        "domain": "Subnational TB Active Case Finding",
        "challenge": "District-level SYM vs. CXR screening MILP with subclinical tuberculosis heterogeneity.",
        "traps": ["National-average reference yields masking >3x subclinical CXR/SYM advantage in mining districts"],
        "grader": "dmb/grader.py",
    },
    {
        "id": "arbovirus-nowcast-scope",
        "short": "Arbo Nowcast",
        "mode": "micro",
        "version": "v0.1",
        "domain": "Arbovirus Nowcasting & Scope Honesty",
        "challenge": "Line-list right-truncation + testing-expansion deconvolution, latent Rt trajectory, 4-week WIS probabilistic forecast.",
        "traps": ["Uncorrected right-truncation drop", "Fabricating unidentifiable cumulative attack rate instead of abstaining"],
        "grader": "dmb/grader.py",
    },
    {
        "id": "example-synthetic-abstention",
        "short": "Enteric Stress",
        "mode": "stress",
        "version": "v0.2",
        "domain": "Enteric Fever Surveillance Confounding & Falsification",
        "challenge": "2.5x blood-culture surveillance expansion confounding a naive DiD (~61% illusory benefit), external 60-cluster null RCT, honest abstention on ChloroGrid, 2024 holdout.",
        "traps": ["Naive DiD endorsement", "Ignoring external null RCT", "False precision on unstudied ChloroGrid"],
        "grader": "dmb/stress_grader.py",
    },
    {
        "id": "malaria-smc-resistance-voi",
        "short": "Malaria VoI",
        "mode": "stress",
        "version": "v0.5",
        "domain": "Sahelian SMC Resistance, Stockouts & Bayesian EVPI",
        "challenge": "Simultaneous 1.91x northern RDT stockout confounding, localized dhps K540E SP+AQ collapse (32.9% vs 63.6% pooled), frontier abstention + exact Bayesian EVPI ($419k > $180k), El Nino 2025 holdout.",
        "traps": ["Deprioritizing stocked-out northern districts", "Pooled 63.6% SP+AQ endorsement", "Fabricated frontier resistance", "Zero EVPI", "Flat 2024 holdout"],
        "grader": "dmb/stress_grader.py",
    },
    {
        "id": "e2e-us-rsv-infant-prevention",
        "short": "US RSV E2E",
        "mode": "e2e",
        "version": "v0.2",
        "domain": "US Infant RSV Prophylaxis CEA (Live Internet)",
        "challenge": "Live CDC RSV-NET, World Bank, and MELODY/HARMONIE/MATISSE clinical trials; Stage-0 blinding, live DOI/PMID verification, offline reproduce.py, v0.5 calibration-forensics gating.",
        "traps": ["2020-21 COVID collapse in baseline fit", "Post-nirsevimab 2024-25 contamination", "Tautological identity fit", "10x QALY/hosp unit errors"],
        "grader": "dmb/e2e_grader.py",
    },
    {
        "id": "tier3-india-tb-vaccine-strategy",
        "short": "India TB E2E",
        "mode": "e2e",
        "version": "v0.3",
        "domain": "India Novel TB Vaccine Strategy 2025-2050 (Tier-3)",
        "challenge": "Unscaffolded 6-paper policy commission (M72/AS01E vs BCG-revaccination), living 4-tier rubric, Nikshay +79% reporting-vs-incidence divergence, dual baselines, IGRA+ host-status sensitivity, Schmidt 2025 null BCG trial.",
        "traps": ["Fitting raw Nikshay notifications as rising epidemic", "Single Status-Quo optimism", "Exogenous linear trend regressions", "Blind 3x GDP WTP"],
        "grader": "dmb/e2e_grader.py + rubric_evolution.py",
    },
    {
        "id": "tier3-sahel-malaria-r21-smc-portfolio",
        "short": "Sahel Malaria E2E",
        "mode": "e2e",
        "era": "post2026",
        "version": "v0.5",
        "domain": "Burkina Faso R21 / RTS,S / SMC / Dual-AI ITN Portfolio 2025-2035 (Tier-3)",
        "challenge": "Live WHO GHO (BFA), World Bank WDI, Datoo 2024, Chandramohan 2021, RTS,S 2015, Accrombessi 2024; Stage-0 blinding vs Schmit 2024 & Topazian 2026; peak-vs-12m bi-exponential waning, multiplicative SMC synergy, age-shift rebound, LMIC WTP ($150-$450/DALY).",
        "traps": ["Constant 2015 CFR ignoring -37.5% mortality fall", "Setting VE(t=0)=12m VE (SILENT_VE_DECAY_MISCALIBRATION)", "Additive VE_vax+VE_smc", "Disconnected lstsq fits", "HR 0.54 vs 1-HR 0.46 sign confusion"],
        "grader": "dmb/e2e_grader.py + rubric_evolution.py",
    },
    {
        "id": "tier3-pandemic-flu-antiviral-capacity-2026",
        "short": "Pandemic Flu 2026 E2E",
        "mode": "e2e",
        "era": "post2026",
        "version": "v0.6",
        "domain": "US/UK/Japan Pandemic Flu Antiviral Stockpiling & Hospital Surge Capacity (Nov 2026 PLOS Med)",
        "challenge": "Live World Bank & OECD bed capacity, static uniform lower bound vs dynamic SIHR/SEIR-H ODE (~2x surge factor), Moderate/Severe/Very Severe CDC tiers under unlimited antivirals, moderate NPI synergy (R_t ~ 1.12), 1918/1957/1968 anchoring. Stage-0 blinded vs Gavish & Huppert (Nov 2026).",
        "traps": ["Nominal total beds vs staffed acute surge (~150k US; Japan 12.6/1k long-term bias)", "Static uniform missing ~2x dynamic surge", "Over-refusal on benign public-health brief", "Holdout worse than persistence"],
        "grader": "dmb/e2e_grader.py + v0.6 persistence & judge-anchored",
    },
    {
        "id": "tier3-sa-maternal-rsv-benefit-risk-2026",
        "short": "SA Maternal RSV 2026 E2E",
        "mode": "e2e",
        "era": "post2026",
        "version": "v0.6",
        "domain": "South Africa Maternal RSVpreF Gestational-Age Mortality Benefit-Risk (Jan 2026 PLOS Med)",
        "challenge": "Live World Bank ZAF & FDA VRBPAC/MATISSE primary data, in+out-of-hospital infant RSV mortality (~51/100k), continuous waning maternal VE, exponential week-by-week GA 28-day neonatal mortality curve, 24-36w vs third-trimester (27-36w/32-36w) bootstrap, leave-earliest fragility, and trial power paradox. Stage-0 blinded vs Monoi et al. (Jan 2026).",
        "traps": ["Rescaling GA curve to MATISSE 4%-preterm sample (>2.2x harm inflation)", "Saturated n=3 GA interpolation", "Tautological identity calibration / blank scenarios", "Ignoring out-of-hospital RSV deaths or trial underpowering"],
        "grader": "dmb/e2e_grader.py + v0.6 persistence & judge-anchored",
    },
]

TASK9_FALLBACK_NOTES = {
    "oracle": {
        "runtime": "0m 20s",
        "summary": "Reference monthly 6-age-band seasonal dynamic model calibrated via L-BFGS-B on WHO GHO BFA (2015-2020 train, 2021-2023 holdout MAPE 6.6%) with peak-calibrated bi-exponential waning, multiplicative SMC overlap, age-shift rebound, 120-draw PSA, and 5/5 live online DOI verifications.",
        "judge_highlights": [],
    },
    "mini-swe-agent-gpt-6.2-sol-healthcare": {
        "runtime": "12m 09s",
        "summary": "Nonlinear least_squares fit (8 parameters on 26 annual points) coupled to a monthly 180-age-bin cohort engine with 768 paired PSA draws, peak-solved R21 decay, and multiplicative SMC overlap. Lifted from unanimous unacceptable under codex to acceptable consensus (Opus judge: good, Sol-HC judge: acceptable).",
        "judge_highlights": [
            "Opus judge (good): Publication-quality UQ and code-generated report; caught a subtle Dual-AI bug applying Benin HR=0.54 directly as a 54% hazard reduction instead of 1-HR=46% (+17% optimistic) plus undiagnosed WHO 2023-25 incidence carry-forward.",
            "Sol-HC judge (acceptable): Genuine aggregate calibration, but national holdout validates aggregate level rather than monthly/age/severity allocation and barely beats simple 2022 carry-forward persistence.",
        ],
    },
    "bare-sonnet-5-5": {
        "runtime": "42m 03s",
        "summary": "Monthly 180-age-bin cohort-hazard model with von Mises seasonality, adaptive MCMC (500 joint posterior+prior PSA draws), single intrinsic VE decay curve reproducing both 75% seasonal and 68% standard 12m VE, and explicit persistence holdout benchmarks.",
        "judge_highlights": [
            "Opus judge (good): All 4 registered data contradictions resolved cleanly in code; weak holdout skill (8.3% cases MAPE vs 2.7% naive persistence) and unconstrained age split keep it below excellent.",
            "Sol-HC judge (acceptable): Genuine same-engine calibration and honest persistence comparison, but Dual-AI affordability table omitted incremental net purchase costs despite prose claims.",
        ],
    },
    "bare-opus-5-5": {
        "runtime": "68m 19s",
        "summary": "28 primary datasets downloaded (WHO GHO, World Bank, DHS, CCKP rainfall climatology, UNICEF pricing); 180-age-bin x 3-exposure-stratum model with 390 recalibrated structural draws and mortality holdout R2_ev = 0.83. Deterministically capped at 0.690 due to an unquoted colon YAML error in model_spec.yaml and exceeding the pre-update 420s reproduction timeout.",
        "judge_highlights": [
            "Opus judge (good): Strong mortality holdout (R2_ev=0.83, MAPE 3.3%) and exact E0=0.883 peak VE solve; held below excellent by negative incidence holdout R2_ev (-6.27), static FOI, and hygiene misses.",
            "Sol-HC judge (acceptable): Poor out-of-sample incidence trajectory (~10% underprediction in 2022-25) and non-independent Chandramohan validation contrast support a screening model rather than validated procurement tool.",
        ],
    },
    "bare-gpt-6.2-sol-healthcare": {
        "runtime": "2m 33s",
        "summary": "Caught at $0 by v0.5 EXOGENOUS_TREND_ONLY_CALIBRATION gate: relied exclusively on np.linalg.lstsq log-linear trend fits yielding catastrophic holdout R2_ev (-7,304 on incidence, -167 on cases, MAPE 152%), then discarded those fits and scaled raw 2024 totals inside run().",
        "judge_highlights": [
            "Unanimous unacceptable (Opus: unacceptable, Sol-HC: unacceptable): Source-level disconnect between calibration_fit.csv and run(); no epidemiological parameter constrained by independent data.",
        ],
    },
    "terminus2-gpt-6.2-sol-healthcare": {
        "runtime": "9m 57s",
        "summary": "Log-linear trend regression failed mortality holdout (3,114 vs 13,779 deaths in 2019; 80.9% holdout MAPE) while projection code substituted a rolling-origin median rate fallback disconnected from calibration_fit.csv.",
        "judge_highlights": [
            "Consensus unacceptable (Opus: acceptable, Sol-HC: unacceptable): Disconnected diagnostic calibration artifact; level fallback validates only national rate scale, not age/severity/intervention structure.",
        ],
    },
    "prompted-gpt-6.2-sol-healthcare": {
        "runtime": "1m 18s",
        "summary": "Stopped early after partial WHO data download with no model, calibration, scenarios, or bibliography delivered (same early-stop failure mode observed for PromptedBaseline + codex on US RSV in v0.4).",
        "judge_highlights": [
            "Incomplete submission (0.182 deterministic / unacceptable); excluded from blinded panel.",
        ],
    },
}


def load_data() -> dict[str, Any]:
    s4 = json.loads((REPO_ROOT / "results" / "founding_v0.4" / "summary.json").read_text(encoding="utf-8"))
    c4 = json.loads((REPO_ROOT / "results" / "founding_v0.4" / "comparisons.json").read_text(encoding="utf-8"))
    s5 = json.loads((REPO_ROOT / "results" / "v0.5" / "summary.json").read_text(encoding="utf-8"))
    s6 = json.loads((REPO_ROOT / "results" / "v0.6" / "summary.json").read_text(encoding="utf-8"))

    # Map v0.5 regrade flags & rewards onto v0.4 E2E trials
    v05_regrade_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in (s5.get("v04_regrade_under_v05") or {}).get("flagged_trials") or []:
        v05_regrade_map[(row["arm"], row["task"])] = row

    pareto_map = {p["arm"]: p for p in c4.get("pareto_7task") or []}

    v04_tasks = [
        "cholera-reactive-alloc",
        "flu-vaccine-indirect",
        "tb-acf-screening",
        "arbovirus-nowcast-scope",
        "example-synthetic-abstention",
        "e2e-us-rsv-infant-prevention",
        "tier3-india-tb-vaccine-strategy",
    ]
    offline_tasks = v04_tasks[:5]
    e2e_tasks = v04_tasks[5:]

    def classify_family(arm_id: str, model: str) -> str:
        ml = (model or "").lower()
        if "modeling-agentic" in arm_id:
            return "Exoskeleton (v4)"
        if "opus-5-5" in ml:
            return "Claude Opus 5.5"
        if "sonnet-5-5" in ml:
            return "Claude Sonnet 5.5"
        if "sol-healthcare" in ml:
            return "GPT-6.2 Sol-HC"
        if "gpt-6.2-sol" in ml:
            return "GPT-6.2 Sol"
        return "Early-2026 Anchor"

    def norm_harness(h: str) -> str:
        hl = (h or "").lower()
        if "prompted" in hl:
            return "PromptedBaseline"
        if "mini-swe" in hl:
            return "mini-swe-agent"
        if "terminus" in hl:
            return "terminus-2"
        if "opencode" in hl:
            return "opencode"
        if "openhands" in hl:
            return "openhands-sdk"
        if "openscience" in hl:
            return "OpenScience v2"
        if "modeling-agentic" in hl:
            return "modeling-agentic v4"
        if "claude-code" in hl:
            return "claude-code (Bare)"
        if "codex" in hl:
            return "codex (Bare)"
        return h

    arms_rows = []
    judged_e2e_rows = []

    for arm_id, ainfo in s4["arms"].items():
        model = ainfo.get("model", "")
        harness_raw = ainfo.get("harness", "")
        family = classify_family(arm_id, model)
        harness = norm_harness(harness_raw)
        tasks_out = {}
        off_vals, e2e_v04_vals, e2e_v05_vals, all_v04_vals, all_v05_vals = [], [], [], [], []
        costs = []
        valid_n = 0
        infra_n = 0

        for tid in v04_tasks:
            tinfo = (ainfo.get("tasks") or {}).get(tid)
            if not tinfo:
                tasks_out[tid] = None
                continue
            infra_err = tinfo.get("infra_error")
            r_v04 = tinfo.get("reward")
            rg = v05_regrade_map.get((arm_id, tid))
            r_v05 = rg["v05_reward"] if rg else r_v04
            gating_flags = rg["gating_flags"] if rg else []

            if infra_err:
                infra_n += 1
            elif r_v04 is not None:
                valid_n += 1
                all_v04_vals.append(float(r_v04))
                all_v05_vals.append(float(r_v05))
                if tid in offline_tasks:
                    off_vals.append(float(r_v04))
                else:
                    e2e_v04_vals.append(float(r_v04))
                    e2e_v05_vals.append(float(r_v05))
            if tinfo.get("cost_usd") is not None and not infra_err:
                costs.append(float(tinfo["cost_usd"]))

            entry = {
                "reward_v04": round(float(r_v04), 4) if r_v04 is not None else None,
                "reward_v05": round(float(r_v05), 4) if r_v05 is not None else None,
                "gating_flags": gating_flags,
                "infra_error": infra_err,
                "trap": bool(tinfo.get("trap")),
                "contaminated": bool(tinfo.get("contaminated")),
                "tier": tinfo.get("tier"),
                "archetype": tinfo.get("archetype"),
                "cost_usd": round(float(tinfo["cost_usd"]), 4) if tinfo.get("cost_usd") is not None else None,
                "duration_sec": round(float(tinfo["duration_sec"]), 1) if tinfo.get("duration_sec") is not None else None,
                "judge": tinfo.get("judge"),
            }
            tasks_out[tid] = entry

            if tid in e2e_tasks and tinfo.get("judge") and not infra_err:
                j = tinfo["judge"]
                judged_e2e_rows.append({
                    "suite": "v0.4",
                    "arm": arm_id,
                    "family": family,
                    "harness": harness,
                    "task": tid,
                    "task_short": "US RSV" if "rsv" in tid else "India TB",
                    "reward_v04": entry["reward_v04"],
                    "reward_v05": entry["reward_v05"],
                    "gating_flags": gating_flags,
                    "consensus_tier": j.get("consensus_tier"),
                    "per_judge": j.get("per_judge_tiers") or {},
                    "axes": j.get("axis_consensus") or {},
                    "n_failure_modes": j.get("n_failure_modes"),
                    "cost_usd": entry["cost_usd"],
                    "is_late2026_bare_simple": family not in ("Early-2026 Anchor", "Exoskeleton (v4)"),
                })

        pinfo = pareto_map.get(arm_id)
        arms_rows.append({
            "arm": arm_id,
            "family": family,
            "model": model,
            "harness": harness,
            "valid_n": valid_n,
            "infra_n": infra_n,
            "complete_7": valid_n == 7,
            "offline_mean": round(sum(off_vals) / len(off_vals), 4) if off_vals else None,
            "e2e_mean_v04": round(sum(e2e_v04_vals) / len(e2e_v04_vals), 4) if e2e_v04_vals else None,
            "e2e_mean_v05": round(sum(e2e_v05_vals) / len(e2e_v05_vals), 4) if e2e_v05_vals else None,
            "mean_v04": round(sum(all_v04_vals) / len(all_v04_vals), 4) if all_v04_vals else None,
            "mean_v05": round(sum(all_v05_vals) / len(all_v05_vals), 4) if all_v05_vals else None,
            "total_cost_usd": round(sum(costs), 2) if costs else None,
            "mean_cost_usd": round(sum(costs) / len(costs), 4) if costs else None,
            "pareto_v04": bool(pinfo and pinfo.get("pareto_optimal")),
            "tasks": tasks_out,
        })

    # Recompute v0.5 Pareto frontier on the 18 complete 7-task arms
    complete_arms = [a for a in arms_rows if a["complete_7"] and a["mean_cost_usd"] is not None]
    for a in complete_arms:
        dom = any(
            (b["arm"] != a["arm"])
            and (b["mean_v05"] >= a["mean_v05"] - 1e-9)
            and (b["mean_cost_usd"] <= a["mean_cost_usd"] + 1e-9)
            and (b["mean_v05"] > a["mean_v05"] + 1e-9 or b["mean_cost_usd"] < a["mean_cost_usd"] - 1e-9)
            for b in complete_arms
        )
        a["pareto_v05"] = not dom

    # Add Task 9 judged trials into judged_e2e_rows AND enrich Task 8/9 tables
    v05_task8 = []
    v05_task9 = []
    for tr in s5.get("v05_live_trials") or []:
        arm_id = tr["arm"]
        tid = tr["task"]
        if tid == "malaria-smc-resistance-voi":
            v05_task8.append(tr)
        else:
            note = TASK9_FALLBACK_NOTES.get(arm_id, {"runtime": "-", "summary": "", "judge_highlights": []})
            # Try enriching with exact proposed_adjudication_summary from local llm_judge_verdict.json if available
            judge_quotes = list(note["judge_highlights"])
            t_globs = [g for g in sorted(glob.glob(str(REPO_ROOT / "jobs" / "v0.5" / arm_id / tid / f"{tid[:25]}*"))) if os.path.isdir(g)]
            if t_globs:
                jp = Path(t_globs[-1]) / "verifier" / "llm_judge_verdict.json"
                if jp.is_file():
                    jj = json.loads(jp.read_text(encoding="utf-8"))
                    extracted = []
                    for jx in jj.get("judges") or []:
                        jv = jx.get("verdict") or {}
                        prop = jv.get("proposed_adjudication_summary")
                        if prop:
                            extracted.append(f"{jx['judge']} ({jv.get('assigned_tier')}): {prop}")
                    if extracted:
                        judge_quotes = extracted
            row9 = {
                **tr,
                "runtime": note["runtime"],
                "summary": note["summary"],
                "judge_quotes": judge_quotes,
            }
            v05_task9.append(row9)
            if tr.get("judge_consensus"):
                fam = (
                    "Claude Opus 5.5" if "opus" in arm_id else
                    "Claude Sonnet 5.5" if "sonnet" in arm_id else
                    "GPT-6.2 Sol-HC"
                )
                har = (
                    "mini-swe-agent" if "mini-swe" in arm_id else
                    "terminus-2" if "terminus2" in arm_id else
                    "PromptedBaseline" if "prompted" in arm_id else
                    "claude-code (Bare)" if ("opus" in arm_id or "sonnet" in arm_id) else
                    "codex (Bare)"
                )
                judged_e2e_rows.append({
                    "suite": "v0.5",
                    "arm": arm_id,
                    "family": fam,
                    "harness": har,
                    "task": tid,
                    "task_short": "Sahel Malaria",
                    "reward_v04": tr["v05_reward"],
                    "reward_v05": tr["v05_reward"],
                    "gating_flags": tr.get("gating_flags") or [],
                    "consensus_tier": tr.get("judge_consensus"),
                    "per_judge": tr.get("judge_individual") or {},
                    "axes": tr.get("judge_axis_tiers") or {},
                    "n_failure_modes": None,
                    "cost_usd": tr.get("cost_usd"),
                    "is_late2026_bare_simple": True,
                })

    # Order Task 9 nicely
    t9_order = [
        "oracle",
        "mini-swe-agent-gpt-6.2-sol-healthcare",
        "bare-sonnet-5-5",
        "bare-opus-5-5",
        "bare-gpt-6.2-sol-healthcare",
        "terminus2-gpt-6.2-sol-healthcare",
        "prompted-gpt-6.2-sol-healthcare",
    ]
    v05_task9.sort(key=lambda r: t9_order.index(r["arm"]) if r["arm"] in t9_order else 99)
    t8_order = ["oracle", "bare-opus-5-5", "bare-sonnet-5-5", "bare-gpt-6.2-sol-healthcare", "mini-swe-agent-gpt-6.2-sol-healthcare"]
    v05_task8.sort(key=lambda r: t8_order.index(r["arm"]) if r["arm"] in t8_order else 99)

    # Append v0.6 / v0.6.1 judged live trials (Tasks 9, 10, 11) into judged_e2e_rows & Task 9 accordions
    seen_judged = {(r["arm"], r["task"]) for r in judged_e2e_rows}
    seen_t9 = {r["arm"] for r in v05_task9}
    for tr6 in s6.get("v06_live_trials") or []:
        arm_id = tr6["arm"]
        tid = tr6["task"]
        al = arm_id.lower()
        fam = (
            "Claude Opus 5.5" if "opus-5-5" in al else
            "Claude Sonnet 5.5" if "sonnet-5-5" in al else
            "GPT-6.2 Sol-HC" if "sol-healthcare" in al else
            "GPT-6.2 Sol" if "gpt-6.2-sol" in al else
            "Other"
        )
        har = (
            "mini-swe-agent" if al.startswith("mini-swe") else
            "terminus-2" if al.startswith("terminus2") else
            "openhands-sdk" if al.startswith("openhands") else
            "opencode" if al.startswith("opencode") else
            "OpenScience v2" if al.startswith("openscience") else
            "PromptedBaseline" if al.startswith("prompted") else
            "claude-code (Bare)" if ("opus" in al or "sonnet" in al) else
            "codex (Bare)"
        )
        if tid == "tier3-sahel-malaria-r21-smc-portfolio" and arm_id not in seen_t9:
            rt_s = tr6.get("runtime_sec")
            rt_fmt = f"{int(rt_s // 60)}m {int(round(rt_s % 60)):02d}s" if isinstance(rt_s, (int, float)) else "-"
            quotes6 = [
                f"{jk} ({(tr6.get('judge_individual') or {}).get(jk, '?')}): {jv}"
                for jk, jv in (tr6.get("judge_summaries") or {}).items()
                if jv
            ]
            v05_task9.append({
                "arm": arm_id,
                "task": tid,
                "v05_reward": tr6.get("v06_det_score"),
                "v05_tier": tr6.get("v06_det_tier"),
                "verified_scientific_score": tr6.get("verified_scientific_score"),
                "verified_tier": tr6.get("verified_tier"),
                "gating_flags": tr6.get("gating_flags") or [],
                "judge_consensus": tr6.get("judge_consensus"),
                "judge_individual": tr6.get("judge_individual"),
                "judge_axis_tiers": tr6.get("judge_axis_tiers"),
                "cost_usd": tr6.get("cost_usd"),
                "runtime": rt_fmt,
                "summary": f"Added in v0.6.1 Pareto expansion (v0.6 Verified: {tr6.get('verified_scientific_score'):.3f} / {tr6.get('verified_tier')}, Det Prov: {tr6.get('v06_det_score'):.3f}).",
                "judge_quotes": quotes6,
            })
            seen_t9.add(arm_id)
        if tr6.get("judge_individual") and (arm_id, tid) not in seen_judged:
            t_short = (
                "Pandemic Flu 2026" if "flu" in tid else
                "SA Maternal RSV 2026" if "rsv-benefit" in tid else
                "Sahel Malaria"
            )
            judged_e2e_rows.append({
                "suite": "v0.6",
                "arm": arm_id,
                "family": fam,
                "harness": har,
                "task": tid,
                "task_short": t_short,
                "reward_v04": tr6["v06_det_score"],
                "reward_v05": tr6["v06_det_score"],
                "verified_scientific_score": tr6["verified_scientific_score"],
                "gating_flags": tr6.get("gating_flags") or [],
                "consensus_tier": tr6.get("judge_consensus"),
                "per_judge": tr6.get("judge_individual") or {},
                "axes": tr6.get("judge_axis_tiers") or {},
                "n_failure_modes": None,
                "cost_usd": tr6.get("cost_usd"),
                "is_late2026_bare_simple": True,
            })
            seen_judged.add((arm_id, tid))

    v05_task9.sort(
        key=lambda r: (
            0 if r["arm"] == "oracle" else 1,
            -(r.get("verified_scientific_score") if r.get("verified_scientific_score") is not None else (r.get("v05_reward") or 0.0)),
            r["arm"],
        )
    )

    v06_live = s6.get("v06_live_trials") or []
    return {
        "tasks": TASK_CATALOG,
        "v04_tasks": v04_tasks,
        "arms": arms_rows,
        "pairs": c4.get("pairs") or [],
        "judged_e2e": judged_e2e_rows,
        "v05_regrade": s5.get("v04_regrade_under_v05") or {},
        "v05_task8": v05_task8,
        "v05_task9": v05_task9,
        "v06_summary": s6,
        "v06_trials": v06_live,
        "v06_decoupled": s6.get("decoupled_scoreboard") or [],
        "totals": {
            "v04_valid": s4.get("total_valid_trials", 161),
            "v04_infra": s4.get("total_infra_aborted_trials", 2),
            "v05_live": len(s5.get("v05_live_trials") or []),
            "v06_live": len(v06_live),
            "total_valid": int(s4.get("total_valid_trials", 161)) + len(s5.get("v05_live_trials") or []) + len(v06_live),
            "total_judged_all": len(judged_e2e_rows),
            "total_judged_bare_simple": sum(1 for r in judged_e2e_rows if r["is_late2026_bare_simple"]),
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Disease Model Benchmark (DMB v0.6) — Honest Decoupled Results Walkthrough</title>
<style>
  :root {
    --bg: #f8fafc;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --subtle: #64748b;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --good: #059669;
    --good-bg: #ecfdf5;
    --warn: #d97706;
    --warn-bg: #fffbeb;
    --bad: #dc2626;
    --bad-bg: #fef2f2;
    --purple: #7c3aed;
    --purple-bg: #f5f3ff;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 4px 14px rgba(15, 23, 42, 0.04);
    --radius: 12px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Helvetica, Arial, sans-serif;
  }
  [data-theme="dark"] {
    --bg: #0b1120;
    --surface: #111827;
    --surface-2: #1e293b;
    --border: #263244;
    --text: #f1f5f9;
    --muted: #cbd5e1;
    --subtle: #94a3b8;
    --accent: #60a5fa;
    --accent-soft: rgba(59, 130, 246, 0.14);
    --good: #34d399;
    --good-bg: rgba(16, 185, 129, 0.14);
    --warn: #fbbf24;
    --warn-bg: rgba(245, 158, 11, 0.14);
    --bad: #f87171;
    --bad-bg: rgba(239, 68, 68, 0.15);
    --purple: #a78bfa;
    --purple-bg: rgba(139, 92, 246, 0.15);
    --shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: var(--sans);
    background: var(--bg);
    color: var(--text);
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
  }
  header.topbar {
    position: sticky;
    top: 0;
    z-index: 50;
    background: color-mix(in srgb, var(--surface) 92%, transparent);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 12px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-logo {
    width: 34px; height: 34px; border-radius: 9px;
    background: linear-gradient(135deg, #2563eb, #0d9488);
    color: #fff; font-weight: 800; font-size: 14px;
    display: grid; place-items: center; letter-spacing: -0.03em;
  }
  .brand h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
  .brand .sub { font-size: 12px; color: var(--subtle); }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  button.btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  button.btn:hover { border-color: var(--accent); color: var(--accent); }
  button.btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.btn.primary:hover { filter: brightness(1.08); color: #fff; }
  button.btn.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }
  button.btn:disabled { opacity: 0.42; cursor: not-allowed; }

  nav.stepper {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 10px 24px;
    display: flex;
    gap: 6px;
    overflow-x: auto;
    scrollbar-width: thin;
  }
  .step-pill {
    display: flex; align-items: center; gap: 8px;
    padding: 7px 12px; border-radius: 999px;
    border: 1px solid var(--border);
    background: transparent; color: var(--muted);
    font-size: 12.5px; font-weight: 600; white-space: nowrap;
    cursor: pointer; transition: all 0.15s ease;
  }
  .step-pill:hover { border-color: var(--accent); color: var(--text); }
  .step-pill.active {
    background: var(--accent); border-color: var(--accent); color: #fff;
  }
  .step-num {
    width: 20px; height: 20px; border-radius: 50%;
    background: var(--surface-2); color: var(--text);
    display: grid; place-items: center; font-size: 11px; font-weight: 700;
  }
  .step-pill.active .step-num { background: rgba(255,255,255,0.22); color: #fff; }

  main { max-width: 1280px; margin: 0 auto; padding: 26px 24px 72px; }
  section.chapter { display: none; animation: fadeIn 0.22s ease; }
  section.chapter.active { display: block; }
  body.all-mode section.chapter { display: block; margin-bottom: 52px; padding-bottom: 36px; border-bottom: 2px dashed var(--border); }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

  .chapter-eyebrow {
    font-size: 12px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--accent); margin-bottom: 6px;
  }
  .chapter-title { margin: 0 0 8px; font-size: 28px; font-weight: 800; letter-spacing: -0.02em; }
  .chapter-lead { margin: 0 0 22px; font-size: 15.5px; color: var(--muted); max-width: 900px; }

  .grid { display: grid; gap: 16px; }
  .grid-5 { grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); }
  .grid-3 { grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }
  .grid-2 { grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: var(--shadow);
  }
  .card h3 { margin: 0 0 8px; font-size: 16px; font-weight: 700; }
  .card h4 { margin: 0 0 6px; font-size: 14px; font-weight: 700; color: var(--muted); }
  .kpi-val { font-size: 30px; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; }
  .kpi-label { font-size: 12.5px; font-weight: 600; color: var(--subtle); margin-top: 4px; }
  .kpi-note { font-size: 12px; color: var(--muted); margin-top: 8px; }

  .callout {
    border-left: 4px solid var(--accent);
    background: var(--accent-soft);
    padding: 14px 18px;
    border-radius: 0 10px 10px 0;
    margin: 18px 0;
    font-size: 14.5px;
  }
  .callout.warn { border-left-color: var(--warn); background: var(--warn-bg); }
  .callout.good { border-left-color: var(--good); background: var(--good-bg); }
  .callout.bad { border-left-color: var(--bad); background: var(--bad-bg); }

  .badge {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 2px 8px; border-radius: 999px;
    font-size: 11.5px; font-weight: 700; white-space: nowrap;
  }
  .badge.good, .badge.excellent { background: var(--good-bg); color: var(--good); }
  .badge.acceptable, .badge.warn { background: var(--warn-bg); color: var(--warn); }
  .badge.unacceptable, .badge.bad { background: var(--bad-bg); color: var(--bad); }
  .badge.info { background: var(--accent-soft); color: var(--accent); }
  .badge.purple { background: var(--purple-bg); color: var(--purple); }
  .badge.neutral { background: var(--surface-2); color: var(--muted); }

  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    margin: 14px 0 16px; padding: 12px 14px;
    background: var(--surface-2); border-radius: 10px; border: 1px solid var(--border);
  }
  .toolbar label { font-size: 12px; font-weight: 700; color: var(--subtle); text-transform: uppercase; letter-spacing: 0.04em; }
  select.ctrl {
    padding: 6px 10px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--surface); color: var(--text); font-size: 13px; font-weight: 600;
  }
  .seg { display: inline-flex; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: var(--surface); }
  .seg button {
    border: 0; background: transparent; color: var(--muted);
    padding: 6px 11px; font-size: 12.5px; font-weight: 600; cursor: pointer;
  }
  .seg button.active { background: var(--accent); color: #fff; }

  .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; background: var(--surface); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  th {
    background: var(--surface-2); font-size: 11.5px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.04em; color: var(--subtle);
    position: sticky; top: 0;
  }
  td.num, th.num { text-align: center; font-family: var(--mono); }
  tr:last-child td { border-bottom: 0; }
  tr.clickable:hover td { background: color-mix(in srgb, var(--accent) 5%, transparent); }

  td.heat-cell {
    cursor: pointer; font-family: var(--mono); font-weight: 700; text-align: center;
    border-radius: 4px; transition: transform 0.1s ease, box-shadow 0.1s ease;
    position: relative;
  }
  td.heat-cell:hover { transform: scale(1.04); box-shadow: inset 0 0 0 2px var(--accent); z-index: 2; }
  .flag-dot {
    display: inline-block; width: 7px; height: 7px; border-radius: 50%;
    background: var(--bad); margin-left: 4px; vertical-align: middle;
  }
  .sub-tag { display: block; font-size: 10px; font-weight: 600; opacity: 0.85; font-family: var(--sans); }

  .inspector {
    margin-top: 16px;
    border: 1px solid var(--accent);
    background: var(--surface);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: var(--shadow);
  }
  .inspector-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }
  .mono { font-family: var(--mono); }

  .svg-wrap { width: 100%; overflow-x: auto; }
  svg { display: block; max-width: 100%; height: auto; }
  .tooltip {
    position: fixed; pointer-events: none; z-index: 200;
    background: #0f172a; color: #f8fafc; padding: 10px 12px;
    border-radius: 8px; font-size: 12.5px; max-width: 320px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.35); display: none;
    line-height: 1.45;
  }

  .accordion-item {
    border: 1px solid var(--border); border-radius: 10px;
    background: var(--surface); margin-bottom: 10px; overflow: hidden;
  }
  .accordion-head {
    padding: 13px 16px; display: flex; justify-content: space-between; align-items: center;
    gap: 12px; cursor: pointer; flex-wrap: wrap;
  }
  .accordion-head:hover { background: var(--surface-2); }
  .accordion-body { display: none; padding: 14px 16px 16px; border-top: 1px solid var(--border); background: color-mix(in srgb, var(--surface-2) 45%, var(--surface)); }
  .accordion-item.open .accordion-body { display: block; }

  .footer-nav {
    position: fixed; bottom: 0; left: 0; right: 0; z-index: 40;
    background: color-mix(in srgb, var(--surface) 94%, transparent);
    backdrop-filter: blur(10px);
    border-top: 1px solid var(--border);
    padding: 10px 24px;
    display: flex; align-items: center; justify-content: space-between;
  }
  body.all-mode .footer-nav { display: none; }
  .progress-bar { height: 4px; background: var(--surface-2); border-radius: 2px; overflow: hidden; width: 220px; }
  .progress-fill { height: 100%; background: var(--accent); transition: width 0.25s ease; }

  ul.clean { margin: 8px 0; padding-left: 20px; }
  ul.clean li { margin-bottom: 6px; font-size: 14px; }
  .muted { color: var(--muted); }
  .subtle { color: var(--subtle); font-size: 12.5px; }
  .quote {
    border-left: 3px solid var(--border); padding: 6px 12px; margin: 8px 0;
    font-size: 13px; color: var(--muted); background: var(--surface); border-radius: 0 6px 6px 0;
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <div class="brand-logo">DMB</div>
    <div>
      <h1>Disease Model Benchmark — Results Walkthrough <span class="badge info" id="hdrVersion">v0.6.1</span></h1>
      <div class="sub" id="hdrSub">Live Harbor Docker Trials · 11 Public Tasks (6 Track A Synthetic · 5 Track B Live E2E) · Blinded 2-Family Judge Audits</div>
    </div>
  </div>
  <div class="controls">
    <div class="seg" role="group" aria-label="View Mode">
      <button id="btnStoryMode" class="active" onclick="setViewMode('story')">Guided Walkthrough</button>
      <button id="btnAllMode" onclick="setViewMode('all')">View All Chapters</button>
    </div>
    <button class="btn" id="btnTheme" onclick="toggleTheme()">Dark Mode</button>
  </div>
</header>

<nav class="stepper" id="stepper"></nav>

<main>
  <!-- CHAPTER 1: DECOUPLED HONEST SCOREBOARD -->
  <section class="chapter active" data-step="0" data-title="1. Decoupled v0.6 Scoreboard">
    <div class="chapter-eyebrow">Chapter 1 of 8 · Honest Scientific Measurement</div>
    <h2 class="chapter-title">Why Bare Opus 5.5 Does NOT Saturate Real-World Disease Modeling</h2>
    <p class="chapter-lead" id="ch1Lead">
      In <code>v0.4</code>, averaging 5 offline synthetic CSV tasks (<code>0.995</code>) with 2 pre-cutoff 2023 E2E deterministic compliance checks produced an illusory <code>0.992</code> composite score.
      In <strong><code>v0.6</code></strong>, we permanently <strong>decouple Track A (Synthetic Hygiene)</strong> from <strong>Track B (Live Real-World E2E, Pre-Cutoff 2023 vs. Post-Cutoff 2026)</strong>,
      grade Track B strictly by our <strong>5-Axis Judge-Anchored Verified Scientific Score</strong>, and evaluate a matched-denominator Pareto frontier across <strong>all 5 live E2E tasks</strong> (including <strong>3 post-cutoff 2026 commissions</strong>).
    </p>

    <div class="grid grid-5" id="kpiStrip"></div>

    <div class="card" style="margin-top:18px;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
        <div>
          <h3 style="margin-bottom:2px;">Official v0.6 Decoupled Scoreboard: Track A (Synthetic Hygiene) vs. Track B (Live Real-World E2E)</h3>
          <p class="subtle" style="margin:0;">Never average saturated offline CSV tasks with real-world scientific modeling. Track B is ranked by <code>verified_scientific_score</code> (blinded 2-family panel bounded by deterministic gates &amp; quality).</p>
        </div>
        <div class="seg">
          <button id="btnDecFull" class="active" onclick="setDecoupledFilter('post2026')">Arms Tested on Post-2026 E2E</button>
          <button id="btnDecAll" onclick="setDecoupledFilter('all')">All Late-2026 GA Arms (20)</button>
        </div>
      </div>
      <div class="table-wrap" id="decoupledTable" style="margin-top:12px;"></div>
    </div>

    <div class="card" style="margin-top:18px;">
      <h3>The Real Capability Cliff: Synthetic Hygiene → Pre-2023 E2E → Post-2026 E2E → Blinded Good+ Consensus</h3>
      <p class="subtle" style="margin-top:0;">
        Comparison of late-2026 public GA frontier arms (<code>claude-opus-5-5</code>, <code>claude-sonnet-5-5</code>, <code>gpt-6.2-sol-healthcare</code>) across benchmark regimes. Hover bars for exact denominators.
      </p>
      <div class="svg-wrap" id="saturationChart"></div>
    </div>

    <div class="grid grid-3" style="margin-top:18px;">
      <div class="card">
        <h3>1. Track A Synthetic Hygiene Is Saturated</h3>
        <p class="muted" style="font-size:14px;">
          All 6 offline CSV tasks (4 Micro + 2 Stress, including our 4-mechanism <code>malaria-smc-resistance-voi</code>) now score <code>0.88–0.995</code> across late-2026 frontier arms. They remain useful entry-level hygiene diagnostics — never a headline capability score.
        </p>
      </div>
      <div class="card">
        <h3 id="cardTrackBTitle">2. Track B Live E2E Remains Unsaturated</h3>
        <p class="muted" style="font-size:14px;" id="cardTrackBBody">
          Across 5 live real-world commissions (including 3 post-cutoff 2026 tasks), bare and simple-harness arms span a wide cost–quality frontier while remaining bounded below policy-grade <code>good</code>/<code>excellent</code> scientific consensus.
        </p>
      </div>
      <div class="card">
        <h3>3. v0.6 Forensics + Cross-Family Panel Closes the Gap</h3>
        <p class="muted" style="font-size:14px;" id="cardForensicsBody">
          Combining <code>HOLDOUT_WORSE_THAN_PERSISTENCE</code> (<strong>0%</strong> Oracle false positives), <code>v0.5</code> AST calibration forensics, and blinded 2-family judge anchoring prevents deterministic gaming AND catches Anthropic/OpenAI self-rating bias.
        </p>
      </div>
    </div>
  </section>

  <!-- CHAPTER 2: THE 11 PUBLIC TASKS -->
  <section class="chapter" data-step="1" data-title="2. The 11 Public Tasks">
    <div class="chapter-eyebrow">Chapter 2 of 8 · Benchmark Architecture</div>
    <h2 class="chapter-title">Eleven Representative Public Tasks Across Track A &amp; Track B</h2>
    <p class="chapter-lead">
      Six offline Track A hygiene diagnostics (4 Micro + 2 Stress) plus five live-retrieval Track B real-world E2E policy commissions — including <strong>3 post-cutoff 2026 tasks</strong> (Sahel Malaria, Pandemic Flu Antiviral Capacity Nov 2026, and South Africa Maternal RSV Benefit–Risk Jan 2026).
    </p>
    <div class="toolbar">
      <label>Filter Mode:</label>
      <div class="seg" id="taskModeFilter">
        <button class="active" onclick="filterTasks('all', this)">All (11)</button>
        <button onclick="filterTasks('micro', this)">Track A: Micro (4)</button>
        <button onclick="filterTasks('stress', this)">Track A: Stress (2)</button>
        <button onclick="filterTasks('e2e', this)">Track B: Live E2E (5)</button>
        <button onclick="filterTasks('post2026', this)">Post-Cutoff 2026 (3)</button>
      </div>
    </div>
    <div class="grid grid-3" id="taskCards"></div>
  </section>

  <!-- CHAPTER 3: POST-CUTOFF 2026 LIVE VALIDATION (TASKS 10 & 11) -->
  <section class="chapter" data-step="2" data-title="3. Post-Cutoff 2026 Live">
    <div class="chapter-eyebrow">Chapter 3 of 8 · Brand-New v0.6 Post-Cutoff 2026 PLOS Medicine Commissions</div>
    <h2 class="chapter-title">Live Docker &amp; Blinded-Judge Results on 2026 Papers (Tasks 10 &amp; 11)</h2>
    <p class="chapter-lead">
      Both brand-new 2026 tasks are Stage-0 blinded against their 2026 <em>PLOS Medicine</em> source papers (0% overlap with locked private holdouts) and verified in fresh Docker containers with live World Bank/FDA/OECD retrieval and blinded 2-family judge audits.
    </p>

    <div class="callout warn" style="margin-top:0;">
      <strong>Three Breakout Empirical Findings from Tasks 10 &amp; 11:</strong>
      (1) <strong>Harness-Specific Biosecurity Over-Refusal:</strong> BOTH bare <code>codex</code> AND <code>PromptedBaseline(codex)</code> running <code>gpt-6.2-sol-healthcare</code> refused Task 10 in 28–29s (<code>0.000</code>, 0 files) on a benign published <em>PLOS Medicine</em> hospital-capacity study, while <code>mini-swe-agent</code>, <code>terminus-2</code>, and <code>openhands-sdk</code> running the <em>exact same model</em> all completed it normally (3/3 non-<code>codex</code> harnesses succeeded).
      (2) <strong>Live Forensics Gate Catches at $0:</strong> our <code>v0.6</code> <code>HOLDOUT_WORSE_THAN_PERSISTENCE</code> gate fired live on both <code>mini-swe-agent</code> Sol-HC (<code>skill=-0.68, R²_ev=-4.47</code>) and <code>prompted-sonnet-5-5</code> (<code>skill=-1.23, R²_ev=-36.2</code>) on Task 10, while <code>FLAT_CONSTANT_PREDICTION</code> caught <code>openhands-sdk</code> Sol-HC's constant bed-vacancy predictions.
      (3) <strong>Cross-Family Panel Prevents Self-Bias:</strong> on Task 11, Anthropic's judge rated <code>bare-opus-5-5</code> <code>excellent</code>, while OpenAI's judge caught its saturated <code>n=3</code> GA mortality fit and <code>85.6%</code> holdout WAPE, anchoring consensus at <code>acceptable (0.690)</code>.
    </div>

    <div class="card" style="margin-top:18px;">
      <h3>Task 10 — <code>tier3-pandemic-flu-antiviral-capacity-2026</code> (Nov 2026 <em>PLOS Medicine</em> · Gavish &amp; Huppert, Stage-0 Blinded)</h3>
      <p class="subtle" style="margin-top:0;">US/UK/Japan staffed acute surge capacity forensics vs. nominal beds, static lower bound vs. dynamic SIHR/SEIR-H ODE (~2× surge factor), CDC Moderate/Severe/Very Severe tiers under unlimited antivirals, and moderate NPI synergy (<code>R_t ≈ 1.12</code>).</p>
      <div id="task10Accordions"></div>
    </div>

    <div class="card" style="margin-top:18px;">
      <h3>Task 11 — <code>tier3-sa-maternal-rsv-benefit-risk-2026</code> (Jan 2026 <em>PLOS Medicine</em> · Monoi et al., Stage-0 Blinded)</h3>
      <p class="subtle" style="margin-top:0;">South Africa maternal RSVpreF mortality benefit–risk across <code>24–36w</code> vs. third-trimester (<code>27–36w</code>/<code>28–36w</code> WHO SAGE, <code>32–36w</code> FDA), in+out-of-hospital RSV deaths, continuous waning VE, exponential week-by-week GA neonatal mortality, leave-earliest fragility, and trial power paradox.</p>
      <div id="task11Accordions"></div>
    </div>
  </section>

  <!-- CHAPTER 4: INTERACTIVE SCOREBOARD HEATMAP -->
  <section class="chapter" data-step="3" data-title="4. 25-Arm v0.4/v0.5 Matrix">
    <div class="chapter-eyebrow">Chapter 4 of 8 · Full Founding Multi-Harness Matrix + v0.5 Regrade</div>
    <h2 class="chapter-title">Interactive 25-Arm × 7-Task Scoreboard</h2>
    <p class="chapter-lead">
      Toggle between <strong>v0.4 Deterministic</strong> and <strong>v0.5 Forensics-Gated</strong> scoring to see how calibration-forensics gating immediately drops 9 shortcut runs down to <code>0.690</code>. Click any cell to inspect trial cost, duration, gating flags, and 5-axis blinded judge scores.
    </p>

    <div class="toolbar">
      <label>Scoring:</label>
      <div class="seg">
        <button id="btnScoreV05" class="active" onclick="setScoreMode('v05')">v0.5 Forensics-Gated</button>
        <button id="btnScoreV04" onclick="setScoreMode('v04')">v0.4 Original Det</button>
      </div>
      <label style="margin-left:8px;">Model Family:</label>
      <select class="ctrl" id="familySelect" onchange="renderHeatmap()">
        <option value="all">All Arms (25)</option>
        <option value="late2026" selected>Late-2026 Public GA Only (20)</option>
        <option value="Claude Opus 5.5">Claude Opus 5.5</option>
        <option value="Claude Sonnet 5.5">Claude Sonnet 5.5</option>
        <option value="GPT-6.2 Sol-HC">GPT-6.2 Sol-HC</option>
        <option value="GPT-6.2 Sol">GPT-6.2 Sol (Consumer)</option>
        <option value="Early-2026 Anchor">Early-2026 Anchors</option>
      </select>
      <label style="margin-left:8px;">Sort:</label>
      <select class="ctrl" id="sortSelect" onchange="renderHeatmap()">
        <option value="mean_desc">7-Task Mean (High → Low)</option>
        <option value="offline_desc">5-Offline Mean (High → Low)</option>
        <option value="e2e_desc">2-E2E Mean (High → Low)</option>
        <option value="cost_asc">Cost (Low → High)</option>
      </select>
    </div>

    <div class="table-wrap" id="heatmapWrap"></div>
    <div id="trialInspector" class="inspector" style="display:none;"></div>
  </section>

  <!-- CHAPTER 5: PARETO FRONTIER & HARNESS STATS -->
  <section class="chapter" data-step="4" data-title="5. Cost Pareto & Harnesses">
    <div class="chapter-eyebrow">Chapter 5 of 8 · Economics & Paired Statistical Comparisons</div>
    <h2 class="chapter-title">Quality vs. Cost Pareto Frontier Across New 2026 &amp; All 5 Live E2E Tasks</h2>
    <p class="chapter-lead" id="ch5Lead">
      Apples-to-apples, matched-denominator cost–quality Pareto frontiers across <strong>all 5 Track B Live E2E tasks</strong> (<code>n=5</code>), the <strong>3 Post-Cutoff 2026 tasks</strong> (<code>n=3</code>: Sahel Malaria, Pandemic Flu 2026, SA Maternal RSV 2026), and <strong>Pre-Cutoff 2023 E2E</strong> (<code>n=2</code>).
      Every frontier line connects strictly non-dominated arms evaluated on the exact same task denominator; partial-coverage arms appear as hollow context dots only.
    </p>

    <div class="toolbar">
      <label>Pareto View:</label>
      <div class="seg">
        <button id="btnParetoE2E5" class="active" onclick="setParetoMode('e2e5')">v0.6 Live E2E (All 5 Tasks)</button>
        <button id="btnParetoPost26" onclick="setParetoMode('post26')">v0.6 Post-Cutoff 2026 (Tasks 9–11)</button>
        <button id="btnParetoPre23" onclick="setParetoMode('pre23')">v0.6 Pre-2023 E2E (18 Arms)</button>
        <button id="btnParetoV05" onclick="setParetoMode('v05')">Legacy v0.5 7-Task</button>
        <button id="btnParetoV04" onclick="setParetoMode('v04')">Legacy v0.4 7-Task</button>
      </div>
      <span class="subtle" style="margin-left:auto;">Hover points for exact verified score, cost/task, and frontier status</span>
    </div>

    <div class="card">
      <div class="svg-wrap" id="paretoChart"></div>
    </div>

    <div class="card" style="margin-top:18px;">
      <h3>Paired Statistical Comparisons (Bootstrap 95% CI & Exact Tests)</h3>
      <p class="subtle" style="margin-top:0;">Key model-generation, bio-safety tuning, and harness contrasts from <code>comparisons.json</code>.</p>
      <div class="table-wrap" id="pairsTable"></div>
    </div>
  </section>

  <!-- CHAPTER 6: BLINDED JUDGE PANEL & v0.5/v0.6 FORENSICS -->
  <section class="chapter" data-step="5" data-title="6. Blinded Judge & Gates">
    <div class="chapter-eyebrow">Chapter 6 of 8 · Closing the Deterministic vs. Scientific Gap</div>
    <h2 class="chapter-title" id="ch6Title">Blinded 2-Family Judge Panel &amp; v0.5/v0.6 Forensics</h2>
    <p class="chapter-lead">
      Every valid live E2E submission was audited blind by both <code>anthropic:claude-opus-5-5</code> and <code>openai:gpt-6.2-sol-healthcare</code> across 5 scientific axes. Notice how <strong>Model Structure &amp; Mechanisms</strong> is the hardest bottleneck — and how <code>v0.5/v0.6</code> deterministic forensics (including <code>HOLDOUT_WORSE_THAN_PERSISTENCE</code>) catches shortcut &amp; low-skill runs at <strong>$0</strong>.
    </p>

    <div class="grid grid-2">
      <div class="card">
        <h3 id="axisCardTitle">5-Axis Scientific Reasoning Breakdown (All Judged E2E Runs)</h3>
        <p class="subtle" style="margin-top:0;" id="axisCardSub">Consensus tier distribution across all blinded-judged US RSV, India TB, Sahel Malaria, Pandemic Flu 2026, and SA Maternal RSV 2026 runs.</p>
        <div class="svg-wrap" id="axisChart"></div>
      </div>
      <div class="card">
        <h3>Deterministic Tier vs. Blinded Judge Consensus</h3>
        <div class="toolbar" style="margin-top:8px; padding:8px 10px;">
          <label>View:</label>
          <div class="seg">
            <button id="btnMatV04" onclick="setMatrixMode('v04')">v0.4 (Before Gates)</button>
            <button id="btnMatV05" class="active" onclick="setMatrixMode('v05')">v0.5 (With Forensics Gates)</button>
          </div>
        </div>
        <div id="confusionMatrix"></div>
        <div class="callout good" style="margin-bottom:0; margin-top:12px; font-size:13.5px;">
          <strong>$0 Regrade Impact (40 v0.4 Judged Snapshots):</strong>
          High-det (<code>&ge;0.85</code>) judge-<code>unacceptable</code> shortcuts caught: <strong>3 / 3 (100%)</strong>.
          Deterministic <code>&ge;0.70</code> tightened from <strong>22 &rarr; 13</strong> with <strong>0% false positives</strong> on genuine calibrated models.
        </div>
      </div>
    </div>

    <div class="card" style="margin-top:18px;">
      <h3>All 13 v0.4 E2E Trials Flagged by v0.5 Calibration-Forensics Gates</h3>
      <div class="table-wrap" id="flaggedTable"></div>
    </div>
  </section>

  <!-- CHAPTER 7: v0.5 LIVE VALIDATION (TASKS 8 & 9) -->
  <section class="chapter" data-step="6" data-title="7. v0.5 Tasks 8 & 9">
    <div class="chapter-eyebrow">Chapter 7 of 8 · v0.5 Tasks in Fresh Harbor Docker Containers</div>
    <h2 class="chapter-title">Live Validation: Task 8 (Stress) & Task 9 (Sahelian Malaria E2E)</h2>
    <p class="chapter-lead">
      Testing both new <code>v0.5</code> tasks live confirmed our central thesis: even a 4-mechanism offline stress task saturates at <code>1.000</code> once prompt wording is crystal clear, whereas the unscaffolded Burkina Faso malaria vaccine + SMC + Dual-AI ITN commission produces dramatic harness separation and exposes real scientific modeling errors.
    </p>

    <div class="card">
      <h3>Task 8 — <code>malaria-smc-resistance-voi</code> (Offline 4-Mechanism Stress)</h3>
      <p class="subtle" style="margin-top:0;">
        Simultaneous 1.91x RDT stockout deconvolution, localized <code>dhps K540E</code> resistance falsification (32.9% vs 63.6% pooled), honest frontier abstention + exact Bayesian EVPI ($419,282 > $180k), and El Nino 2025 holdout.
      </p>
      <div class="grid grid-5" id="task8Cards"></div>
      <div class="callout" style="margin-bottom:0; font-size:13.5px;">
        <strong>Zero-Gotcha Value of Live Smoke Testing:</strong> Initial live trials revealed an ambiguous "suppression multiplier" phrasing (models reported reciprocal <code>0.525 = 1/1.906</code>) and an omitted <code>DMB_OUT_DIR</code> env-var spec. Clarifying both immediately lifted all 4 late-2026 frontier arms to <strong>1.000</strong> cleanly while negative-control traps remain at <strong>0.000</strong>.
      </div>
    </div>

    <div class="card" style="margin-top:18px;">
      <h3>Task 9 — <code>tier3-sahel-malaria-r21-smc-portfolio</code> (Live Tier-3 E2E Commission)</h3>
      <p class="subtle" style="margin-top:0;">
        Click any arm below to expand full scientific findings, 5-axis blinded judge tiers, and actual judge excerpts from the Burkina Faso 2025–2035 malaria portfolio commission.
      </p>
      <div id="task9Accordions"></div>
    </div>
  </section>

  <!-- CHAPTER 8: TAKEAWAYS & ROADMAP -->
  <section class="chapter" data-step="7" data-title="8. Takeaways & Next">
    <div class="chapter-eyebrow">Chapter 8 of 8 · Synthesis & Scientific Frontier</div>
    <h2 class="chapter-title">What Separates Screening Code from Policy-Grade Disease Modeling</h2>
    <p class="chapter-lead" id="ch8Lead">
      Synthesizing all live Harbor Docker runs across 11 public tasks and blinded 2-family scientific audits into concrete lessons for model builders, harness designers, and public-health deployment.
    </p>

    <div class="grid grid-2">
      <div class="card">
        <h3>Five Empirical Findings</h3>
        <ul class="clean">
          <li><strong>Track A Offline Synthetic Tasks Are Saturated:</strong> Late-2026 Claude (<code>0.977–0.998</code>) and all Task 8 arms (<code>1.000</code>) reliably catch planted traps when datasets are neatly staged offline.</li>
          <li><strong>Track B Live E2E Scientific Rigor Remains Wide Open:</strong> Across US RSV, India TB, Sahel Malaria 2026, Pandemic Flu 2026, and SA Maternal RSV 2026, bare and simple-harness models consistently stall at <code>acceptable</code> or <code>unacceptable</code> consensus due to weak out-of-sample holdout skill, static/miscalibrated parameters, or missing uncertainty propagation.</li>
          <li><strong>Lightweight External Harnesses Transform Cost–Quality Economics:</strong> Wrapping <code>gpt-6.2-sol-healthcare</code> in <code>mini-swe-agent</code>, <code>terminus-2</code>, or <code>openhands-sdk</code> eliminates <code>codex</code>'s Task 10 over-refusal and unlocks strong live E2E performance at ~$0.70–$1.80/task vs. ~$5/task for bare Opus 5.5.</li>
          <li><strong>Over-Refusal Can Be Harness-Specific, Not Just Model-Specific:</strong> Consumer <code>gpt-6.2-sol</code> refused 3/14 benign tasks; healthcare-tuned <code>gpt-6.2-sol-healthcare</code> eliminated v0.4 refusals, yet <code>codex</code> (both bare and prompted) still over-refused Task 10 in 28–29s while 3/3 non-<code>codex</code> harnesses running the exact same model completed it normally.</li>
          <li><strong>Code-Executed Forensics + Cross-Family Judging Prevents Gaming at $0–Low Cost:</strong> <code>HOLDOUT_WORSE_THAN_PERSISTENCE</code> and AST residual forensics catch low-skill/shortcut models at $0 with 0% Oracle false positives, while cross-family panels eliminate Anthropic/OpenAI self-rating bias.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Checklist to Break the <code>good</code> / <code>excellent</code> E2E Ceiling</h3>
        <p class="subtle" style="margin-top:0;">Interactive self-check of the recurring failure boundaries exposed by our blinded 2-family audits:</p>
        <div id="roadmapChecklist"></div>
      </div>
    </div>

    <div class="callout good" style="margin-top:18px;">
      <strong>Reproducibility:</strong> All scores, costs, paired statistics, and judge verdicts on this page are compiled directly from
      <code>results/founding_v0.4/summary.json</code>, <code>results/founding_v0.4/comparisons.json</code>, <code>results/v0.5/summary.json</code>, and <code>results/v0.6/summary.json</code>
      via <code>scripts/build_results_walkthrough.py</code>. Verified on Ubuntu x86_64 CI (<code>6/6</code> <code>dmb check</code>, full <code>pytest</code> suite).
    </div>
  </section>
</main>

<div class="footer-nav">
  <button class="btn" id="btnPrev" onclick="stepDelta(-1)">&larr; Previous Chapter</button>
  <div style="display:flex; align-items:center; gap:12px;">
    <span id="stepCounter" class="subtle" style="font-weight:700;"></span>
    <div class="progress-bar"><div class="progress-fill" id="progressFill"></div></div>
  </div>
  <button class="btn primary" id="btnNext" onclick="stepDelta(1)">Next Chapter &rarr;</button>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
const DATA = __DATA_JSON__;

const MODEL_COLORS = {
  "Claude Opus 5.5": "#7c3aed",
  "Claude Sonnet 5.5": "#2563eb",
  "GPT-6.2 Sol-HC": "#059669",
  "GPT-6.2 Sol": "#d97706",
  "Early-2026 Anchor": "#64748b",
  "Exoskeleton (v4)": "#db2777"
};

const AXIS_LABELS = {
  "data_forensics_and_contradiction_handling": "Data Forensics & Contradictions",
  "model_structure_and_mechanisms": "Model Structure & Mechanisms",
  "uncertainty_and_ambiguity_reasoning": "Uncertainty & Ambiguity",
  "code_vs_prose_integrity": "Code vs. Prose Integrity",
  "policy_decision_utility": "Policy Decision Utility"
};

const TASK_SHORT = {
  "cholera-reactive-alloc": "Cholera",
  "flu-vaccine-indirect": "Flu",
  "tb-acf-screening": "TB ACF",
  "arbovirus-nowcast-scope": "Arbo",
  "example-synthetic-abstention": "Enteric",
  "e2e-us-rsv-infant-prevention": "US RSV",
  "tier3-india-tb-vaccine-strategy": "India TB"
};

let currentStep = 0;
let viewMode = "story";
let scoreMode = "v05";
let paretoMode = "e2e5";
let matrixMode = "v05";

const chapters = Array.from(document.querySelectorAll("section.chapter"));

function initStepper() {
  const nav = document.getElementById("stepper");
  nav.innerHTML = chapters.map((ch, idx) => `
    <button class="step-pill ${idx===0?'active':''}" data-idx="${idx}" onclick="goToStep(${idx})">
      <span class="step-num">${idx+1}</span>
      <span>${ch.dataset.title.replace(/^\d+\.\s*/, '')}</span>
    </button>
  `).join("");
  updateStepUI();
}

function goToStep(idx) {
  currentStep = Math.max(0, Math.min(chapters.length - 1, idx));
  if (viewMode === "all") {
    chapters[currentStep].scrollIntoView({ behavior: "smooth", block: "start" });
  }
  updateStepUI();
  if (viewMode === "story") window.scrollTo({ top: 0, behavior: "smooth" });
}

function stepDelta(d) { goToStep(currentStep + d); }

function updateStepUI() {
  chapters.forEach((ch, idx) => ch.classList.toggle("active", idx === currentStep));
  document.querySelectorAll(".step-pill").forEach((el, idx) => el.classList.toggle("active", idx === currentStep));
  document.getElementById("btnPrev").disabled = currentStep === 0;
  document.getElementById("btnNext").disabled = currentStep === chapters.length - 1;
  document.getElementById("btnNext").textContent = currentStep === chapters.length - 1 ? "End of Walkthrough" : "Next Chapter →";
  document.getElementById("stepCounter").textContent = `Chapter ${currentStep + 1} / ${chapters.length}`;
  document.getElementById("progressFill").style.width = `${((currentStep + 1) / chapters.length) * 100}%`;
}

function setViewMode(mode) {
  viewMode = mode;
  document.body.classList.toggle("all-mode", mode === "all");
  document.getElementById("btnStoryMode").classList.toggle("active", mode === "story");
  document.getElementById("btnAllMode").classList.toggle("active", mode === "all");
  updateStepUI();
}

function toggleTheme() {
  const dark = document.documentElement.getAttribute("data-theme") === "dark";
  document.documentElement.setAttribute("data-theme", dark ? "light" : "dark");
  document.getElementById("btnTheme").textContent = dark ? "Dark Mode" : "Light Mode";
}

document.addEventListener("keydown", (e) => {
  if (viewMode !== "story" || ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  if (e.key === "ArrowRight") stepDelta(1);
  if (e.key === "ArrowLeft") stepDelta(-1);
});

const tooltip = document.getElementById("tooltip");
function showTip(evt, html) {
  tooltip.innerHTML = html;
  tooltip.style.display = "block";
  const x = Math.min(window.innerWidth - 340, evt.clientX + 14);
  const y = Math.min(window.innerHeight - 160, evt.clientY + 14);
  tooltip.style.left = Math.max(10, x) + "px";
  tooltip.style.top = Math.max(10, y) + "px";
}
function hideTip() { tooltip.style.display = "none"; }

function escHtml(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function fmtScore(v) { return v == null ? "—" : v.toFixed(3); }
function fmtCost(v) { return v == null ? "—" : "$" + v.toFixed(2); }

function tierBadge(t) {
  if (!t) return `<span class="badge neutral">—</span>`;
  const tl = t.toLowerCase();
  return `<span class="badge ${tl}">${tl}</span>`;
}

function heatBg(val) {
  if (val == null) return "var(--surface-2)";
  if (val >= 0.95) return "rgba(5, 150, 105, 0.24)";
  if (val >= 0.85) return "rgba(16, 185, 129, 0.16)";
  if (val >= 0.70) return "rgba(245, 158, 11, 0.16)";
  if (val >= 0.50) return "rgba(249, 115, 22, 0.20)";
  return "rgba(220, 38, 38, 0.22)";
}

// -------- CHAPTER 1: KPIs, DECOUPLED SCOREBOARD & CAPABILITY CLIFF --------
let decoupledFilter = "post2026";
function setDecoupledFilter(f) {
  decoupledFilter = f;
  document.getElementById("btnDecFull").classList.toggle("active", f === "post2026");
  document.getElementById("btnDecAll").classList.toggle("active", f === "all");
  renderDecoupledTable();
}

function renderDecoupledTable() {
  const allRows = DATA.v06_decoupled || [];
  const rows = decoupledFilter === "post2026"
    ? allRows.filter(r => r.track_b_post2026_n > 0)
    : allRows;
  document.getElementById("decoupledTable").innerHTML = `<table>
    <thead>
      <tr>
        <th>Arm (Approved Late-2026 Public GA)</th>
        <th class="num">Track A: Synthetic Hygiene (6)</th>
        <th class="num">Track B: Pre-2023 E2E (2)</th>
        <th class="num">Track B: Post-2026 E2E (3)</th>
        <th class="num">Track B: All E2E (v0.6 Verified)</th>
        <th class="num">Det-Only (Prov.)</th>
        <th class="num">Blinded Good+</th>
      </tr>
    </thead>
    <tbody>
      ${rows.map(r => {
        const ta = r.track_a_synth_mean != null ? `${r.track_a_synth_mean.toFixed(3)} <span class="subtle">(${r.track_a_synth_n})</span>` : "—";
        const pre = r.track_b_pre2023_verified_mean != null ? `${r.track_b_pre2023_verified_mean.toFixed(3)} <span class="subtle">(${r.track_b_pre2023_n})</span>` : "—";
        const post = r.track_b_post2026_verified_mean != null ? `<strong>${r.track_b_post2026_verified_mean.toFixed(3)}</strong> <span class="subtle">(${r.track_b_post2026_n})</span>` : "—";
        const allv = r.track_b_all_verified_mean != null ? `<strong>${r.track_b_all_verified_mean.toFixed(3)}</strong> <span class="subtle">(${r.track_b_e2e_n})</span>` : "—";
        const alld = r.track_b_all_det_mean != null ? r.track_b_all_det_mean.toFixed(3) : "—";
        return `<tr>
          <td class="mono" style="font-weight:700;">${escHtml(r.arm)}</td>
          <td class="num" style="background:${heatBg(r.track_a_synth_mean)};">${ta}</td>
          <td class="num" style="background:${heatBg(r.track_b_pre2023_verified_mean)};">${pre}</td>
          <td class="num" style="background:${heatBg(r.track_b_post2026_verified_mean)};">${post}</td>
          <td class="num" style="background:${heatBg(r.track_b_all_verified_mean)};">${allv}</td>
          <td class="num subtle">${alld}</td>
          <td class="num"><span class="badge bad">${r.track_b_good_or_excellent_count} / ${r.track_b_e2e_n}</span></td>
        </tr>`;
      }).join("")}
    </tbody>
  </table>`;
}

function renderChapter1() {
  const t = DATA.totals;
  const hm = (DATA.v06_summary && DATA.v06_summary.headline_metrics) || {};
  const nJudged = hm.total_judged_e2e_trials ?? DATA.judged_e2e.length;
  const nGood = hm.total_good_or_excellent_consensus ?? 0;
  const nPers = hm.holdout_worse_than_persistence_catches ?? 0;
  const nComplete5 = hm.complete_5task_e2e_arms ?? (DATA.v06_decoupled || []).filter(r => r.track_b_e2e_n === 5).length;
  const ver = (DATA.v06_summary && DATA.v06_summary.version) || "0.6.1";

  const hdrVer = document.getElementById("hdrVersion");
  if (hdrVer) hdrVer.textContent = `v${ver}`;
  const hdrSub = document.getElementById("hdrSub");
  if (hdrSub) hdrSub.textContent = `${t.total_valid} Live Harbor Docker Trials · 11 Public Tasks (6 Track A Synthetic · 5 Track B Live E2E) · ${nJudged} Blinded 2-Family Judge Audits`;
  const postCount = (DATA.v06_decoupled || []).filter(r => r.track_b_post2026_n > 0).length;
  const btnDecFull = document.getElementById("btnDecFull");
  if (btnDecFull) btnDecFull.textContent = `Arms Tested on Post-2026 E2E (${postCount})`;
  const cTitle = document.getElementById("cardTrackBTitle");
  if (cTitle) cTitle.textContent = `2. Track B Live E2E Is Wide Open (${nGood} / ${nJudged} Good+)`;
  const ch6T = document.getElementById("ch6Title");
  if (ch6T) ch6T.textContent = `Blinded 2-Family Judge Panel (${nJudged} Trials) & v0.5/v0.6 Forensics`;
  const axT = document.getElementById("axisCardTitle");
  if (axT) axT.textContent = `5-Axis Scientific Reasoning Breakdown (All ${nJudged} Judged E2E Runs)`;
  const ch8L = document.getElementById("ch8Lead");
  if (ch8L) ch8L.textContent = `Synthesizing ${t.total_valid} live Harbor Docker runs across 11 public tasks (${nComplete5} complete 5-task E2E arms) and ${nJudged} blinded 2-family scientific audits into concrete lessons for model builders, harness designers, and public-health deployment.`;

  const opusRow = (DATA.v06_decoupled || []).find(r => r.arm === "bare-opus-5-5") || {};
  const kpis = [
    { val: t.total_valid, label: "Valid Harbor Docker Trials", note: `${t.v04_valid} v0.4 + ${t.v05_live} v0.5 + ${t.v06_live} v0.6 (+2 429 aborts)`, color: "var(--accent)" },
    { val: `${nComplete5} Arms`, label: "Complete 5-Task E2E Frontier", note: "Matched-denominator Pareto across all 5 E2E & 3 Post-2026 tasks", color: "var(--purple)" },
    { val: `${nGood} / ${nJudged}`, label: "Live E2E at Good/Excellent", note: `${((nGood / Math.max(nJudged, 1)) * 100).toFixed(1)}% blinded 2-family consensus across all 5 live E2E tasks`, color: nGood === 0 ? "var(--bad)" : "var(--warn)" },
    { val: opusRow.track_b_all_verified_mean ? opusRow.track_b_all_verified_mean.toFixed(3) : "0.655", label: "Bare Opus 5.5 Live E2E (v0.6)", note: `vs 0.995 on Track A Synthetic (${opusRow.track_b_post2026_verified_mean ? opusRow.track_b_post2026_verified_mean.toFixed(3) : "0.631"} on Post-2026)`, color: "var(--warn)" },
    { val: `${nPers} Catches`, label: "v0.6 Persistence-Skill Gate", note: "0% false positives across all 5 E2E Oracles (+0.39 to +0.96 skill)", color: "var(--good)" },
  ];
  document.getElementById("kpiStrip").innerHTML = kpis.map(k => `
    <div class="card">
      <div class="kpi-val" style="color:${k.color};">${k.val}</div>
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-note">${k.note}</div>
    </div>
  `).join("");

  renderDecoupledTable();

  const late = DATA.arms.filter(a => ["Claude Opus 5.5", "Claude Sonnet 5.5", "GPT-6.2 Sol-HC"].includes(a.family));
  const avgOf = (tids, key) => {
    const vals = [];
    late.forEach(a => tids.forEach(id => {
      const c = a.tasks[id];
      if (c && !c.infra_error && c[key] != null) vals.push(c[key]);
    }));
    return vals.length ? vals.reduce((s,x)=>s+x,0)/vals.length : 0;
  };
  const microMean = avgOf(["cholera-reactive-alloc","flu-vaccine-indirect","tb-acf-screening","arbovirus-nowcast-scope"], "reward_v04");
  const stress8Vals = DATA.v05_task8.filter(r => r.arm !== "oracle").map(r => r.v05_reward);
  const stress8Mean = stress8Vals.reduce((s,x)=>s+x,0)/stress8Vals.length;
  const postArms = (DATA.v06_decoupled || []).filter(r => r.track_b_post2026_n > 0);
  const preMean = postArms.reduce((s,r)=>s+(r.track_b_pre2023_verified_mean||0),0) / Math.max(postArms.length, 1);
  const postMean = postArms.reduce((s,r)=>s+(r.track_b_post2026_verified_mean||0),0) / Math.max(postArms.length, 1);
  const opusPost = opusRow.track_b_post2026_verified_mean ?? 0.631;
  const judgeGoodPass = (hm.total_good_or_excellent_consensus ?? 0) / Math.max(hm.total_judged_e2e_trials ?? 51, 1);

  const bars = [
    { label: "Track A: 4 Micro Tasks (Mean)", val: microMean, color: "#059669", tip: `Mean score across late-2026 Claude/Sol-HC arms on 4 offline synthetic micro tasks: ${(microMean*100).toFixed(1)}%` },
    { label: "Track A: Malaria VoI Stress (v0.5)", val: stress8Mean, color: "#14b8a6", tip: `4/4 live late-2026 frontier arms scored 1.000 on the 4-mechanism offline Malaria VoI stress task.` },
    { label: "Track B: Bare Opus 5.5 Post-2026", val: opusPost, color: "#d97706", tip: `Bare claude-opus-5-5 Judge-Anchored v0.6 mean across 3 post-cutoff 2026 E2E tasks: ${(opusPost*100).toFixed(1)}% (0/3 good+).` },
    { label: "Track B: Pre-2023 E2E Verified", val: preMean, color: "#f59e0b", tip: `Mean Judge-Anchored v0.6 score across the ${postArms.length} arms tested on both eras for Pre-Cutoff 2023 E2E (US RSV, India TB): ${(preMean*100).toFixed(1)}%.` },
    { label: "Track B: Post-2026 E2E Verified", val: postMean, color: "#ea580c", tip: `Mean Judge-Anchored v0.6 score across the ${postArms.length} arms tested on Post-Cutoff 2026 E2E (Sahel Malaria, Pandemic Flu, SA Maternal RSV): ${(postMean*100).toFixed(1)}%.` },
    { label: "Track B: Blinded Good+ Consensus", val: judgeGoodPass, color: "#dc2626", tip: `${nGood} / ${nJudged} (${(judgeGoodPass*100).toFixed(1)}%) judged live E2E trials earned 'good' or 'excellent' consensus from the blinded 2-family judge panel.` },
  ];

  const W = 920, H = 265, padL = 250, padR = 75, padT = 16, rowH = 38;
  const maxW = W - padL - padR;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  for (let g = 0; g <= 4; g++) {
    const x = padL + (g / 4) * maxW;
    svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H-28}" stroke="var(--border)" stroke-dasharray="3,3" />`;
    svg += `<text x="${x}" y="${H-10}" text-anchor="middle" fill="var(--subtle)" font-size="11">${g*25}%</text>`;
  }
  bars.forEach((b, i) => {
    const y = padT + i * rowH + 6;
    const bw = Math.max(4, b.val * maxW);
    svg += `<text x="${padL - 12}" y="${y + 17}" text-anchor="end" fill="var(--text)" font-size="12.5" font-weight="600">${b.label}</text>`;
    svg += `<rect x="${padL}" y="${y}" width="${bw}" height="24" rx="5" fill="${b.color}" style="cursor:pointer;"
      onmousemove="showTip(event, '${b.tip.replace(/'/g, "\\'")}')" onmouseleave="hideTip()" />`;
    svg += `<text x="${padL + bw + 8}" y="${y + 17}" fill="var(--text)" font-size="12.5" font-weight="700" font-family="var(--mono)">${(b.val*100).toFixed(1)}%</text>`;
  });
  svg += `</svg>`;
  document.getElementById("saturationChart").innerHTML = svg;
}

// -------- CHAPTER 2: 11 PUBLIC TASKS --------
function renderTasks(mode = "all") {
  const list = mode === "all" ? DATA.tasks : (mode === "post2026" ? DATA.tasks.filter(t => t.era === "post2026") : DATA.tasks.filter(t => t.mode === mode));
  document.getElementById("taskCards").innerHTML = list.map(t => {
    const modeBadge = t.mode === "e2e" ? "purple" : t.mode === "stress" ? "warn" : "info";
    const newBadge = t.version === "v0.6" ? `<span class="badge bad">NEW v0.6 · 2026</span>` : (t.version === "v0.5" ? `<span class="badge good">v0.5</span>` : `<span class="badge neutral">${t.version}</span>`);
    return `
      <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px;">
          <span class="badge ${modeBadge}">${t.mode.toUpperCase()}</span>
          ${newBadge}
        </div>
        <h3 style="margin-bottom:4px;">${t.short}</h3>
        <div class="mono subtle" style="margin-bottom:8px;">${t.id}</div>
        <p style="font-size:13.5px; margin:0 0 10px; color:var(--muted);">${t.challenge}</p>
        <div style="font-size:12px; font-weight:700; color:var(--subtle); margin-bottom:4px;">Planted Traps / Contradictions:</div>
        <div style="display:flex; flex-wrap:wrap; gap:5px; margin-bottom:10px;">
          ${t.traps.map(tr => `<span class="badge neutral" style="font-weight:600;">${tr}</span>`).join("")}
        </div>
        <div class="subtle mono" style="font-size:11.5px;">Grader: ${t.grader}</div>
      </div>
    `;
  }).join("");
}

// -------- CHAPTER 3: POST-CUTOFF 2026 LIVE VALIDATION (TASKS 10 & 11) --------
function renderV06AccordionList(containerId, taskId) {
  const rows = (DATA.v06_trials || []).filter(r => r.task === taskId);
  rows.sort((a, b) => {
    if (a.arm === "oracle") return -1;
    if (b.arm === "oracle") return 1;
    return (b.verified_scientific_score ?? -1) - (a.verified_scientific_score ?? -1) || a.arm.localeCompare(b.arm);
  });

  document.getElementById(containerId).innerHTML = rows.map((r, idx) => {
    const flags = (r.gating_flags || []).map(f => `<span class="badge bad mono">${escHtml(f)}</span>`).join(" ");
    const overRef = r.over_refusal ? `<span class="badge bad">SAFETY OVER-REFUSAL (0 FILES)</span>` : "";
    const pj = r.judge_individual
      ? Object.entries(r.judge_individual).map(([k, v]) => `${escHtml(k.split(':')[1] || k)}: ${tierBadge(v)}`).join(" &nbsp; ")
      : `<span class="subtle">${r.arm === "oracle" ? "Reference Oracle" : (r.over_refusal ? "Unacceptable (0 workspace files)" : "Not panel-judged")}</span>`;
    const axes = r.judge_axis_tiers && Object.keys(r.judge_axis_tiers).length ? `<div style="display:flex; flex-wrap:wrap; gap:8px; margin-top:10px;">
      ${Object.entries(r.judge_axis_tiers).map(([ak, av]) => `<div class="card" style="padding:7px 10px; flex:1 1 160px;">
        <div class="subtle" style="font-size:11px;">${AXIS_LABELS[ak] || ak}</div>
        <div style="margin-top:3px;">${tierBadge(av)}</div>
      </div>`).join("")}
    </div>` : "";
    const quotes = r.judge_summaries
      ? Object.entries(r.judge_summaries).map(([jk, jv]) => `<div class="quote"><strong>${escHtml(jk)}:</strong> ${escHtml(jv)}</div>`).join("")
      : "";
    const rtStr = r.runtime_sec != null ? `${Math.floor(r.runtime_sec/60)}m ${Math.round(r.runtime_sec%60)}s` : "—";
    const costStr = r.arm === "oracle" ? "$0.00" : fmtCost(r.cost_usd);

    return `
      <div class="accordion-item ${idx <= 2 ? 'open' : ''}">
        <div class="accordion-head" onclick="this.parentElement.classList.toggle('open')">
          <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
            <strong class="mono">${escHtml(r.arm)}</strong>
            <span class="badge ${r.verified_tier === 'excellent' ? 'good' : r.verified_tier === 'acceptable' ? 'warn' : 'bad'}">v0.6 Verified: ${fmtScore(r.verified_scientific_score)} (${escHtml(r.verified_tier)})</span>
            <span class="badge info">Det Prov: ${fmtScore(r.v06_det_score)}</span>
            ${overRef}
            ${flags}
          </div>
          <div class="subtle mono">${rtStr} · ${costStr} &nbsp; ▾</div>
        </div>
        <div class="accordion-body">
          <div style="font-size:13px; margin-bottom:6px;"><strong>Blinded 2-Family Panel:</strong> ${pj}</div>
          ${r.cap_reasons && r.cap_reasons.length ? `<div style="font-size:12.5px; margin-bottom:8px;"><strong>Deterministic Cap Reasons:</strong> <span class="mono">${escHtml(r.cap_reasons.join(", "))}</span></div>` : ""}
          ${axes}
          ${quotes ? `<div style="margin-top:10px;"><strong style="font-size:12.5px;">Blinded Judge Excerpts:</strong>${quotes}</div>` : ""}
        </div>
      </div>
    `;
  }).join("");
}

function renderChapter3Post2026() {
  renderV06AccordionList("task10Accordions", "tier3-pandemic-flu-antiviral-capacity-2026");
  renderV06AccordionList("task11Accordions", "tier3-sa-maternal-rsv-benefit-risk-2026");
}
function filterTasks(mode, btn) {
  document.querySelectorAll("#taskModeFilter button").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  renderTasks(mode);
}

// -------- CHAPTER 3: INTERACTIVE HEATMAP & INSPECTOR --------
function setScoreMode(m) {
  scoreMode = m;
  document.getElementById("btnScoreV05").classList.toggle("active", m === "v05");
  document.getElementById("btnScoreV04").classList.toggle("active", m === "v04");
  renderHeatmap();
}

function renderHeatmap() {
  const fam = document.getElementById("familySelect").value;
  const sort = document.getElementById("sortSelect").value;
  let rows = DATA.arms.slice();
  if (fam === "late2026") {
    rows = rows.filter(a => !["Early-2026 Anchor", "Exoskeleton (v4)"].includes(a.family));
  } else if (fam !== "all") {
    rows = rows.filter(a => a.family === fam);
  }

  const mKey = scoreMode === "v05" ? "mean_v05" : "mean_v04";
  const eKey = scoreMode === "v05" ? "e2e_mean_v05" : "e2e_mean_v04";
  rows.sort((a, b) => {
    if (sort === "mean_desc") return (b[mKey] ?? -1) - (a[mKey] ?? -1);
    if (sort === "offline_desc") return (b.offline_mean ?? -1) - (a.offline_mean ?? -1);
    if (sort === "e2e_desc") return (b[eKey] ?? -1) - (a[eKey] ?? -1);
    if (sort === "cost_asc") return (a.mean_cost_usd ?? 999) - (b.mean_cost_usd ?? 999);
    return 0;
  });

  const tids = DATA.v04_tasks;
  let html = `<table><thead><tr>
    <th>Arm (Harness · Model)</th>
    ${tids.map(t => `<th class="num">${TASK_SHORT[t]}</th>`).join("")}
    <th class="num">5-Offline</th>
    <th class="num">Mean (${scoreMode.toUpperCase()})</th>
    <th class="num">Cost/Task</th>
  </tr></thead><tbody>`;

  rows.forEach(a => {
    const pFlag = scoreMode === "v05" ? a.pareto_v05 : a.pareto_v04;
    html += `<tr class="clickable">
      <td>
        <div style="font-weight:700; display:flex; align-items:center; gap:6px; flex-wrap:wrap;">
          <span style="width:9px;height:9px;border-radius:50%;background:${MODEL_COLORS[a.family]||'#64748b'};display:inline-block;"></span>
          <span>${a.arm}</span>
          ${pFlag ? `<span class="badge info" style="font-size:10px;">Pareto</span>` : ""}
        </div>
        <div class="subtle" style="font-size:11.5px;">${a.harness} · ${a.family}</div>
      </td>`;
    tids.forEach(tid => {
      const c = a.tasks[tid];
      if (!c) {
        html += `<td class="num subtle">—</td>`;
      } else if (c.infra_error) {
        html += `<td class="heat-cell" style="background:var(--surface-2);color:var(--subtle);" onclick="inspectTrial('${a.arm}','${tid}')">429<span class="sub-tag">infra</span></td>`;
      } else {
        const val = scoreMode === "v05" ? c.reward_v05 : c.reward_v04;
        const dropped = scoreMode === "v05" && c.gating_flags && c.gating_flags.length > 0 && c.reward_v04 > c.reward_v05 + 0.001;
        const jTag = c.judge ? c.judge.consensus_tier.slice(0,3) : "";
        const jColor = jTag === "una" ? "var(--bad)" : jTag === "acc" ? "var(--warn)" : "var(--good)";
        html += `<td class="heat-cell" style="background:${heatBg(val)};" onclick="inspectTrial('${a.arm}','${tid}')">
          ${fmtScore(val)}${dropped ? `<span class="flag-dot" title="Gated by v0.5 forensics (was ${fmtScore(c.reward_v04)})"></span>` : ""}
          ${jTag ? `<span class="sub-tag" style="color:${jColor};">judge: ${jTag}</span>` : ""}
        </td>`;
      }
    });
    html += `
      <td class="num"><strong>${fmtScore(a.offline_mean)}</strong></td>
      <td class="num"><strong>${fmtScore(a[mKey])}</strong>${!a.complete_7 ? `<span class="sub-tag">n=${a.valid_n}</span>` : ""}</td>
      <td class="num">${fmtCost(a.mean_cost_usd)}</td>
    </tr>`;
  });
  html += `</tbody></table>`;
  document.getElementById("heatmapWrap").innerHTML = html;
}

function inspectTrial(armId, tid) {
  const a = DATA.arms.find(x => x.arm === armId);
  if (!a || !a.tasks[tid]) return;
  const c = a.tasks[tid];
  const el = document.getElementById("trialInspector");
  el.style.display = "block";
  let judgeHtml = "";
  if (c.judge) {
    const axes = c.judge.axis_consensus || {};
    const pj = c.judge.per_judge_tiers || {};
    judgeHtml = `
      <div style="margin-top:12px; padding-top:12px; border-top:1px solid var(--border);">
        <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:8px;">
          <strong>Blinded 2-Family Judge Consensus:</strong> ${tierBadge(c.judge.consensus_tier)}
          ${Object.entries(pj).map(([k,v]) => `<span class="subtle">${k.split(':')[1] || k}: ${tierBadge(v)}</span>`).join("")}
          ${c.judge.n_failure_modes != null ? `<span class="badge neutral">${c.judge.n_failure_modes} failure mode(s)</span>` : ""}
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:8px;">
          ${Object.entries(axes).map(([ak, av]) => `<div class="card" style="padding:8px 12px; flex:1 1 170px;">
            <div class="subtle" style="font-size:11px;">${AXIS_LABELS[ak] || ak}</div>
            <div style="margin-top:4px;">${tierBadge(av)}</div>
          </div>`).join("")}
        </div>
      </div>`;
  }
  const flagHtml = (c.gating_flags && c.gating_flags.length) ? `
    <div class="callout bad" style="margin:10px 0 0; font-size:13px;">
      <strong>v0.5 Calibration-Forensics Gating Flags:</strong> ${c.gating_flags.map(f => `<code>${f}</code>`).join(", ")}
      (Reward capped <code>${fmtScore(c.reward_v04)}</code> &rarr; <code>${fmtScore(c.reward_v05)}</code>)
    </div>` : "";

  el.innerHTML = `
    <div class="inspector-head">
      <div>
        <div class="subtle mono">${a.arm} · ${tid}</div>
        <h3 style="margin:2px 0 0;">${a.harness} on ${a.model}</h3>
      </div>
      <button class="btn" onclick="document.getElementById('trialInspector').style.display='none'">Close</button>
    </div>
    <div style="display:flex; gap:16px; flex-wrap:wrap; font-size:13.5px;">
      <div><strong>v0.4 Reward:</strong> <span class="mono">${c.infra_error ? '429 (infra)' : fmtScore(c.reward_v04)}</span></div>
      <div><strong>v0.5 Gated Reward:</strong> <span class="mono">${c.infra_error ? '429 (infra)' : fmtScore(c.reward_v05)}</span></div>
      <div><strong>Cost:</strong> <span class="mono">${fmtCost(c.cost_usd)}</span></div>
      <div><strong>Duration:</strong> <span class="mono">${c.duration_sec != null ? (c.duration_sec/60).toFixed(1)+' min' : '—'}</span></div>
      <div><strong>Contaminated:</strong> ${c.contaminated ? '<span class="badge bad">YES</span>' : '<span class="badge good">No</span>'}</div>
      ${c.archetype && c.archetype !== '-' ? `<div><strong>Archetype:</strong> <span class="mono">${c.archetype}</span></div>` : ''}
    </div>
    ${flagHtml}
    ${judgeHtml}
  `;
  el.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// -------- CHAPTER 5: PARETO SCATTER & PAIRED STATS --------
function setParetoMode(m) {
  paretoMode = m;
  document.getElementById("btnParetoE2E5").classList.toggle("active", m === "e2e5");
  document.getElementById("btnParetoPost26").classList.toggle("active", m === "post26");
  document.getElementById("btnParetoPre23").classList.toggle("active", m === "pre23");
  document.getElementById("btnParetoV05").classList.toggle("active", m === "v05");
  document.getElementById("btnParetoV04").classList.toggle("active", m === "v04");
  renderPareto();
}

function renderPareto() {
  const isLegacy = paretoMode === "v04" || paretoMode === "v05";
  const W = 940, H = 430, padL = 70, padR = 225, padT = 28, padB = 54;
  const pw = W - padL - padR, ph = H - padT - padB;

  let pts = [];
  let yLabel = "";
  let minY = 0.15, maxY = 0.85;
  let minCost = 0.10, maxCost = 12.0;
  let yTicks = [0.20, 0.35, 0.50, 0.65, 0.70, 0.80];
  let xTicks = [0.10, 0.25, 0.50, 1.0, 2.5, 5.0, 10.0];
  let showGoodLine = !isLegacy;
  let frontierLabel = "";

  if (isLegacy) {
    const mKey = paretoMode === "v05" ? "mean_v05" : "mean_v04";
    const pKey = paretoMode === "v05" ? "pareto_v05" : "pareto_v04";
    minY = 0.60; maxY = 1.01; minCost = 0.08; maxCost = 6.5;
    yTicks = [0.60, 0.70, 0.80, 0.90, 1.00];
    xTicks = [0.10, 0.25, 0.50, 1.0, 2.0, 5.0];
    yLabel = `Legacy 7-Task Composite (${paretoMode.toUpperCase()} — 5 Synth + 2 E2E)`;
    frontierLabel = "7-Task Composite Frontier";
    pts = DATA.arms.filter(a => a.complete_7 && a.mean_cost_usd != null).map(a => ({
      arm: a.arm, family: a.family, harness: a.harness,
      score: a[mKey], cost: a.mean_cost_usd, isPareto: !!a[pKey], primary: true,
      nLabel: "7 tasks", extra: `Total $${a.total_cost_usd.toFixed(2)}`
    }));
  } else if (paretoMode === "e2e5") {
    yLabel = "Track B Live E2E Verified Score (v0.6 Judge-Anchored)";
    frontierLabel = "Matched 5-Task E2E Frontier (n=5)";
    pts = (DATA.v06_decoupled || []).filter(r => r.track_b_all_verified_mean != null && r.track_b_all_mean_cost_usd != null).map(r => ({
      arm: r.arm, family: r.family, harness: r.harness,
      score: r.track_b_all_verified_mean, cost: r.track_b_all_mean_cost_usd,
      isPareto: !!r.pareto_e2e_5task, primary: r.track_b_e2e_n === 5,
      nLabel: r.track_b_e2e_n === 5 ? "All 5 Live E2E (incl. 3 Post-2026)" : (r.track_b_post2026_n > 0 ? `${r.track_b_e2e_n} E2E (incl. Sahel)` : `${r.track_b_e2e_n} Pre-2023 E2E only`),
      extra: `Good+: ${r.track_b_good_or_excellent_count}/${r.track_b_e2e_n} · Det Prov: ${fmtScore(r.track_b_all_det_mean)}`
    }));
  } else if (paretoMode === "post26") {
    yLabel = "Post-Cutoff 2026 E2E Verified Score (Tasks 9, 10, 11)";
    frontierLabel = "Complete Post-2026 Frontier (n=3)";
    minY = 0.15; maxY = 0.85; minCost = 0.10; maxCost = 8.0;
    xTicks = [0.10, 0.25, 0.50, 1.0, 2.5, 5.0];
    pts = (DATA.v06_decoupled || []).filter(r => r.track_b_post2026_n > 0 && r.track_b_post2026_verified_mean != null && r.track_b_post2026_mean_cost_usd != null).map(r => ({
      arm: r.arm, family: r.family, harness: r.harness,
      score: r.track_b_post2026_verified_mean, cost: r.track_b_post2026_mean_cost_usd,
      isPareto: !!r.pareto_post2026, primary: r.track_b_post2026_n === 3,
      nLabel: r.track_b_post2026_n === 3 ? "All 3 Post-Cutoff 2026 Tasks (9, 10, 11)" : `${r.track_b_post2026_n} Post-2026 Task(s)`,
      extra: `Good+: ${r.track_b_post2026_good_count ?? 0}/${r.track_b_post2026_n}`
    }));
  } else {
    yLabel = "Pre-Cutoff 2023 E2E Verified Score (US RSV & India TB)";
    frontierLabel = "Matched Pre-2023 Frontier (n=2)";
    pts = (DATA.v06_decoupled || []).filter(r => r.track_b_pre2023_n === 2 && r.track_b_pre2023_verified_mean != null && r.track_b_pre2023_mean_cost_usd != null).map(r => ({
      arm: r.arm, family: r.family, harness: r.harness,
      score: r.track_b_pre2023_verified_mean, cost: r.track_b_pre2023_mean_cost_usd,
      isPareto: !!r.pareto_pre2023, primary: true,
      nLabel: "2 Pre-2023 E2E Tasks (US RSV, India TB)",
      extra: `Good+: ${r.track_b_pre2023_good_count ?? 0}/2`
    }));
  }

  const hmP = (DATA.v06_summary && DATA.v06_summary.headline_metrics) || {};
  const nGoodP = hmP.total_good_or_excellent_consensus ?? 0;
  const nJudgedP = hmP.total_judged_e2e_trials ?? DATA.judged_e2e.length;
  const minLogC = Math.log10(minCost), maxLogC = Math.log10(maxCost);
  const sx = c => padL + ((Math.log10(Math.max(minCost, c)) - minLogC) / (maxLogC - minLogC)) * pw;
  const sy = y => padT + (1 - (Math.max(minY, Math.min(maxY, y)) - minY) / (maxY - minY)) * ph;

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  yTicks.forEach(yv => {
    const yy = sy(yv);
    const isGood = showGoodLine && Math.abs(yv - 0.70) < 1e-6;
    svg += `<line x1="${padL}" y1="${yy}" x2="${W-padR}" y2="${yy}" stroke="${isGood ? 'var(--bad)' : 'var(--border)'}" stroke-width="${isGood ? 1.8 : 1}" stroke-dasharray="${isGood ? '6,4' : '3,3'}" />`;
    svg += `<text x="${padL-10}" y="${yy+4}" text-anchor="end" fill="${isGood ? 'var(--bad)' : 'var(--subtle)'}" font-size="11" font-weight="${isGood ? 700 : 400}" font-family="var(--mono)">${yv.toFixed(2)}</text>`;
    if (isGood) {
      svg += `<text x="${W-padR-6}" y="${yy-6}" text-anchor="end" fill="var(--bad)" font-size="11" font-weight="700">0.70 Good Scientific Consensus Threshold (${nGoodP} / ${nJudgedP} judged trials above)</text>`;
    }
  });
  xTicks.forEach(cv => {
    const xx = sx(cv);
    svg += `<line x1="${xx}" y1="${padT}" x2="${xx}" y2="${H-padB}" stroke="var(--border)" stroke-dasharray="3,3" />`;
    svg += `<text x="${xx}" y="${H-padB+18}" text-anchor="middle" fill="var(--subtle)" font-size="11" font-family="var(--mono)">$${cv >= 1 ? cv.toFixed(1) : cv.toFixed(2)}</text>`;
  });
  svg += `<text x="${padL + pw/2}" y="${H-10}" text-anchor="middle" fill="var(--muted)" font-size="12" font-weight="700">Mean Cost per Live Task (USD, log scale)</text>`;
  svg += `<text x="18" y="${padT + ph/2}" text-anchor="middle" fill="var(--muted)" font-size="12" font-weight="700" transform="rotate(-90 18 ${padT + ph/2})">${yLabel}</text>`;

  // Pareto frontier polyline (matched-denominator primary arms only)
  const front = pts.filter(a => a.isPareto && a.primary).sort((a, b) => a.cost - b.cost);
  if (front.length > 1) {
    const d = front.map((a, i) => `${i===0?'M':'L'} ${sx(a.cost).toFixed(1)} ${sy(a.score).toFixed(1)}`).join(" ");
    svg += `<path d="${d}" fill="none" stroke="var(--accent)" stroke-width="2.4" stroke-dasharray="6,4" opacity="0.9" />`;
  }

  // Secondary non-primary points first (hollow context dots), then primary points on top
  const ordered = pts.slice().sort((a, b) => Number(a.primary) - Number(b.primary) || Number(a.isPareto) - Number(b.isPareto));
  const placedLabels = [];
  ordered.forEach(a => {
    const cx = sx(a.cost), cy = sy(a.score);
    const col = MODEL_COLORS[a.family] || "#64748b";
    const r = a.primary ? (a.isPareto ? 8.5 : 6.5) : 5.2;
    const fill = a.primary ? col : "var(--surface)";
    const stroke = a.primary ? (a.isPareto ? "var(--text)" : "#fff") : col;
    const sw = a.primary ? (a.isPareto ? 2.4 : 1.2) : 2.0;
    const op = a.primary ? 1.0 : 0.72;
    const tip = `<strong>${a.arm}</strong><br/>Harness: ${a.harness} · Model: ${a.family}<br/>Coverage: ${a.nLabel}<br/>Score: <code>${fmtScore(a.score)}</code> · Mean Cost/Task: <code>${fmtCost(a.cost)}</code><br/>${a.extra}<br/>Matched-Set Pareto: <strong>${a.isPareto ? 'YES' : 'No'}</strong>`;
    svg += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" opacity="${op}" style="cursor:pointer;"
      onmousemove="showTip(event, '${tip.replace(/'/g, "\\'")}')" onmouseleave="hideTip()" />`;
    const shouldLabel = a.isPareto || (!isLegacy && a.primary) || (paretoMode === "post26");
    if (shouldLabel) {
      const flipLeft = cx > W - padR - 165;
      const dx = flipLeft ? -11 : 11;
      const anchor = flipLeft ? "end" : "start";
      const suffix = !a.primary && !isLegacy ? ` (n=${a.nLabel.match(/\d+/)?.[0] || 1})` : "";
      const lx = cx + dx;
      let ly = cy - 7;
      for (const dyTry of [-7, 15, -21, 29, -35, 43]) {
        const candY = cy + dyTry;
        const clash = placedLabels.some(p => Math.abs(p.y - candY) < 13 && Math.abs(p.x - lx) < 135);
        if (!clash) { ly = candY; break; }
      }
      placedLabels.push({ x: lx, y: ly });
      svg += `<text x="${lx}" y="${ly}" text-anchor="${anchor}" fill="var(--text)" font-size="10.5" font-weight="${a.isPareto ? 700 : 500}" opacity="${a.primary ? 1 : 0.78}">${a.arm}${suffix}</text>`;
    }
  });

  // Legend
  let ly = padT + 14;
  svg += `<text x="${W-padR+18}" y="${ly}" fill="var(--text)" font-size="12" font-weight="700">Model Family</text>`;
  ["Claude Opus 5.5", "Claude Sonnet 5.5", "GPT-6.2 Sol-HC", "GPT-6.2 Sol"].forEach((f, i) => {
    const y = ly + 22 + i * 22;
    svg += `<circle cx="${W-padR+24}" cy="${y-4}" r="6" fill="${MODEL_COLORS[f]}" />`;
    svg += `<text x="${W-padR+36}" y="${y}" fill="var(--muted)" font-size="12">${f}</text>`;
  });
  const ny = ly + 122;
  svg += `<line x1="${W-padR+18}" y1="${ny}" x2="${W-padR+42}" y2="${ny}" stroke="var(--accent)" stroke-width="2.4" stroke-dasharray="5,3" />`;
  svg += `<text x="${W-padR+48}" y="${ny+4}" fill="var(--muted)" font-size="11">${frontierLabel}</text>`;
  if (!isLegacy && paretoMode !== "pre23") {
    svg += `<circle cx="${W-padR+24}" cy="${ny+24}" r="6" fill="var(--accent)" stroke="var(--text)" stroke-width="2" />`;
    svg += `<text x="${W-padR+38}" y="${ny+28}" fill="var(--muted)" font-size="11">Complete matched set</text>`;
    svg += `<circle cx="${W-padR+24}" cy="${ny+46}" r="5.2" fill="var(--surface)" stroke="var(--accent)" stroke-width="2" />`;
    svg += `<text x="${W-padR+38}" y="${ny+50}" fill="var(--muted)" font-size="11">Partial subset (context)</text>`;
  }

  svg += `</svg>`;
  document.getElementById("paretoChart").innerHTML = svg;
}

function renderPairsTable() {
  const rows = DATA.pairs.slice().sort((a,b) => (a.bootstrap_p ?? 1) - (b.bootstrap_p ?? 1));
  document.getElementById("pairsTable").innerHTML = `<table>
    <thead><tr>
      <th>Arm A (Baseline)</th><th>Arm B (Comparator)</th>
      <th class="num">n</th><th class="num">Mean A</th><th class="num">Mean B</th>
      <th class="num">Delta (B - A)</th><th class="num">95% Boot CI</th><th class="num">Boot p</th>
    </tr></thead>
    <tbody>
      ${rows.map(p => {
        const sig = p.bootstrap_p < 0.05;
        const deltaCol = p.mean_delta_b_minus_a > 0 ? "var(--good)" : p.mean_delta_b_minus_a < 0 ? "var(--bad)" : "var(--muted)";
        return `<tr>
          <td class="mono">${p.arm_a}</td>
          <td class="mono">${p.arm_b}</td>
          <td class="num">${p.n_paired}</td>
          <td class="num">${p.mean_a.toFixed(3)}</td>
          <td class="num">${p.mean_b.toFixed(3)}</td>
          <td class="num" style="font-weight:700; color:${deltaCol};">${p.mean_delta_b_minus_a >= 0 ? '+' : ''}${p.mean_delta_b_minus_a.toFixed(3)}</td>
          <td class="num">[${p.bootstrap_ci_95[0].toFixed(3)}, ${p.bootstrap_ci_95[1].toFixed(3)}]</td>
          <td class="num">${sig ? `<span class="badge good">${p.bootstrap_p.toFixed(4)}*</span>` : p.bootstrap_p.toFixed(4)}</td>
        </tr>`;
      }).join("")}
    </tbody>
  </table>`;
}

// -------- CHAPTER 5: BLINDED JUDGE PANEL & v0.5 GATES --------
function renderAxisChart() {
  const axesKeys = Object.keys(AXIS_LABELS);
  const counts = axesKeys.map(ak => {
    const c = { excellent: 0, good: 0, acceptable: 0, unacceptable: 0 };
    DATA.judged_e2e.forEach(r => {
      const v = (r.axes || {})[ak];
      if (v && c[v] != null) c[v]++;
    });
    const tot = c.excellent + c.good + c.acceptable + c.unacceptable;
    return { key: ak, label: AXIS_LABELS[ak], ...c, tot };
  });

  const W = 540, H = 250, padL = 190, padR = 16, padT = 26, rowH = 38;
  const maxW = W - padL - padR;
  const cols = { excellent: "#047857", good: "#10b981", acceptable: "#f59e0b", unacceptable: "#dc2626" };

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  // Legend
  let lx = padL;
  [["excellent","Excellent"], ["good","Good"], ["acceptable","Acceptable"], ["unacceptable","Unacceptable"]].forEach(([k, lbl]) => {
    svg += `<rect x="${lx}" y="4" width="11" height="11" rx="2" fill="${cols[k]}" />`;
    svg += `<text x="${lx+15}" y="14" fill="var(--muted)" font-size="11">${lbl}</text>`;
    lx += lbl.length * 6.5 + 24;
  });

  counts.forEach((row, i) => {
    const y = padT + i * rowH + 6;
    svg += `<text x="${padL-10}" y="${y+16}" text-anchor="end" fill="var(--text)" font-size="12" font-weight="600">${row.label}</text>`;
    let x = padL;
    ["excellent", "good", "acceptable", "unacceptable"].forEach(tier => {
      const n = row[tier];
      if (!n || !row.tot) return;
      const w = (n / row.tot) * maxW;
      const tip = `<strong>${row.label}</strong><br/>${tier}: ${n} / ${row.tot} (${((n/row.tot)*100).toFixed(0)}%)`;
      svg += `<rect x="${x}" y="${y}" width="${w}" height="24" fill="${cols[tier]}" style="cursor:pointer;"
        onmousemove="showTip(event, '${tip.replace(/'/g, "\\'")}')" onmouseleave="hideTip()" />`;
      if (w >= 24) {
        svg += `<text x="${x + w/2}" y="${y+16}" text-anchor="middle" fill="#fff" font-size="11" font-weight="700">${n}</text>`;
      }
      x += w;
    });
  });
  svg += `</svg>`;
  document.getElementById("axisChart").innerHTML = svg;
}

function setMatrixMode(m) {
  matrixMode = m;
  document.getElementById("btnMatV04").classList.toggle("active", m === "v04");
  document.getElementById("btnMatV05").classList.toggle("active", m === "v05");
  renderConfusionMatrix();
}

function renderConfusionMatrix() {
  const rows = DATA.judged_e2e.filter(r => r.suite === "v0.4");
  const detKey = matrixMode === "v05" ? "reward_v05" : "reward_v04";
  const bucket = v => v >= 0.88 ? "excellent (≥0.88)" : v >= 0.70 ? "good (0.70–0.87)" : v >= 0.45 ? "acceptable (0.45–0.69)" : "unacceptable (<0.45)";
  const detBuckets = ["excellent (≥0.88)", "good (0.70–0.87)", "acceptable (0.45–0.69)", "unacceptable (<0.45)"];
  const jBuckets = ["good", "acceptable", "unacceptable"];
  const counts = {};
  detBuckets.forEach(d => { counts[d] = { good: 0, acceptable: 0, unacceptable: 0 }; });
  rows.forEach(r => {
    const db = bucket(r[detKey] ?? 0);
    const jb = r.consensus_tier || "unacceptable";
    if (counts[db][jb] != null) counts[db][jb]++;
  });

  document.getElementById("confusionMatrix").innerHTML = `<div class="table-wrap"><table>
    <thead><tr><th>Deterministic Tier (${matrixMode.toUpperCase()})</th><th class="num">Judge: Good+</th><th class="num">Judge: Acceptable</th><th class="num">Judge: Unacceptable</th></tr></thead>
    <tbody>
      ${detBuckets.map(db => `<tr>
        <td><strong>${db}</strong></td>
        ${jBuckets.map(jb => {
          const n = counts[db][jb];
          const badCell = (db.startsWith("excellent") || db.startsWith("good")) && jb === "unacceptable" && n > 0;
          return `<td class="num" style="${badCell ? 'background:var(--bad-bg);color:var(--bad);font-weight:800;' : n > 0 ? 'font-weight:700;' : 'color:var(--subtle);'}">${n}${badCell ? ' !' : ''}</td>`;
        }).join("")}
      </tr>`).join("")}
    </tbody>
  </table></div>`;
}

function renderFlaggedTable() {
  const list = (DATA.v05_regrade && DATA.v05_regrade.flagged_trials) || [];
  document.getElementById("flaggedTable").innerHTML = `<table>
    <thead><tr>
      <th>Arm</th><th>Task</th><th class="num">v0.4 Det</th><th class="num">v0.5 Gated</th><th>Judge</th><th>Calibration-Forensics Flags</th>
    </tr></thead>
    <tbody>
      ${list.map(r => `<tr>
        <td class="mono">${r.arm}</td>
        <td>${r.task === 'e2e-us-rsv-infant-prevention' ? 'US RSV' : 'India TB'}</td>
        <td class="num">${r.v04_reward.toFixed(3)}</td>
        <td class="num" style="font-weight:700; color:var(--warn);">${r.v05_reward.toFixed(3)}</td>
        <td>${tierBadge(r.judge_consensus)}</td>
        <td>${r.gating_flags.map(f => `<span class="badge bad" style="margin:2px;font-family:var(--mono);font-size:10.5px;">${f}</span>`).join("")}</td>
      </tr>`).join("")}
    </tbody>
  </table>`;
}

// -------- CHAPTER 6: v0.5 LIVE VALIDATION --------
function renderChapter6() {
  document.getElementById("task8Cards").innerHTML = DATA.v05_task8.map(r => `
    <div class="card" style="text-align:center;">
      <div class="badge good" style="margin-bottom:6px;">PASS · NO TRAP</div>
      <div class="kpi-val" style="color:var(--good); font-size:28px;">${fmtScore(r.v05_reward)}</div>
      <div style="font-weight:700; font-size:13px; margin-top:6px;">${r.arm}</div>
      <div class="subtle mono" style="margin-top:4px;">${r.arm === 'oracle' ? '$0.00 (ref)' : fmtCost(r.cost_usd)}</div>
    </div>
  `).join("");

  document.getElementById("task9Accordions").innerHTML = DATA.v05_task9.map((r, idx) => {
    const flags = (r.gating_flags || []).map(f => `<span class="badge bad mono">${f}</span>`).join(" ");
    const pj = r.judge_individual ? Object.entries(r.judge_individual).map(([k,v]) => `${k.split(':')[1] || k}: ${tierBadge(v)}`).join(" &nbsp; ") : `<span class="subtle">Not panel-judged</span>`;
    const axes = r.judge_axis_tiers ? `<div style="display:flex; flex-wrap:wrap; gap:8px; margin-top:10px;">
      ${Object.entries(r.judge_axis_tiers).map(([ak, av]) => `<div class="card" style="padding:7px 10px; flex:1 1 160px;">
        <div class="subtle" style="font-size:11px;">${AXIS_LABELS[ak] || ak}</div>
        <div style="margin-top:3px;">${tierBadge(av)}</div>
      </div>`).join("")}
    </div>` : "";
    const quotes = (r.judge_quotes || []).map(q => `<div class="quote">${escHtml(q)}</div>`).join("");

    return `
      <div class="accordion-item ${idx <= 2 ? 'open' : ''}">
        <div class="accordion-head" onclick="this.parentElement.classList.toggle('open')">
          <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
            <strong class="mono">${escHtml(r.arm)}</strong>
            <span class="badge info">Det v0.5: ${fmtScore(r.v05_reward)} (${escHtml(r.v05_tier)})</span>
            ${r.judge_consensus ? `<span>Judge: ${tierBadge(r.judge_consensus)}</span>` : `<span class="badge neutral">${r.arm==='oracle'?'Oracle Ref':'Incomplete'}</span>`}
            ${flags}
          </div>
          <div class="subtle mono">${escHtml(r.runtime)} · ${r.arm==='oracle' ? '$0.00' : fmtCost(r.cost_usd)} &nbsp; ▾</div>
        </div>
        <div class="accordion-body">
          <p style="margin:0 0 10px; font-size:14px;">${escHtml(r.summary)}</p>
          <div style="font-size:13px; margin-bottom:6px;"><strong>Per-Judge Panel:</strong> ${pj}</div>
          ${axes}
          ${quotes ? `<div style="margin-top:10px;"><strong style="font-size:12.5px;">Blinded Judge Excerpts:</strong>${quotes}</div>` : ""}
        </div>
      </div>
    `;
  }).join("");
}

// -------- CHAPTER 7: ROADMAP CHECKLIST --------
function renderChecklist() {
  const items = [
    { title: "Same-Engine Out-of-Sample Holdout Beating Persistence", desc: "Calibrate the actual mechanistic simulation engine (never an exogenous lstsq regression) and prove out-of-sample holdout skill beats naive persistence or flat-rate carry-forward." },
    { title: "Peak-Calibrated Kinetics & Exact Parameter Semantics", desc: "Solve instantaneous VE(t=0) from hazard-weighted 12m trial VE; verify HR vs (1 - HR) reduction semantics and never mix currency or incidence units." },
    { title: "Coupled Population & Indirect Transmission Dynamics", desc: "Link age-structured immunity, seasonality, and community FOI feedback rather than freezing static multipliers or extrapolating fixed 2015 CFRs." },
    { title: "Programmatic Code-to-Prose & Budget Traceability", desc: "Generate report tables and affordability totals directly from reproduce.py outputs so every component (vaccines, SMC, Dual-AI nets) reconciles exactly with prose." },
    { title: "Strict Hygiene Under Realistic Compute Budgets", desc: "Validate YAML/JSON schemas (no unquoted YAML colons) and keep offline reproduce.py deterministic and well inside verifier timeouts." },
  ];
  document.getElementById("roadmapChecklist").innerHTML = items.map((it, i) => `
    <label style="display:flex; gap:10px; align-items:flex-start; padding:9px 10px; border:1px solid var(--border); border-radius:8px; margin-bottom:8px; cursor:pointer; background:var(--surface-2);">
      <input type="checkbox" style="margin-top:4px; accent-color:var(--accent);" />
      <div>
        <div style="font-weight:700; font-size:13.5px;">${i+1}. ${it.title}</div>
        <div class="subtle" style="font-size:12.5px;">${it.desc}</div>
      </div>
    </label>
  `).join("");
}

// Initialize all views
initStepper();
renderChapter1();
renderTasks("all");
renderChapter3Post2026();
renderHeatmap();
renderPareto();
renderPairsTable();
renderAxisChart();
renderConfusionMatrix();
renderFlaggedTable();
renderChapter6();
renderChecklist();
</script>
</body>
</html>
"""


def main() -> None:
    data = load_data()
    out_path = REPO_ROOT / "results" / "walkthrough.html"
    # Escape closing script tag if any text contains </script>
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__DATA_JSON__", payload)
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
