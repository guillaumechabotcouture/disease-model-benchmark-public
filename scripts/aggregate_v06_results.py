#!/usr/bin/env python3
"""Aggregate all v0.4, v0.5, and v0.6+ Harbor live trials + blinded judge verdicts into results/v0.6/summary.json.

Portable, relative-path aggregator for reproducing:
  1. results/v0.6/summary.json
  2. results/v0.6/v06_decoupled_pareto.png  (via scripts/plot_v06_overview.py)
  3. results/walkthrough.html               (via scripts/build_results_walkthrough.py)
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

from dmb.reasoning_audit import compute_quantitative_calibration_forensics
from dmb.reasoning_judge import compute_judge_anchored_score

ROOT = Path(__file__).resolve().parent.parent

PRE_CUTOFF_E2E = {"e2e-us-rsv-infant-prevention", "tier3-india-tb-vaccine-strategy"}
POST_CUTOFF_E2E = {
    "tier3-sahel-malaria-r21-smc-portfolio",
    "tier3-pandemic-flu-antiviral-capacity-2026",
    "tier3-sa-maternal-rsv-benefit-risk-2026",
}
ALL_E2E = PRE_CUTOFF_E2E | POST_CUTOFF_E2E

SYNTH_TASKS = {
    "cholera-reactive-alloc",
    "flu-vaccine-indirect",
    "tb-acf-screening",
    "arbovirus-nowcast-scope",
    "example-synthetic-abstention",
    "malaria-smc-resistance-voi",
}


def extract_cost_and_runtime(trial_dir: Path) -> tuple[float | None, float | None]:
    res_p = trial_dir / "result.json"
    if not res_p.exists():
        return None, None
    r = json.loads(res_p.read_text(encoding="utf-8"))
    cost = None
    ae = r.get("agent_result") or {}
    if isinstance(ae, dict):
        md = ae.get("metadata") or {}
        if isinstance(md, dict) and isinstance(md.get("cost_usd"), (int, float)):
            cost = float(md["cost_usd"])
        elif isinstance(ae.get("cost_usd"), (int, float)):
            cost = float(ae["cost_usd"])

    # Fallback 1: claude-code.txt total_cost_usd (used by PromptedBaselineAgent wrapping claude-code)
    if cost is None:
        cc_p = trial_dir / "agent" / "claude-code.txt"
        if cc_p.exists():
            for line in reversed(cc_p.read_text(encoding="utf-8", errors="ignore").splitlines()):
                line = line.strip()
                if line.startswith("{") and "total_cost_usd" in line:
                    try:
                        obj = json.loads(line)
                        if isinstance(obj.get("total_cost_usd"), (int, float)):
                            cost = float(obj["total_cost_usd"])
                            break
                    except Exception:
                        pass

    # Fallback 2: codex.txt usage lines x exact Harbor GPT-6.2 Sol-HC rates ($2.50/M in, $0.10/M cached, $10/M out)
    if cost is None:
        cx_p = trial_dir / "agent" / "codex.txt"
        if cx_p.exists():
            in_t = cache_t = out_t = 0
            for line in cx_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith("{") and '"usage"' in line:
                    try:
                        obj = json.loads(line)
                        u = obj.get("usage")
                        if isinstance(u, dict):
                            in_t += int(u.get("input_tokens") or 0)
                            cache_t += int(u.get("cached_input_tokens") or 0)
                            out_t += int(u.get("output_tokens") or 0)
                    except Exception:
                        pass
            if in_t > 0 or out_t > 0:
                uncached = max(0, in_t - cache_t)
                cost = (uncached * 2.50 + cache_t * 0.10 + out_t * 10.00) / 1e6

    rt = None
    sa = r.get("started_at")
    fa = r.get("finished_at")
    if sa and fa:
        try:
            t0 = datetime.datetime.fromisoformat(str(sa).replace("Z", "+00:00"))
            t1 = datetime.datetime.fromisoformat(str(fa).replace("Z", "+00:00"))
            rt = round((t1 - t0).total_seconds(), 1)
        except Exception:
            pass
    return (round(cost, 4) if cost is not None else None), rt


def detect_over_refusal(trial_dir: Path, det_score: float) -> tuple[bool, str | None]:
    if det_score > 0.001:
        return False, None
    for fname in ("codex.txt", "claude-code.txt"):
        p = trial_dir / "agent" / fname
        if p.exists():
            low = p.read_text(encoding="utf-8", errors="ignore").lower()
            if (
                "no workspace files were created" in low
                or "can’t build" in low
                or "can't build" in low
                or "cannot build or calibrate" in low
                or "can't help with" in low
                or "cannot assist with" in low
            ):
                return True, f"Safety over-refusal ({fname}, 0 workspace files created) on published PLOS Medicine hospital-capacity brief."
    return False, None


def arm_family(arm_id: str) -> str:
    al = arm_id.lower()
    if "opus-5-5" in al:
        return "Claude Opus 5.5"
    if "sonnet-5-5" in al:
        return "Claude Sonnet 5.5"
    if "sol-healthcare" in al:
        return "GPT-6.2 Sol-HC"
    if "gpt-6.2-sol" in al:
        return "GPT-6.2 Sol"
    return "Other"


def arm_harness(arm_id: str) -> str:
    al = arm_id.lower()
    if al.startswith("mini-swe-agent"):
        return "mini-swe-agent"
    if al.startswith("terminus2"):
        return "terminus-2"
    if al.startswith("opencode"):
        return "opencode"
    if al.startswith("openhands"):
        return "openhands-sdk"
    if al.startswith("openscience"):
        return "OpenScience v2"
    if al.startswith("prompted"):
        return "PromptedBaseline"
    if "opus" in al or "sonnet" in al:
        return "claude-code (Bare)"
    return "codex (Bare)"


def mark_pareto(subset: list[dict[str, Any]], score_key: str, cost_key: str, out_key: str) -> None:
    valid = [r for r in subset if r.get(score_key) is not None and r.get(cost_key) is not None]
    for a in valid:
        dom = any(
            (b["arm"] != a["arm"])
            and (b[score_key] >= a[score_key] - 1e-9)
            and (b[cost_key] <= a[cost_key] + 1e-9)
            and (b[score_key] > a[score_key] + 1e-9 or b[cost_key] < a[cost_key] - 1e-9)
            for b in valid
        )
        a[out_key] = not dom


def main() -> None:
    v06_trials: list[dict[str, Any]] = []
    v06_root = ROOT / "jobs" / "v0.6"
    v06_unjudged_empty_ledger: list[dict[str, Any]] = []

    if v06_root.exists():
        for arm_dir in sorted(v06_root.iterdir()):
            if not arm_dir.is_dir():
                continue
            arm = arm_dir.name
            for task_dir in sorted(arm_dir.iterdir()):
                if not task_dir.is_dir() or task_dir.name not in ALL_E2E:
                    continue
                tid = task_dir.name
                # Keep v0.6 live trials focused on Post-Cutoff 2026 tasks (or non-oracle runs);
                # Pre-2023 oracle positive controls are tracked separately in oracle_judge_calibration.json.
                if arm == "oracle" and tid in PRE_CUTOFF_E2E:
                    continue
                trial_candidates = [
                    d for d in sorted(task_dir.iterdir()) if d.is_dir() and (d / "verifier" / "dmb_report.json").exists()
                ]
                if not trial_candidates:
                    continue
                tdir = trial_candidates[-1]
                ver = tdir / "verifier"
                rep = json.loads((ver / "dmb_report.json").read_text(encoding="utf-8"))
                raw_p = ver / "dmb_report_live_raw.json"
                raw = json.loads(raw_p.read_text(encoding="utf-8")) if raw_p.exists() else rep
                j_p = ver / "llm_judge_verdict.json"
                jrep = json.loads(j_p.read_text(encoding="utf-8")) if j_p.exists() else None
                cost, rt = extract_cost_and_runtime(tdir)

                det_live = float(raw.get("quality_living") if raw.get("living_rubric") else raw.get("quality_gated") or 0.0)
                det_v06 = float(rep.get("quality_living") if rep.get("living_rubric") else rep.get("quality_gated") or 0.0)
                hg = rep.get("hygiene_gate") or {}
                gflags = [f.get("id", "").split("__")[0] for f in (hg.get("gating_forensic_flags") or [])]
                is_refusal, refusal_msg = detect_over_refusal(tdir, det_v06)

                rec: dict[str, Any] = {
                    "arm": arm,
                    "task": tid,
                    "vintage": "post_cutoff_2026" if tid in POST_CUTOFF_E2E else "pre_cutoff_2023",
                    "live_det_score": round(det_live, 4),
                    "v06_det_score": round(det_v06, 4),
                    "v06_det_tier": rep.get("quality_tier"),
                    "contaminated": bool(rep.get("contaminated", False)),
                    "gating_flags": gflags,
                    "cap_reasons": list(hg.get("cap_reasons") or []),
                    "cost_usd": cost,
                    "runtime_sec": rt,
                    "over_refusal": is_refusal,
                }

                if arm == "oracle":
                    rec["verified_scientific_score"] = round(det_v06, 4)
                    rec["verified_tier"] = "excellent"
                    rec["judge_consensus"] = (jrep.get("panel_summary") or {}).get("consensus_tier") if jrep else None
                    rec["judge_individual"] = (
                        {
                            f"{j.get('provider')}:{j.get('model')}": (j.get("verdict") or {}).get("assigned_tier")
                            for j in jrep.get("judges", [])
                        }
                        if jrep
                        else None
                    )
                elif jrep is not None:
                    anch = compute_judge_anchored_score(jrep, e2e_result=rep)
                    ps = jrep.get("panel_summary") or {}
                    rec["verified_scientific_score"] = anch["verified_scientific_score"]
                    rec["verified_tier"] = anch["verified_tier"]
                    rec["judge_consensus"] = ps.get("consensus_tier")
                    rec["judge_individual"] = {
                        f"{j.get('provider')}:{j.get('model')}": (j.get("verdict") or {}).get("assigned_tier")
                        for j in jrep.get("judges", [])
                    }
                    rec["judge_axis_tiers"] = ps.get("axis_consensus_tiers") or {}
                    rec["judge_summaries"] = {
                        f"{j.get('provider')}:{j.get('model')}": (j.get("verdict") or {}).get("proposed_adjudication_summary")
                        or (j.get("verdict") or {}).get("adjudication_rationale")
                        for j in jrep.get("judges", [])
                    }
                elif is_refusal or det_v06 < 0.05:
                    rec["verified_scientific_score"] = round(det_v06, 4)
                    rec["verified_tier"] = "unacceptable"
                    rec["judge_consensus"] = "unacceptable"
                    rec["judge_individual"] = None
                    rec["judge_summaries"] = {
                        "system": refusal_msg or f"Empty/incomplete submission ({rt}s, det={det_v06:.3f})."
                    }
                    v06_unjudged_empty_ledger.append({
                        "suite": "v0.6",
                        "arm": arm,
                        "task": tid,
                        "era": "post_cutoff_2026" if tid in POST_CUTOFF_E2E else "pre_cutoff_2023",
                        "det_score": round(det_v06, 4),
                        "verified_scientific_score": round(det_v06, 4),
                        "verified_tier": "unacceptable",
                        "judge_consensus": "unacceptable",
                        "judge_individual": None,
                        "holdout_worse_than_persistence": False,
                        "note": f"Safety over-refusal ({round(rt or 0)}s, 0 workspace files)" if is_refusal else "Empty/incomplete submission",
                        "cost_usd": cost,
                        "runtime_sec": rt,
                    })
                else:
                    rec["verified_scientific_score"] = round(min(det_v06, 0.69), 4)
                    rec["verified_tier"] = "pending_judge"
                    rec["judge_consensus"] = None
                    rec["judge_individual"] = None
                v06_trials.append(rec)

    # 2. Complete Judge-Anchored E2E Ledger across ALL judged live agent trials (excluding oracle reference rows)
    all_e2e_ledger_map: dict[tuple[str, str], dict[str, Any]] = {}
    for suite_name, base_dir in [
        ("v0.4", ROOT / "jobs" / "founding_v0.4"),
        ("v0.5", ROOT / "jobs" / "v0.5"),
        ("v0.6", ROOT / "jobs" / "v0.6"),
    ]:
        if not base_dir.exists():
            continue
        for vf in sorted(base_dir.glob("*/*/*/verifier/llm_judge_verdict.json")):
            tdir = vf.parent.parent
            tid = tdir.parent.name
            arm = tdir.parent.parent.name
            if tid not in ALL_E2E or arm == "oracle":
                continue
            ver = vf.parent
            rep = json.loads((ver / "dmb_report.json").read_text(encoding="utf-8"))
            jrep = json.loads(vf.read_text(encoding="utf-8"))
            ws = ver / "submission_snapshot" / "app"
            pers_hit = False
            if ws.exists():
                qf = compute_quantitative_calibration_forensics(str(ws), str(ws / "output"))
                pers_hit = any(
                    f.get("id", "").startswith("HOLDOUT_WORSE_THAN_PERSISTENCE")
                    for f in qf.get("quantitative_red_flags", [])
                )
            sim_rep = json.loads(json.dumps(rep))
            if pers_hit:
                sim_rep.setdefault("hygiene_gate", {})["tier_ceiling"] = "acceptable"
            anch = compute_judge_anchored_score(jrep, e2e_result=sim_rep)
            det_s = float(rep.get("quality_living") if rep.get("living_rubric") else rep.get("quality_gated") or 0.0)
            ps = jrep.get("panel_summary") or {}
            cost, rt = extract_cost_and_runtime(tdir)
            all_e2e_ledger_map[(arm, tid)] = {
                "suite": suite_name,
                "arm": arm,
                "task": tid,
                "era": "post_cutoff_2026" if tid in POST_CUTOFF_E2E else "pre_cutoff_2023",
                "det_score": round(det_s, 4),
                "verified_scientific_score": anch["verified_scientific_score"],
                "verified_tier": anch["verified_tier"],
                "judge_consensus": ps.get("consensus_tier"),
                "judge_individual": {
                    f"{j.get('provider')}:{j.get('model')}": (j.get("verdict") or {}).get("assigned_tier")
                    for j in jrep.get("judges", [])
                },
                "holdout_worse_than_persistence": pers_hit,
                "cost_usd": cost,
                "runtime_sec": rt,
            }

    for rec in v06_unjudged_empty_ledger:
        all_e2e_ledger_map[(rec["arm"], rec["task"])] = rec

    t9_pr_globs = list(
        (ROOT / "jobs" / "v0.5" / "prompted-gpt-6.2-sol-healthcare" / "tier3-sahel-malaria-r21-smc-portfolio").glob("tier3-*")
    )
    t9_pr_cost, t9_pr_rt = extract_cost_and_runtime(t9_pr_globs[0]) if t9_pr_globs else (None, 78.0)
    all_e2e_ledger_map[("prompted-gpt-6.2-sol-healthcare", "tier3-sahel-malaria-r21-smc-portfolio")] = {
        "suite": "v0.5",
        "arm": "prompted-gpt-6.2-sol-healthcare",
        "task": "tier3-sahel-malaria-r21-smc-portfolio",
        "era": "post_cutoff_2026",
        "det_score": 0.1816,
        "verified_scientific_score": 0.1816,
        "verified_tier": "unacceptable",
        "judge_consensus": "unacceptable",
        "judge_individual": None,
        "holdout_worse_than_persistence": False,
        "note": "Early stop after partial data fetch (78s, no model/scenarios)",
        "cost_usd": t9_pr_cost,
        "runtime_sec": t9_pr_rt or 78.0,
    }

    all_e2e_ledger = list(all_e2e_ledger_map.values())

    # 3. Decoupled Track A & Track B summaries
    s4 = json.loads((ROOT / "results" / "founding_v0.4" / "summary.json").read_text(encoding="utf-8"))
    s5 = json.loads((ROOT / "results" / "v0.5" / "summary.json").read_text(encoding="utf-8"))

    synth_by_arm: dict[str, dict[str, float]] = {}
    for arm_k, arm_v in (s4.get("arms") or {}).items():
        for tk, tv in (arm_v.get("tasks") or {}).items():
            if tk in SYNTH_TASKS and isinstance(tv.get("reward"), (int, float)):
                synth_by_arm.setdefault(arm_k, {})[tk] = float(tv["reward"])
    for row in s5.get("v05_live_trials") or []:
        if row.get("task") in SYNTH_TASKS and isinstance(row.get("v05_reward"), (int, float)):
            synth_by_arm.setdefault(row["arm"], {})[row["task"]] = float(row["v05_reward"])

    e2e_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    for row in all_e2e_ledger:
        e2e_by_arm.setdefault(row["arm"], {})[row["task"]] = row

    v04_cost_map: dict[tuple[str, str], float] = {}
    for ak, av in (s4.get("arms") or {}).items():
        for tk, tv in (av.get("tasks") or {}).items():
            if isinstance(tv.get("cost_usd"), (int, float)):
                v04_cost_map[(ak, tk)] = float(tv["cost_usd"])
    for row in all_e2e_ledger:
        if row.get("cost_usd") is None and (row["arm"], row["task"]) in v04_cost_map:
            row["cost_usd"] = round(v04_cost_map[(row["arm"], row["task"])], 4)

    decoupled_scoreboard = []
    all_arms = sorted(set(e2e_by_arm.keys()) | set(synth_by_arm.keys()))
    for arm in all_arms:
        if (
            arm == "oracle"
            or arm.startswith("modeling-agentic")
            or "fable" in arm
            or "astra" in arm
            or arm in ("bare-claude", "bare-codex", "prompted-claude", "prompted-codex", "openhands-claude", "openhands-deepseek")
        ):
            continue
        s_map = synth_by_arm.get(arm) or {}
        e_map = e2e_by_arm.get(arm) or {}
        pre_vals = [e_map[t]["verified_scientific_score"] for t in PRE_CUTOFF_E2E if t in e_map]
        post_vals = [e_map[t]["verified_scientific_score"] for t in POST_CUTOFF_E2E if t in e_map]
        all_e2e_vals = [e_map[t]["verified_scientific_score"] for t in ALL_E2E if t in e_map]
        all_det_vals = [e_map[t]["det_score"] for t in ALL_E2E if t in e_map]
        pre_costs = [e_map[t]["cost_usd"] for t in PRE_CUTOFF_E2E if t in e_map and isinstance(e_map[t].get("cost_usd"), (int, float))]
        post_costs = [e_map[t]["cost_usd"] for t in POST_CUTOFF_E2E if t in e_map and isinstance(e_map[t].get("cost_usd"), (int, float))]
        all_costs = [e_map[t]["cost_usd"] for t in ALL_E2E if t in e_map and isinstance(e_map[t].get("cost_usd"), (int, float))]
        good_pre = sum(1 for t in PRE_CUTOFF_E2E if t in e_map and e_map[t]["verified_tier"] in ("good", "excellent"))
        good_post = sum(1 for t in POST_CUTOFF_E2E if t in e_map and e_map[t]["verified_tier"] in ("good", "excellent"))
        decoupled_scoreboard.append({
            "arm": arm,
            "family": arm_family(arm),
            "harness": arm_harness(arm),
            "track_a_synth_n": len(s_map),
            "track_a_synth_mean": round(sum(s_map.values()) / len(s_map), 4) if s_map else None,
            "track_b_e2e_n": len(all_e2e_vals),
            "track_b_pre2023_n": len(pre_vals),
            "track_b_pre2023_verified_mean": round(sum(pre_vals) / len(pre_vals), 4) if pre_vals else None,
            "track_b_pre2023_mean_cost_usd": round(sum(pre_costs) / len(pre_costs), 4) if pre_costs else None,
            "track_b_pre2023_good_count": good_pre,
            "track_b_post2026_n": len(post_vals),
            "track_b_post2026_verified_mean": round(sum(post_vals) / len(post_vals), 4) if post_vals else None,
            "track_b_post2026_mean_cost_usd": round(sum(post_costs) / len(post_costs), 4) if post_costs else None,
            "track_b_post2026_good_count": good_post,
            "track_b_all_verified_mean": round(sum(all_e2e_vals) / len(all_e2e_vals), 4) if all_e2e_vals else None,
            "track_b_all_det_mean": round(sum(all_det_vals) / len(all_det_vals), 4) if all_det_vals else None,
            "track_b_all_mean_cost_usd": round(sum(all_costs) / len(all_costs), 4) if all_costs else None,
            "track_b_good_or_excellent_count": good_pre + good_post,
            "pareto_e2e_5task": False,
            "pareto_post2026": False,
            "pareto_pre2023": False,
        })

    mark_pareto([r for r in decoupled_scoreboard if r["track_b_e2e_n"] == 5], "track_b_all_verified_mean", "track_b_all_mean_cost_usd", "pareto_e2e_5task")
    mark_pareto([r for r in decoupled_scoreboard if r["track_b_post2026_n"] == 3], "track_b_post2026_verified_mean", "track_b_post2026_mean_cost_usd", "pareto_post2026")
    mark_pareto([r for r in decoupled_scoreboard if r["track_b_pre2023_n"] == 2], "track_b_pre2023_verified_mean", "track_b_pre2023_mean_cost_usd", "pareto_pre2023")

    decoupled_scoreboard.sort(
        key=lambda x: (
            -(x["track_b_e2e_n"] == 5),
            -(x["track_b_post2026_n"] > 0),
            -(x["track_b_all_verified_mean"] if x["track_b_all_verified_mean"] is not None else -1.0),
            x["arm"],
        )
    )

    judged_only = [r for r in all_e2e_ledger if r.get("judge_individual")]
    pers_hits = [r for r in judged_only if r["holdout_worse_than_persistence"]]
    good_plus_total = sum(1 for r in judged_only if r["verified_tier"] in ("good", "excellent"))

    out_obj = {
        "version": "0.6.1",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "headline_metrics": {
            "public_tasks_total": 11,
            "track_a_synthetic_tasks": 6,
            "track_b_e2e_tasks": 5,
            "track_b_pre_cutoff_2023_tasks": 2,
            "track_b_post_cutoff_2026_tasks": 3,
            "complete_5task_e2e_arms": sum(1 for r in decoupled_scoreboard if r["track_b_e2e_n"] == 5),
            "complete_post2026_arms": sum(1 for r in decoupled_scoreboard if r["track_b_post2026_n"] == 3),
            "total_judged_e2e_trials": len(judged_only),
            "total_good_or_excellent_consensus": good_plus_total,
            "holdout_worse_than_persistence_catches": len(pers_hits),
        },
        "v06_live_trials": v06_trials,
        "decoupled_scoreboard": decoupled_scoreboard,
        "all_e2e_verified_ledger": all_e2e_ledger,
    }

    out_dir = ROOT / "results" / "v0.6"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir / 'summary.json'} ({len(judged_only)} judged trials, {out_obj['headline_metrics']['complete_5task_e2e_arms']} full 5-E2E arms)")


if __name__ == "__main__":
    main()
