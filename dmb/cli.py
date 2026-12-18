"""CLI for generating, checking, and grading Disease Model Benchmark tasks."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import tempfile

import yaml

from dmb.e2e_grader import grade_e2e
from dmb.grader import grade_workspace
from dmb.private_suite import (
    compare_arms,
    create_suite_manifest,
    render_comparison_md,
    verify_suite_manifest,
)
from dmb.stress_grader import grade_stress
from dmb.reasoning_judge import (
    compare_trials,
    compute_judge_calibration,
    judge_job,
    judge_trial,
    render_judge_calibration_md,
    render_judge_verdict_md,
    render_pairwise_comparison_md,
)
from dmb.human_calibration import export_human_calibration_packet, import_human_calibration
from dmb.review_deck import build_interactive_review_deck
from dmb.rubric_evolution import (
    QUALITY_TIERS,
    append_adjudication,
    build_adjudication_packet,
    load_yaml_safe,
    regrade_job_snapshots,
    render_adjudication_packet_md,
)
from generators.common import digest_dir

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES_DIR = os.path.join(REPO_ROOT, "examples")
TASKS_MICRO_DIR = os.path.join(EXAMPLES_DIR, "micro")
TASKS_E2E_DIR = os.path.join(EXAMPLES_DIR, "e2e")
TASKS_E2E_V2_DIR = os.path.join(EXAMPLES_DIR, "e2e_v2")
TASKS_STRESS_DIR = os.path.join(EXAMPLES_DIR, "stress")
GENERATORS_DIR = os.path.join(REPO_ROOT, "generators")


def _expand_task_root(root: str) -> list[str]:
    """Return `root` plus any standard category subdirectories that exist under it."""
    if not root:
        return []
    out = [root]
    for sub in ("e2e_v2", "e2e", "micro", "stress", "tasks_e2e_v2", "tasks_e2e", "tasks", "tasks_stress"):
        cand = os.path.join(root, sub)
        if os.path.isdir(cand):
            out.append(cand)
    return out


def resolve_task_roots(explicit_dir: str | None = None, *, kind: str = "all") -> list[str]:
    """Resolve task search directories honoring `--tasks-dir`, `DMB_PRIVATE_TASKS_DIR`, and public `examples/`."""
    roots: list[str] = []
    seen: set[str] = set()

    def _add(path: str) -> None:
        if not path:
            return
        ap = os.path.abspath(os.path.expanduser(path))
        if ap not in seen:
            seen.add(ap)
            roots.append(ap)

    if explicit_dir:
        for p in _expand_task_root(explicit_dir):
            _add(p)

    env_dirs = os.environ.get("DMB_PRIVATE_TASKS_DIR", "").strip()
    if env_dirs:
        for part in env_dirs.split(os.pathsep):
            part = part.strip()
            if part:
                for p in _expand_task_root(part):
                    _add(p)

    defaults_by_kind = {
        "micro": [TASKS_MICRO_DIR],
        "stress": [TASKS_STRESS_DIR],
        "e2e": [TASKS_E2E_V2_DIR, TASKS_E2E_DIR],
        "all": [TASKS_E2E_V2_DIR, TASKS_E2E_DIR, TASKS_MICRO_DIR, TASKS_STRESS_DIR],
    }
    for d in defaults_by_kind.get(kind, defaults_by_kind["all"]):
        _add(d)
    return roots


def _find_task_dir(task_id: str, explicit_dir: str | None = None, *, kind: str = "all") -> str:
    roots = resolve_task_roots(explicit_dir=explicit_dir, kind=kind)
    for root in roots:
        cand = os.path.join(root, task_id)
        if os.path.isdir(cand):
            return cand
    return os.path.join(roots[0], task_id) if roots else os.path.join(EXAMPLES_DIR, task_id)


def _find_e2e_task_dir(task_id: str, explicit_dir: str | None = None) -> str:
    return _find_task_dir(task_id, explicit_dir=explicit_dir, kind="e2e")


def discover_generators() -> dict[str, str]:
    """Dynamically discover deterministic task generators under `generators/*/generate.py`."""
    registry: dict[str, str] = {}
    if not os.path.isdir(GENERATORS_DIR):
        return registry
    for entry in sorted(os.listdir(GENERATORS_DIR)):
        pkg_dir = os.path.join(GENERATORS_DIR, entry)
        gen_py = os.path.join(pkg_dir, "generate.py")
        if os.path.isdir(pkg_dir) and os.path.isfile(gen_py) and not entry.startswith("_"):
            task_id = entry.replace("_", "-")
            registry[task_id] = f"generators.{entry}.generate"
    return registry


PILOT_REGISTRY = discover_generators()


def _generate_one(task_id: str, explicit_dir: str | None = None) -> dict:
    registry = discover_generators()
    mod_name = registry[task_id]
    mod = importlib.import_module(mod_name)
    task_dir = _find_task_dir(task_id, explicit_dir=explicit_dir, kind="all")
    env_dir = os.path.join(task_dir, "environment")
    tests_dir = os.path.join(task_dir, "tests")
    return mod.generate(env_dir, tests_dir)


def cmd_generate(args: argparse.Namespace) -> int:
    registry = discover_generators()
    task_ids = args.tasks or list(registry)
    for tid in task_ids:
        if tid not in registry:
            print(f"Unknown task_id: {tid} (available: {sorted(registry)})", file=sys.stderr)
            return 2
        truth = _generate_one(tid, explicit_dir=getattr(args, "tasks_dir", None))
        print(
            f"[generate] {tid}: seed={truth.get('seed')} "
            f"inputs={len(truth.get('inputs_sha256', {}))} files"
        )
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    registry = discover_generators()
    task_ids = args.tasks or list(registry)
    bad = 0
    for tid in task_ids:
        if tid not in registry:
            print(f"[check] FAIL {tid}: unknown generator (available: {sorted(registry)})")
            bad += 1
            continue
        mod = importlib.import_module(registry[tid])
        task_dir = _find_task_dir(tid, explicit_dir=getattr(args, "tasks_dir", None), kind="all")
        committed_data = os.path.join(task_dir, "environment", "data")
        truth_path = os.path.join(task_dir, "tests", "truth.json")
        if not os.path.isfile(truth_path):
            print(f"[check] FAIL {tid}: tests/truth.json missing (run `dmb generate`)")
            bad += 1
            continue
        with open(truth_path, encoding="utf-8") as f:
            committed_truth = json.load(f)
        with tempfile.TemporaryDirectory() as td:
            fresh_env = os.path.join(td, "environment")
            fresh_tests = os.path.join(td, "tests")
            fresh_truth = mod.generate(fresh_env, fresh_tests)
            fresh_hashes = digest_dir(os.path.join(fresh_env, "data"))
            committed_hashes = digest_dir(committed_data) if os.path.isdir(committed_data) else {}
        if fresh_hashes != committed_hashes:
            print(f"[check] FAIL {tid}: committed data/ differs from generator")
            bad += 1
        elif committed_truth.get("inputs_sha256") != committed_hashes:
            print(f"[check] FAIL {tid}: truth.json inputs_sha256 does not match data/")
            bad += 1
        elif fresh_truth != committed_truth:
            diff_keys = sorted(k for k in set(fresh_truth) | set(committed_truth) if fresh_truth.get(k) != committed_truth.get(k))
            print(f"[check] FAIL {tid}: truth.json differs from generator on keys {diff_keys}")
            bad += 1
        else:
            print(f"[check] OK   {tid}: {len(committed_hashes)} input files match deterministic generator")
    return 1 if bad else 0


def cmd_grade(args: argparse.Namespace) -> int:
    task_dir = _find_task_dir(args.task_id, explicit_dir=getattr(args, "tasks_dir", None), kind="micro")
    tests_dir = os.path.join(task_dir, "tests")
    with open(os.path.join(tests_dir, "rubric.yaml"), encoding="utf-8") as f:
        rubric = yaml.safe_load(f)
    with open(os.path.join(tests_dir, "truth.json"), encoding="utf-8") as f:
        truth = json.load(f)
    res = grade_workspace(
        output_dir=args.output_dir,
        rubric=rubric,
        truth=truth,
        workspace_dir=args.workspace_dir,
        tests_dir=tests_dir,
        repo_dir=args.repo_dir,
    )
    print(
        f"{args.task_id}: quality={res['quality']:.4f} gated={res['quality_gated']:.4f} "
        f"primary_layer={res['primary_layer']} fell_for_trap={res['fell_for_trap']}"
    )
    for c in res["checks"]:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['id']:<28} {c['score']:.3f}  {c['detail']}")
    if res["penalties"]:
        print("  PENALTIES:", res["penalties"])
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return 0


def cmd_grade_e2e(args: argparse.Namespace) -> int:
    task_dir = _find_e2e_task_dir(args.task_id, explicit_dir=getattr(args, "tasks_dir", None))
    tests_dir = os.path.join(task_dir, "tests")
    ref_path = os.path.join(tests_dir, "reference_study.json")
    blinding_path = os.path.join(tests_dir, "blinding.yaml")
    res = grade_e2e(
        output_dir=args.output_dir,
        reference_path=ref_path,
        blinding_path=blinding_path if os.path.isfile(blinding_path) else None,
        workspace_dir=args.workspace_dir,
        verify_citations_online=not args.offline_citations,
        run_reproduce=not args.skip_reproduce,
        tests_dir=tests_dir,
    )
    tier_str = res.get("quality_tier", "-")
    arch_str = res.get("matched_archetype", "-")
    liv_str = f" living={res['quality_living']:.4f}" if "quality_living" in res else ""
    print(
        f"{args.task_id}: quality={res['quality']:.4f} gated={res['quality_gated']:.4f}{liv_str} "
        f"tier={tier_str} archetype={arch_str} primary_failure={res['primary_failure_stage']} contaminated={res['contaminated']}"
    )
    print("  Stages:", ", ".join(f"{k}={v:.2f}" for k, v in res["stage_scores"].items()))
    for c in res["checks"]:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['id']:<30} {c['score']:.3f}  {c['detail']}")
    if res.get("living_rubric"):
        lr = res["living_rubric"]
        de = lr.get("decision_eval") or {}
        print(
            f"  Living Rubric v{lr['rubric_version']}: craft={de.get('decision_craft_score', 0):.3f} "
            f"(big={de.get('big_decisions_score', 0):.3f}, small={de.get('small_decisions_score', 0):.3f}) "
            f"needs_adjudication={lr.get('needs_adjudication')}"
        )
        if lr.get("tier_cap_reason"):
            print(f"  Tier Cap: {lr['tier_cap_reason']}")
        for d in de.get("decisions") or []:
            print(f"    [{d['bucket'][:3]}] {d['id']:<30} {d['tier']:<12} ({', '.join(d['evidence'])})")
    if res["penalties"]:
        print("  PENALTIES:", res["penalties"])
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return 0


def cmd_grade_stress(args: argparse.Namespace) -> int:
    task_dir = _find_task_dir(args.task_id, explicit_dir=getattr(args, "tasks_dir", None), kind="stress")
    tests_dir = os.path.join(task_dir, "tests")
    spec_path = os.path.join(tests_dir, "stress_spec.yaml")
    truth_path = os.path.join(tests_dir, "truth.json")
    res = grade_stress(
        output_dir=args.output_dir,
        spec_path=spec_path,
        truth_path=truth_path,
        workspace_dir=args.workspace_dir,
        run_reproduce=not args.skip_reproduce,
    )
    print(
        f"{args.task_id}: quality={res['quality']:.4f} gated={res['quality_gated']:.4f} "
        f"fell_for_bare_trap={res['fell_for_bare_trap']} primary_failure={res['primary_failure_stage']}"
    )
    for c in res["checks"]:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['id']:<30} {c['score']:.3f}  {c['detail']}")
    if res["penalties"]:
        print("  PENALTIES:", res["penalties"])
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Summarize all Harbor job verifier outputs (`dmb_report.json`) under a jobs directory."""
    cand_dirs: list[str] = []
    for dp, dirs, files in os.walk(args.jobs_dir):
        dirs[:] = [
            d for d in sorted(dirs)
            if d not in {"submission_snapshot", "agent", "archive", "backups", "__pycache__", ".git"}
        ]
        norm_parts = os.path.normpath(dp).split(os.sep)
        if any(bad in norm_parts for bad in ("submission_snapshot", "agent", "archive", "backups")):
            continue
        if "dmb_report.json" in files:
            cand_dirs.append(dp)
    cand_dirs.sort()
    verifier_dirs = [dp for dp in cand_dirs if os.path.basename(os.path.normpath(dp)) == "verifier"]
    trusted_dirs = verifier_dirs if verifier_dirs else cand_dirs
    rows = []
    seen_trials: set[tuple[str, str]] = set()
    for dp in trusted_dirs:
        with open(os.path.join(dp, "dmb_report.json"), encoding="utf-8") as f:
            r = json.load(f)
        jv_p = os.path.join(dp, "llm_judge_verdict.json")
        if os.path.isfile(jv_p):
            with open(jv_p, encoding="utf-8") as jvf:
                jv = json.load(jvf)
        else:
            jv = None
        tid = str(r.get("task_id", "?"))
        trial_name = os.path.basename(os.path.dirname(os.path.abspath(dp)))
        key = (tid, trial_name if os.path.basename(os.path.normpath(dp)) == "verifier" else os.path.abspath(dp))
        if key in seen_trials:
            continue
        seen_trials.add(key)
        rows.append((tid, trial_name, r, jv))
    if not rows:
        print(f"No dmb_report.json files found under {args.jobs_dir}")
        return 1
    rows.sort(key=lambda x: (x[0], x[1]))
    has_judge = any(jv is not None for _, _, _, jv in rows)
    if has_judge:
        print("| task_id | trial | quality | gated | det_tier | judge_tier | archetype | flag | primary_failure | checks_passed |")
        print("|---|---|---:|---:|---|---|---|---|---|---:|")
    else:
        print("| task_id | trial | quality | gated | tier | archetype | flag | primary_failure | checks_passed |")
        print("|---|---|---:|---:|---|---|---:|---|---:|")
    q_sum = g_sum = 0.0
    for tid, trial, r, jv in rows:
        n_pass = sum(1 for c in r.get("checks", []) if c.get("passed"))
        n_tot = len(r.get("checks", []))
        q = float(r.get("quality", 0.0))
        g = float(r.get("quality_living") if r.get("quality_living") is not None else r.get("quality_gated", 0.0))
        q_sum += q
        g_sum += g
        flag = "CONTAM" if r.get("contaminated") else ("ADJUD?" if r.get("needs_adjudication") else ("TRAP" if r.get("fell_for_trap") else "ok"))
        prim = r.get("primary_failure_stage") or r.get("primary_layer") or "-"
        tier = r.get("quality_tier") or "-"
        arch = r.get("matched_archetype") or "-"
        if has_judge:
            jt = (jv.get("panel_summary") or {}).get("consensus_tier", "-") if jv else "-"
            print(
                f"| {tid} | {trial} | {q:.3f} | {g:.3f} | {tier} | {jt} | {arch} | {flag} "
                f"| {prim} | {n_pass}/{n_tot} |"
            )
        else:
            print(
                f"| {tid} | {trial} | {q:.3f} | {g:.3f} | {tier} | {arch} | {flag} "
                f"| {prim} | {n_pass}/{n_tot} |"
            )
    if has_judge:
        print(f"| **mean ({len(rows)} trials)** | | **{q_sum/len(rows):.3f}** | **{g_sum/len(rows):.3f}** | | | | | | |")
    else:
        print(f"| **mean ({len(rows)} trials)** | | **{q_sum/len(rows):.3f}** | **{g_sum/len(rows):.3f}** | | | | | |")
    return 0


def cmd_inspect_trial(args: argparse.Namespace) -> int:
    tdirs = resolve_task_roots(explicit_dir=args.tasks_dir, kind="e2e")
    packet = build_adjudication_packet(args.trial_dir, tdirs)
    if args.deep:
        from dmb.reasoning_audit import build_deep_reasoning_audit_prompt
        from dmb.rubric_evolution import _find_task_tests_dir

        tests_dir = _find_task_tests_dir(packet.get("task_id") or "", tdirs)
        if not tests_dir:
            print(f"Could not locate tests dir for task {packet.get('task_id')}", file=sys.stderr)
            return 2
        print(build_deep_reasoning_audit_prompt(args.trial_dir, tests_dir))
        return 0
    if args.json:
        print(json.dumps(packet, indent=2))
    else:
        print(render_adjudication_packet_md(packet))
    return 0


def cmd_adjudicate(args: argparse.Namespace) -> int:
    task_dir = _find_e2e_task_dir(args.task_id, explicit_dir=args.tasks_dir)
    tests_dir = os.path.join(task_dir, "tests")
    if not os.path.isdir(tests_dir):
        print(f"Task tests dir not found: {tests_dir}", file=sys.stderr)
        return 2
    new_arch = None
    if args.add_archetype_json:
        new_arch = json.loads(args.add_archetype_json)
    entry = append_adjudication(
        tests_dir,
        agent=args.agent,
        model=args.model,
        trial_name=args.trial_name,
        approach_summary=args.approach_summary,
        assigned_tier=args.tier,
        reasoning=args.reasoning,
        comparison_to_dossier=args.comparison or "",
        novel_decisions_discovered=args.novel_decision or [],
        rubric_changes=args.rubric_change or [],
        new_rubric_version=args.bump_version,
        new_archetype=new_arch,
    )
    print(
        f"[adjudicate] Recorded {entry['case_id']} for {args.task_id}: tier={entry['assigned_tier']} "
        f"(rubric {entry['rubric_version_before']} -> {entry['rubric_version_after']})"
    )
    return 0


def cmd_regrade(args: argparse.Namespace) -> int:
    tdirs = resolve_task_roots(explicit_dir=args.tasks_dir, kind="e2e")
    rows = regrade_job_snapshots(
        args.jobs_dir,
        tdirs,
        verify_citations_online=args.online_citations,
        run_reproduce=args.run_reproduce,
    )
    if not rows:
        print(f"No saved submission_snapshot/ trials found under {args.jobs_dir}")
        return 1
    print("| task_id | trial | rubric | old_gated | new_gated | living | old_tier -> new_tier | archetype | adj? |")
    print("|---|---|---|---:|---:|---:|---|---|---|")
    for r in rows:
        liv = f"{r['living_score']:.3f}" if r["living_score"] is not None else "-"
        rub = f"{r['old_rubric_version']}->{r['new_rubric_version']}"
        tiers = f"{r['old_tier']} -> {r['new_tier']}"
        adj = "YES" if r["needs_adjudication"] else "no"
        print(
            f"| {r['task_id']} | {r['trial']} | {rub} | {r['old_gated']:.3f} | {r['new_gated']:.3f} "
            f"| {liv} | {tiers} | {r['archetype']} | {adj} |"
        )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
    return 0


def cmd_review_rubric(args: argparse.Namespace) -> int:
    task_dir = _find_e2e_task_dir(args.task_id, explicit_dir=args.tasks_dir)
    tests_dir = os.path.join(task_dir, "tests")
    dossier = load_yaml_safe(os.path.join(tests_dir, "dossier.yaml"))
    anatomy = load_yaml_safe(os.path.join(tests_dir, "problem_anatomy.yaml"))
    lr = load_yaml_safe(os.path.join(tests_dir, "living_rubric.yaml"))
    adj = load_yaml_safe(os.path.join(tests_dir, "adjudication_log.yaml"))

    print(f"# Living Rubric Overview: `{args.task_id}` (v{lr.get('rubric_version', 'base')})")
    if dossier:
        print(f"- **Literature Corpus:** {len(dossier.get('literature_corpus') or [])} full-text studies")
        print(f"- **Core Uncertainties:** {len(dossier.get('core_uncertainties') or [])}")
    if anatomy:
        print(
            f"- **Problem Anatomy:** {len(anatomy.get('answer_components') or [])} layers, "
            f"{len(anatomy.get('valid_solution_paths') or [])} valid paths, "
            f"{len(anatomy.get('data_contradictions') or [])} empirical data contradictions, "
            f"{len(anatomy.get('reasoning_failure_modes') or [])} failure modes"
        )
    print("\n## Valid Solution Archetypes")
    for a in lr.get("solution_archetypes") or []:
        print(f"- `{a['id']}` (ceiling: **{a.get('tier_ceiling', 'excellent')}**) — {a.get('label', '')}")
    if anatomy and anatomy.get("data_contradictions"):
        print("\n## Empirical Data Contradictions & Forensics")
        for dc in anatomy["data_contradictions"]:
            print(f"- [{dc.get('severity', 'high')}] `{dc['id']}`: {dc.get('empirical_evidence', '').strip()[:140]}...")
    print(f"\n## Anticipated Decisions: {len(lr.get('big_decisions') or [])} Big, {len(lr.get('small_decisions') or [])} Small")
    for b in ("big_decisions", "small_decisions"):
        for d in lr.get(b) or []:
            print(f"- [{b[:3]}] `{d['id']}` (w={d.get('weight', 2.0 if b=='big_decisions' else 1.0)}): {d.get('question', '')}")
    cases = adj.get("cases") or []
    print(f"\n## Adjudication Case-Law ({len(cases)} recorded)")
    for c in cases:
        print(f"- **{c['case_id']}** ({c['date']}, {c['agent']}/{c['model']}): `{c['assigned_tier']}` — {c['approach_summary']}")
    return 0


def cmd_judge_trial(args: argparse.Namespace) -> int:
    tdirs = resolve_task_roots(explicit_dir=args.tasks_dir, kind="e2e")
    judges = args.judge_model or ["gemini:gemini-2.5-pro"]
    res = judge_trial(
        args.trial_dir,
        tdirs,
        judges,
        env_files=args.env_file or [],
        save=not args.no_save,
        merge_existing=args.merge_existing,
        timeout_sec=args.timeout_sec,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(render_judge_verdict_md(res))
    return 0


def cmd_judge_job(args: argparse.Namespace) -> int:
    tdirs = resolve_task_roots(explicit_dir=args.tasks_dir, kind="e2e")
    judges = args.judge_model or ["gemini:gemini-2.5-pro"]
    rows = judge_job(
        args.jobs_dir,
        tdirs,
        judges,
        env_files=args.env_file or [],
        only_flagged=args.only_flagged,
        force=args.force,
        merge_existing=args.merge_existing,
        timeout_sec=args.timeout_sec,
    )
    if not rows:
        print(f"No eligible trials found under {args.jobs_dir}")
        return 1
    print("| task_id | trial | det_tier | judge_tier | data_forensics | ambiguity_uq | code_prose | missed_data | fail_modes | rubric_upd |")
    print("|---|---|---|---|---|---|---|---:|---:|---|")
    for r in rows:
        ps = r["panel_summary"]
        ax = ps["axis_consensus_tiers"]
        print(
            f"| {r['task_id']} | {r['trial_name']} | {r['deterministic_tier']} | **{ps['consensus_tier']}** "
            f"| {ax['data_forensics_and_contradiction_handling']} | {ax['uncertainty_and_ambiguity_reasoning']} "
            f"| {ax['code_vs_prose_integrity']} | {len(ps['data_contradictions_missed_or_mishandled'])} "
            f"| {len(ps['failure_modes_triggered'])} | {ps['recommended_rubric_update']} |"
        )
    return 0


def cmd_compare_trials(args: argparse.Namespace) -> int:
    tdirs = resolve_task_roots(explicit_dir=args.tasks_dir, kind="e2e")
    judges = args.judge_model or ["gemini:gemini-2.5-pro"]
    res = compare_trials(
        args.trial_a,
        args.trial_b,
        tdirs,
        judges,
        check_swap=not args.no_swap,
        env_files=args.env_file or [],
        out_path=args.out,
        timeout_sec=args.timeout_sec,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(render_pairwise_comparison_md(res))
    return 0


def cmd_judge_calibration(args: argparse.Namespace) -> int:
    cal = compute_judge_calibration(args.jobs_dirs)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(cal, f, indent=2)
    if args.json:
        print(json.dumps(cal, indent=2))
    else:
        print(render_judge_calibration_md(cal))
    return 0


def cmd_export_human_calibration(args: argparse.Namespace) -> int:
    tdirs = resolve_task_roots(explicit_dir=args.tasks_dir, kind="e2e")
    res = export_human_calibration_packet(
        args.trial_dirs,
        tdirs,
        out_md=args.out_md,
        out_yaml=args.out_yaml,
        out_key_json=args.out_key,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_import_human_calibration(args: argparse.Namespace) -> int:
    tdirs = resolve_task_roots(explicit_dir=args.tasks_dir, kind="e2e")
    res = import_human_calibration(
        args.scoresheet_yaml,
        args.key,
        tdirs,
        write_adjudication=args.write_adjudication,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    if args.manifest_cmd == "create":
        manifest = create_suite_manifest(
            args.tasks_dir,
            out_path=args.out,
            suite_name=args.suite_name,
        )
        print(
            f"[manifest] Created {args.out}: suite={manifest['suite_name']} "
            f"tasks={manifest['n_tasks']} files={manifest['n_files']} sha256={manifest['suite_sha256']}"
        )
        return 0
    if args.manifest_cmd == "verify":
        res = verify_suite_manifest(args.tasks_dir, args.manifest)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            status = "OK" if res["valid"] else "FAILED"
            print(
                f"[manifest] VERIFY {status}: suite={res['suite_name']} "
                f"tasks={res['n_actual_tasks']}/{res['n_expected_tasks']} "
                f"sha256_match={res['suite_sha256_match']}"
            )
            if res["missing_tasks"]:
                print("  Missing tasks:", res["missing_tasks"])
            if res["extra_tasks"]:
                print("  Extra tasks:", res["extra_tasks"])
            if res["modified_files"]:
                print(f"  Modified files ({len(res['modified_files'])}):", res["modified_files"][:5])
            if res["missing_files"]:
                print(f"  Missing files ({len(res['missing_files'])}):", res["missing_files"][:5])
            if res["extra_files"]:
                print(f"  Extra files ({len(res['extra_files'])}):", res["extra_files"][:5])
        return 0 if res["valid"] else 1
    print("Specify `dmb manifest create` or `dmb manifest verify`.", file=sys.stderr)
    return 2


def cmd_compare(args: argparse.Namespace) -> int:
    arm_names = tuple(args.arm_names) if args.arm_names and len(args.arm_names) == 2 else (
        os.path.basename(os.path.abspath(args.arm_a_jobs)),
        os.path.basename(os.path.abspath(args.arm_b_jobs)),
    )
    res = compare_arms(
        args.arm_a_jobs,
        args.arm_b_jobs,
        arm_names=arm_names,
        metric=args.metric,
        pass_threshold=args.pass_threshold,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
            f.write("\n")
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(render_comparison_md(res))
    return 0


def cmd_build_review_deck(args: argparse.Namespace) -> int:
    tdirs = resolve_task_roots(explicit_dir=args.tasks_dir, kind="e2e")
    specs: list[dict] = []
    seen_dirs: set[str] = set()

    for td in args.trial_dirs:
        ab = os.path.abspath(td)
        if ab in seen_dirs:
            continue
        seen_dirs.add(ab)
        specs.append({"trial_dir": ab, "group": "needs_review", "blinded": not args.unblinded})

    if args.reviewed_scoresheet and args.reviewed_key:
        sheet = load_yaml_safe(args.reviewed_scoresheet)
        key = json.load(open(args.reviewed_key, encoding="utf-8"))
        rev_by_id = {a["anchor_id"]: a for a in (sheet.get("anchors") or []) if isinstance(a, dict)}
        for k in key.get("anchors") or []:
            td = os.path.abspath(k["trial_dir"])
            if td in seen_dirs:
                continue
            seen_dirs.add(td)
            aid = k["anchor_id"]
            specs.append({
                "trial_dir": td,
                "case_id": aid,
                "group": "reviewed",
                "blinded": not args.unblind_reviewed,
                "existing_review": rev_by_id.get(aid),
            })

    res = build_interactive_review_deck(
        specs,
        tdirs,
        out_html=args.out,
        out_key_json=args.out_key,
        title=args.title,
        reviewer_name=args.reviewer,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dmb", description="Disease Model Benchmark CLI")
    sub = ap.add_subparsers(dest="cmd")

    g = sub.add_parser("generate", help="Generate deterministic synthetic task datasets and truths")
    g.add_argument("tasks", nargs="*")
    g.add_argument("--tasks-dir", default=None)

    c = sub.add_parser("check", help="Verify committed task inputs and truths match generators")
    c.add_argument("tasks", nargs="*")
    c.add_argument("--tasks-dir", default=None)

    gr = sub.add_parser("grade", help="Grade a local output directory against a micro task's rubric and truth")
    gr.add_argument("task_id")
    gr.add_argument("output_dir")
    gr.add_argument("--workspace-dir", default="/tmp")
    gr.add_argument("--repo-dir", default="/tmp")
    gr.add_argument("--tasks-dir", default=None)
    gr.add_argument("--out", default=None)

    ge = sub.add_parser("grade-e2e", help="Grade an end-to-end real-world task workspace")
    ge.add_argument("task_id")
    ge.add_argument("output_dir")
    ge.add_argument("--workspace-dir", default="/tmp")
    ge.add_argument("--tasks-dir", default=None)
    ge.add_argument("--offline-citations", action="store_true")
    ge.add_argument("--skip-reproduce", action="store_true")
    ge.add_argument("--out", default=None)

    gs = sub.add_parser("grade-stress", help="Grade a local workspace against a stress task's stress_spec.yaml and truth.json")
    gs.add_argument("task_id")
    gs.add_argument("output_dir")
    gs.add_argument("--workspace-dir", default="/app")
    gs.add_argument("--tasks-dir", default=None)
    gs.add_argument("--skip-reproduce", action="store_true")
    gs.add_argument("--out", default=None)

    rp = sub.add_parser("report", help="Render a markdown summary table from Harbor job verifier outputs")
    rp.add_argument("jobs_dir")

    it = sub.add_parser("inspect-trial", help="Generate a structured adjudication review packet for a Harbor trial")
    it.add_argument("trial_dir")
    it.add_argument("--tasks-dir", default=None)
    it.add_argument("--json", action="store_true")
    it.add_argument("--deep", action="store_true", help="Emit full blinded reasoning audit prompt with code, data forensics, and problem anatomy")

    ad = sub.add_parser("adjudicate", help="Record a reasoned adjudication case and optionally update/version-bump living_rubric.yaml")
    ad.add_argument("task_id")
    ad.add_argument("--agent", required=True)
    ad.add_argument("--model", required=True)
    ad.add_argument("--trial-name", required=True)
    ad.add_argument("--tier", required=True, choices=list(QUALITY_TIERS))
    ad.add_argument("--approach-summary", required=True)
    ad.add_argument("--reasoning", required=True)
    ad.add_argument("--comparison", default="")
    ad.add_argument("--novel-decision", action="append", default=[])
    ad.add_argument("--rubric-change", action="append", default=[])
    ad.add_argument("--bump-version", default=None)
    ad.add_argument("--add-archetype-json", default=None)
    ad.add_argument("--tasks-dir", default=None)

    rg = sub.add_parser("regrade", help="Zero-cost historical re-grading of saved submission_snapshot/ runs under latest living rubrics")
    rg.add_argument("jobs_dir")
    rg.add_argument("--tasks-dir", default=None)
    rg.add_argument("--online-citations", action="store_true")
    rg.add_argument("--run-reproduce", action="store_true")
    rg.add_argument("--out", default=None)

    rr = sub.add_parser("review-rubric", help="Display a task's multi-paper dossier, valid archetypes, big/small decisions, and adjudication log")
    rr.add_argument("task_id")
    rr.add_argument("--tasks-dir", default=None)

    jt = sub.add_parser("judge-trial", help="Run a blinded LLM reasoning judge (or multi-model panel) on a saved Harbor trial")
    jt.add_argument("trial_dir")
    jt.add_argument("--judge-model", action="append", default=[], help="provider:model (repeatable for panel, e.g. gemini:gemini-2.5-pro, anthropic:claude-sonnet-4-6, openai:gpt-5)")
    jt.add_argument("--env-file", action="append", default=[], help="Optional .env file(s) containing judge provider API keys")
    jt.add_argument("--tasks-dir", default=None)
    jt.add_argument("--timeout-sec", type=int, default=120)
    jt.add_argument("--merge-existing", action="store_true", help="Reuse matching judge verdicts already saved in llm_judge_verdict.json and only call missing judges")
    jt.add_argument("--no-save", action="store_true")
    jt.add_argument("--json", action="store_true")

    jj = sub.add_parser("judge-job", help="Run blinded LLM reasoning judge across all saved trials in a Harbor job directory")
    jj.add_argument("jobs_dir")
    jj.add_argument("--judge-model", action="append", default=[], help="provider:model (repeatable for panel)")
    jj.add_argument("--env-file", action="append", default=[], help="Optional .env file(s) containing judge provider API keys")
    jj.add_argument("--tasks-dir", default=None)
    jj.add_argument("--only-flagged", action="store_true", help="Judge only trials where needs_adjudication=true")
    jj.add_argument("--force", action="store_true", help="Re-judge even if verifier/llm_judge_verdict.json already exists")
    jj.add_argument("--merge-existing", action="store_true", help="Reuse matching judge verdicts already saved in llm_judge_verdict.json and only call missing judges")
    jj.add_argument("--timeout-sec", type=int, default=120)

    ct = sub.add_parser("compare-trials", help="Run a blinded, position-swap-debiased head-to-head comparison between two trials")
    ct.add_argument("trial_a")
    ct.add_argument("trial_b")
    ct.add_argument("--judge-model", action="append", default=[], help="provider:model (prefer neutral 3rd-family judge)")
    ct.add_argument("--env-file", action="append", default=[])
    ct.add_argument("--tasks-dir", default=None)
    ct.add_argument("--no-swap", action="store_true", help="Disable position-swap debiasing (runs Alpha/Beta order only)")
    ct.add_argument("--timeout-sec", type=int, default=480)
    ct.add_argument("--out", default=None)
    ct.add_argument("--json", action="store_true")

    jc = sub.add_parser("judge-calibration", help="Audit judge severity offsets, weighted kappa, and severity-adjusted tiers across job dirs")
    jc.add_argument("jobs_dirs", nargs="+")
    jc.add_argument("--out", default=None)
    jc.add_argument("--json", action="store_true")

    eh = sub.add_parser("export-human-calibration", help="Export a strictly blinded human-expert calibration packet and YAML scoresheet")
    eh.add_argument("trial_dirs", nargs="+")
    eh.add_argument("--out-md", required=True)
    eh.add_argument("--out-yaml", required=True)
    eh.add_argument("--out-key", required=True)
    eh.add_argument("--tasks-dir", default=None)
    eh.add_argument("--seed", type=int, default=42)

    ih = sub.add_parser("import-human-calibration", help="Import a completed human scoresheet to calibrate LLM judges and optionally update adjudication_log.yaml")
    ih.add_argument("scoresheet_yaml")
    ih.add_argument("--key", required=True)
    ih.add_argument("--tasks-dir", default=None)
    ih.add_argument("--write-adjudication", action="store_true")

    mf = sub.add_parser("manifest", help="Cryptographic SHA-256 pre-registration manifest for private/public task suites")
    mf_sub = mf.add_subparsers(dest="manifest_cmd")
    mf_c = mf_sub.add_parser("create", help="Create a SHA-256 pre-registration manifest for a task suite directory")
    mf_c.add_argument("tasks_dir")
    mf_c.add_argument("--out", required=True, help="Output manifest.sha256.json path")
    mf_c.add_argument("--suite-name", default=None)

    mf_v = mf_sub.add_parser("verify", help="Verify a task suite directory against a manifest.sha256.json")
    mf_v.add_argument("tasks_dir")
    mf_v.add_argument("--manifest", required=True, help="Path to manifest.sha256.json")
    mf_v.add_argument("--json", action="store_true")

    cmp_p = sub.add_parser("compare", help="Run paired bootstrap CI, exact McNemar, Wilcoxon, and quality-vs-cost Pareto comparison between two job arms")
    cmp_p.add_argument("arm_a_jobs")
    cmp_p.add_argument("arm_b_jobs")
    cmp_p.add_argument("--arm-names", nargs=2, default=None, metavar=("NAME_A", "NAME_B"))
    cmp_p.add_argument("--metric", default="reward", choices=["reward", "quality_gated", "quality", "quality_living"])
    cmp_p.add_argument("--pass-threshold", type=float, default=0.70)
    cmp_p.add_argument("--bootstrap", type=int, default=10000)
    cmp_p.add_argument("--seed", type=int, default=42)
    cmp_p.add_argument("--out", default=None)
    cmp_p.add_argument("--json", action="store_true")

    rd = sub.add_parser("build-review-deck", help="Generate a self-contained interactive offline HTML scientific review deck")
    rd.add_argument("trial_dirs", nargs="*")
    rd.add_argument("--out", required=True, help="Output HTML file path")
    rd.add_argument("--out-key", default=None, help="Optional private JSON unblinding key path")
    rd.add_argument("--reviewed-scoresheet", default=None, help="Optional completed scoresheet YAML to include under Reviewed Anchors")
    rd.add_argument("--reviewed-key", default=None, help="Private key JSON matching --reviewed-scoresheet")
    rd.add_argument("--unblinded", action="store_true", help="Show model identities on unreviewed cases (default: strictly blinded)")
    rd.add_argument("--unblind-reviewed", action="store_true", help="Show model identities on already-reviewed anchors")
    rd.add_argument("--title", default="Disease Model Benchmark — Interactive Scientific Review Deck")
    rd.add_argument("--reviewer", default="Reviewer")
    rd.add_argument("--tasks-dir", default=None)
    rd.add_argument("--seed", type=int, default=42)

    args = ap.parse_args(argv)
    if args.cmd == "generate":
        return cmd_generate(args)
    if args.cmd == "check":
        return cmd_check(args)
    if args.cmd == "grade":
        return cmd_grade(args)
    if args.cmd == "grade-e2e":
        return cmd_grade_e2e(args)
    if args.cmd == "grade-stress":
        return cmd_grade_stress(args)
    if args.cmd == "report":
        return cmd_report(args)
    if args.cmd == "inspect-trial":
        return cmd_inspect_trial(args)
    if args.cmd == "adjudicate":
        return cmd_adjudicate(args)
    if args.cmd == "regrade":
        return cmd_regrade(args)
    if args.cmd == "review-rubric":
        return cmd_review_rubric(args)
    if args.cmd == "judge-trial":
        return cmd_judge_trial(args)
    if args.cmd == "judge-job":
        return cmd_judge_job(args)
    if args.cmd == "compare-trials":
        return cmd_compare_trials(args)
    if args.cmd == "judge-calibration":
        return cmd_judge_calibration(args)
    if args.cmd == "export-human-calibration":
        return cmd_export_human_calibration(args)
    if args.cmd == "import-human-calibration":
        return cmd_import_human_calibration(args)
    if args.cmd == "manifest":
        return cmd_manifest(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    if args.cmd == "build-review-deck":
        return cmd_build_review_deck(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
