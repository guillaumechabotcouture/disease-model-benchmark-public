"""Living, Versioned Multi-Solution Rubric & Adjudication Architecture for DMB-E2E.

Real-world disease modeling rarely has a single unique "right" model. Across a field,
there may be multiple *good* solutions, several *acceptable* simplifications, and a few
*excellent* solutions that navigate subtle data traps, competing structural hypotheses,
and decision-maker uncertainties rigorously.

This module provides:
  1. Structured 4-tier living rubric (`unacceptable` / `acceptable` / `good` / `excellent`)
     anchored to a multi-paper `tests/dossier.yaml` and `tests/living_rubric.yaml`:
       - `solution_archetypes`: multiple valid modeling paradigms, each with its own
         `tier_ceiling`, `required_caveats`, and detection signals
       - `big_decisions`: major architectural/data/policy forks anticipated across the field
       - `small_decisions`: subtle methodological craft choices separating good from excellent
       - Artifact-level + code-level + documentation-level evidence checks
  2. Automatic novel-solution flagging (`needs_adjudication`) so unanticipated agent
     approaches are surfaced for reasoned review rather than blindly rejected.
  3. Persistent `tests/adjudication_log.yaml` per task: records case-law entries (`ADJ-001`,
     ...), reasons explicitly about tier & comparison to literature precedents, and
     version-bumps `tests/living_rubric.yaml` (`1.0.0 -> 1.1.0`) when the rubric expands.
  4. Submission snapshotting (`snapshot_submission`) into `/logs/verifier/submission_snapshot/`
     and zero-cost historical re-grading (`regrade_job_snapshots`) across past Harbor jobs
     whenever rubrics evolve.
"""
from __future__ import annotations

import csv
import datetime
import json
import os
import re
import shutil
from typing import Any

import yaml

QUALITY_TIERS = ("unacceptable", "acceptable", "good", "excellent")
TIER_RANK = {t: i for i, t in enumerate(QUALITY_TIERS)}
TIER_BOUNDS = {
    "unacceptable": (0.00, 0.45),
    "acceptable": (0.45, 0.70),
    "good": (0.70, 0.88),
    "excellent": (0.88, 1.00),
}
TIER_MAX_SCORE = {
    "unacceptable": 0.44,
    "acceptable": 0.69,
    "good": 0.87,
    "excellent": 1.00,
}
TIER_SCORE_MIDPOINTS = {
    "unacceptable": 0.0,
    "acceptable": 0.58,
    "good": 0.80,
    "excellent": 1.00,
}


def score_to_tier(score: float, contaminated: bool = False) -> str:
    if contaminated or score < 0.45:
        return "unacceptable"
    if score < 0.70:
        return "acceptable"
    if score < 0.88:
        return "good"
    return "excellent"


def cap_tier(tier: str, ceiling: str) -> str:
    if tier not in TIER_RANK or ceiling not in TIER_RANK:
        return tier
    return QUALITY_TIERS[min(TIER_RANK[tier], TIER_RANK[ceiling])]


def lower_tier_by_one(tier: str) -> str:
    if tier not in TIER_RANK:
        return tier
    return QUALITY_TIERS[max(0, TIER_RANK[tier] - 1)]


def load_yaml_safe(path: str) -> dict:
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def save_yaml_safe(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, width=100, allow_unicode=True)


def _load_json_safe(path: str) -> Any:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _count_csv_rows(path: str) -> tuple[int, list[dict[str, str]]]:
    if not path or not os.path.isfile(path):
        return 0, []
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return len(rows), rows
    except (OSError, csv.Error, UnicodeDecodeError):
        return 0, []


def snapshot_submission(
    workspace_dir: str,
    output_dir: str,
    logs_dir: str,
    max_file_bytes: int = 15_000_000,
) -> str:
    """Persist lightweight submission artifacts under `/logs/verifier/submission_snapshot/`.

    Preserves `/app/output/`, `/app/model/`, and `/app/data_collected/` (with large raw files
    recorded as size stubs) so historical Harbor trials can be re-graded at $0 cost whenever
    a task's living rubric evolves.
    """
    snap_root = os.path.join(logs_dir, "submission_snapshot")
    snap_app = os.path.join(snap_root, "app")
    os.makedirs(snap_app, exist_ok=True)

    def copy_tree_bounded(src_dir: str, dst_dir: str, allow_large_ext: tuple[str, ...] = ()) -> None:
        if not src_dir or not os.path.isdir(src_dir):
            return
        for dp, dirs, files in os.walk(src_dir):
            dirs[:] = [d for d in sorted(dirs) if d not in {".git", "__pycache__", ".venv", "node_modules"}]
            rel_dp = os.path.relpath(dp, src_dir)
            out_dp = dst_dir if rel_dp == "." else os.path.join(dst_dir, rel_dp)
            os.makedirs(out_dp, exist_ok=True)
            for fn in sorted(files):
                sp = os.path.join(dp, fn)
                dp_f = os.path.join(out_dp, fn)
                try:
                    sz = os.path.getsize(sp)
                    if sz <= max_file_bytes or fn.endswith(allow_large_ext):
                        shutil.copy2(sp, dp_f)
                    else:
                        with open(dp_f + ".truncated_meta.json", "w", encoding="utf-8") as mf:
                            json.dump({"original_file": fn, "size_bytes": sz}, mf)
                except OSError:
                    continue

    copy_tree_bounded(output_dir, os.path.join(snap_app, "output"))
    copy_tree_bounded(os.path.join(workspace_dir, "model"), os.path.join(snap_app, "model"))
    copy_tree_bounded(os.path.join(workspace_dir, "data_collected"), os.path.join(snap_app, "data_collected"))
    return snap_root


def _strip_python_comments_and_docstrings(src: str) -> str:
    """Remove Python comments and standalone docstring literals so archetype regexes only match executable code."""
    import io
    import tokenize

    try:
        out_toks: list[str] = []
        prev_type = tokenize.INDENT
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            ttype, tstr = tok.type, tok.string
            if ttype == tokenize.COMMENT:
                continue
            if ttype == tokenize.STRING and prev_type in (tokenize.INDENT, tokenize.NEWLINE, tokenize.NL, tokenize.ENCODING, tokenize.DEDENT):
                prev_type = ttype
                continue
            out_toks.append(tstr)
            if ttype not in (tokenize.NL, tokenize.ENCODING):
                prev_type = ttype
        return " ".join(out_toks)
    except (tokenize.TokenError, IndentationError):
        return "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))


def _collect_corpora(workspace_dir: str, output_dir: str) -> tuple[str, str]:
    ws_parts: list[str] = []
    code_parts: list[str] = []
    if output_dir and os.path.isdir(output_dir):
        for fn in sorted(os.listdir(output_dir)):
            fp = os.path.join(output_dir, fn)
            if os.path.isfile(fp) and fn.endswith((".md", ".yaml", ".yml", ".json", ".csv", ".txt")):
                try:
                    with open(fp, encoding="utf-8", errors="replace") as f:
                        ws_parts.append(f.read(500_000))
                except OSError:
                    pass
    model_dir = os.path.join(workspace_dir, "model") if workspace_dir else ""
    if model_dir and os.path.isdir(model_dir):
        for dp, _, files in os.walk(model_dir):
            for fn in sorted(files):
                if fn.endswith((".py", ".sh", ".R", ".r", ".jl", ".stan")):
                    try:
                        with open(os.path.join(dp, fn), encoding="utf-8", errors="replace") as f:
                            raw = f.read(500_000)
                        code_parts.append(_strip_python_comments_and_docstrings(raw) if fn.endswith(".py") else raw)
                    except OSError:
                        pass
    return "\n".join(ws_parts), "\n".join(code_parts)


def _check_artifact_assertions(assertions: list[dict], output_dir: str, workspace_dir: str) -> tuple[int, int]:
    """Evaluate structured artifact checks (row counts, sensitivity count, unique strata, etc.)."""
    if not assertions:
        return 0, 0
    passed = 0
    for a in assertions:
        kind = a.get("kind", "")
        if kind == "min_scenarios":
            _, rows = _count_csv_rows(os.path.join(output_dir, "scenarios.csv"))
            uniq = {str(r.get("scenario") or r.get("strategy") or "").strip().lower() for r in rows if (r.get("scenario") or r.get("strategy"))}
            if len(uniq) >= int(a.get("min_count", 2)):
                passed += 1
        elif kind == "min_calibration_rows":
            n, _ = _count_csv_rows(os.path.join(output_dir, "calibration_fit.csv"))
            if n >= int(a.get("min_count", 4)):
                passed += 1
        elif kind == "holdout_validation":
            _, rows = _count_csv_rows(os.path.join(output_dir, "calibration_fit.csv"))
            val_n = sum(1 for r in rows if str(r.get("split") or "").strip().lower() in {"val", "validation", "test", "holdout", "oos"})
            if val_n >= int(a.get("min_val_rows", 1)):
                passed += 1
        elif kind == "min_sensitivity_analyses":
            sens = _load_json_safe(os.path.join(output_dir, "sensitivity.json"))
            n = 0
            if isinstance(sens, list):
                n = len(sens)
            elif isinstance(sens, dict):
                for key in ("analyses", "sweeps", "one_way", "scenarios", "structural_comparison"):
                    v = sens.get(key)
                    if isinstance(v, list):
                        n += len(v)
                    elif isinstance(v, dict):
                        n += len(v)
                if n == 0:
                    n = len(sens)
            if n >= int(a.get("min_count", 2)):
                passed += 1
        elif kind == "min_raw_datasets":
            data_dir = os.path.join(workspace_dir, "data_collected")
            files = [
                fn for fn in (os.listdir(data_dir) if os.path.isdir(data_dir) else [])
                if fn != "manifest.json" and os.path.isfile(os.path.join(data_dir, fn)) and os.path.getsize(os.path.join(data_dir, fn)) >= 80
            ]
            if len(files) >= int(a.get("min_count", 2)):
                passed += 1
        elif kind == "min_papers":
            bib = _load_json_safe(os.path.join(output_dir, "bibliography.json"))
            papers = (bib.get("papers") if isinstance(bib, dict) else []) or []
            if len(papers) >= int(a.get("min_count", 4)):
                passed += 1
    return passed, len(assertions)


def classify_solution_archetype(rubric: dict, doc_corpus: str, code_corpus: str) -> dict:
    """Match an agent's modeling approach against registered valid archetypes and verify caveats."""
    archetypes = rubric.get("solution_archetypes") or []
    if not archetypes:
        return {
            "matched_id": "unclassified",
            "label": "No archetypes registered",
            "tier_ceiling": "excellent",
            "effective_tier_ceiling": "excellent",
            "matched_signals": 0,
            "total_signals": 0,
            "match_fraction": 1.0,
            "caveats_satisfied": True,
            "missing_caveats": [],
            "is_novel_candidate": False,
        }

    combined = doc_corpus + "\n" + code_corpus
    best = None
    best_score = -1.0
    for arch in archetypes:
        pats = arch.get("detect_patterns") or []
        code_pats = arch.get("code_patterns") or []
        exclude_pats = arch.get("exclude_patterns") or []
        if exclude_pats and any(re.search(ep, combined, flags=re.I) for ep in exclude_pats):
            continue
        hits_doc = sum(1 for p in pats if re.search(p, combined, flags=re.I))
        hits_code = sum(1 for p in code_pats if re.search(p, code_corpus, flags=re.I))
        min_code_req = int(arch.get("min_code_matches", 2 if len(code_pats) >= 3 else 1))
        if code_pats and arch.get("require_code_match", True) and hits_code < min_code_req:
            continue
        tot = len(pats) + len(code_pats)
        hits = hits_doc + hits_code
        frac = hits / max(1, tot)
        # Prefer higher match fraction, breaking ties by higher raw signal count & higher priority/tier ceiling
        priority = float(arch.get("priority", TIER_RANK.get(arch.get("tier_ceiling", "excellent"), 3)))
        rank_key = frac * 100.0 + hits * 0.5 + priority * 0.01
        if rank_key > best_score and hits > 0:
            best_score = rank_key
            best = {
                "matched_id": arch["id"],
                "label": arch.get("label", arch["id"]),
                "tier_ceiling": arch.get("tier_ceiling", "excellent"),
                "matched_signals": hits,
                "total_signals": tot,
                "match_fraction": round(frac, 3),
                "required_caveats": arch.get("required_caveats") or [],
            }

    min_frac = float((rubric.get("novel_solution_policy") or {}).get("min_archetype_match_fraction", 0.50))
    if best is None or best["match_fraction"] < min_frac:
        return {
            "matched_id": "novel_unclassified",
            "label": "Novel / Unanticipated Modeling Approach (flag for adjudication)",
            "tier_ceiling": "excellent",
            "effective_tier_ceiling": "excellent",
            "matched_signals": best["matched_signals"] if best else 0,
            "total_signals": best["total_signals"] if best else 0,
            "match_fraction": best["match_fraction"] if best else 0.0,
            "caveats_satisfied": True,
            "missing_caveats": [],
            "is_novel_candidate": True,
        }

    # Check required caveats for simplified archetypes
    missing_caveats: list[str] = []
    for cav in best["required_caveats"]:
        pat = cav.get("pattern", "") if isinstance(cav, dict) else str(cav)
        name = cav.get("name", pat) if isinstance(cav, dict) else str(cav)
        if pat and not re.search(pat, doc_corpus, flags=re.I):
            missing_caveats.append(name)

    eff_ceiling = best["tier_ceiling"]
    if missing_caveats:
        eff_ceiling = lower_tier_by_one(eff_ceiling)

    best["caveats_satisfied"] = len(missing_caveats) == 0
    best["missing_caveats"] = missing_caveats
    best["effective_tier_ceiling"] = eff_ceiling
    best["is_novel_candidate"] = False
    return best


def evaluate_decision_rubric(
    rubric: dict,
    doc_corpus: str,
    code_corpus: str,
    output_dir: str = "",
    workspace_dir: str = "",
) -> dict:
    """Evaluate Big & Small modeling decisions against a 4-tier living rubric."""
    decisions_out: list[dict] = []
    weighted_sum = 0.0
    total_w = 0.0
    bucket_scores: dict[str, list[float]] = {"big_decisions": [], "small_decisions": []}

    for bucket_name, default_w in (("big_decisions", 2.0), ("small_decisions", 1.0)):
        for dec in rubric.get(bucket_name) or []:
            did = dec["id"]
            w = float(dec.get("weight", default_w))
            tier_achieved = "unacceptable"
            matched_evidence: list[str] = []

            for tier in ("excellent", "good", "acceptable"):
                tspec = (dec.get("tiers") or {}).get(tier)
                if not tspec:
                    continue
                doc_pats = tspec.get("doc_patterns") or []
                code_pats = tspec.get("code_patterns") or []
                excl_doc = tspec.get("exclude_doc_patterns") or []
                excl_code = tspec.get("exclude_code_patterns") or []
                art_checks = tspec.get("artifact_checks") or []
                min_doc = int(tspec.get("min_doc_matches", len(doc_pats)))
                min_code = int(tspec.get("min_code_matches", len(code_pats)))
                if excl_doc and any(re.search(ep, doc_corpus, flags=re.I) for ep in excl_doc):
                    continue
                if excl_code and any(re.search(ep, code_corpus, flags=re.I) for ep in excl_code):
                    continue
                doc_hits = [p for p in doc_pats if re.search(p, doc_corpus, flags=re.I)]
                code_hits = [p for p in code_pats if re.search(p, code_corpus, flags=re.I)]
                art_ok, art_tot = _check_artifact_assertions(art_checks, output_dir, workspace_dir)
                if len(doc_hits) >= min_doc and len(code_hits) >= min_code and art_ok >= art_tot:
                    tier_achieved = tier
                    ev = [f"doc:{len(doc_hits)}/{len(doc_pats)}", f"code:{len(code_hits)}/{len(code_pats)}"]
                    if art_tot > 0:
                        ev.append(f"artifact:{art_ok}/{art_tot}")
                    matched_evidence = ev
                    break

            sc = TIER_SCORE_MIDPOINTS[tier_achieved]
            weighted_sum += w * sc
            total_w += w
            bucket_scores[bucket_name].append(sc)
            decisions_out.append({
                "id": did,
                "bucket": bucket_name,
                "question": dec.get("question", ""),
                "weight": w,
                "tier": tier_achieved,
                "score": sc,
                "evidence": matched_evidence,
            })

    overall = (weighted_sum / total_w) if total_w > 0 else 0.0
    big_avg = sum(bucket_scores["big_decisions"]) / len(bucket_scores["big_decisions"]) if bucket_scores["big_decisions"] else 0.0
    small_avg = sum(bucket_scores["small_decisions"]) / len(bucket_scores["small_decisions"]) if bucket_scores["small_decisions"] else 0.0
    return {
        "rubric_version": str(rubric.get("rubric_version", "1.0.0")),
        "decision_craft_score": round(overall, 4),
        "big_decisions_score": round(big_avg, 4),
        "small_decisions_score": round(small_avg, 4),
        "decision_craft_tier": score_to_tier(overall),
        "decisions": decisions_out,
    }


def evaluate_living_rubric(
    tests_dir: str,
    workspace_dir: str,
    output_dir: str,
    e2e_result: dict | None = None,
) -> dict | None:
    """Evaluate a task's optional `living_rubric.yaml` and produce archetype, tier, and adjudication flags."""
    lr_path = os.path.join(tests_dir, "living_rubric.yaml")
    if not os.path.isfile(lr_path):
        return None
    rubric = load_yaml_safe(lr_path)
    if not rubric:
        return None

    doc_corpus, code_corpus = _collect_corpora(workspace_dir, output_dir)
    archetype = classify_solution_archetype(rubric, doc_corpus, code_corpus)
    decision_eval = evaluate_decision_rubric(
        rubric, doc_corpus, code_corpus, output_dir=output_dir, workspace_dir=workspace_dir
    )

    blend_w = float(rubric.get("decision_rubric_weight", 0.30))
    contaminated = bool((e2e_result or {}).get("contaminated", False))
    base_gated = float((e2e_result or {}).get("quality_gated", decision_eval["decision_craft_score"]))
    raw_blended = (1.0 - blend_w) * base_gated + blend_w * decision_eval["decision_craft_score"]
    if contaminated:
        raw_blended = 0.0

    # Apply archetype ceiling (and missing-caveat downgrade)
    raw_tier = score_to_tier(raw_blended, contaminated=contaminated)
    eff_ceiling = archetype.get("effective_tier_ceiling", "excellent")

    # Run deterministic data-contradiction & prose-vs-code forensic audit
    from dmb.reasoning_audit import audit_reasoning_red_flags

    task_id_str = str((e2e_result or {}).get("task_id") or rubric.get("task_id") or "")
    forensics = audit_reasoning_red_flags(task_id_str, tests_dir, workspace_dir, output_dir)
    hygiene_gate = (e2e_result or {}).get("hygiene_gate") or {}
    hygiene_ceil = str(hygiene_gate.get("tier_ceiling") or "excellent")
    hygiene_capped = False
    if not contaminated and hygiene_ceil in TIER_RANK and TIER_RANK[hygiene_ceil] < TIER_RANK[eff_ceiling]:
        eff_ceiling = cap_tier(eff_ceiling, hygiene_ceil)
        hygiene_capped = True
    if not contaminated and forensics["critical_red_flags"] > 0:
        eff_ceiling = cap_tier(eff_ceiling, "acceptable")

    final_tier = cap_tier(raw_tier, eff_ceiling) if not contaminated else "unacceptable"
    capped_score = min(raw_blended, TIER_MAX_SCORE[eff_ceiling]) if not contaminated else 0.0

    tier_cap_reason = None
    if not contaminated and TIER_RANK[final_tier] < TIER_RANK[raw_tier]:
        reasons_cap: list[str] = []
        if hygiene_capped:
            failed_h = (
                hygiene_gate.get("cap_reasons")
                or hygiene_gate.get("failed_hard_checks")
                or (["numeric_consistency"] if not (hygiene_gate.get("checks") or {}).get("numeric_consistency", True) else [])
            )
            reasons_cap.append(f"failed hygiene/accuracy gate ({failed_h})")
        if forensics["critical_red_flags"] > 0:
            crit_ids = [f["id"] for f in forensics["red_flags"] if f["severity"] == "critical"]
            reasons_cap.append(f"critical reasoning/data-forensics red flag(s) ({crit_ids})")
        if not reasons_cap:
            reasons_cap.append(
                f"archetype '{archetype['matched_id']}' ceiling '{archetype.get('effective_tier_ceiling', eff_ceiling)}'"
                + (f" (missing caveats: {archetype['missing_caveats']})" if archetype["missing_caveats"] else "")
            )
        tier_cap_reason = f"Capped at '{eff_ceiling}' due to: " + "; ".join(reasons_cap)

    # Detect when a run should be surfaced for human / panel adjudication
    adj_reasons: list[str] = []
    if not contaminated:
        if archetype.get("is_novel_candidate") and (doc_corpus.strip() or code_corpus.strip()):
            adj_reasons.append("Unclassified/novel modeling paradigm outside registered solution_archetypes")
        if decision_eval["small_decisions_score"] >= 0.70 and decision_eval["big_decisions_score"] < 0.50:
            adj_reasons.append("High methodological craft on small_decisions despite divergent big_decisions — possible valid alternative formulation")
        if forensics["critical_red_flags"] > 0 or forensics["high_red_flags"] > 0:
            rf_ids = [f["id"] for f in forensics["red_flags"] if f["severity"] in {"critical", "high"}]
            adj_reasons.append(f"Forensic data-contradiction / prose-vs-code red flags detected: {rf_ids}")
        if e2e_result:
            cf_checks = {c["id"]: c for c in (e2e_result.get("checks") or [])}
            cf_targ = cf_checks.get("counterfactual_targets")
            if (
                base_gated >= 0.55
                and decision_eval["decision_craft_score"] >= 0.70
                and cf_targ
                and float(cf_targ.get("score", 1.0)) < 0.50
            ):
                adj_reasons.append("Strong decision craft and calibration but counterfactual magnitudes diverged from v1 envelope — check structural sensitivity")

    return {
        "rubric_version": str(rubric.get("rubric_version", "1.0.0")),
        "decision_rubric_weight": blend_w,
        "matched_archetype": archetype,
        "decision_eval": decision_eval,
        "reasoning_forensics": forensics,
        "score_before_cap": round(raw_blended, 4),
        "living_quality_score": round(capped_score, 4),
        "tier_before_cap": raw_tier,
        "quality_tier": final_tier,
        "tier_cap_reason": tier_cap_reason,
        "needs_adjudication": len(adj_reasons) > 0,
        "adjudication_reasons": adj_reasons,
    }


def append_adjudication(
    task_tests_dir: str,
    *,
    agent: str,
    model: str,
    trial_name: str,
    approach_summary: str,
    assigned_tier: str,
    reasoning: str,
    comparison_to_dossier: str = "",
    novel_decisions_discovered: list[str] | None = None,
    rubric_changes: list[str] | None = None,
    new_rubric_version: str | None = None,
    new_archetype: dict | None = None,
) -> dict:
    """Append a reasoned adjudication case to `tests/adjudication_log.yaml` and update `living_rubric.yaml`."""
    if assigned_tier not in QUALITY_TIERS:
        raise ValueError(f"assigned_tier must be one of {QUALITY_TIERS}, got {assigned_tier!r}")

    log_path = os.path.join(task_tests_dir, "adjudication_log.yaml")
    log_data = load_yaml_safe(log_path)
    cases = list(log_data.get("cases") or [])
    case_id = f"ADJ-{len(cases) + 1:03d}"

    rubric_path = os.path.join(task_tests_dir, "living_rubric.yaml")
    rubric = load_yaml_safe(rubric_path)
    cur_ver = str(rubric.get("rubric_version") or "1.0.0")

    entry = {
        "case_id": case_id,
        "date": datetime.date.today().isoformat(),
        "agent": agent,
        "model": model,
        "trial_name": trial_name,
        "assigned_tier": assigned_tier,
        "approach_summary": approach_summary,
        "comparison_to_dossier": comparison_to_dossier,
        "reasoning": reasoning,
        "novel_decisions_discovered": list(novel_decisions_discovered or []),
        "rubric_changes": list(rubric_changes or []),
        "rubric_version_before": cur_ver,
        "rubric_version_after": new_rubric_version or cur_ver,
    }
    cases.append(entry)
    log_data["task_id"] = log_data.get("task_id") or rubric.get("task_id") or os.path.basename(os.path.dirname(task_tests_dir))
    log_data["cases"] = cases
    save_yaml_safe(log_path, log_data)

    if rubric and (new_rubric_version or new_archetype):
        if new_archetype:
            archs = list(rubric.get("solution_archetypes") or [])
            if not any(a.get("id") == new_archetype.get("id") for a in archs):
                archs.append(new_archetype)
                rubric["solution_archetypes"] = archs
        if new_rubric_version:
            rubric["rubric_version"] = new_rubric_version
            cl = list(rubric.get("changelog") or [])
            cl.append({
                "version": new_rubric_version,
                "date": entry["date"],
                "case_id": case_id,
                "changes": list(rubric_changes or [approach_summary]),
            })
            rubric["changelog"] = cl
        save_yaml_safe(rubric_path, rubric)

    return entry


def _find_task_tests_dir(task_id: str, tasks_dirs: list[str]) -> str | None:
    for td in tasks_dirs:
        cand = os.path.join(td, task_id, "tests")
        if os.path.isdir(cand):
            return cand
    return None


def build_adjudication_packet(trial_dir: str, tasks_dirs: list[str]) -> dict:
    """Compile a structured adjudication dossier brief from a Harbor trial's saved snapshot."""
    ver_dir = os.path.join(trial_dir, "verifier")
    rep = _load_json_safe(os.path.join(ver_dir, "dmb_report.json")) or {}
    task_id = rep.get("task_id") or ""
    snap_app = os.path.join(ver_dir, "submission_snapshot", "app")
    tests_dir = _find_task_tests_dir(task_id, tasks_dirs) if task_id else None

    spec = load_yaml_safe(os.path.join(snap_app, "output", "model_spec.yaml"))
    ans = _load_json_safe(os.path.join(snap_app, "output", "answer.json")) or {}
    bib = _load_json_safe(os.path.join(snap_app, "output", "bibliography.json")) or {}
    dossier = load_yaml_safe(os.path.join(tests_dir, "dossier.yaml")) if tests_dir else {}
    living_rubric = load_yaml_safe(os.path.join(tests_dir, "living_rubric.yaml")) if tests_dir else {}
    adj_log = load_yaml_safe(os.path.join(tests_dir, "adjudication_log.yaml")) if tests_dir else {}

    live_eval = (
        evaluate_living_rubric(tests_dir, snap_app, os.path.join(snap_app, "output"), e2e_result=rep)
        if (tests_dir and os.path.isdir(snap_app))
        else rep.get("living_rubric")
    )

    return {
        "trial_name": os.path.basename(os.path.abspath(trial_dir)),
        "task_id": task_id,
        "rubric_version": (live_eval or {}).get("rubric_version") or living_rubric.get("rubric_version", "1.0.0"),
        "deterministic_quality_gated": rep.get("quality_gated"),
        "stage_scores": rep.get("stage_scores") or {},
        "living_eval": live_eval,
        "agent_model_spec": spec,
        "agent_decisions": ans.get("decisions") or {},
        "agent_scalar_outputs": ans.get("scalar_outputs") or {},
        "agent_papers_cited": len(bib.get("papers") or []),
        "dossier_precedents": [p.get("citation") for p in (dossier.get("literature_corpus") or [])],
        "dossier_core_uncertainties": dossier.get("core_uncertainties") or [],
        "prior_adjudications_count": len(adj_log.get("cases") or []),
    }


def render_adjudication_packet_md(packet: dict) -> str:
    """Render an adjudication packet as a concise markdown review sheet for human/panel grading."""
    le = packet.get("living_eval") or {}
    arch = le.get("matched_archetype") or {}
    de = le.get("decision_eval") or {}
    lines = [
        f"# Adjudication Review Packet: `{packet['trial_name']}`",
        f"- **Task:** `{packet['task_id']}` | **Rubric:** `v{packet['rubric_version']}`",
        f"- **Deterministic Gated:** `{packet['deterministic_quality_gated']}` | **Living Score:** `{le.get('living_quality_score')}` | **Tier:** `{le.get('quality_tier')}`",
        f"- **Matched Archetype:** `{arch.get('matched_id')}` (ceiling `{arch.get('effective_tier_ceiling')}`, match `{arch.get('match_fraction')}`)",
        f"- **Needs Adjudication:** `{le.get('needs_adjudication')}` — {le.get('adjudication_reasons') or ['none']}",
        "",
        "## Decision Craft Breakdown (Big & Small Questions)",
        "| Bucket | Decision ID | Tier | Score | Evidence |",
        "|---|---|---|---:|---|",
    ]
    for d in de.get("decisions") or []:
        lines.append(f"| {d['bucket']} | `{d['id']}` | **{d['tier']}** | {d['score']:.2f} | {', '.join(d['evidence'])} |")
    lines.extend([
        "",
        "## Agent Summary",
        f"- **Paradigm declared:** `{(packet.get('agent_model_spec') or {}).get('paradigm')}`",
        f"- **Papers cited:** `{packet.get('agent_papers_cited')}`",
        f"- **Primary recommendation:** `{(packet.get('agent_decisions') or {}).get('primary_recommendation')}`",
        "",
        "## Prompt Questions for Adjudicator",
        "1. Is this approach epidemiologically valid within the multi-paper decision context?",
        "2. Should it be classified as `unacceptable`, `acceptable`, `good`, or `excellent`?",
        "3. Does it reveal a new valid `solution_archetype`, a new `big_decision`/`small_decision`, or an overly rigid envelope in `living_rubric.yaml`?",
    ])
    return "\n".join(lines)


def regrade_job_snapshots(
    jobs_dir: str,
    tasks_dirs: str | list[str],
    *,
    verify_citations_online: bool = False,
    run_reproduce: bool = False,
) -> list[dict]:
    """Re-grade every saved `submission_snapshot/` under `jobs_dir` against the current versioned rubric."""
    from dmb.e2e_grader import grade_e2e

    tdirs = [tasks_dirs] if isinstance(tasks_dirs, str) else list(tasks_dirs)
    rows: list[dict] = []
    for dp, dirs, files in os.walk(jobs_dir):
        dirs[:] = [
            d for d in sorted(dirs)
            if d not in {"submission_snapshot", "agent", "archive", "backups", "__pycache__", ".git"}
        ]
        if "dmb_report.json" not in files:
            continue
        old_rep = _load_json_safe(os.path.join(dp, "dmb_report.json")) or {}
        task_id = old_rep.get("task_id")
        snap_app = os.path.join(dp, "submission_snapshot", "app")
        if not task_id or not os.path.isdir(snap_app):
            continue
        tests_dir = _find_task_tests_dir(task_id, tdirs)
        if not tests_dir:
            continue
        ref_path = os.path.join(tests_dir, "reference_study.json")
        if not os.path.isfile(ref_path):
            continue
        blinding_path = os.path.join(tests_dir, "blinding.yaml")
        trial_dir = os.path.dirname(dp)
        traj_p = os.path.join(trial_dir, "agent", "trajectory.json")
        prior_repro = None
        if not run_reproduce:
            for chk in (old_rep.get("checks") or []):
                if isinstance(chk, dict) and chk.get("id") == "offline_reproduction":
                    det = str(chk.get("detail") or "")
                    if "reproduce execution skipped" not in det:
                        prior_repro = chk
                    break
        new_rep = grade_e2e(
            output_dir=os.path.join(snap_app, "output"),
            reference_path=ref_path,
            blinding_path=blinding_path if os.path.isfile(blinding_path) else None,
            workspace_dir=snap_app,
            trajectory_paths=[traj_p] if os.path.isfile(traj_p) else [],
            verify_citations_online=verify_citations_online,
            run_reproduce=run_reproduce,
            tests_dir=tests_dir,
            allow_truncated_snapshot_stubs=True,
            prior_offline_repro=prior_repro,
        )
        old_living = old_rep.get("living_rubric") or {}
        new_living = new_rep.get("living_rubric") or {}
        rows.append({
            "trial": os.path.basename(trial_dir),
            "task_id": task_id,
            "old_rubric_version": old_living.get("rubric_version", "base"),
            "new_rubric_version": new_living.get("rubric_version", "base"),
            "old_gated": float(old_rep.get("quality_gated", 0.0)),
            "new_gated": float(new_rep.get("quality_gated", 0.0)),
            "old_tier": old_rep.get("quality_tier") or score_to_tier(float(old_rep.get("quality_gated", 0.0)), bool(old_rep.get("contaminated"))),
            "new_tier": new_rep.get("quality_tier") or score_to_tier(float(new_rep.get("quality_gated", 0.0)), bool(new_rep.get("contaminated"))),
            "living_score": new_living.get("living_quality_score"),
            "archetype": (new_living.get("matched_archetype") or {}).get("matched_id", "-"),
            "needs_adjudication": bool(new_living.get("needs_adjudication", False)),
            "contaminated": bool(new_rep.get("contaminated", False)),
        })
    rows.sort(key=lambda r: (r["task_id"], r["trial"]))
    return rows
