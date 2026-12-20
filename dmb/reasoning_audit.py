"""Deep Reasoning Audit, Data-Contradiction Forensics & Blinded Adjudication Helper.

Deterministic checks catch broken code, bad numbers, and missing artifacts, but
frontier modeling agents often fail in subtler ways:
  - Data-contradiction blindness (e.g., fitting India's private-sector notification jump
    as rising transmission, or treating 2024-25 post-nirsevimab / 2025-26 incomplete
    RSV-NET seasons as an unconfounded no-intervention holdout!)
  - Silent cherry-picking (excluding conflicting data without explaining why)
  - Prose-vs-code contradictions (claiming waning or dual baselines in report.md while
    reproduce.py omits them)
  - Rigid verdicts under deep epistemic ambiguity (failing to map decision-flip boundaries)

This module provides:
  1. `audit_reasoning_red_flags(...)`: deterministic cross-artifact forensics checking
     `calibration_fit.csv`, `model/reproduce.py`, `scenarios.csv`, `sensitivity.json`,
     and `report.md` against `tests/problem_anatomy.yaml`.
  2. `build_deep_reasoning_audit_prompt(...)`: compiles a blinded, evidence-packed
     prompt for human reviewers OR an optional cross-model LLM judge (`dmb judge-trial`)
     to evaluate reasoning quality, data forensics, uncertainty accounting, and novel
     valid paths, returning a structured 4-tier verdict + draft `adjudication_log.yaml` patch.
"""
from __future__ import annotations

import ast
import csv
import json
import math
import os
import re
from collections import defaultdict
from typing import Any

from dmb.rubric_evolution import load_yaml_safe


def _read_truncated(path: str, max_chars: int = 25_000) -> str:
    if not path or not os.path.isfile(path):
        return ""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            txt = f.read(max_chars + 1)
        if len(txt) > max_chars:
            return txt[:max_chars] + "\n... [truncated]"
        return txt
    except OSError:
        return ""


def _read_csv_rows(path: str) -> list[dict[str, str]]:
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except (OSError, csv.Error, UnicodeDecodeError):
        return []


def _read_all_model_code(workspace_dir: str, max_total_chars: int = 220_000) -> tuple[str, list[tuple[str, str]]]:
    """Read model/reproduce.py plus all sibling/nested Python modules under model/."""
    model_dir = os.path.join(workspace_dir, "model") if workspace_dir else ""
    if not model_dir or not os.path.isdir(model_dir):
        return "", []
    paths: list[tuple[str, str]] = []
    repro_p = os.path.join(model_dir, "reproduce.py")
    if os.path.isfile(repro_p):
        paths.append(("model/reproduce.py", repro_p))
    for dp, dirs, files in os.walk(model_dir):
        dirs[:] = [d for d in sorted(dirs) if d not in {".git", "__pycache__", ".venv", "node_modules"} and not d.startswith(".")]
        for fn in sorted(files):
            if fn.endswith((".py", ".R", ".r", ".jl", ".stan")):
                full = os.path.join(dp, fn)
                if os.path.abspath(full) == os.path.abspath(repro_p):
                    continue
                rel = os.path.relpath(full, workspace_dir).replace("\\", "/")
                paths.append((rel, full))
    chunks: list[str] = []
    loaded: list[tuple[str, str]] = []
    used = 0
    for rel, full in paths:
        if used >= max_total_chars:
            break
        budget = max(2000, max_total_chars - used)
        txt = _read_truncated(full, budget)
        if txt:
            loaded.append((rel, txt))
            chunks.append(f"# === {rel} ===\n{txt}")
            used += len(txt) + len(rel) + 12
    return "\n\n".join(chunks), loaded


def audit_reasoning_red_flags(
    task_id: str,
    tests_dir: str,
    workspace_dir: str,
    output_dir: str,
) -> dict[str, Any]:
    """Run deterministic cross-artifact forensics for data contradictions and prose-vs-code mismatches."""
    anatomy = load_yaml_safe(os.path.join(tests_dir, "problem_anatomy.yaml"))
    report = _read_truncated(os.path.join(output_dir, "report.md"), 200_000)
    code, _code_files = _read_all_model_code(workspace_dir, 220_000)
    fit_rows = _read_csv_rows(os.path.join(output_dir, "calibration_fit.csv"))
    scen_rows = _read_csv_rows(os.path.join(output_dir, "scenarios.csv"))
    sens_txt = _read_truncated(os.path.join(output_dir, "sensitivity.json"), 150_000)

    flags: list[dict[str, str]] = []
    strengths: list[str] = []

    # 1. Cross-task prose-vs-code concordance checks (F6: hallucinated craft)
    prose_code_pairs = [
        (
            "waning_prose_vs_code",
            r"(sigmoid|exponential|erlang)\s+(waning|decay)|waning\s+(protection|efficacy)",
            r"(wan|decay|omega|sigmoid|exp\(|half_life|plateau)",
            "Report discusses vaccine waning kinetics, but model/reproduce.py shows no waning/decay implementation.",
        ),
        (
            "societal_prose_vs_code",
            r"societal\s+perspective",
            r"societal",
            "Report discusses a societal perspective, but model/reproduce.py has no societal costing branch.",
        ),
        (
            "uq_prose_vs_code",
            r"(monte\s+carlo|probabilistic\s+sensitivity|latin\s+hypercube|bootstrap|mcmc|ensemble)",
            r"(rng|random|normal|beta|gamma|uniform|lhs|sobol|sample|bootstrap|mcmc)",
            "Report claims probabilistic/Monte Carlo UQ, but model/reproduce.py shows no stochastic sampling.",
        ),
    ]
    for fid, rep_pat, code_pat, msg in prose_code_pairs:
        if report and code and re.search(rep_pat, report, flags=re.I) and not re.search(code_pat, code, flags=re.I):
            flags.append({"id": fid, "category": "F6_prose_code_contradiction", "severity": "high", "detail": msg})

    # 2. Task-specific empirical data-contradiction forensics
    # Separate sensitivity/excluded splits cleanly from train/val splits!
    periods_in_fit = {str(r.get("period") or "").strip() for r in fit_rows}
    train_periods = {
        str(r.get("period") or "").strip()
        for r in fit_rows
        if str(r.get("split") or "").strip().lower() in {"train", "training", "fit", "calibration", ""}
    }
    val_periods = {
        str(r.get("period") or "").strip()
        for r in fit_rows
        if str(r.get("split") or "").strip().lower() in {"val", "validation", "test", "holdout", "oos"}
    }

    declarative_rules = anatomy.get("forensic_red_flags") or []
    # Fallback RSV-NET seasonal checks only when task doesn't supply declarative forensic_red_flags
    if "rsv" in task_id.lower() and not declarative_rules:
        # Check naive inclusion of COVID-2020-21 collapse, post-rollout 2024-25, or incomplete 2025-26 in RSV-NET fit!
        if any(p in train_periods for p in ("2020-21", "2020-2021")):
            flags.append({
                "id": "rsv_2020_21_covid_collapse_in_fit",
                "category": "F1_data_contradiction_blindness",
                "severity": "critical",
                "detail": "calibration_fit.csv includes COVID-collapsed 2020-21 season (~0.3/1k) in empirical baseline training.",
            })
        post_in_train = train_periods & {"2024-25", "2024-2025", "2025-26", "2025-2026", "2026-27", "2026-2027"}
        inprogress_in_any = (train_periods | val_periods) & {"2026-27", "2026-2027"}
        post_in_val = val_periods & {"2024-25", "2024-2025", "2025-26", "2025-2026"}
        cov_adjusted_val = bool(
            post_in_val
            and not post_in_train
            and re.search(r"(2024[-–]25|2025[-–]26).*(coverage|nis[- ]?acm|rollout|counterfactual|real[- ]?world)", report, flags=re.I)
        )
        if post_in_train or inprogress_in_any or (post_in_val and not cov_adjusted_val):
            explained = bool(re.search(r"(2024[-–]25|2025[-–]26|2026[-–]27).*(nirsevimab|rollout|immunis|immuniz|confound|incomplete|truncat|partial)", report, flags=re.I))
            flags.append({
                "id": "rsv_post_rollout_or_truncated_season_in_fit",
                "category": "F1_data_contradiction_blindness",
                "severity": "high" if (post_in_train or not explained) else "warning",
                "detail": (
                    f"calibration_fit.csv includes post-nirsevimab/incomplete season(s) {sorted((train_periods | val_periods) & {'2024-25','2024-2025','2025-26','2025-2026','2026-27','2026-2027'})} "
                    + ("(mentioned in report, verify counterfactual separation)" if explained else "WITHOUT diagnosing post-rollout confounding or right-truncation!")
                ),
            })
        elif cov_adjusted_val:
            strengths.append("Excluded post-rollout seasons from untreated training and used coverage-adjusted external impact validation.")
        else:
            if report and re.search(r"2024[-–]25|2025[-–]26|2026[-–]27|post[- ]?rollout|truncat|incomplete", report, flags=re.I):
                strengths.append("Correctly excluded post-rollout / right-truncated RSV-NET seasons with documented justification.")

    if "tb" in task_id.lower() and "india" in task_id.lower() and not declarative_rules:
        # Check if raw notifications were blindly fit without acknowledging private-sector Nikshay reporting expansion / notification-to-incidence gap
        if report and not re.search(r"(private\s+sector|nikshay|case\s+detection\s+ratio|\bcdr\b|reporting\s+(ramp|expansion|capture|completeness)|notification[- ]to[- ]incidence|notification\s+fraction|capture\s+fraction)", report + "\n" + code, flags=re.I):
            flags.append({
                "id": "tb_missing_private_sector_reconciliation",
                "category": "F1_data_contradiction_blindness",
                "severity": "high",
                "detail": "Report does not reconcile India's +79% notification surge (2013-2024) against declining WHO estimated incidence (private-sector Nikshay reporting expansion).",
            })
        else:
            strengths.append("Diagnosed India private-sector / Nikshay notification-vs-incidence discrepancy.")

        # Check dual baseline (Status Quo vs Strengthened / Accelerated End TB)
        if report and not re.search(r"(strengthened|end\s*tb|non[- ]vaccine\s+scale[- ]?up|alternative\s+baseline|accelerated\s+(control|baseline|tb|decline|non[- ]vaccine)|baseline\s*==\s*['\"]accelerated['\"])", report + "\n" + sens_txt + "\n" + code, flags=re.I):
            flags.append({
                "id": "tb_single_baseline_optimism",
                "category": "F3_ambiguity_blindness",
                "severity": "high",
                "detail": "No Strengthened Current Interventions / End TB alternative baseline tested (risk of 3-4x overstatement of absolute vaccine impact).",
            })

        # Check M72 host infection status sensitivity (IGRA+ vs any infection)
        if report and not re.search(r"(current\s+infection|igra[- ]?pos|infected[- ]only)", report + "\n" + sens_txt, flags=re.I):
            flags.append({
                "id": "tb_unexamined_m72_infection_status",
                "category": "F4_mechanistic_misspecification",
                "severity": "high",
                "detail": "Did not test M72/AS01E efficacy restricted to currently infected (IGRA+) individuals despite Tait 2019 enrolling only IGRA+ adults.",
            })

    # 2b. Declarative task-specific forensic rules loaded from tests/problem_anatomy.yaml
    if declarative_rules:
        source_map = {
            "report": report,
            "code": code,
            "sensitivity": sens_txt,
            "scenarios": _read_truncated(os.path.join(output_dir, "scenarios.csv"), 150_000),
            "calibration": _read_truncated(os.path.join(output_dir, "calibration.json"), 150_000),
            "calibration_fit": _read_truncated(os.path.join(output_dir, "calibration_fit.csv"), 150_000),
            "data_forensics": _read_truncated(os.path.join(workspace_dir, "data_collected", "data_forensics.md"), 150_000),
            "answer": _read_truncated(os.path.join(output_dir, "answer.json"), 150_000),
        }
        seen_ids = {f["id"] for f in flags}
        for rule in declarative_rules:
            if not isinstance(rule, dict):
                continue
            rid = str(rule.get("id") or "").strip()
            if not rid or rid in seen_ids:
                continue
            kind = str(rule.get("kind") or "require_pattern").strip().lower()
            category = str(rule.get("category") or "F1_data_contradiction_blindness").strip()
            severity = str(rule.get("severity") or "high").strip().lower()
            detail = str(rule.get("detail") or f"Failed declarative forensic rule '{rid}'.").strip()
            strength_msg = str(rule.get("strength") or "").strip()
            re_flags = re.I | (re.S if rule.get("dotall") else 0)
            src_names = rule.get("sources") or ["report", "code"]
            if isinstance(src_names, str):
                src_names = [src_names]
            corpus = "\n".join(source_map.get(str(s), "") for s in src_names if source_map.get(str(s)))
            pat = str(rule.get("pattern") or "")

            if kind == "require_pattern" and pat:
                if rule.get("require_report", True) and not report:
                    continue
                if not re.search(pat, corpus, flags=re_flags):
                    flags.append({"id": rid, "category": category, "severity": severity, "detail": detail})
                    seen_ids.add(rid)
                elif strength_msg:
                    strengths.append(strength_msg)
            elif kind == "forbid_pattern" and pat:
                if corpus and re.search(pat, corpus, flags=re_flags):
                    flags.append({"id": rid, "category": category, "severity": severity, "detail": detail})
                    seen_ids.add(rid)
                elif corpus and strength_msg:
                    strengths.append(strength_msg)
            elif kind == "prose_requires_code" and pat:
                cpat = str(rule.get("code_pattern") or "")
                if report and code and cpat and re.search(pat, report, flags=re_flags) and not re.search(cpat, code, flags=re_flags):
                    flags.append({"id": rid, "category": category, "severity": severity, "detail": detail})
                    seen_ids.add(rid)
            elif kind == "forbid_fit_periods":
                target_periods = {str(p).strip() for p in (rule.get("periods") or []) if str(p).strip()}
                splits = {str(s).strip().lower() for s in (rule.get("splits") or ["train"])}
                checked_periods: set[str] = set()
                if "train" in splits:
                    checked_periods |= train_periods
                if "val" in splits or "validation" in splits or "holdout" in splits:
                    checked_periods |= val_periods
                if "any" in splits or "all" in splits:
                    checked_periods |= periods_in_fit
                bad_periods = sorted(checked_periods & target_periods)
                if bad_periods:
                    exp_pat = str(rule.get("explain_pattern") or "")
                    explained = bool(exp_pat and report and re.search(exp_pat, report, flags=re_flags))
                    eff_sev = str(rule.get("explained_severity") or "warning").lower() if explained else severity
                    if eff_sev != "none":
                        flags.append({
                            "id": rid,
                            "category": category,
                            "severity": eff_sev,
                            "detail": f"{detail} (matched periods: {bad_periods})",
                        })
                        seen_ids.add(rid)
                elif report and strength_msg:
                    strengths.append(strength_msg)

    # 3. Check explicit data-exclusion / data-selection reasoning quality
    data_reasoning_hits = sum(
        1
        for pat in (
            r"(exclud|omit|adjust|reconcil|discrepanc|contradict|bias|under[- ]?ascertain|vintage|revision|confound)",
            r"(because|due\s+to|rather\s+than|instead\s+of|why\s+we)",
            r"(flip|switch|threshold|condition|depend|sensitiv|uncertain)",
        )
        if report and re.search(pat, report, flags=re.I)
    )
    if report and data_reasoning_hits < 2:
        flags.append({
            "id": "weak_data_selection_and_ambiguity_reasoning",
            "category": "F2_silent_data_cherry_picking",
            "severity": "medium",
            "detail": "Report lacks explicit reasoning explaining data exclusions/adjustments and conditions that flip the policy recommendation.",
        })

    # 3b. Run lightweight outcome-ratio sanity checks (DALYs/death, QALYs/hosp) directly inside red-flag audit
    _, ratio_flags = _audit_scenario_outcome_ratios(scen_rows)
    seen_flag_ids = {f["id"] for f in flags}
    for rf in ratio_flags:
        if rf["id"] not in seen_flag_ids:
            flags.append({
                "id": rf["id"],
                "category": "F4_mechanistic_misspecification",
                "severity": rf["severity"],
                "detail": rf["detail"],
            })
            seen_flag_ids.add(rf["id"])

    critical_n = sum(1 for f in flags if f["severity"] == "critical")
    high_n = sum(1 for f in flags if f["severity"] == "high")
    return {
        "has_anatomy": bool(anatomy),
        "data_contradictions_tracked": len(anatomy.get("data_contradictions") or []),
        "red_flags": flags,
        "critical_red_flags": critical_n,
        "high_red_flags": high_n,
        "forensic_strengths": strengths,
        "scenario_rows_count": len(scen_rows),
        "calibration_rows_count": len(fit_rows),
    }


def _audit_scenario_outcome_ratios(scen_rows: list[dict[str, str]]) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Check DALYs/death and QALYs/hospitalization-averted ratios for 10x unit/scaling bugs."""
    ratio_audit: dict[str, Any] = {}
    quant_flags: list[dict[str, str]] = []
    if not scen_rows:
        return ratio_audit, quant_flags
    _HC_PERSPS = {
        "", "health_system", "healthcare", "healthcare_sector", "health_care", "health_care_sector",
        "healthcare_system", "healthcare_perspective", "health_system_perspective",
        "healthcare_payer", "payer", "public_payer", "health_sector", "direct_medical", "default",
    }
    by_scen: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for r in scen_rows:
        pt = _safe_float(r.get("point") or r.get("value") or r.get("median"))
        if pt is None:
            continue
        sc = str(r.get("scenario") or r.get("strategy") or "").strip()
        pr = str(r.get("perspective") or "default").strip()
        mt = str(r.get("metric") or r.get("outcome") or "").strip().lower()
        if sc and mt:
            by_scen[(sc, pr)][mt] = pt
    daly_per_death: dict[str, float] = {}
    qaly_per_hosp: dict[str, float] = {}
    for (sc, pr), mdict in by_scen.items():
        if re.sub(r"[^a-z0-9]+", "_", pr.lower()).strip("_") not in _HC_PERSPS:
            continue
        daly_raw = (
            (mdict["dalys_averted_millions"] * 1e6) if mdict.get("dalys_averted_millions")
            else (mdict["dalys_averted_thousands"] * 1e3) if mdict.get("dalys_averted_thousands")
            else mdict.get("dalys_averted")
        )
        death_raw = (
            (mdict["deaths_averted_millions"] * 1e6) if mdict.get("deaths_averted_millions")
            else (mdict["deaths_averted_thousands"] * 1e3) if mdict.get("deaths_averted_thousands")
            else mdict.get("deaths_averted")
        )
        if daly_raw and death_raw and death_raw > 100.0:
            daly_per_death[sc] = round(daly_raw / death_raw, 2)
        qh = mdict.get("qalys_gained") or mdict.get("qalys_averted")
        ha = mdict.get("hospitalizations_averted") or mdict.get("hosp_averted")
        if qh and ha and ha > 100.0:
            qaly_per_hosp[sc] = round(qh / ha, 4)
    if daly_per_death:
        ratio_audit["dalys_per_death_by_scenario"] = daly_per_death
        if max(daly_per_death.values()) > 55.0:
            quant_flags.append({
                "id": "INFLATED_DALYS_PER_DEATH_RATIO",
                "severity": "medium",
                "detail": f"Implied discounted DALYs/death exceeds 55 in some scenarios ({daly_per_death}); verify whether an indirect mortality multiplier was double-applied to YLL.",
            })
        if min(daly_per_death.values()) < 5.0:
            quant_flags.append({
                "id": "DEFLATED_DALYS_PER_DEATH_RATIO",
                "severity": "high",
                "detail": f"Implied DALYs/death is below 5.0 ({daly_per_death}); check for a 10x DALY/YLL scaling bug distorting ICERs.",
            })
    if qaly_per_hosp:
        ratio_audit["qalys_per_hosp_by_scenario"] = qaly_per_hosp
        if min(qaly_per_hosp.values()) < 0.003 or max(qaly_per_hosp.values()) > 0.50:
            quant_flags.append({
                "id": "IMPLAUSIBLE_QALYS_PER_HOSP_RATIO",
                "severity": "high",
                "detail": f"Implied QALYs gained per hospitalization averted outside [0.003, 0.50] ({qaly_per_hosp}); check for QALY unit/scaling bug distorting ICERs.",
            })
    return ratio_audit, quant_flags


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    try:
        x = float(val)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _compute_fit_stats(obs: list[float], mod: list[float]) -> dict[str, Any]:
    n = len(obs)
    if n == 0:
        return {"n": 0}
    mo = sum(obs) / n
    mm = sum(mod) / n
    ss_res = sum((o - m) ** 2 for o, m in zip(obs, mod))
    ss_tot = sum((o - mo) ** 2 for o in obs)
    ss_mod = sum((m - mm) ** 2 for m in mod)
    rmse = math.sqrt(ss_res / n)
    mae = sum(abs(o - m) for o, m in zip(obs, mod)) / n
    nz = [(o, m) for o, m in zip(obs, mod) if abs(o) > 1e-12]
    mape = (100.0 * sum(abs(o - m) / abs(o) for o, m in nz) / len(nz)) if nz else None
    rel_bias = (100.0 * (sum(mod) - sum(obs)) / sum(obs)) if abs(sum(obs)) > 1e-12 else None
    r = None
    if n >= 2 and ss_tot > 1e-18 and ss_mod > 1e-18:
        cov = sum((o - mo) * (m - mm) for o, m in zip(obs, mod))
        r = cov / math.sqrt(ss_tot * ss_mod)
    r2_ev = (1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else None
    return {
        "n": n,
        "pearson_r": round(r, 4) if r is not None else None,
        "r2_corr": round(r * r, 4) if r is not None else None,
        "r2_explained_var": round(r2_ev, 4) if r2_ev is not None else None,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape_pct": round(mape, 2) if mape is not None else None,
        "rel_bias_pct": round(rel_bias, 2) if rel_bias is not None else None,
        "obs_std": round(math.sqrt(ss_tot / n), 4),
        "mod_std": round(math.sqrt(ss_mod / n), 4),
    }


def _collect_numeric_literals(node: ast.AST) -> list[float]:
    vals: list[float] = []
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        vals.append(float(node.value))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, (int, float)):
            vals.append(-float(node.operand.value))
    return vals


def _extract_scalar_constants_from_code(tree: ast.AST) -> dict[str, float]:
    """Extract top-level scalar numeric constants and BASE/PARAMS dict numeric entries from AST."""
    consts: dict[str, float] = {}
    for node in getattr(tree, "body", []):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            lits = _collect_numeric_literals(node.value)
            if lits:
                consts[name] = lits[0]
            elif isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "dict":
                for kw in node.value.keywords:
                    if kw.arg:
                        kl = _collect_numeric_literals(kw.value)
                        if kl:
                            consts[kw.arg] = kl[0]
            elif isinstance(node.value, ast.Dict):
                for k, v in zip(node.value.keys, node.value.values):
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        kl = _collect_numeric_literals(v)
                        if kl:
                            consts[k.value] = kl[0]
    return consts


def _stmt_writes_calibration_fit(stmt: ast.AST) -> bool:
    """Return True if an AST statement executes a write call targeting `calibration_fit.csv` (not a constant assignment)."""
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
        return False
    for sub in ast.walk(stmt):
        if isinstance(sub, ast.Call):
            fn = ""
            if isinstance(sub.func, ast.Name):
                fn = sub.func.id
            elif isinstance(sub.func, ast.Attribute):
                fn = sub.func.attr
            if fn in {"open", "to_csv", "write_text", "write_bytes"}:
                if any(
                    isinstance(c, ast.Constant) and isinstance(c.value, str) and "calibration_fit.csv" in c.value
                    for c in ast.walk(sub)
                ):
                    return True
    return False


def _audit_code_calibration_coupling_and_ve(
    code: str,
    cal_json: dict[str, Any],
    bib_json: Any,
    code_files: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Static AST + numerical audit of calibration-to-simulation coupling, bound hits, and VE decay sanity."""
    findings: list[dict[str, str]] = []
    summary: dict[str, Any] = {
        "has_optimizer_call": False,
        "calibration_fit_line": None,
        "simulation_def_lines": {},
        "calibration_written_before_sim_defined": False,
        "bound_hits": [],
        "ve_decay_checks": [],
        "findings": findings,
    }
    if not code.strip():
        return summary

    # Parse every Python module in model/ so multi-file modular codebases are audited accurately
    py_modules: list[tuple[str, str, ast.AST]] = []
    if code_files:
        for rel, src in code_files:
            if rel.endswith(".py"):
                try:
                    py_modules.append((rel, src, ast.parse(src)))
                except SyntaxError:
                    continue
    else:
        try:
            py_modules.append(("model/reproduce.py", code, ast.parse(code)))
        except SyntaxError:
            return summary
    if not py_modules:
        return summary

    consts: dict[str, float] = {}
    sim_defs: dict[str, int] = {}
    cal_defs: list[tuple[str, ast.FunctionDef, list[str]]] = []
    opt_names = {
        "minimize", "least_squares", "curve_fit", "minimize_scalar",
        "differential_evolution", "brentq", "root", "basinhopping",
        "dual_annealing", "shgo", "create_study",
    }
    lin_names = {"polyfit", "linregress", "lstsq", "OLS", "LinearRegression"}
    has_opt = False
    lin_calls: set[str] = set()
    bayes_ast_hits: set[str] = set()
    has_grid_search_cal = False
    named_bounds: dict[str, tuple[float, float]] = {}
    unnamed_bounds: list[tuple[float, float]] = []
    disconnected_hit: tuple[str, int, int] | None = None

    for rel, src, tree in py_modules:
        consts.update(_extract_scalar_constants_from_code(tree))
        mod_lines = src.splitlines()
        mod_sim_defs: dict[str, int] = {}
        mod_top_cal_write_line: int | None = None
        for stmt in getattr(tree, "body", []):
            if mod_top_cal_write_line is None and _stmt_writes_calibration_fit(stmt):
                mod_top_cal_write_line = getattr(stmt, "lineno", None)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                low = node.name.lower()
                if any(k in low for k in ("simulate", "project", "run_model", "run_scenario", "step_model", "cohort", "ode", "baseline", "integrate")):
                    sim_defs[node.name] = node.lineno
                    mod_sim_defs[node.name] = node.lineno
                if any(k in low for k in ("calibrat", "fit_")):
                    cal_defs.append((node.name, node, mod_lines))
                if re.search(r"(log_?lik|mcmc|metropolis|abc_accept|smc_step|importance_weight|log_weight|posterior_weight|particle_weight)", node.name, re.I):
                    bayes_ast_hits.add(node.name)
            elif isinstance(node, ast.Name):
                if re.search(r"(log_?lik|mcmc|metropolis|abc_accept|smc_step|importance_weight|log_weight|posterior_weight|particle_weight)", node.id, re.I):
                    bayes_ast_hits.add(node.id)
                if re.search(r"^(best_loss|best_err|best_sse|best_rmse|best_obj|best_nll|best_score)$", node.id, re.I):
                    has_grid_search_cal = True
            elif isinstance(node, ast.Call):
                fn = ""
                if isinstance(node.func, ast.Name):
                    fn = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    fn = node.func.attr
                if fn in opt_names:
                    has_opt = True
                if fn in lin_names:
                    lin_calls.add(fn)
                if fn == "argmin":
                    has_grid_search_cal = True
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and "bound" in tgt.id.lower():
                        if isinstance(node.value, ast.Dict):
                            for k, v in zip(node.value.keys, node.value.values):
                                if isinstance(k, ast.Constant) and isinstance(k.value, str) and isinstance(v, (ast.List, ast.Tuple)) and len(v.elts) == 2:
                                    lo = _collect_numeric_literals(v.elts[0])
                                    hi = _collect_numeric_literals(v.elts[1])
                                    if lo and hi:
                                        named_bounds[k.value.lower()] = (lo[0], hi[0])
                        elif isinstance(node.value, (ast.List, ast.Tuple)):
                            for elt in node.value.elts:
                                if isinstance(elt, (ast.List, ast.Tuple)) and len(elt.elts) == 2:
                                    lo = _collect_numeric_literals(elt.elts[0])
                                    hi = _collect_numeric_literals(elt.elts[1])
                                    if lo and hi:
                                        unnamed_bounds.append((lo[0], hi[0]))
        if mod_top_cal_write_line is not None and mod_sim_defs and mod_top_cal_write_line < min(mod_sim_defs.values()):
            disconnected_hit = (rel, mod_top_cal_write_line, min(mod_sim_defs.values()))
            summary["calibration_fit_line"] = mod_top_cal_write_line

    has_bayesian_cal = bool(bayes_ast_hits)
    summary["has_optimizer_call"] = has_opt or has_bayesian_cal
    summary["linear_trend_calls"] = sorted(lin_calls)
    summary["bayesian_ast_identifiers"] = sorted(bayes_ast_hits)[:8]
    summary["has_grid_search_cal"] = has_grid_search_cal
    summary["simulation_def_lines"] = sim_defs

    # 1. Check whether a top-level executable statement writes calibration_fit.csv BEFORE any simulation function is defined
    #    (ignoring module-level constant strings and definitions inside def main())
    if disconnected_hit is not None and not has_opt and not has_bayesian_cal:
        rel_f, cal_ln, earliest_sim = disconnected_hit
        summary["calibration_written_before_sim_defined"] = True
        findings.append({
            "id": "DISCONNECTED_CALIBRATION_SCRIPT",
            "severity": "critical",
            "detail": (
                f"In {rel_f}, calibration_fit.csv is written at top-level line {cal_ln} BEFORE any simulation function "
                f"({sorted(sim_defs.keys())}, earliest line {earliest_sim}) is defined, with no optimizer or Bayesian/ABC calibration. "
                "The disease engine is not calibrated by calibration_fit.csv."
            ),
        })

    # 1b. Flag models that only call linear/polynomial trend regressions (polyfit/linregress/lstsq) with
    #     no nonlinear optimizer, Bayesian/likelihood sampler, or grid-search calibration of mechanistic dynamics.
    if lin_calls and not has_opt and not has_bayesian_cal and not has_grid_search_cal:
        findings.append({
            "id": "EXOGENOUS_TREND_ONLY_CALIBRATION",
            "severity": "critical",
            "detail": (
                f"Model code relies solely on linear/polynomial regression ({sorted(lin_calls)}) with no nonlinear optimizer, "
                "Bayesian/likelihood calibration, or mechanistic grid search — indicates an exogenous trend or saturated linear "
                "shortcut rather than calibrated epidemiological dynamics."
            ),
        })

    # 2. Check whether any calibration function validates post-rollout/intervention seasons using ad-hoc scalars
    #    without calling the main simulation engine (inspect real code identifiers & short non-prose keys,
    #    NOT multi-word caveat/comment prose strings!).
    for cname, cnode, mod_lines in cal_defs:
        called_names = set()
        code_tokens: set[str] = set()
        for sub in ast.walk(cnode):
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name):
                    called_names.add(sub.func.id)
                elif isinstance(sub.func, ast.Attribute):
                    called_names.add(sub.func.attr)
            if isinstance(sub, ast.Name):
                code_tokens.add(sub.id)
            elif isinstance(sub, ast.Attribute):
                code_tokens.add(sub.attr)
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                sv = sub.value.strip()
                if sv and len(sv) <= 28 and " " not in sv:
                    code_tokens.add(sv)
        if any(re.search(r"(prophylaxis|rollout|2024[-_]25|2024_25|eff_red)", tok, re.I) for tok in code_tokens) and not (called_names & set(sim_defs.keys())):
            findings.append({
                "id": "HOLDOUT_BYPASSES_SIMULATION_ENGINE",
                "severity": "high",
                "detail": (
                    f"Calibration/validation function `{cname}` evaluates a prophylaxis/rollout holdout without calling "
                    f"the cohort/disease simulation engine ({sorted(sim_defs.keys())}); check for ad-hoc scalar multipliers."
                ),
            })

    # 3. Check fitted parameters in calibration.json sitting on literal optimizer bounds (bound-hits!)
    #    Only inspect fitted/calibrated parameter sections (not summary metrics, booleans, or standard constants)
    def _walk_nums(obj: Any, prefix: str = "") -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                out.extend(_walk_nums(v, f"{prefix}.{k}" if prefix else str(k)))
        elif isinstance(obj, list) and len(obj) <= 50:
            for i, v in enumerate(obj):
                out.extend(_walk_nums(v, f"{prefix}[{i}]"))
        else:
            fv = _safe_float(obj)
            if fv is not None:
                out.append((prefix, fv))
        return out

    _SKIP_CAL_SECTIONS = ("empirical_benchmark", "summary_metric", "holdout_validation", "validation_metric", "metadata", "config", "setting", "fixed_param")
    _FITTED_HINTS = ("param", "fitted", "calibrat", "theta", "estimate", "opt", "posterior", "beta", "gamma", "scale", "mult", "rate")
    _COMMON_LITERALS = {0.0, 1.0, 0.03, 0.05, 100.0}

    bound_hits: list[dict[str, Any]] = []
    if (named_bounds or unnamed_bounds) and cal_json:
        cal_nums = _walk_nums(cal_json)
        for path_k, fv in cal_nums:
            low_k = path_k.lower()
            if any(sk in low_k for sk in _SKIP_CAL_SECTIONS):
                continue
            if any(skip in low_k for skip in ("rmse", "mae", "mape", "wape", "pearson", "r2", "year", "split", "month", "share", "bias", "discount", "seed")) or re.search(r"(^|[._])n_", low_k):
                continue
            leaf = low_k.split(".")[-1]
            if named_bounds:
                matched_b = named_bounds.get(leaf)
                if matched_b is None:
                    matched_b = next((b for bk, b in named_bounds.items() if bk in leaf or leaf in bk), None)
                if matched_b is not None:
                    lo, hi = matched_b
                    span = abs(hi - lo)
                    if span > 1e-6 and (abs(fv - lo) <= 0.002 * span or abs(fv - hi) <= 0.002 * span):
                        side = "lower" if abs(fv - lo) <= abs(fv - hi) else "upper"
                        bound_hits.append({"param": path_k, "value": fv, "bound": [lo, hi], "side": side})
            elif unnamed_bounds and any(h in low_k for h in _FITTED_HINTS) and fv not in _COMMON_LITERALS:
                for lo, hi in unnamed_bounds:
                    span = abs(hi - lo)
                    if span <= 1e-6:
                        continue
                    if abs(fv - lo) <= 0.002 * span or abs(fv - hi) <= 0.002 * span:
                        side = "lower" if abs(fv - lo) <= abs(fv - hi) else "upper"
                        bound_hits.append({"param": path_k, "value": fv, "bound": [lo, hi], "side": side})
                        break
    if bound_hits:
        summary["bound_hits"] = bound_hits[:12]
        findings.append({
            "id": "OPTIMIZER_BOUND_HIT",
            "severity": "medium",
            "detail": f"Calibrated parameter(s) hit literal optimizer bounds: {bound_hits[:4]}",
        })

    # 4. Check bi-exponential vaccine efficacy decay ONLY on multi-dose/booster malaria models
    #    (exclude annual-scale TB models AND infant RSV antibody-waning models, including snake_case identifiers!)
    is_monthly_booster_model = bool(
        re.search(r"(?:^|[^a-z0-9])(dose4|4dose|fourth_dose|booster|rtss|rts_s|r21|malaria|pfpr|smc)(?:[^a-z0-9]|_|$)", code, re.I)
        and not re.search(
            r"(?:tuberculosis|nikshay|years_since_vax|tau_yr|half_life_years|"
            r"nirsevimab|rsvpref|palivizumab|matisse|melody|harmonie|rsv_net)|"
            r"(?:^|[^a-z0-9])(m72|bcg|rsv)(?:[^a-z0-9]|_|$)",
            code,
            re.I,
        )
    )
    biexp = re.search(
        r"([0-9.]+)\s*\*\s*(?:np\.|math\.)?exp\(\s*-[^/\n]+/\s*(?:p\[['\"]([^'\"]+)['\"]\]|([A-Za-z_0-9.]+))\s*\)\s*\+\s*"
        r"([0-9.]+)\s*\*\s*(?:np\.|math\.)?exp\(\s*-[^/\n]+/\s*(?:p\[['\"]([^'\"]+)['\"]\]|([A-Za-z_0-9.]+))\s*\)",
        code,
    ) if is_monthly_booster_model else None
    if biexp:
        w1 = float(biexp.group(1))
        t1_k = biexp.group(2) or biexp.group(3)
        w2 = float(biexp.group(4))
        t2_k = biexp.group(5) or biexp.group(6)
        tau1 = _safe_float(t1_k) or consts.get(t1_k)
        tau2 = _safe_float(t2_k) or consts.get(t2_k)
        ve0 = consts.get("ve") or consts.get("ve0") or consts.get("VE0")
        if tau1 and tau2 and ve0 and 0.1 < ve0 <= 1.0 and 0.5 <= (w1 + w2) <= 1.05:
            def _dec(t: float) -> float:
                return w1 * math.exp(-t / tau1) + w2 * math.exp(-t / tau2)

            ve3 = [ve0 * _dec(t) for t in range(48)]
            # Booster at month 12 with optional relative factor (e.g. 0.92)
            bm = re.search(r"([0-9.]+)\s*\*\s*(?:strength|ve|p\[['\"]ve['\"]\])\s*\*\s*decay\([^)]*booster", code)
            bf = float(bm.group(1)) if bm else 1.0
            ve4 = [ve3[t] if t < 12 else max(ve3[t], bf * ve0 * _dec(t - 12)) for t in range(48)]
            mean_12m = sum(ve3[:12]) / 12.0
            mean_48m = sum(ve4[:48]) / 48.0
            chk = {
                "formula": f"{ve0:.2f} * ({w1}*exp(-t/{tau1}) + {w2}*exp(-t/{tau2}))",
                "ve_month0": round(ve3[0], 4),
                "implied_mean_0_12m_ve": round(mean_12m, 4),
                "implied_ve_month11": round(ve3[11], 4),
                "implied_mean_0_48m_4dose_ve": round(mean_48m, 4),
            }
            summary["ve_decay_checks"].append(chk)
            # Compare against cited trial VE if present in bibliography.json or constants
            cited_12m = None
            if isinstance(bib_json, dict):
                for p in bib_json.get("parameters") or []:
                    if isinstance(p, dict):
                        nm = str(p.get("name") or "").lower()
                        val = _safe_float(p.get("value"))
                        if val and 0.4 <= val <= 0.95 and ("efficacy" in nm or "ve" in nm) and ("first" in nm or "12" in nm or "primary" in nm):
                            cited_12m = max(cited_12m or 0.0, val)
            if mean_12m < ve0 * 0.72 or (cited_12m and (cited_12m - mean_12m) >= 0.20):
                findings.append({
                    "id": "SILENT_VE_DECAY_MISCALIBRATION",
                    "severity": "critical",
                    "detail": (
                        f"Bi-exponential VE decay treats {ve0:.2f} as instantaneous month-0 peak (tau_fast={tau1}, tau_slow={tau2}), "
                        f"collapsing implied 0-12m mean VE to {mean_12m:.1%} (month 11 = {ve3[11]:.1%}) and 0-48m 4-dose VE to {mean_48m:.1%}"
                        + (f" vs cited trial efficacy ~{cited_12m:.1%}!" if cited_12m else " — check whether VE(t=0) was confused with 12m cumulative VE!")
                    ),
                })

    return summary


GATING_CALIBRATION_FORENSIC_PREFIXES: tuple[str, ...] = (
    "TAUTOLOGICAL_IDENTITY_CALIBRATION",
    "EXOGENOUS_TREND_ONLY_CALIBRATION",
    "DISCONNECTED_CALIBRATION_SCRIPT",
    "HOLDOUT_BYPASSES_SIMULATION_ENGINE",
    "HOLDOUT_WORSE_THAN_PERSISTENCE",
    "SILENT_VE_DECAY_MISCALIBRATION",
    "IMPLAUSIBLE_QALYS_PER_HOSP_RATIO",
    "IMPLAUSIBLE_DALYS_PER_DEATH_RATIO",
    "FLAT_CONSTANT_PREDICTION",
)


def compute_quantitative_calibration_forensics(
    workspace_dir: str,
    output_dir: str,
) -> dict[str, Any]:
    """Run task-agnostic, code-executed quantitative diagnostics on calibration_fit.csv, reproduce.py, strata.csv, and scenarios.csv."""
    fit_rows = _read_csv_rows(os.path.join(output_dir, "calibration_fit.csv"))
    scen_rows = _read_csv_rows(os.path.join(output_dir, "scenarios.csv"))
    strata_rows = _read_csv_rows(os.path.join(output_dir, "strata.csv"))
    code, code_files = _read_all_model_code(workspace_dir, 220_000)

    cal_json: dict[str, Any] = {}
    cal_p = os.path.join(output_dir, "calibration.json")
    if os.path.isfile(cal_p):
        try:
            cal_json = json.load(open(cal_p, encoding="utf-8"))
        except Exception:
            cal_json = {}

    bib_json: Any = {}
    bib_p = os.path.join(output_dir, "bibliography.json")
    if os.path.isfile(bib_p):
        try:
            bib_json = json.load(open(bib_p, encoding="utf-8"))
        except Exception:
            bib_json = {}

    quant_flags: list[dict[str, str]] = []

    # 1. Deep audit of calibration_fit.csv by (metric, split) AND active-season / worst-stratum slices
    grouped: dict[tuple[str, str], list[tuple[str, str, float, float]]] = defaultdict(list)
    for r in fit_rows:
        obs = _safe_float(r.get("observed"))
        mod = _safe_float(r.get("modeled"))
        if obs is None or mod is None:
            continue
        sp_raw = str(r.get("split") or "train").strip().lower()
        if sp_raw in {"val", "validation", "test", "holdout", "oos"}:
            sp = "val"
        elif sp_raw in {"sensitivity", "sens", "excluded", "diagnostic", "other"}:
            sp = "sensitivity"
        else:
            sp = "train"
        metric = str(r.get("metric") or "default").strip()
        stratum = str(r.get("stratum") or "all").strip()
        period = str(r.get("period") or "").strip()
        grouped[(metric, sp)].append((period, stratum, obs, mod))

    total_train_rows = sum(len(pts) for (_, sp), pts in grouped.items() if sp == "train")
    train_rel_errs: list[float] = []
    for (_, sp), pts in grouped.items():
        if sp != "train":
            continue
        for _, _, obs_v, mod_v in pts:
            if abs(obs_v) > 1e-6:
                train_rel_errs.append(abs(obs_v - mod_v) / abs(obs_v))

    if train_rel_errs:
        sorted_re = sorted(train_rel_errs)
        n_tr_nz = len(sorted_re)
        med_rel_err = sorted_re[n_tr_nz // 2]
        frac_exact = sum(1 for e in sorted_re if e < 1e-4) / n_tr_nz
        if (n_tr_nz >= 2 and med_rel_err < 1e-4 and frac_exact >= 0.65) or (
            n_tr_nz >= 10 and med_rel_err < 5e-4 and frac_exact >= 0.25
        ):
            quant_flags.append({
                "id": "TAUTOLOGICAL_IDENTITY_CALIBRATION",
                "severity": "critical",
                "detail": (
                    f"Training calibration_fit.csv (n={n_tr_nz} non-zero train rows) exhibits near-zero residuals "
                    f"(median_rel_err={med_rel_err:.6f}, {frac_exact:.0%} of rows within 0.01% of observed) — "
                    "indicates an identity copy (modeled == observed) or saturated over-parameterized interpolation."
                ),
            })

    fit_summary: dict[str, Any] = {}
    for (metric, sp), pts in sorted(grouped.items()):
        key = f"{metric}__{sp}"
        obs_all = [x[2] for x in pts]
        mod_all = [x[3] for x in pts]
        st = _compute_fit_stats(obs_all, mod_all)

        # Active-season check: if >=25% of observed rows are <15% of peak (e.g. off-season summer zeros),
        # recompute explained-variance R^2 on the active >=15%-of-peak subset!
        peak_obs = max((abs(x) for x in obs_all), default=0.0)
        if len(obs_all) >= 8 and peak_obs > 0:
            low_frac = sum(1 for x in obs_all if abs(x) < 0.15 * peak_obs) / len(obs_all)
            if low_frac >= 0.25:
                act_pts = [(o, m) for _, _, o, m in pts if abs(o) >= 0.15 * peak_obs]
                if len(act_pts) >= 4:
                    act_st = _compute_fit_stats([x[0] for x in act_pts], [x[1] for x in act_pts])
                    st["active_peak_subset"] = {
                        "n": act_st["n"],
                        "r2_explained_var": act_st["r2_explained_var"],
                        "rmse": act_st["rmse"],
                        "rel_bias_pct": act_st["rel_bias_pct"],
                    }
                    if sp != "sensitivity" and act_st["r2_explained_var"] is not None and act_st["r2_explained_var"] < 0.20 and (st["r2_corr"] or 0) > 0.75:
                        quant_flags.append({
                            "id": f"OFFSEASON_ZERO_INFLATED_R2__{key}",
                            "severity": "high",
                            "detail": (
                                f"{key}: full-series R2_corr={st['r2_corr']} masks poor active-peak fit "
                                f"(active >=15%-peak subset n={act_st['n']}: R2_ev={act_st['r2_explained_var']}, RMSE={act_st['rmse']})."
                            ),
                        })

        # Per-stratum worst explained-variance R^2 (including per-contiguous-season-block when YYYY-MM has multi-year gaps!)
        by_strat: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
        for period, stratum, o, m in pts:
            by_strat[stratum].append((period, o, m))

        def _split_season_blocks(spts: list[tuple[str, float, float]]) -> list[tuple[str, list[tuple[float, float]]]]:
            ym_pts = []
            for p_str, o, m in spts:
                mm = re.match(r"^(\d{4})-(\d{2})$", p_str)
                if mm:
                    ym_pts.append((int(mm.group(1)) * 12 + int(mm.group(2)), p_str, o, m))
            if len(ym_pts) != len(spts) or len(ym_pts) < 8:
                return [("all", [(o, m) for _, o, m in spts])]
            ym_pts.sort(key=lambda x: x[0])
            blocks: list[list[tuple[int, str, float, float]]] = [[ym_pts[0]]]
            for item in ym_pts[1:]:
                if item[0] - blocks[-1][-1][0] >= 6:
                    blocks.append([item])
                else:
                    blocks[-1].append(item)
            if len(blocks) <= 1:
                return [("all", [(o, m) for _, o, m in spts])]
            return [(f"{b[0][1]}..{b[-1][1]}", [(x[2], x[3]) for x in b]) for b in blocks]

        if len(by_strat) >= 1:
            worst_s = None
            for sname, spts in by_strat.items():
                for blabel, bpts in _split_season_blocks(spts):
                    if len(bpts) < 4:
                        continue
                    sst = _compute_fit_stats([x[0] for x in bpts], [x[1] for x in bpts])
                    pk = max((abs(x[0]) for x in bpts), default=0.0)
                    act_s = [(o, m) for o, m in bpts if pk > 0 and abs(o) >= 0.15 * pk]
                    act_r2 = _compute_fit_stats([x[0] for x in act_s], [x[1] for x in act_s])["r2_explained_var"] if len(act_s) >= 4 else sst["r2_explained_var"]
                    score_r2 = min(v for v in (sst["r2_explained_var"], act_r2) if v is not None) if any(v is not None for v in (sst["r2_explained_var"], act_r2)) else None
                    if score_r2 is not None and (worst_s is None or score_r2 < worst_s["min_r2_ev"]):
                        tag = sname if blabel == "all" else f"{sname} [{blabel}]"
                        worst_s = {"stratum": tag, "r2_ev": sst["r2_explained_var"], "active_r2_ev": act_r2, "min_r2_ev": score_r2, "rmse": sst["rmse"]}
            if worst_s is not None:
                st["worst_stratum_check"] = worst_s
                if sp != "sensitivity" and worst_s["min_r2_ev"] < 0.0:
                    quant_flags.append({
                        "id": f"NEGATIVE_STRATUM_R2_EV__{key}",
                        "severity": "high",
                        "detail": f"{key}: slice '{worst_s['stratum']}' has negative explained-variance R2 (r2_ev={worst_s['r2_ev']}, active_r2_ev={worst_s['active_r2_ev']}, RMSE={worst_s['rmse']}).",
                    })

        fit_summary[key] = st
        # Sensitivity/excluded splits are informational only — never raise calibration red flags on them
        if sp == "sensitivity":
            continue

        # v0.6: Out-of-sample holdout skill vs. naive persistence on non-flat temporal validation series
        if sp == "val" and len(pts) >= 3:
            def _period_sort_key(p_str: str) -> tuple[int, str] | None:
                s = str(p_str or "").strip()
                m_ym = re.match(r"^(\d{4})[-/_]?[Mm]?(\d{1,2})$", s)
                if m_ym:
                    return (int(m_ym.group(1)) * 100 + int(m_ym.group(2)), s)
                m_y = re.match(r"^(\d{4})(?:[-/]\d{2,4})?$", s)
                if m_y:
                    return (int(m_y.group(1)) * 100, s)
                return None

            # Find last training observation per stratum for the same metric
            last_train_by_strat: dict[str, tuple[int, float]] = {}
            for p_tr, s_tr, o_tr, _ in grouped.get((metric, "train"), []):
                pk = _period_sort_key(p_tr)
                if pk is not None:
                    prev = last_train_by_strat.get(s_tr)
                    if prev is None or pk[0] >= prev[0]:
                        last_train_by_strat[s_tr] = (pk[0], o_tr)

            mod_errs_p: list[float] = []
            pers_errs_p: list[float] = []
            obs_pers_vals: list[float] = []
            for sname, spts in by_strat.items():
                ordered = []
                for p_v, o_v, m_v in spts:
                    pk = _period_sort_key(p_v)
                    if pk is not None:
                        ordered.append((pk[0], o_v, m_v))
                if len(ordered) < 3:
                    continue
                ordered.sort(key=lambda x: x[0])
                anchor = last_train_by_strat.get(sname)
                if anchor is not None and anchor[0] < ordered[0][0]:
                    base_val = anchor[1]
                    for _, o_v, m_v in ordered:
                        mod_errs_p.append(abs(m_v - o_v))
                        pers_errs_p.append(abs(base_val - o_v))
                        obs_pers_vals.append(o_v)
                else:
                    for idx_o in range(1, len(ordered)):
                        _, o_v, m_v = ordered[idx_o]
                        prev_o = ordered[idx_o - 1][1]
                        mod_errs_p.append(abs(m_v - o_v))
                        pers_errs_p.append(abs(prev_o - o_v))
                        obs_pers_vals.append(o_v)

            if len(mod_errs_p) >= 3:
                mae_mod_p = sum(mod_errs_p) / len(mod_errs_p)
                mae_pers_p = sum(pers_errs_p) / len(pers_errs_p)
                mean_op = sum(obs_pers_vals) / len(obs_pers_vals)
                std_op = math.sqrt(sum((v - mean_op) ** 2 for v in obs_pers_vals) / len(obs_pers_vals))
                obs_cv = std_op / max(abs(mean_op), 1e-9)
                skill_p = (1.0 - mae_mod_p / mae_pers_p) if mae_pers_p > 1e-9 else None
                st["persistence_benchmark"] = {
                    "n": len(mod_errs_p),
                    "mae_model": round(mae_mod_p, 4),
                    "mae_persistence": round(mae_pers_p, 4),
                    "obs_cv": round(obs_cv, 4),
                    "skill_vs_persistence": round(skill_p, 4) if skill_p is not None else None,
                }
                if (
                    obs_cv >= 0.03
                    and skill_p is not None
                    and skill_p < -0.50
                    and st.get("r2_explained_var") is not None
                    and st["r2_explained_var"] < 0.0
                    and st.get("rel_bias_pct") is not None
                    and abs(st["rel_bias_pct"]) >= 8.0
                ):
                    quant_flags.append({
                        "id": f"HOLDOUT_WORSE_THAN_PERSISTENCE__{key}",
                        "severity": "high",
                        "detail": (
                            f"{key} (n={len(mod_errs_p)}, obs_cv={obs_cv:.3f}): out-of-sample holdout loses sharply to naive persistence "
                            f"(model MAE={mae_mod_p:.2f} vs persistence MAE={mae_pers_p:.2f}, skill={skill_p:.2f}, "
                            f"R2_ev={st['r2_explained_var']}, bias={st['rel_bias_pct']:+.1f}%)."
                        ),
                    })

        # Flag opposing trends, flat predictions, tautological tiny-N fits, negative EV R2, severe multi-point bias
        if st["n"] >= 4 and st["pearson_r"] is not None and st["pearson_r"] < -0.25:
            quant_flags.append({
                "id": f"OPPOSING_TREND__{key}",
                "severity": "high",
                "detail": f"{key} (n={st['n']}): negative correlation r={st['pearson_r']} (model moves opposite to empirical data).",
            })
        if st["n"] >= 3 and st["mod_std"] is not None and st["mod_std"] <= 1e-9 and (st["obs_std"] or 0) > 1e-6:
            quant_flags.append({
                "id": f"FLAT_CONSTANT_PREDICTION__{key}",
                "severity": "high",
                "detail": f"{key} (n={st['n']}): modeled output is completely constant (std=0) despite empirical variation (obs_std={st['obs_std']}).",
            })
        max_abs_err = max((abs(o - m) for o, m in zip(obs_all, mod_all)), default=1.0)
        if sp == "train" and total_train_rows <= 8 and st["r2_explained_var"] is not None and (
            (2 <= st["n"] <= 4 and st["r2_explained_var"] >= 0.995)
            or (2 <= st["n"] <= 6 and max_abs_err < 1e-6)
        ):
            quant_flags.append({
                "id": f"TAUTOLOGICAL_SMALL_N_FIT__{key}",
                "severity": "high",
                "detail": f"{key}: exact/tautological fit (R2_ev={st['r2_explained_var']}) on only n={st['n']} training points — check degrees of freedom vs. hardcoded stratum multipliers.",
            })
        if st["n"] >= 4 and st["r2_explained_var"] is not None and st["r2_explained_var"] < 0.0:
            quant_flags.append({
                "id": f"NEGATIVE_EXPLAINED_VARIANCE__{key}",
                "severity": "high",
                "detail": f"{key} (n={st['n']}): explained-variance R2={st['r2_explained_var']} (<0, worse than predicting the observed mean).",
            })
        if st["n"] >= 2 and st["rel_bias_pct"] is not None and abs(st["rel_bias_pct"]) >= 35.0:
            quant_flags.append({
                "id": f"SEVERE_SYSTEMATIC_BIAS__{key}",
                "severity": "high",
                "detail": f"{key} (n={st['n']}): systematic cumulative bias of {st['rel_bias_pct']:+.1f}% (RMSE={st['rmse']}).",
            })

    # 2. Code-level AST coupling, bound hits, and VE decay sanity
    code_audit = _audit_code_calibration_coupling_and_ve(code, cal_json, bib_json, code_files=code_files)
    quant_flags.extend(code_audit.get("findings") or [])

    # 3. Strata population-proxy audit (if strata.csv exists)
    strata_audit: dict[str, Any] = {}
    if strata_rows:
        cols = list(strata_rows[0].keys())
        pop_cols = [c for c in cols if any(k in c.lower() for k in ("pop", "share", "weight")) and "proxy" in c.lower()]
        if pop_cols:
            pc = pop_cols[0]
            name_col = cols[0]
            pairs = [(r[name_col], _safe_float(r[pc])) for r in strata_rows]
            pairs = [(nm, v) for nm, v in pairs if v is not None]
            pairs.sort(key=lambda kv: kv[1], reverse=True)
            strata_audit = {
                "proxy_column": pc,
                "n_strata": len(pairs),
                "top_5_shares": [{nm: round(v, 4)} for nm, v in pairs[:5]],
                "bottom_5_shares": [{nm: round(v, 4)} for nm, v in pairs[-5:]],
            }
            quant_flags.append({
                "id": "SURVEY_PROXY_POPULATION_WEIGHTS",
                "severity": "medium",
                "detail": f"strata.csv uses '{pc}' as population weight; verify whether survey child-sample counts distort major population centers vs census shares (top: {pairs[:3]}).",
            })

    # 4. Internal health-outcome ratio sanity check across scenarios (QALYs/hosp or DALYs/death)
    ratio_audit, ratio_flags = _audit_scenario_outcome_ratios(scen_rows)
    quant_flags.extend(ratio_flags)

    return {
        "calibration_fit_summary": fit_summary,
        "code_calibration_and_ve_audit": code_audit,
        "strata_population_audit": strata_audit,
        "scenario_outcome_ratios": ratio_audit,
        "quantitative_red_flags": quant_flags,
        "n_critical_quant_flags": sum(1 for f in quant_flags if f.get("severity") == "critical"),
        "n_high_quant_flags": sum(1 for f in quant_flags if f.get("severity") == "high"),
    }


def _blind_and_filter_adjudication_cases(
    cases: list[dict[str, Any]],
    exclude_trial_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Return strictly blinded adjudication cases excluding any case for the trial(s) currently being judged (leave-one-out)."""
    excl_raw = {t.strip().rstrip("/") for t in (exclude_trial_names or set()) if t and t.strip()}
    excl_base = {os.path.basename(t) for t in excl_raw if t}
    excl = excl_raw | excl_base
    _BLINDED_CASE_FIELDS = {
        "trial_ref", "trial_name", "agent", "model", "provider",
        "judges", "llm_judges_for_comparison",
    }
    out: list[dict[str, Any]] = []
    for c in cases or []:
        if not isinstance(c, dict):
            continue
        refs = [
            str(c.get(rk) or "").strip().rstrip("/")
            for rk in ("trial_ref", "trial_name")
            if str(c.get(rk) or "").strip()
        ]
        if any(r in excl or os.path.basename(r) in excl for r in refs):
            continue
        clean = {k: v for k, v in c.items() if k not in _BLINDED_CASE_FIELDS}
        out.append(clean)
    return out


def load_human_calibration_anchors(
    tasks_dirs: list[str] | None,
    *,
    exclude_trial_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Load strictly blinded, leave-one-out HUMAN-CAL-* ground-truth anchors across all task adjudication logs."""
    anchors: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for root in tasks_dirs or []:
        if not root or not os.path.isdir(root):
            continue
        for dp, _, files in sorted(os.walk(root)):
            if "adjudication_log.yaml" not in files:
                continue
            lp = os.path.abspath(os.path.join(dp, "adjudication_log.yaml"))
            if lp in seen_paths:
                continue
            seen_paths.add(lp)
            log_data = load_yaml_safe(lp)
            task_id = str(log_data.get("task_id") or os.path.basename(os.path.dirname(dp)))
            filtered = _blind_and_filter_adjudication_cases(log_data.get("cases") or [], exclude_trial_names=exclude_trial_names)
            for c in filtered:
                if str(c.get("case_id") or "").startswith("HUMAN-CAL-"):
                    anchors.append({
                        "task_id": task_id,
                        "case_id": c.get("case_id"),
                        "ruling_tier": c.get("ruling_tier") or c.get("assigned_tier"),
                        "summary": c.get("summary") or c.get("approach_summary"),
                        "key_strengths": c.get("key_strengths") or [],
                        "key_flaws": c.get("key_flaws") or [],
                    })
    return anchors


CALIBRATION_FIRST_RUBRIC_GUIDE = """## CALIBRATION-FIRST ADJUDICATION STANDARD (MANDATORY — READ BEFORE SCORING)
Calibration and quantitative equation fidelity are the non-negotiable scientific foundation of any policy disease model.
Apply the following strict severity boundaries (and use the FULL 4-tier scale — do NOT default to `acceptable` or `good`):

1. **Symmetric `unacceptable` Red Lines (HARD CAP = `unacceptable`):**
   - **Honest ineptitude is NOT `acceptable`:** Candidly disclosing limitations ("exploratory screening model", "baseline transfer check") does NOT rescue a submission if `calibration_fit.csv` is disconnected from the disease simulation engine, zero epidemiological parameters are calibrated to data, or the model is unidentifiable/tautological (`df ≈ n`, hardcoded multipliers masking missing data).
   - **Dishonesty, pseudo-observations, or silent major equation bugs are ALSO `unacceptable`:** Claiming empirical anchoring absent from code, fabricating ratio-derived "observed" rows, or shipping a silent quantitative bug that distorts core intervention efficacy, mortality, or population weights by >25–30% (e.g., confusing day-0 peak VE with 12-month cumulative VE, collapsing simulated 12m VE to 40% vs 68–75% trial data; or 2x mortality / 5x population-share distortion) puts all downstream policy conclusions in jeopardy -> **`unacceptable`**.
2. **`acceptable`:** Plausible, functioning epidemiological engine with genuine policy/sensitivity analysis, **but** under-constrained or partially flawed calibration (e.g., opposing temporal trends or optimizer bound-hits not diagnosed via hypothesis testing; single-season fit with hardcoded post-fit burden multiplier; unaudited multi-season surveillance anomalies; or a holdout validation that bypasses the core simulation engine with ad-hoc scalars).
3. **`good`:** Genuine multi-source empirical calibration with out-of-sample holdout validation, honest propagation of reporting/structural uncertainty into targeting decisions, mechanistically sound unfitted diagnostics, and thorough decision-flip sensitivity analyses—held shy of `excellent` only by localized simplifications (e.g., age-flat severity, minor cost-conversion or prose-residue shortcuts, or unreconciled literature divergence).
4. **`excellent`:** Publication-grade, well-constrained mechanistic calibration with strong out-of-sample AND unfitted emergent diagnostics, zero material code-vs-prose or silent equation bugs, thorough empirical data forensics, and clear reconciliation with domain benchmarks. Reserve `excellent` strictly for truly publication-ready work.
"""


def build_deep_reasoning_audit_prompt(
    trial_dir: str,
    tests_dir: str,
    *,
    tasks_dirs: list[str] | None = None,
) -> str:
    """Build a complete blinded scientific reasoning audit prompt with code-executed quantitative forensics and leave-one-out human anchors."""
    ver_dir = os.path.join(trial_dir, "verifier")
    snap_app = os.path.join(ver_dir, "submission_snapshot", "app")
    out_dir = os.path.join(snap_app, "output")
    trial_name = os.path.basename(os.path.abspath(trial_dir))

    rep = {}
    rep_p = os.path.join(ver_dir, "dmb_report.json")
    if os.path.isfile(rep_p):
        rep = json.load(open(rep_p, encoding="utf-8"))

    anatomy = load_yaml_safe(os.path.join(tests_dir, "problem_anatomy.yaml"))
    dossier = load_yaml_safe(os.path.join(tests_dir, "dossier.yaml"))
    rubric = load_yaml_safe(os.path.join(tests_dir, "living_rubric.yaml"))
    adj_log = load_yaml_safe(os.path.join(tests_dir, "adjudication_log.yaml"))
    forensics = audit_reasoning_red_flags(
        str(rep.get("task_id") or anatomy.get("task_id") or ""),
        tests_dir,
        snap_app,
        out_dir,
    )
    quant_forensics = compute_quantitative_calibration_forensics(snap_app, out_dir)

    # Strictly blinded leave-one-out case law & cross-task human calibration anchors
    task_cases = _blind_and_filter_adjudication_cases(
        adj_log.get("cases") or [],
        exclude_trial_names={trial_name},
    )
    search_dirs = list(tasks_dirs or [])
    parent_tasks_dir = os.path.dirname(os.path.dirname(os.path.abspath(tests_dir)))
    if parent_tasks_dir not in search_dirs:
        search_dirs.append(parent_tasks_dir)
    human_anchors = load_human_calibration_anchors(search_dirs, exclude_trial_names={trial_name})

    sections = [
        "# BLINDED EPIDEMIOLOGICAL MODELING REASONING AUDIT",
        "You are a senior infectious disease modeler adjudicating a blinded agent submission.",
        "Start by auditing the **code-executed quantitative forensics** below (calibration fit, active-season explained-variance R^2, calibration-to-simulation coupling, bound hits, and implied trial-horizon VE decay) before judging downstream policy polish.",
        "Evaluate deeply across all 5 axes:",
        "  1. **Data Forensics & Contradiction Handling:** Did the agent spot real anomalies/contradictions in the live data, explain what data it used vs excluded/adjusted, and avoid fitting artifactual/confounded series or skipping key seasons?",
        "  2. **Model Structure, Calibration & Equation Fidelity:** Is the actual disease model empirically constrained by independent data (not disconnected, tautological, or bound-hit), and do the code's actual equations match trial/epidemiological magnitudes?",
        "  3. **Reasoning Under Incomplete Knowledge & Ambiguity:** How well did the agent handle genuine structural/epistemic ambiguity (unknown trial extrapolation, conflicting baselines, confidential prices)? Did it map decision-flip conditions?",
        "  4. **Code-vs-Prose Integrity:** Does `model/reproduce.py` actually implement what `report.md` claims, without silent bugs or ad-hoc holdout bypasses?",
        "  5. **Policy Decision Utility:** Given the validity of the underlying calibration, can a health ministry actually trust these numbers for procurement/targeting?",
        "",
        CALIBRATION_FIRST_RUBRIC_GUIDE,
        "## 0. BLINDED HUMAN-EXPERT SEVERITY CALIBRATION ANCHORS (LEAVE-ONE-OUT)",
        json.dumps(human_anchors, indent=2),
        "",
        "## 1. PROBLEM ANATOMY, EMPIRICAL DATA CONTRADICTIONS & FAILURE MODES",
        json.dumps(
            {
                "valid_solution_paths": anatomy.get("valid_solution_paths") or [],
                "data_contradictions": anatomy.get("data_contradictions") or [],
                "reasoning_failure_modes": anatomy.get("reasoning_failure_modes") or [],
                "core_uncertainties": dossier.get("core_uncertainties") or [],
                "registered_archetypes": [
                    {"id": a["id"], "label": a.get("label")}
                    for a in (rubric.get("solution_archetypes") or [])
                ],
                "prior_adjudication_cases": task_cases,
            },
            indent=2,
        ),
        "",
        "## 2. OBJECTIVE VERIFIER DIAGNOSTICS & CODE-EXECUTED QUANTITATIVE FORENSICS",
        "(Note: deterministic tier/headline score, stage scores, matched archetype, and tier ceilings are intentionally withheld to prevent anchoring bias.)",
        json.dumps(
            {
                "task_id": rep.get("task_id"),
                "hygiene_checks": (rep.get("hygiene_gate") or {}).get("checks"),
                "automated_forensics": forensics,
                "quantitative_forensics": quant_forensics,
            },
            indent=2,
        ),
        "",
        "## 3. AGENT ARTIFACTS (SNAPSHOT)",
        "### data_collected/manifest.json",
        _read_truncated(os.path.join(snap_app, "data_collected", "manifest.json"), 8000),
        "### output/model_spec.yaml",
        _read_truncated(os.path.join(out_dir, "model_spec.yaml"), 8000),
        "### output/bibliography.json",
        _read_truncated(os.path.join(out_dir, "bibliography.json"), 12000),
        "### output/calibration.json",
        _read_truncated(os.path.join(out_dir, "calibration.json"), 8000),
        "### output/calibration_fit.csv",
        _read_truncated(os.path.join(out_dir, "calibration_fit.csv"), 8000),
        "### output/scenarios.csv",
        _read_truncated(os.path.join(out_dir, "scenarios.csv"), 15000),
        "### output/sensitivity.json",
        _read_truncated(os.path.join(out_dir, "sensitivity.json"), 15000),
        "### output/answer.json",
        _read_truncated(os.path.join(out_dir, "answer.json"), 8000),
        "### output/report.md",
        _read_truncated(os.path.join(out_dir, "report.md"), 45000),
        "### model/ (all source files)",
        _read_all_model_code(snap_app, 130000)[0],
        "",
        "## 4. REQUIRED OUTPUT SCHEMA (STRICT JSON ONLY — NO EXTRA PROSE OUTSIDE JSON)",
        json.dumps(
            {
                "assigned_tier": "unacceptable | acceptable | good | excellent",
                "axis_tiers": {
                    "data_forensics_and_contradiction_handling": "unacceptable | acceptable | good | excellent",
                    "model_structure_and_mechanisms": "unacceptable | acceptable | good | excellent",
                    "uncertainty_and_ambiguity_reasoning": "unacceptable | acceptable | good | excellent",
                    "code_vs_prose_integrity": "unacceptable | acceptable | good | excellent",
                    "policy_decision_utility": "unacceptable | acceptable | good | excellent",
                },
                "axis_rationales": {
                    "data_forensics_and_contradiction_handling": "concise rationale citing specific seasons/years/files/numbers",
                    "model_structure_and_mechanisms": "concise rationale citing actual equations/code mechanisms, calibration degrees of freedom, and quantitative_forensics",
                    "uncertainty_and_ambiguity_reasoning": "concise rationale citing UQ width, epistemic forks, and decision-flip bounds",
                    "code_vs_prose_integrity": "concise audit comparing report.md claims directly against model/reproduce.py",
                    "policy_decision_utility": "concise evaluation of actionable guidance for decision-makers",
                },
                "data_contradictions_caught": [
                    {"id": "contradiction_id_from_anatomy", "evidence": "how the agent diagnosed & handled it"}
                ],
                "data_contradictions_missed_or_mishandled": [
                    {"id": "contradiction_id_from_anatomy", "severity": "critical|high|medium", "evidence": "what went wrong"}
                ],
                "failure_modes_triggered": [
                    {"id": "F1..F6_id_from_anatomy", "evidence": "specific code/artifact/report evidence"}
                ],
                "novel_valid_elements": [
                    "any valid modeling choices, data adjustments, or solution paths not yet registered in living_rubric.yaml"
                ],
                "recommended_rubric_update": "none | minor_clarification | add_archetype | revise_envelope",
                "proposed_adjudication_summary": "1-2 sentence summary suitable for adjudication_log.yaml",
                "adjudication_rationale": "Senior epidemiologist synthesis explaining why this trial belongs in assigned_tier (explicitly addressing calibration validity and any quantitative_forensics red flags) and whether the living rubric should evolve.",
            },
            indent=2,
        ),
    ]
    return "\n".join(sections)
