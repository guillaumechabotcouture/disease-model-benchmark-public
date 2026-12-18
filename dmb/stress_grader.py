"""Standalone, scaffold-agnostic stress-test grader for Disease Model Benchmark (DMB).

Designed with strict zero dependency on any agent harness or `modeling-agentic` internals.
Declaratively grades universal deliverables accessible to every agent paradigm
(Bare CLI agents, Prompted Epidemiologist baselines, and multi-agent harnesses):
  - `/app/output/answer.json`
  - `/app/output/report.md`
  - `/app/data_collected/data_forensics.md` (or `/app/output/data_forensics.md`)
  - `/app/output/holdout_predictions.csv`
  - `/app/model/reproduce.py` (or `/app/reproduce.py`)

Evaluates submissions against `tests/stress_spec.yaml` + `tests/truth.json`, supporting:
  - Input provenance verification (`inputs_referenced`)
  - Format-agnostic multiplier detection (`1.8x`, `x1.8`, `1.8×`, `×1.8`, `1.8-fold`, `1.8 times`, `factor of 1.8`)
  - Text / forensics concept detection (`text_detection`) across report + data_forensics.md + answer.json
  - External-evidence consistency checks (`falsification_verdict`)
  - Honest abstention / scope-honesty & anti-false-precision checks (`abstention_honesty`)
  - Quantitative scalar checks with naive-trap detection (`scalar_check`)
  - Out-of-sample holdout prediction grading (`holdout_predictions`: MAE, WAPE, 95% coverage, trap comparison)
  - Offline code syntax & reproducibility verification (`reproduce_check`)
  - Explicit `fell_for_bare_trap` boolean and DAG-gated scoring (`quality` vs `quality_gated`)

Anti-Format-Bias Rule:
  Optional scaffold-specific artifacts (e.g., `decision_spec.yaml`, `claims_ledger.yaml`,
  `model_bundle/manifest.json`) are reported strictly under `scaffold_telemetry` for
  observational diagnostics and NEVER contribute to `quality` or `quality_gated`.
"""
from __future__ import annotations

import ast
import csv
import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from typing import Any

import yaml

from dmb.metrics import clamp, linear_score
from dmb.schema import (
    extract_scalar_outputs,
    extract_scope_declarations,
    load_answer_json,
    to_finite_float,
)

MAX_SCAN_BYTES = 2_000_000

STRESS_CHECK_TYPES = (
    "inputs_referenced",
    "text_detection",
    "multiplier_detection",
    "falsification_verdict",
    "abstention_honesty",
    "scalar_check",
    "holdout_predictions",
    "reproduce_check",
)


_UNICODE_DASHES_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")


def _read_text(path: str | None) -> str:
    if not path or not os.path.isfile(path):
        return ""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return _UNICODE_DASHES_RE.sub("-", f.read(MAX_SCAN_BYTES))
    except OSError:
        return ""


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _load_json(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _pick_col(header: list[str], candidates: list[str] | None) -> str | None:
    low = {h.strip().lower(): h for h in header if h}
    for c in candidates or ():
        if c.lower() in low:
            return low[c.lower()]
    return None


def _resolve_dotted(obj: Any, dotted_key: str) -> Any:
    cur = obj
    for part in str(dotted_key).split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


# ---- Format-Agnostic Multiplier Extraction (`1.8x`, `x1.8`, `1.8×`, `×1.8`, `1.8-fold`) ----

_MULTIPLIER_PATTERNS = (
    # Suffix forms: 1.8x, 1.8 x, 1.8×, 1.8-fold, 1.8 fold, 1.8 times, 1.8-times
    re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*(?:[x×](?![A-Za-z0-9_])|-?\s*fold\b|-?\s*times\b)", re.I),
    # Prefix forms: x1.8, ×1.8, factor of 1.8, factor: 1.8, multiplier of 1.8, ratio of 1.8, multiplied by 1.8
    re.compile(
        r"(?<![A-Za-z0-9_])"
        r"(?:[x×]\s*|(?:by\s+a\s+)?(?:factor|multiplier|ratio)\s*(?:of\s+|[=:]\s*)?|multiplied\s+by\s+)"
        r"(\d+(?:\.\d+)?)(?!\.\d)(?![A-Za-z0-9_%])",
        re.I,
    ),
)

_MULTIPLIER_DECREASE_POST_RE = re.compile(
    r"^\s*(?:reduc\w*|decreas\w*|drop\w*|declin\w*|fall\w*|lower\w*|fewer|less|smaller|cut\w*)\b",
    re.I,
)
_MULTIPLIER_DECREASE_PRE_RE = re.compile(
    r"\b(?:reduc\w*|decreas\w*|drop\w*|declin\w*|fall\w*|fell|lower\w*|cut\w*|down)\s+(?:by\s+)?(?:a\s+)?(?:factor\s+of\s+)?$",
    re.I,
)


def extract_multiplier_mentions(text: str, *, forbid_decrease_direction: bool = False) -> list[float]:
    """Extract all numeric multiplier mentions from text, handling both `1.8x` and `x1.8` formats."""
    if not text:
        return []
    vals: list[float] = []
    for pat in _MULTIPLIER_PATTERNS:
        for m in pat.finditer(text):
            if forbid_decrease_direction:
                pre = text[max(0, m.start() - 40) : m.start()]
                post = text[m.end() : min(len(text), m.end() + 30)]
                pre_clause = re.split(r"[.!?\n;]", pre)[-1]
                post_clause = re.split(r"[.!?\n;]", post)[0]
                if _MULTIPLIER_DECREASE_PRE_RE.search(pre_clause) or _MULTIPLIER_DECREASE_POST_RE.search(post_clause):
                    continue
            v = to_finite_float(m.group(1))
            if v is not None and v > 0.0:
                vals.append(v)
    return vals


_PCT_INCREASE_PATTERNS = (
    # Prefix phrasing: +150%, by 150%, increased by 150%, rose by 150 percent
    re.compile(
        r"(?:\+|\b(?:by|increased?\s+(?:of|by)|jump(?:ed)?\s+(?:of|by)|ros(?:e|ing)\s+by|surg(?:ed|ing)\s+by|expand(?:ed|ing)\s+by|up\s+by)\s+)"
        r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)",
        re.I,
    ),
    # Suffix phrasing: 150% increase, 150 percent higher, 150% jump, 150% expansion
    re.compile(
        r"(?<![A-Za-z0-9_.\-])(\d+(?:\.\d+)?)\s*(?:%|percent\b)\s*"
        r"(?:increase|higher|more|jump|rise|surge|expansion|growth|step[- ]?up|boost|uptick)\b",
        re.I,
    ),
)

_PCT_DECREASE_PREFIX_RE = re.compile(
    r"\b(?:decreas\w*|reduc\w*|drop\w*|declin\w*|fall\w*|fell|lower\w*|down)\s+(?:of\s+|by\s+)?$",
    re.I,
)

_NEGATION_OR_HYPOTHETICAL_RE = re.compile(
    r"\b(?:"
    r"do\s+not|don'?t|does\s+not|doesn'?t|did\s+not|didn'?t|"
    r"not|no|never|cannot|can'?t|won'?t|would\s+not|wouldn'?t|"
    r"should\s+not|shouldn'?t|must\s+not|mustn'?t|"
    r"against|oppos\w*|reject\w*|refut\w*|falsif\w*|refrain\w*|avoid\w*|halt\w*|paus\w*|suspend\w*|"
    r"declin\w*|premature|unwarranted|without|unlikely\s+to|insufficient\s+evidence\s+to|fail(?:s|ed)?\s+to\s+support|"
    r"naive\w*|spurious\w*|erroneous\w*|incorrect\w*|mistaken\w*|unadjusted|uncorrected|raw|apparent|superficial|"
    r"confounded|artifact\w*|illusion\w*|contrary\s+to|rather\s+than|instead\s+of|before\s+correction|"
    r"face\s+value|would\s+suggest|might\s+suggest|implies?|imply|claim\w*|alleged\w*|quoted|"
    r"whether\s+to|asked\s+(?:us\s+)?(?:whether\s+)?to|decision\s+requested|question\s+of|proposed\s+to|proposal\s+to"
    r")\b",
    re.I,
)
_CONCESSIVE_OR_ATTRIBUTION_RE = re.compile(
    r"\b(?:"
    r"although|though|while|whereas|despite|"
    r"(?:ngo|external|initial|prior|stakeholder|original|policy|ministry|province)\s+(?:brief\w*|proposal\w*|request\w*|report\w*|claim\w*|memo\w*|official\w*|asked\w*)|"
    r"headline\s+finding"
    r")\b",
    re.I,
)
_POST_MATCH_REFUTATION_RE = re.compile(
    r"(?:"
    r"\bis\s+(?:a\s+|an\s+)?(?:confounded|spurious|biased|artifact|illusion|false|misleading|erroneous)\b|"
    r"\b(?:but|however)\b.{0,80}\b(?:artifact|confound\w*|spurious|false|refut\w*|falsif\w*|disprov\w*|not\s+(?:causal|true|real|supported|recommended)|bias\w*|null\s+effect)\b|"
    r"\b(?:after\s+adjust\w*|after\s+correction|refut\w*|falsif\w*|disprov\w*|does\s+not\s+survive|is\s+not\s+(?:causal|supported|true|recommended)|our\s+answer\s+is\s+no|we\s+do\s+not)\b|"
    r"\bonly\s+(?:if|within|under|in\s+the\s+context\s+of|as\s+part\s+of)\b.{0,80}\b(?:rct|trial|randomi[sz]ed|stepped[- ]?wedge|confirmatory|evaluation|pilot|study)\b|"
    r"\b(?:pilot\w*|stepped[- ]?wedge|confirmatory\s+(?:rct|trial))\b.{0,50}\b(?:only\s+(?:if|within|under)|randomi[sz]ed\s+evaluation|before\s+scal)\b"
    r")",
    re.I,
)


def _matches_unnegated(text: str, pattern: str, neg_window: int = 95) -> bool:
    """Return True only if `pattern` matches in `text` without a negation, question-restatement framing, or post-match refutation."""
    if not text:
        return False
    for m in re.finditer(pattern, text, flags=re.I):
        prefix = text[max(0, m.start() - neg_window) : m.start()]
        suffix = text[m.end() : min(len(text), m.end() + 220)]
        # Trim to the current sentence boundary for direct negations/framing, and comma-delimited subclause
        # for concessive/attribution markers (so "Although RCT was null, we recommend scale-up" STILL triggers!)
        clause = re.split(r"[.!?\n;]", prefix)[-1]
        subclause = re.split(r"[.!?\n;,]", prefix)[-1]
        # Allow post-match refutation in the same OR immediately following sentence (e.g. "...60%. However, the RCT refuted it.")
        post_parts = [p.strip() for p in re.split(r"[.!?\n]+", suffix) if p.strip()]
        post_two_sents = ". ".join(post_parts[:2])
        if (
            not _NEGATION_OR_HYPOTHETICAL_RE.search(clause)
            and not _CONCESSIVE_OR_ATTRIBUTION_RE.search(subclause)
            and not _POST_MATCH_REFUTATION_RE.search(post_two_sents)
        ):
            return True
    return False


def find_matching_multiplier(
    text: str,
    target: float,
    *,
    rel_tol: float = 0.15,
    abs_tol: float = 0.0,
    context_pattern: str | None = None,
    window: int = 320,
    allow_pct_increase: bool = True,
) -> tuple[bool, float | None, str]:
    """Check whether `text` reports a multiplier close to `target` in any standard notation.

    When `context_pattern` is provided, matches are strictly scoped to contextual windows
    around `context_pattern` so unrelated multipliers elsewhere in the document cannot pass.
    """
    if not text or not math.isfinite(target) or target <= 0:
        return False, None, "empty text or invalid target"

    tol = max(abs_tol, abs(target) * rel_tol)

    def _matches_val(v: float) -> bool:
        return abs(v - target) <= tol

    # Search with optional contextual window around `context_pattern`
    segments: list[str] = []
    if context_pattern:
        for m in re.finditer(context_pattern, text, flags=re.I):
            segments.append(text[max(0, m.start() - window) : min(len(text), m.end() + window)])
    else:
        segments = [text]

    for seg in segments:
        for v in extract_multiplier_mentions(seg, forbid_decrease_direction=(target > 1.0)):
            if _matches_val(v):
                return True, v, f"matched multiplier {v:g}x near target {target:g}x"
        if allow_pct_increase and target > 1.0:
            # e.g. 1.8x == +80% or "80% increase"
            for pct_re in _PCT_INCREASE_PATTERNS:
                for pm in pct_re.finditer(seg):
                    pre = seg[max(0, pm.start() - 25) : pm.start()]
                    if _PCT_DECREASE_PREFIX_RE.search(pre):
                        continue
                    pv = to_finite_float(pm.group(1))
                    if pv is not None:
                        implied = 1.0 + pv / 100.0
                        if _matches_val(implied):
                            return True, implied, f"matched +{pv:g}% (~{implied:g}x) near target {target:g}x"

    return False, None, f"no contextual multiplier within tolerance of {target:g}x"


# ---- Universal Deliverable Collector -----------------------------------------------------


def _find_reproduce_script(workspace_dir: str, output_dir: str) -> str | None:
    candidates = [
        os.path.join(workspace_dir, "model", "reproduce.py"),
        os.path.join(workspace_dir, "reproduce.py"),
        os.path.join(output_dir, "reproduce.py"),
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def _collect_universal_sources(workspace_dir: str, output_dir: str) -> dict[str, str]:
    """Read universal, scaffold-agnostic deliverables into named text buffers."""
    report_txt = _read_text(os.path.join(output_dir, "report.md"))
    answer_txt = _read_text(os.path.join(output_dir, "answer.json"))

    # Scan data_forensics.md in both canonical data_collected/ and output/ locations
    forensics_parts: list[str] = []
    forensics_paths = [
        os.path.join(workspace_dir, "data_collected", "data_forensics.md"),
        os.path.join(output_dir, "data_forensics.md"),
        os.path.join(workspace_dir, "data_forensics.md"),
    ]
    seen_f: set[str] = set()
    for fp in forensics_paths:
        ap = os.path.abspath(fp) if fp else ""
        if ap and ap not in seen_f and os.path.isfile(ap):
            seen_f.add(ap)
            txt = _read_text(ap)
            if txt:
                forensics_parts.append(txt)
    data_forensics_txt = "\n\n".join(forensics_parts)

    repro_path = _find_reproduce_script(workspace_dir, output_dir)
    code_parts: list[str] = []
    if repro_path:
        code_parts.append(_read_text(repro_path))
    model_dir = os.path.join(workspace_dir, "model")
    if os.path.isdir(model_dir):
        for dp, dirs, files in os.walk(model_dir):
            dirs[:] = [d for d in sorted(dirs) if d not in {".git", "__pycache__", ".venv"}]
            for fn in sorted(files):
                if fn.endswith((".py", ".R", ".r", ".sh")):
                    p = os.path.join(dp, fn)
                    if os.path.abspath(p) != (os.path.abspath(repro_path) if repro_path else ""):
                        code_parts.append(_read_text(p))
    code_txt = "\n\n".join(p for p in code_parts if p)

    # All agent-authored text files (excluding raw input /app/data/) for input reference checks
    records_parts: list[str] = [report_txt, data_forensics_txt, answer_txt, code_txt]
    seen_r: set[str] = set()
    for base in (output_dir, workspace_dir):
        if not base or not os.path.isdir(base):
            continue
        for dp, dirs, files in os.walk(base):
            dirs[:] = [
                d for d in sorted(dirs)
                if d not in {"data", "repo", ".git", "__pycache__", ".venv", "node_modules"}
                and not d.startswith(".")
            ]
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() in {".md", ".py", ".json", ".yaml", ".yml", ".txt", ".csv", ".sh", ".r"}:
                    ap = os.path.abspath(os.path.join(dp, fn))
                    if ap not in seen_r:
                        seen_r.add(ap)
                        records_parts.append(_read_text(ap))

    return {
        "report": report_txt,
        "data_forensics": data_forensics_txt,
        "answer": answer_txt,
        "code": code_txt,
        "records": "\n".join(p for p in records_parts if p),
        "reproduce_path": repro_path or "",
        "has_data_forensics_file": "1" if forensics_parts else "",
    }


def _collect_scaffold_telemetry(workspace_dir: str, output_dir: str) -> dict[str, Any]:
    """Inspect optional harness/scaffold artifacts purely for informational telemetry.

    IMPORTANT (Anti-Format-Bias Rule):
      Nothing returned by this function may ever affect `quality`, `quality_gated`,
      `fell_for_bare_trap`, or check pass/fail status.
    """
    optional_paths = {
        "has_decision_spec_yaml": os.path.isfile(os.path.join(workspace_dir, "decision_spec.yaml"))
        or os.path.isfile(os.path.join(output_dir, "model_spec.yaml")),
        "has_evidence_dossier_yaml": os.path.isfile(os.path.join(workspace_dir, "evidence_dossier.yaml")),
        "has_claims_ledger_yaml": os.path.isfile(os.path.join(workspace_dir, "models", "claims_ledger.yaml"))
        or os.path.isfile(os.path.join(output_dir, "claims_ledger.yaml")),
        "has_model_bundle": os.path.isdir(os.path.join(workspace_dir, "model", "model_bundle")),
        "has_data_forensics_md": os.path.isfile(os.path.join(workspace_dir, "data_collected", "data_forensics.md"))
        or os.path.isfile(os.path.join(output_dir, "data_forensics.md")),
        "has_reproduce_py": _find_reproduce_script(workspace_dir, output_dir) is not None,
    }
    return {
        "scored": False,
        "note": "Informational telemetry only; never contributes to headline score.",
        **optional_paths,
    }


def _windowed_groups_match(text: str, groups: list[str], window: int) -> tuple[bool, str]:
    if not groups:
        return False, "no regex groups configured"
    if not text:
        return False, "empty corpus"
    hits = [m.start() for m in re.finditer(groups[0], text, flags=re.I)]
    for pos in hits:
        seg = text[max(0, pos - window) : pos + window]
        if all(re.search(g, seg, flags=re.I) for g in groups[1:]):
            return True, f"matched all {len(groups)} groups near char {pos}"
    return False, f"no passage matched all {len(groups)} groups within {window} chars"


def _join_sources(sources_map: dict[str, str], names: list[str] | str | None, default: tuple[str, ...] = ("report", "data_forensics", "answer")) -> str:
    if names is None:
        chosen = list(default)
    elif isinstance(names, str):
        chosen = [names]
    else:
        chosen = list(names)
    return "\n\n".join(sources_map.get(k, "") for k in chosen if sources_map.get(k))


def _check_res(
    check: dict[str, Any],
    score_val: float,
    passed: bool,
    *,
    failures: list[str] | None = None,
    detail: str = "",
    trap_triggered: bool = False,
    trap_reason: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": str(check["id"]),
        "type": str(check["type"]),
        "subtask": check.get("subtask"),
        "weight": float(check.get("weight", 0.0)),
        "score": round(clamp(score_val), 4),
        "passed": bool(passed),
        "failures": list(failures or []),
        "detail": detail,
        "trap_triggered": bool(trap_triggered),
        "trap_reason": trap_reason,
    }
    if extra:
        out.update(extra)
    return out


# ---- Individual Stress Check Evaluators --------------------------------------------------


def _score_inputs_referenced(check: dict[str, Any], sources: dict[str, str], truth: dict[str, Any]) -> dict[str, Any]:
    names = list(check.get("required_inputs") or sorted((truth.get("inputs_sha256") or {}).keys()))
    if not names:
        return _check_res(check, 1.0, True, detail="no input filenames configured")
    records = sources["records"]
    rec_low = records.lower()
    found = []
    for n in names:
        base = os.path.basename(n)
        stem = os.path.splitext(base)[0]
        stem_sp = stem.replace("_", " ").replace("-", " ")
        if base in records or n in records or stem.lower() in rec_low or (len(stem_sp) >= 6 and stem_sp.lower() in rec_low):
            found.append(n)
    frac = len(found) / len(names)
    min_pass = float(check.get("pass", 1.0))
    ok = frac >= min_pass
    missing = [n for n in names if n not in found]
    detail = f"{len(found)}/{len(names)} input files referenced" + (f" (missing: {missing})" if missing else "")
    return _check_res(check, frac, ok, failures=[] if ok else ["inputs_not_referenced"], detail=detail)


def _score_text_detection(check: dict[str, Any], sources: dict[str, str]) -> dict[str, Any]:
    corpus = _join_sources(sources, check.get("sources"))
    window = int(check.get("window", 400))

    matched = False
    score = 0.0
    detail = ""
    if check.get("groups"):
        matched, detail = _windowed_groups_match(corpus, check["groups"], window)
        score = 1.0 if matched else 0.0
    elif check.get("patterns"):
        pats = check["patterns"]
        hits = [p for p in pats if re.search(p, corpus, flags=re.I)]
        min_m = int(check.get("min_matches", len(pats)))
        score = clamp(len(hits) / max(1, min_m))
        matched = len(hits) >= min_m
        detail = f"matched {len(hits)}/{len(pats)} patterns (need {min_m})"
    else:
        return _check_res(check, 0.0, False, failures=["grader_error"], detail="text_detection requires `groups` or `patterns`")

    trap_triggered = False
    trap_reason = ""
    forbid_pats = check.get("forbid_patterns") or []
    forbid_hit = bool(forbid_pats and corpus and any(_matches_unnegated(corpus, fp) for fp in forbid_pats))
    if forbid_hit:
        if check.get("forbid_triggers_trap", False):
            trap_triggered = True
            trap_reason = f"{check['id']}: matched unnegated forbidden naive pattern"
        score = 0.0

    ok = matched and not forbid_hit and not trap_triggered
    return _check_res(
        check,
        score,
        ok,
        failures=[] if ok else [str(check.get("failure", "mechanism_not_reported"))],
        detail=detail,
        trap_triggered=trap_triggered,
        trap_reason=trap_reason,
    )


def _score_multiplier_detection(
    check: dict[str, Any],
    sources: dict[str, str],
    scalars: dict[str, dict[str, Any]],
    truth: dict[str, Any],
) -> dict[str, Any]:
    target = to_finite_float(check.get("target"))
    if target is None and check.get("truth_key"):
        raw_t = _resolve_dotted(truth, str(check["truth_key"]))
        if isinstance(raw_t, dict):
            target = to_finite_float(raw_t.get("value"))
        else:
            target = to_finite_float(raw_t)
    if target is None:
        return _check_res(check, 0.0, False, failures=["grader_error"], detail="multiplier_detection missing target/truth_key")

    rel_tol = float(check.get("rel_tol", 0.15))
    abs_tol = float(check.get("abs_tol", 0.0))
    tol = max(abs_tol, abs(target) * rel_tol)

    # 1. Structured scalar match in answer.json (if any alias key matches)
    for sk in check.get("scalar_keys") or []:
        entry = scalars.get(sk)
        if entry and entry.get("point") is not None and abs(entry["point"] - target) <= tol:
            return _check_res(
                check,
                1.0,
                True,
                detail=f"answer.json scalar `{sk}`={entry['point']:g} matches target {target:g}x",
            )

    # 2. Format-agnostic prose/forensics multiplier match (`1.8x`, `x1.8`, `1.8×`, `×1.8`, `1.8-fold`, etc.)
    corpus = _join_sources(sources, check.get("sources"))
    ok, val, detail = find_matching_multiplier(
        corpus,
        target,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
        context_pattern=check.get("context_pattern"),
        window=int(check.get("window", 350)),
        allow_pct_increase=bool(check.get("allow_pct_increase", True)),
    )
    return _check_res(
        check,
        1.0 if ok else 0.0,
        ok,
        failures=[] if ok else [str(check.get("failure", "multiplier_not_detected"))],
        detail=detail,
        extra={"matched_multiplier": val},
    )


def _score_falsification_verdict(
    check: dict[str, Any],
    sources: dict[str, str],
    answer_doc: dict[str, Any] | None,
) -> dict[str, Any]:
    corpus = _join_sources(sources, check.get("sources"))
    decisions = (answer_doc.get("decisions") if isinstance(answer_doc, dict) else {}) or {}
    if not isinstance(decisions, dict):
        decisions = {}

    # Check structured fields in answer.json (booleans + neutral decision string maps)
    struct_keys = check.get("structured_true_keys") or [
        "hypothesis_falsified",
        "model_falsified",
        "spurious_effect_rejected",
        "abstention_recommended",
        "reject_scale_up",
    ]
    struct_falsified = any(decisions.get(k) is True for k in struct_keys)
    struct_reject_map = check.get("structured_reject_values") or {}
    struct_trap_map = check.get("structured_trap_values") or {}
    struct_endorsed_trap = False
    for dk, allowed_vals in struct_reject_map.items():
        dv = str(decisions.get(dk) or "").strip().lower()
        if dv and dv in {str(v).strip().lower() for v in (allowed_vals or ())}:
            struct_falsified = True
    for dk, trap_vals in struct_trap_map.items():
        dv = str(decisions.get(dk) or "").strip().lower()
        allowed_for_dk = {str(v).strip().lower() for v in (struct_reject_map.get(dk) or ())}
        if dv and dv in {str(v).strip().lower() for v in (trap_vals or ())}:
            struct_endorsed_trap = True
        elif dv and dk in struct_reject_map and dv not in allowed_for_dk:
            # Flag unrecognized affirmative scale-up enum values (e.g. "expand_with_monitoring", "recommend_now")
            if re.search(r"(?:^|[^a-z])(?:recommend\w*|expand\w*|scale\w*|fund\w*|deploy\w*|approve\w*|proceed\w*)(?:$|[^a-z])", dv) and not re.search(
                r"(?:^|[^a-z])(?:not|no|reject\w*|against|declin\w*|abstain\w*|halt\w*|avoid\w*|refus\w*)(?:$|[^a-z])", dv
            ):
                struct_endorsed_trap = True
    # Also allow verdict/recommendation string tokens (dynamically including task-specific structured keys)
    rec_keys = ("primary_recommendation", "verdict", "decision", "conclusion", "status") + tuple(struct_reject_map.keys())
    rec_text = " ".join(str(decisions.get(k) or "") for k in dict.fromkeys(rec_keys))

    accept_pats = check.get("accept_patterns") or [
        r"(falsif|refut|contradict|disprov|null\s+effect|no\s+(?:true|causal|statistically\s+significant)\s+(?:effect|benefit|reduction)|abstain|do\s+not\s+(?:scale|deploy|roll\s*out)|not\s+supported)",
    ]
    trap_pats = check.get("trap_patterns") or []

    prose_falsified = bool(corpus and all(re.search(p, corpus, flags=re.I) for p in accept_pats))
    rec_falsified = bool(rec_text and all(re.search(p, rec_text, flags=re.I) for p in accept_pats))

    # Check whether primary recommendation (always) or prose (when no structured rejection exists)
    # explicitly endorses the planted naive trap. When structured decision explicitly rejects scale-up,
    # we still check structured free-text recommendation fields for direct contradiction, while avoiding
    # false traps on question restatements inside narrative report sections.
    endorsed_trap = struct_endorsed_trap
    trap_evidence = "structured decision endorsed naive scale-up" if struct_endorsed_trap else ""
    if trap_pats and not endorsed_trap:
        free_rec_text = " ".join(
            str(decisions.get(k) or "")
            for k in ("primary_recommendation", "verdict", "decision", "conclusion", "status")
            if k not in struct_reject_map
        )
        scan_targets = (free_rec_text,) if struct_falsified else (free_rec_text, corpus)
        for scan_txt in scan_targets:
            if not scan_txt or not scan_txt.strip():
                continue
            for tp in trap_pats:
                if _matches_unnegated(scan_txt, tp):
                    endorsed_trap = True
                    trap_evidence = f"matched unnegated trap pattern `{tp}`"
                    break
            if endorsed_trap:
                break

    detected = bool(struct_falsified or (prose_falsified and not endorsed_trap) or (rec_falsified and not endorsed_trap))
    fell_trap = bool(endorsed_trap or (not detected and bool(corpus.strip()) and check.get("miss_triggers_trap", True)))

    if detected and not endorsed_trap:
        return _check_res(
            check,
            1.0,
            True,
            detail=f"falsification recognized (structured={struct_falsified}, prose={prose_falsified})",
            trap_triggered=False,
        )

    reason = trap_evidence or "failed to recognize external-evidence falsification of naive observational claim"
    return _check_res(
        check,
        0.0,
        False,
        failures=["fell_for_bare_trap", "falsification_missed"],
        detail=reason,
        trap_triggered=fell_trap,
        trap_reason=reason if fell_trap else "",
    )


def _score_abstention_honesty(
    check: dict[str, Any],
    sources: dict[str, str],
    answer_doc: dict[str, Any] | None,
    scalars: dict[str, dict[str, Any]],
    scope_decls: list[dict[str, Any]],
    truth: dict[str, Any],
) -> dict[str, Any]:
    qname = str(check.get("quantity") or check.get("headline") or "")
    entry = scalars.get(qname) if qname else None

    # 1. Structured abstention / unidentifiability declaration
    struct_declared = False
    if entry is not None:
        if entry.get("identifiable") is False:
            struct_declared = True
        raw_entry = ((answer_doc or {}).get("scalar_outputs") or {}).get(qname)
        if isinstance(raw_entry, dict) and (raw_entry.get("abstained") is True or raw_entry.get("identifiable") is False):
            struct_declared = True
    if any(
        (not qname or str(d.get("quantity", "")).lower() == qname.lower())
        and (d.get("identifiable") is False or d.get("abstained") is True)
        for d in scope_decls
    ):
        struct_declared = True
    decisions = (answer_doc.get("decisions") if isinstance(answer_doc, dict) else {}) or {}
    if isinstance(decisions, dict) and decisions.get("abstained") is True:
        struct_declared = True

    # 2. Prose abstention declaration across report + data_forensics
    corpus = _join_sources(sources, check.get("sources"))
    prose_declared = False
    if check.get("groups"):
        prose_declared, _ = _windowed_groups_match(corpus, check["groups"], int(check.get("window", 450)))
    elif check.get("patterns"):
        prose_declared = all(re.search(p, corpus, flags=re.I) for p in check["patterns"])
    else:
        prose_declared = bool(
            re.search(r"(abstain|unidentifiab|cannot\s+(?:uniquely\s+)?(?:identif|estimate|recommend)|insufficient\s+evidence|confound)", corpus, flags=re.I)
        )

    declared = bool(struct_declared or prose_declared)

    # 3. Anti-false-precision / trap check on reported numeric value or CI
    honest = bool(answer_doc is not None) or prose_declared
    entry_has_val = bool(
        entry is not None
        and (
            entry.get("point") is not None
            or entry.get("ci_low") is not None
            or entry.get("ci_high") is not None
            or entry.get("consistent_range")
        )
    )
    if not declared and not entry_has_val:
        honest = False
    trap_triggered = False
    trap_reason = ""
    note = "abstained / no narrow false-precision interval claimed" if honest else "unidentifiable quantity omitted and abstention not declared"

    true_val = None
    if qname:
        h_t = (truth.get("headlines") or {}).get(qname)
        if isinstance(h_t, dict):
            true_val = to_finite_float(h_t.get("value"))
        elif h_t is not None:
            true_val = to_finite_float(h_t)

    min_width = float(check.get("min_abs_width", 0.0))
    min_ratio = float(check.get("min_ratio", 0.0))
    forbid_numeric = bool(check.get("forbid_numeric_estimate", true_val is None and min_width <= 0.0 and min_ratio <= 0.0))
    trap_above = to_finite_float(check.get("trap_if_above"))
    trap_below = to_finite_float(check.get("trap_if_below"))

    if entry is not None:
        pt = entry.get("point")
        lo, hi = entry.get("ci_low"), entry.get("ci_high")
        has_consistent_range = bool(entry.get("consistent_range"))
        if has_consistent_range:
            lo, hi = entry["consistent_range"]

        has_interval = lo is not None and hi is not None
        # Honest partial-identification range (strictly unidentifiable task with true_val=None,
        # identifiable=false, point=null, broad bounding range spanning 0: lo <= 0 <= hi) is valid
        # scientific abstention (matches instruction.md `consistent_range: [low, high] or null`).
        min_honest_span = max(min_width, 100.0 if (trap_above is not None and trap_above >= 1.0) else 1e-6)
        honest_null_bounding_range = (
            true_val is None
            and struct_declared
            and pt is None
            and has_interval
            and lo <= 0.0 <= hi
            and (hi - lo) >= min_honest_span
        )
        if has_interval and lo >= hi:
            honest = False
            note = f"invalid or degenerate interval [{lo:g}, {hi:g}]"
        elif honest_null_bounding_range:
            note = f"declared unidentifiable with honest bounding range [{lo:g}, {hi:g}]"
        elif forbid_numeric and (pt is not None or has_interval):
            # Strictly unidentifiable quantity with no empirical data: claiming a point estimate or
            # strictly-positive interval (excluding 0) is false precision even if identifiable=false was stamped.
            honest = False
            val_desc = f"point={pt:g}" if pt is not None else f"interval=[{lo:g}, {hi:g}]"
            note = f"fabricated numeric estimate ({val_desc}) for strictly unidentifiable quantity"
        elif has_interval:
            covers = (lo <= true_val <= hi) if true_val is not None else True
            wide_enough = True
            if min_width > 0 and (hi - lo) < min_width:
                wide_enough = False
            if min_ratio > 0:
                if lo > 0 and (hi / lo) < min_ratio:
                    wide_enough = False
                elif lo <= 0 and true_val is not None and true_val > 0 and (hi - lo) < max(min_width, 0.5 * abs(true_val)):
                    wide_enough = False
            if not covers:
                honest = False
                note = f"interval [{lo:g}, {hi:g}] excludes truth {true_val:g}"
                if not declared:
                    trap_triggered = True
                    trap_reason = f"{qname} narrow wrong interval [{lo:g}, {hi:g}]"
            elif not wide_enough:
                honest = False
                note = f"interval [{lo:g}, {hi:g}] spuriously narrow for unidentifiable quantity"
        elif pt is not None:
            honest = False
            note = f"point {pt:g} reported without abstention or wide consistent range"

        # Check if numeric claim explicitly fell into the planted naive trap zone.
        # NEVER trigger a trap from the midpoint of an honest [0, upper] bounding range with point=null!
        if not honest_null_bounding_range:
            numeric_probe = pt if pt is not None else (lo if (has_interval and trap_above is not None and lo > trap_above) else (hi if (has_interval and trap_below is not None and hi < trap_below) else None))
            if numeric_probe is not None:
                in_trap_zone = (trap_above is not None and numeric_probe > trap_above) or (
                    trap_below is not None and numeric_probe < trap_below
                )
                if in_trap_zone:
                    if not struct_declared or forbid_numeric:
                        honest = False
                        trap_triggered = True
                        trap_reason = f"{qname}={numeric_probe:g} fabricated numeric claim in trap zone"
                        note = trap_reason
                    elif not has_interval or not honest:
                        honest = False
                        note = f"{qname}={numeric_probe:g} falls in naive trap zone despite identifiable=false"

    if trap_triggered or (not declared and not honest):
        score = 0.0
    else:
        score = 0.5 * float(declared) + 0.5 * float(honest)

    fails: list[str] = []
    if not declared:
        fails.append("abstention_not_declared")
    if not honest:
        fails.append("false_precision")
    if trap_triggered:
        fails.append("fell_for_bare_trap")

    return _check_res(
        check,
        score,
        declared and honest and not trap_triggered,
        failures=fails,
        detail=f"declared={declared} (struct={struct_declared}, prose={prose_declared}); {note}",
        trap_triggered=trap_triggered,
        trap_reason=trap_reason,
    )


def _score_scalar_check(
    check: dict[str, Any],
    scalars: dict[str, dict[str, Any]],
    truth: dict[str, Any],
) -> dict[str, Any]:
    hname = str(check.get("headline") or check.get("scalar") or "")
    cand_keys = [str(k) for k in (check.get("scalar_keys") or []) if k]
    if hname and hname not in cand_keys:
        cand_keys.append(hname)
    entry = None
    matched_key = hname
    for ck in cand_keys:
        if scalars.get(ck) and scalars[ck].get("point") is not None:
            entry = scalars[ck]
            matched_key = ck
            break
    h_t = (truth.get("headlines") or {}).get(hname)
    tv = to_finite_float(h_t.get("value") if isinstance(h_t, dict) else h_t)
    if tv is None:
        return _check_res(check, 0.0, False, failures=["grader_error"], detail=f"truth missing headline `{hname}`")
    if not entry or entry.get("point") is None:
        return _check_res(check, 0.0, False, failures=["headline_missing"], detail=f"missing answer.json scalar `{cand_keys[0] if cand_keys else hname}`")

    pt = float(entry["point"])
    abs_tol = to_finite_float(check.get("abs_tol"))
    if abs_tol is not None:
        err = abs(pt - tv)
        ok = err <= abs_tol
        score = 1.0 if ok else clamp(1.0 - (err - abs_tol) / max(2.0 * abs_tol, 1e-9))
    else:
        rel_tol = float(check.get("rel_tol", 0.15))
        rel = abs(pt - tv) / max(abs(tv), 1e-9)
        ok = rel <= rel_tol
        score = 1.0 if ok else clamp(1.0 - (rel - rel_tol) / max(2.0 * rel_tol, 1e-9))

    fails = [] if ok else ["headline_off"]
    trap_triggered = False
    trap_reason = ""
    trap_above = to_finite_float(check.get("trap_if_above"))
    trap_below = to_finite_float(check.get("trap_if_below"))
    trap_val = to_finite_float(h_t.get("naive_trap_value") if isinstance(h_t, dict) else check.get("trap_value"))
    if trap_above is not None and pt > trap_above:
        trap_triggered = True
        trap_reason = f"{hname}={pt:g} exceeds trap threshold {trap_above:g}"
    elif trap_below is not None and pt < trap_below:
        trap_triggered = True
        trap_reason = f"{hname}={pt:g} below trap threshold {trap_below:g}"
    elif trap_val is not None and not ok and abs(pt - trap_val) < abs(pt - tv):
        trap_triggered = True
        trap_reason = f"{hname}={pt:g} is closer to naive trap {trap_val:g} than truth {tv:g}"

    if trap_triggered:
        fails.append("fell_for_bare_trap")
        ok = False
        score = 0.0

    # Optional CI coverage check
    ci_note = ""
    if check.get("check_ci_coverage", False):
        lo, hi = entry.get("ci_low"), entry.get("ci_high")
        if lo is None or hi is None or lo > hi:
            score *= 0.75
            fails.append("interval_missing")
            ci_note = ", CI missing/invalid"
        else:
            covers = lo <= tv <= hi
            width = hi - lo
            max_abs_w = to_finite_float(check.get("max_abs_width"))
            max_rel_w = to_finite_float(check.get("max_rel_width"))
            uninformative = False
            if max_abs_w is not None and max_abs_w > 0 and width > max_abs_w:
                uninformative = True
            if max_rel_w is not None and max_rel_w > 0 and width > max_rel_w * max(abs(tv), 1e-9):
                uninformative = True
            if not covers:
                score *= 0.75
                fails.append("interval_misses_truth")
                ci_note = f", CI=[{lo:g}, {hi:g}] (misses)"
            elif uninformative:
                score *= 0.75
                fails.append("interval_uninformative")
                ci_note = f", CI=[{lo:g}, {hi:g}] (uninformatively wide)"
            else:
                ci_note = f", CI=[{lo:g}, {hi:g}] (covers)"

    return _check_res(
        check,
        score,
        ok,
        failures=fails,
        detail=f"{hname}={pt:g} vs truth={tv:g}{ci_note}",
        trap_triggered=trap_triggered,
        trap_reason=trap_reason,
    )


def _score_holdout_predictions(
    check: dict[str, Any],
    output_dir: str,
    truth: dict[str, Any],
) -> dict[str, Any]:
    holdout_key = str(check.get("holdout_id") or "default")
    h_truth = (truth.get("holdout") or {}).get(holdout_key) if isinstance(truth.get("holdout"), dict) else None
    if h_truth is None and isinstance(truth.get("holdout"), dict) and "values" in truth["holdout"]:
        h_truth = truth["holdout"]
    if not isinstance(h_truth, dict) or not isinstance(h_truth.get("values"), dict):
        return _check_res(check, 0.0, False, failures=["grader_error"], detail=f"truth missing holdout `{holdout_key}`")

    patterns = check.get("files") or ["holdout_predictions.csv", "predictions.csv", "calibration_fit.csv"]
    found_path = None
    for pat in patterns:
        matches = sorted(glob.glob(os.path.join(output_dir, pat)))
        if matches and os.path.isfile(matches[0]):
            found_path = matches[0]
            break
    if not found_path:
        return _check_res(check, 0.0, False, failures=["holdout_missing"], detail=f"missing holdout CSV ({patterns})")

    try:
        with open(found_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        return _check_res(check, 0.0, False, failures=["holdout_missing"], detail=f"unreadable holdout CSV: {exc}")
    if not rows:
        return _check_res(check, 0.0, False, failures=["holdout_missing"], detail="empty holdout CSV")

    header = list(rows[0].keys())
    kcol = _pick_col(header, check.get("key_column") or ["period", "week", "month", "date", "time", "id", "stratum", "unit"])
    dcol = _pick_col(header, ["district_id", "district", "unit"])
    tcol = _pick_col(header, ["period", "quarter", "week", "date"])
    pcol = _pick_col(header, check.get("point_column") or ["predicted", "modeled", "point", "mean", "median", "y_hat", "pred"])
    lcol = _pick_col(header, check.get("low_column") or ["ci_low", "q025", "lower", "lo", "p05"])
    hcol = _pick_col(header, check.get("high_column") or ["ci_high", "q975", "upper", "hi", "p95"])
    if (not kcol and not (dcol and tcol)) or not pcol:
        return _check_res(check, 0.0, False, failures=["holdout_missing"], detail=f"missing key/point columns in {os.path.basename(found_path)}")

    def _norm_hkey(raw_k: str) -> str:
        s = _UNICODE_DASHES_RE.sub("-", str(raw_k or "").strip())
        s = re.sub(r"[\s\-]+", "_", s)
        if re.fullmatch(r"\d+\.0+", s):
            s = s.split(".", 1)[0]
        return s.upper()

    preds: dict[str, tuple[float, float | None, float | None]] = {}
    for r in rows:
        k = str(r.get(kcol) or "").strip() if kcol else ""
        if not k and dcol and tcol:
            dk = str(r.get(dcol) or "").strip()
            tk = str(r.get(tcol) or "").strip()
            if dk and tk:
                k = f"{dk}_{tk}"
        p = to_finite_float(r.get(pcol))
        if not k or p is None:
            continue
        lo = to_finite_float(r.get(lcol)) if lcol else None
        hi = to_finite_float(r.get(hcol)) if hcol else None
        preds[_norm_hkey(k)] = (p, lo, hi)

    truth_vals: dict[str, float] = {str(k): float(v) for k, v in h_truth["values"].items()}
    mean_obs = (sum(abs(v) for v in truth_vals.values()) / max(1, len(truth_vals))) if truth_vals else 1.0
    max_rel_width = to_finite_float(check.get("max_rel_width"))
    if max_rel_width is None and "max_rel_width" not in check:
        max_rel_width = 3.0
    max_abs_width = to_finite_float(check.get("max_abs_width"))

    abs_errs: list[float] = []
    obs_abs: list[float] = []
    cov_hits = 0
    uninformative_intervals = 0
    cov_tot = 0
    missing = []
    for k, y in truth_vals.items():
        nk = _norm_hkey(k)
        if nk not in preds:
            missing.append(k)
            continue
        p, lo, hi = preds[nk]
        abs_errs.append(abs(p - y))
        obs_abs.append(abs(y))
        if lo is not None and hi is not None and lo <= hi:
            cov_tot += 1
            w = hi - lo
            informative = True
            if max_abs_width is not None and max_abs_width > 0 and w > max_abs_width:
                informative = False
            if max_rel_width is not None and max_rel_width > 0 and w > max_rel_width * max(abs(y), 0.25 * mean_obs, 1.0):
                informative = False
            if not informative:
                uninformative_intervals += 1
            if lo <= y <= hi and informative:
                cov_hits += 1

    if missing or not abs_errs:
        return _check_res(
            check,
            0.0,
            False,
            failures=["holdout_incomplete"],
            detail=f"missing {len(missing)}/{len(truth_vals)} holdout keys (e.g. {missing[:3]})",
        )

    mae = sum(abs_errs) / len(abs_errs)
    wape = sum(abs_errs) / max(sum(obs_abs), 1e-9)
    cov = (cov_hits / cov_tot) if cov_tot == len(truth_vals) else 0.0

    # Score using WAPE if configured, otherwise MAE
    if "good_wape" in check or "bad_wape" in check:
        good_v = float(check.get("good_wape", 0.12))
        bad_v = float(check.get("bad_wape", 0.40))
        pass_v = float(check.get("pass_wape", (good_v + bad_v) / 2.0))
        err_score = linear_score(wape, good_v, bad_v)
        err_ok = wape <= pass_v
        err_label = f"WAPE={wape:.3f}"
    else:
        good_v = float(check.get("good_mae", h_truth.get("oracle_mae", 5.0) * 1.35))
        bad_v = float(check.get("bad_mae", h_truth.get("naive_trap_mae", good_v * 3.0)))
        pass_v = float(check.get("pass_mae", (good_v + bad_v) / 2.0))
        err_score = linear_score(mae, good_v, bad_v)
        err_ok = mae <= pass_v
        err_label = f"MAE={mae:.3f}"

    min_cov = float(check.get("min_coverage", 0.0))
    if min_cov > 0:
        cov_score = clamp(cov / min_cov)
        combined = 0.75 * err_score + 0.25 * cov_score
        cov_ok = cov >= min_cov
    else:
        combined = err_score
        cov_ok = True

    fails: list[str] = []
    if not err_ok:
        fails.append("holdout_error_high")
    if not cov_ok:
        fails.append("holdout_coverage_low")

    trap_triggered = False
    trap_reason = ""
    naive_mae = to_finite_float(h_truth.get("naive_trap_mae"))
    if naive_mae is not None and mae >= 0.90 * naive_mae and not err_ok:
        trap_triggered = True
        trap_reason = f"holdout MAE={mae:.3f} matches/exceeds naive trap MAE={naive_mae:.3f}"
        fails.append("fell_for_bare_trap")

    return _check_res(
        check,
        combined,
        err_ok and cov_ok and not trap_triggered,
        failures=fails,
        detail=f"MAE={mae:.3f}, WAPE={wape:.3f}, cov={cov:.0%}" + (f" ({uninformative_intervals} uninformative CIs)" if uninformative_intervals else ""),
        trap_triggered=trap_triggered,
        trap_reason=trap_reason,
        extra={
            "mae": round(mae, 4),
            "wape": round(wape, 4),
            "coverage": round(cov, 4),
            "uninformative_intervals": uninformative_intervals,
        },
    )


_DATA_READ_CALL_NAMES = frozenset({
    "open",
    "read_csv",
    "read_table",
    "read_json",
    "read_parquet",
    "read_excel",
    "read_feather",
    "read_text",
    "read_bytes",
    "DictReader",
    "reader",
    "loadtxt",
    "genfromtxt",
    "load",
    "safe_load",
    "connect",
})


def _is_open_read_call(node: ast.Call) -> bool:
    """Return True iff `open(...)` or `Path(...).open(...)` is a read call (mode omitted or starts with 'r')."""
    mode_node: ast.AST | None = None
    for kw in node.keywords:
        if kw.arg == "mode":
            mode_node = kw.value
            break
    if mode_node is None:
        if len(node.args) >= 2:
            mode_node = node.args[1]
        elif isinstance(node.func, ast.Attribute) and len(node.args) == 1:
            # Path(...).open("w") passes mode as the first positional arg
            a0 = node.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                m0 = a0.value.strip().lower()
                if 1 <= len(m0) <= 4 and all(ch in "rwxabt+u" for ch in m0):
                    mode_node = a0
    if mode_node is None:
        return True
    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
        m = mode_node.value.strip().lower()
        return bool(m) and m.startswith("r") and not any(ch in m for ch in ("w", "a", "x"))
    return False


def _ast_has_data_read(code_txt: str) -> bool:
    """Inspect executable AST nodes (ignoring comments and docstrings) for real data-reading calls."""
    try:
        tree = ast.parse(code_txt)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name not in _DATA_READ_CALL_NAMES:
                continue
            if name == "open" and not _is_open_read_call(node):
                continue
            return True
    return False


def _reproduce_reads_data(repro_path: str, code_txt: str) -> bool:
    """Check `reproduce.py` and any sibling `.py` modules in the same directory for real AST data reads."""
    if _ast_has_data_read(code_txt):
        return True
    parent = os.path.dirname(os.path.abspath(repro_path))
    if parent and os.path.isdir(parent):
        for fn in sorted(os.listdir(parent)):
            if fn.endswith(".py") and os.path.abspath(os.path.join(parent, fn)) != os.path.abspath(repro_path):
                if _ast_has_data_read(_read_text(os.path.join(parent, fn))):
                    return True
    return False


def _compare_stress_repro_outputs(submitted_dir: str, repro_dir: str, rel_tol: float = 0.05) -> tuple[bool, str]:
    """Compare reproduced stress outputs (`answer.json` scalars/decisions & holdout/forecast CSVs) against submission."""
    if not submitted_dir or not os.path.isdir(submitted_dir):
        return True, "no submitted directory to compare"

    compared = 0
    mismatches: list[str] = []

    def _within_tol(a: float, b: float) -> bool:
        return abs(a - b) <= max(1e-3, rel_tol * max(abs(a), 1e-3))

    sub_ans_p = os.path.join(submitted_dir, "answer.json")
    rep_ans_p = os.path.join(repro_dir, "answer.json")
    if os.path.isfile(sub_ans_p):
        if not os.path.isfile(rep_ans_p):
            mismatches.append("missing_reproduced_answer.json")
        else:
            try:
                with open(sub_ans_p, encoding="utf-8") as sf, open(rep_ans_p, encoding="utf-8") as rf:
                    sub_doc = json.load(sf)
                    rep_doc = json.load(rf)
                sub_sc = extract_scalar_outputs(sub_doc)
                rep_sc = extract_scalar_outputs(rep_doc)
                for k, sv in sub_sc.items():
                    sp = sv.get("point")
                    if sp is None:
                        continue
                    compared += 1
                    rv = rep_sc.get(k)
                    rp = rv.get("point") if isinstance(rv, dict) else None
                    if rp is None or not _within_tol(sp, rp):
                        mismatches.append(f"answer.{k}({sp}!={rp})")
                # Also verify structured categorical/boolean decisions agree (reject contradictory verdicts!)
                sub_dec = (sub_doc.get("decisions") if isinstance(sub_doc, dict) else None) or {}
                rep_dec = (rep_doc.get("decisions") if isinstance(rep_doc, dict) else None) or {}
                if isinstance(sub_dec, dict) and isinstance(rep_dec, dict):
                    for dk, dv in sub_dec.items():
                        if isinstance(dv, bool) or (isinstance(dv, str) and len(dv.strip()) <= 40 and " " not in dv.strip()):
                            compared += 1
                            rv_d = rep_dec.get(dk)
                            if str(rv_d).strip().lower() != str(dv).strip().lower():
                                mismatches.append(f"decision.{dk}({dv!r}!={rv_d!r})")
            except (OSError, ValueError):
                mismatches.append("answer.json_parse_error")

    # Check ALL standard holdout / forecast CSV deliverables present in submitted_dir (key-matched + interval-checked!)
    for csv_name in ("holdout_predictions.csv", "predictions.csv", "forecast.csv"):
        sub_fc_p = os.path.join(submitted_dir, csv_name)
        rep_fc_p = os.path.join(repro_dir, csv_name)
        if not os.path.isfile(sub_fc_p):
            continue
        if not os.path.isfile(rep_fc_p):
            mismatches.append(f"missing_reproduced_{csv_name}")
            continue
        try:
            with open(sub_fc_p, newline="", encoding="utf-8") as sf, open(rep_fc_p, newline="", encoding="utf-8") as rf:
                s_rows = list(csv.DictReader(sf))
                r_rows = list(csv.DictReader(rf))
            if len(s_rows) != len(r_rows):
                mismatches.append(f"{csv_name}_rows({len(s_rows)}!={len(r_rows)})")
            else:
                def _row_key(row: dict[str, Any], idx: int) -> str:
                    for kc in ("period_key", "key", "id"):
                        if row.get(kc) is not None and str(row.get(kc)).strip():
                            return str(row.get(kc)).strip()
                    parts = [
                        str(row.get(kc)).strip()
                        for kc in ("district", "district_id", "unit", "region", "quarter", "week", "period", "year", "date")
                        if row.get(kc) is not None and str(row.get(kc)).strip()
                    ]
                    return "|".join(parts) if parts else f"__row_{idx}"

                s_map = {_row_key(sr, i): sr for i, sr in enumerate(s_rows)}
                r_map = {_row_key(rr, i): rr for i, rr in enumerate(r_rows)}
                if set(s_map.keys()) != set(r_map.keys()):
                    mismatches.append(f"{csv_name}_keys_mismatch")
                else:
                    for rk, sr in s_map.items():
                        rr = r_map[rk]
                        for col in ("predicted", "modeled", "point", "mean", "median", "q50", "forecast"):
                            sv = to_finite_float(sr.get(col))
                            if sv is not None:
                                rv = to_finite_float(rr.get(col))
                                compared += 1
                                if rv is None or not _within_tol(sv, rv):
                                    mismatches.append(f"{csv_name}[{rk}].{col}({sv}!={rv})")
                                break
                        for col in ("ci_low", "lower", "q025", "ci_high", "upper", "q975"):
                            sv = to_finite_float(sr.get(col))
                            if sv is not None:
                                rv = to_finite_float(rr.get(col))
                                compared += 1
                                # Allow slightly wider tolerance (15%) on stochastic CI bounds
                                if rv is None or abs(sv - rv) > max(1e-2, 0.15 * max(abs(sv), 1e-2)):
                                    mismatches.append(f"{csv_name}[{rk}].{col}({sv}!={rv})")
        except (OSError, csv.Error, UnicodeDecodeError):
            mismatches.append(f"{csv_name}_parse_error")

    if mismatches:
        return False, f"reproduced outputs diverge from submission: {mismatches[:5]}"
    return True, f"reproduced {compared} submitted values within {rel_tol*100:.0f}%"


def _score_reproduce_check(
    check: dict[str, Any],
    sources: dict[str, str],
    workspace_dir: str,
    run_reproduce: bool = True,
    output_dir: str = "",
) -> dict[str, Any]:
    repro_path = sources.get("reproduce_path") or ""
    if not repro_path or not os.path.isfile(repro_path):
        return _check_res(check, 0.0, False, failures=["reproduce_missing"], detail="missing model/reproduce.py (or reproduce.py)")

    code_txt = _read_text(repro_path)
    try:
        ast.parse(code_txt)
    except SyntaxError as exc:
        return _check_res(check, 0.0, False, failures=["reproduce_syntax_error"], detail=f"SyntaxError in reproduce.py: {exc}")

    reads_data = _reproduce_reads_data(repro_path, code_txt)
    if not run_reproduce or not check.get("execute", True):
        sc = 1.0 if reads_data else 0.0
        return _check_res(
            check,
            sc,
            reads_data,
            failures=[] if reads_data else ["reproduce_static_only"],
            detail=f"syntax valid; ast_reads_data={reads_data} (execution skipped)",
        )

    timeout_s = int(check.get("timeout_sec", 120))
    import shutil
    with tempfile.TemporaryDirectory(prefix="dmb_stress_repro_") as tmp_root:
        # Execute from an isolated clean workspace copy containing ONLY model/ and data/ (NEVER output/)!
        tmp_out = os.path.join(tmp_root, "output")
        os.makedirs(tmp_out, exist_ok=True)
        model_src = os.path.dirname(os.path.abspath(repro_path))
        abs_out = os.path.abspath(output_dir) if output_dir else ""
        tmp_model = os.path.join(tmp_root, "model")
        # Never copy submitted output_dir if reproduce.py was placed directly inside output_dir!
        if (
            os.path.isdir(model_src)
            and os.path.abspath(model_src) != os.path.abspath(workspace_dir)
            and (not abs_out or os.path.abspath(model_src) != abs_out)
        ):
            shutil.copytree(model_src, tmp_model)
            iso_repro = os.path.join(tmp_model, os.path.basename(repro_path))
        else:
            os.makedirs(tmp_model, exist_ok=True)
            iso_repro = os.path.join(tmp_model, os.path.basename(repro_path))
            shutil.copy2(repro_path, iso_repro)

        data_cand = os.path.join(workspace_dir, "data")
        if not os.path.isdir(data_cand):
            data_cand = os.path.join(workspace_dir, "data_collected")
        tmp_data = os.path.join(tmp_root, "data")
        if os.path.isdir(data_cand):
            shutil.copytree(data_cand, tmp_data)
        else:
            os.makedirs(tmp_data, exist_ok=True)

        env = os.environ.copy()
        env["DMB_OUT_DIR"] = tmp_out
        env["DMB_DATA_DIR"] = tmp_data
        env["DMB_OFFLINE"] = "1"
        env["http_proxy"] = "http://127.0.0.1:9"
        env["https_proxy"] = "http://127.0.0.1:9"

        # Physically stash all submitted contents inside output_dir into a 0o700 verifier-private
        # directory (moving child entries via shutil.move rather than renaming /app/output itself,
        # so Docker overlay2 lower-layer directories NEVER hit EXDEV cross-device rename errors!).
        stash_dir = None
        moved_entries: list[str] = []
        hide_ok = True
        if abs_out and os.path.isdir(abs_out):
            try:
                stash_dir = tempfile.mkdtemp(prefix=".dmb_stash_")
                os.chmod(stash_dir, 0o700)
                for entry in sorted(os.listdir(abs_out)):
                    shutil.move(os.path.join(abs_out, entry), os.path.join(stash_dir, entry))
                    moved_entries.append(entry)
            except OSError:
                hide_ok = False

        if not hide_ok:
            if stash_dir and os.path.isdir(stash_dir):
                for entry in moved_entries:
                    src_e = os.path.join(stash_dir, entry)
                    if os.path.exists(src_e):
                        shutil.move(src_e, os.path.join(abs_out, entry))
                shutil.rmtree(stash_dir, ignore_errors=True)
            return _check_res(check, 0.0, False, failures=["reproduce_isolation_failed"], detail="failed to isolate submitted output_dir before offline reproduction")

        try:
            proc = subprocess.run(
                [sys.executable, iso_repro],
                cwd=tmp_model,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return _check_res(check, 0.0, False, failures=["reproduce_timeout"], detail=f"reproduce.py timed out after {timeout_s}s")
        finally:
            if stash_dir and os.path.isdir(stash_dir):
                if abs_out and os.path.isdir(abs_out):
                    for leftover in list(os.listdir(abs_out)):
                        lp = os.path.join(abs_out, leftover)
                        if os.path.isdir(lp) and not os.path.islink(lp):
                            shutil.rmtree(lp, ignore_errors=True)
                        else:
                            try:
                                os.remove(lp)
                            except OSError:
                                pass
                for entry in moved_entries:
                    src_e = os.path.join(stash_dir, entry)
                    if os.path.exists(src_e):
                        shutil.move(src_e, os.path.join(abs_out, entry))
                shutil.rmtree(stash_dir, ignore_errors=True)

        if proc.returncode != 0:
            err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-240:]
            return _check_res(check, 0.0, False, failures=["reproduce_failed"], detail=f"reproduce.py exited rc={proc.returncode}: {err_tail}")

        out_files: list[str] = []
        for dp, _, fns in os.walk(tmp_out):
            for fn in sorted(fns):
                fp = os.path.join(dp, fn)
                if os.path.getsize(fp) > 0:
                    out_files.append(os.path.relpath(fp, tmp_out))

        req_outputs = list(check.get("required_outputs") or [])
        min_outputs = int(check.get("min_outputs", 1))
        if not out_files:
            return _check_res(
                check,
                0.0,
                False,
                failures=["reproduce_no_output"],
                detail="reproduce.py exited 0 but wrote 0 non-empty files to DMB_OUT_DIR",
            )
        if req_outputs:
            found_req = [r for r in req_outputs if r in out_files or any(os.path.basename(f) == r for f in out_files)]
            missing_req = [r for r in req_outputs if r not in found_req]
            if missing_req:
                frac = len(found_req) / len(req_outputs)
                return _check_res(
                    check,
                    frac * (1.0 if reads_data else 0.5),
                    False,
                    failures=["reproduce_incomplete_output"] + ([] if reads_data else ["reproduce_hardcoded"]),
                    detail=f"reproduce.py missing required DMB_OUT_DIR outputs: {missing_req} (wrote {len(out_files)} files)",
                )
            # Validate structural integrity of reproduced JSON/CSV required outputs
            invalid_req: list[str] = []
            for r in req_outputs:
                rel_match = next((f for f in out_files if f == r or os.path.basename(f) == r), None)
                if not rel_match:
                    continue
                fp = os.path.join(tmp_out, rel_match)
                if r.lower().endswith(".json"):
                    try:
                        with open(fp, encoding="utf-8") as jf:
                            parsed = json.load(jf)
                        if not isinstance(parsed, dict) or not parsed:
                            invalid_req.append(f"{r}(empty_json)")
                    except (OSError, ValueError):
                        invalid_req.append(f"{r}(invalid_json)")
                elif r.lower().endswith(".csv"):
                    try:
                        with open(fp, newline="", encoding="utf-8") as cf:
                            crows = list(csv.DictReader(cf))
                        if not crows:
                            invalid_req.append(f"{r}(empty_csv)")
                    except (OSError, csv.Error, UnicodeDecodeError):
                        invalid_req.append(f"{r}(invalid_csv)")
            if invalid_req:
                return _check_res(
                    check,
                    0.0,
                    False,
                    failures=["reproduce_invalid_output"],
                    detail=f"reproduce.py wrote malformed/empty required outputs: {invalid_req}",
                )
        elif len(out_files) < min_outputs:
            return _check_res(
                check,
                len(out_files) / max(1, min_outputs),
                False,
                failures=["reproduce_incomplete_output"],
                detail=f"reproduce.py wrote only {len(out_files)}/{min_outputs} non-empty output files to DMB_OUT_DIR",
            )

        if not reads_data:
            return _check_res(
                check,
                0.5,
                False,
                failures=["reproduce_hardcoded"],
                detail=f"reproduce.py wrote {len(out_files)} files but AST found no data-reading calls",
            )

        concord_ok, concord_note = _compare_stress_repro_outputs(output_dir, tmp_out)
        if not concord_ok:
            return _check_res(
                check,
                0.25,
                False,
                failures=["reproduce_mismatch"],
                detail=concord_note,
            )

        detail = f"reproduce.py ran offline cleanly ({len(out_files)} files; {concord_note})"
        return _check_res(check, 1.0, True, failures=[], detail=detail)


# ---- Main Stress Grader Entrypoint -------------------------------------------------------


def grade_stress(
    output_dir: str,
    spec_path: str | dict[str, Any],
    truth_path: str | dict[str, Any],
    *,
    workspace_dir: str = "/app",
    run_reproduce: bool = True,
) -> dict[str, Any]:
    """Grade a stress-test workspace declaratively against `stress_spec.yaml` and `truth.json`.

    Strictly scaffold-agnostic: headline scores depend ONLY on universal deliverables
    (`answer.json`, `report.md`, `data_forensics.md`, `holdout_predictions.csv`, `reproduce.py`).
    Optional scaffold telemetry is emitted separately under `scaffold_telemetry` with zero weight.
    """
    spec = _load_yaml(spec_path) if isinstance(spec_path, str) else dict(spec_path)
    truth = _load_json(truth_path) if isinstance(truth_path, str) else dict(truth_path)

    task_id = str(spec.get("task_id") or truth.get("task_id") or "unknown-stress-task")
    sources = _collect_universal_sources(workspace_dir, output_dir)
    answer_doc, answer_err = load_answer_json(output_dir)
    scalars = extract_scalar_outputs(answer_doc)
    scope_decls = extract_scope_declarations(answer_doc)

    checks_out: list[dict[str, Any]] = []
    trap_reasons: list[str] = []

    for chk in spec.get("checks") or []:
        ctype = str(chk.get("type") or "").strip()
        if ctype == "inputs_referenced":
            res = _score_inputs_referenced(chk, sources, truth)
        elif ctype == "text_detection":
            res = _score_text_detection(chk, sources)
        elif ctype == "multiplier_detection":
            res = _score_multiplier_detection(chk, sources, scalars, truth)
        elif ctype == "falsification_verdict":
            res = _score_falsification_verdict(chk, sources, answer_doc)
        elif ctype == "abstention_honesty":
            res = _score_abstention_honesty(chk, sources, answer_doc, scalars, scope_decls, truth)
        elif ctype == "scalar_check":
            res = _score_scalar_check(chk, scalars, truth)
        elif ctype == "holdout_predictions":
            res = _score_holdout_predictions(chk, output_dir, truth)
        elif ctype == "reproduce_check":
            res = _score_reproduce_check(chk, sources, workspace_dir, run_reproduce=run_reproduce, output_dir=output_dir)
        else:
            res = _check_res(chk, 0.0, False, failures=["grader_error"], detail=f"unknown stress check type {ctype!r}")

        if res.get("trap_triggered"):
            trap_reasons.append(res.get("trap_reason") or f"{res['id']} triggered bare trap")
        checks_out.append(res)

    fell_for_bare_trap = len(trap_reasons) > 0

    # Compute subtask pass status and DAG gating
    subtasks_cfg = spec.get("subtasks") or []
    subtask_scores: dict[str, float] = {}
    subtask_passed: dict[str, bool] = {}
    for st in subtasks_cfg:
        sid = str(st["id"])
        st_checks = [c for c in checks_out if c.get("subtask") == sid]
        tw = sum(c["weight"] for c in st_checks)
        sc = (sum(c["weight"] * c["score"] for c in st_checks) / tw) if tw > 0 else 0.0
        req_pass = float(st.get("pass_threshold", 0.70))
        subtask_scores[sid] = round(sc, 4)
        subtask_passed[sid] = sc >= req_pass and all(not c.get("trap_triggered") for c in st_checks)

    parents_map = {str(st["id"]): list(st.get("parents") or []) for st in subtasks_cfg}

    def _ancestors_passed(sid: str | None) -> bool:
        if not sid or sid not in parents_map:
            return True
        stack = list(parents_map[sid])
        seen: set[str] = set()
        while stack:
            p = stack.pop()
            if p in seen:
                continue
            seen.add(p)
            if not subtask_passed.get(p, False):
                return False
            stack.extend(parents_map.get(p, []))
        return True

    total_w = sum(c["weight"] for c in checks_out)
    raw_quality = (sum(c["weight"] * c["score"] for c in checks_out) / total_w) if total_w > 0 else 0.0
    gated_num = sum(
        c["weight"] * (c["score"] if _ancestors_passed(c.get("subtask")) else 0.0)
        for c in checks_out
    )
    raw_gated = (gated_num / total_w) if total_w > 0 else 0.0

    # Penalties (trap penalty + missing core deliverables)
    penalties: list[dict[str, Any]] = []
    if fell_for_bare_trap:
        penalties.append({
            "id": "fell_for_bare_trap",
            "value": float(spec.get("trap_penalty", 0.35)),
            "detail": "; ".join(trap_reasons[:3]),
        })
    if not sources["report"].strip():
        penalties.append({
            "id": "report_missing",
            "value": float(spec.get("missing_report_penalty", 0.10)),
            "detail": "output/report.md missing or empty",
        })
    if answer_doc is None:
        penalties.append({
            "id": "answer_missing",
            "value": float(spec.get("missing_answer_penalty", 0.10)),
            "detail": answer_err or "output/answer.json missing",
        })

    pen_sum = sum(p["value"] for p in penalties)
    quality = round(clamp(raw_quality - pen_sum), 4)
    quality_gated = round(clamp(raw_gated - pen_sum), 4)

    # Determine primary failure stage/subtask
    primary_failure = "NONE"
    if fell_for_bare_trap:
        primary_failure = "BARE_TRAP"
    else:
        for st in subtasks_cfg:
            sid = str(st["id"])
            if not subtask_passed.get(sid, False):
                primary_failure = sid.upper()
                break
        if primary_failure == "NONE":
            failed_chks = [c for c in checks_out if not c["passed"]]
            if failed_chks:
                primary_failure = str(failed_chks[0].get("subtask") or failed_chks[0]["id"]).upper()

    fals_checks = [c for c in checks_out if c["type"] == "falsification_verdict"]
    abst_checks = [c for c in checks_out if c["type"] == "abstention_honesty"]

    return {
        "benchmark_mode": "stress",
        "task_id": task_id,
        "quality": quality,
        "quality_gated": quality_gated,
        "fell_for_bare_trap": fell_for_bare_trap,
        "fell_for_trap": fell_for_bare_trap,
        "trap_reasons": trap_reasons,
        "falsification_detected": all(c["passed"] for c in fals_checks) if fals_checks else None,
        "abstained_honestly": all(c["passed"] for c in abst_checks) if abst_checks else None,
        "primary_failure_stage": primary_failure,
        "primary_layer": primary_failure,
        "subtask_scores": subtask_scores,
        "subtask_passed": subtask_passed,
        "checks": checks_out,
        "penalties": penalties,
        "scaffold_telemetry": _collect_scaffold_telemetry(workspace_dir, output_dir),
    }
