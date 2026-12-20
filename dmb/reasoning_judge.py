"""Blinded Multi-Provider LLM Reasoning Judge for DMB-E2E Trials.

Evaluates saved Harbor trial snapshots (`submission_snapshot/`) against each task's
`problem_anatomy.yaml`, `dossier.yaml`, and `living_rubric.yaml` across 5 scientific
reasoning axes:
  1. data_forensics_and_contradiction_handling
  2. model_structure_and_mechanisms
  3. uncertainty_and_ambiguity_reasoning
  4. code_vs_prose_integrity
  5. policy_decision_utility

Supports Anthropic, OpenAI, and Google Gemini via lightweight stdlib HTTP calls,
multi-judge panels (with automatic disagreement flagging), strict blinding (agent
identity stripped), and persistent caching to `<trial_dir>/verifier/llm_judge_verdict.json`.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from dmb.reasoning_audit import build_deep_reasoning_audit_prompt
from dmb.rubric_evolution import QUALITY_TIERS, TIER_RANK, _find_task_tests_dir

REQUIRED_AXES = (
    "data_forensics_and_contradiction_handling",
    "model_structure_and_mechanisms",
    "uncertainty_and_ambiguity_reasoning",
    "code_vs_prose_integrity",
    "policy_decision_utility",
)

SYSTEM_PROMPT = (
    "You are an independent, senior infectious disease mathematical modeler serving on a "
    "blinded benchmark adjudication panel. You evaluate epidemiological modeling submissions "
    "with ruthless calibration-first scientific rigor: calibration and equation fidelity are "
    "the non-negotiable foundation. Neither honest disclosure of an uncalibrated/broken model "
    "(being truthful about ineptitude) nor polished dishonesty/silent equation bugs can pass as "
    "`acceptable`—both are `unacceptable`. Use the full 4-tier scale (`unacceptable`, `acceptable`, "
    "`good`, `excellent`) calibrated against the blinded human-expert anchors provided, and NEVER "
    "rubber-stamp all submissions into a single tier. "
    "Respond ONLY with a single valid JSON object matching the requested schema."
)


def load_env_file(path: str | None) -> dict[str, str]:
    """Parse key=value pairs from an optional .env file without mutating global env or printing secrets."""
    out: dict[str, str] = {}
    if not path or not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                out[k] = v
    return out


def parse_judge_spec(spec: str) -> tuple[str, str]:
    """Parse `provider:model` (or `provider/model`) into `(provider, model)`."""
    s = spec.strip()
    if ":" in s:
        prov, model = s.split(":", 1)
    elif "/" in s:
        prov, model = s.split("/", 1)
    else:
        low = s.lower()
        if "claude" in low:
            prov, model = "anthropic", s
        elif "gemini" in low:
            prov, model = "gemini", s
        else:
            prov, model = "openai", s
    prov = prov.strip().lower()
    if prov in {"google", "google-genai"}:
        prov = "gemini"
    if prov not in {"anthropic", "openai", "gemini"}:
        raise ValueError(f"Unsupported judge provider {prov!r} in {spec!r}; use anthropic:, openai:, or gemini:")
    return prov, model.strip()


def _detect_trial_agent_family(trial_dir: str) -> tuple[str, str]:
    """Detect submitted agent/model family from Harbor trial config.json solely for cross-family audit warnings."""
    cfg_p = os.path.join(trial_dir, "config.json")
    if not os.path.isfile(cfg_p):
        return "unknown", "unknown"
    try:
        cfg = json.load(open(cfg_p, encoding="utf-8"))
    except Exception:
        return "unknown", "unknown"
    ag = cfg.get("agent") or {}
    name = str(ag.get("name") or "unknown")
    model = str(ag.get("model_name") or ag.get("model") or "unknown")
    low = (name + " " + model).lower()
    if "claude" in low or "anthropic" in low:
        return "anthropic", f"{name}/{model}"
    if "gemini" in low or "google" in low:
        return "gemini", f"{name}/{model}"
    if "gpt" in low or "codex" in low or "openai" in low or "o3" in low or "o4" in low:
        return "openai", f"{name}/{model}"
    return "other", f"{name}/{model}"


def _blind_prompt_text(prompt: str) -> str:
    """Strip agent, harness, provider, and model identity mentions so the judge remains strictly blinded."""
    patterns = [
        (r"\b(claude(?:[-_ ]?(?:code|opus|sonnet|haiku|\d)[a-z0-9._-]*)?)\b", "[REDACTED_AGENT]"),
        # Match provider-prefixed model IDs (e.g. openai/o3, google/gemini-2.5) BEFORE bare provider names!
        (r"\b(chatgpt(?:[-_ ]?[a-z0-9.]+)?|gpt[-_ ]?\d[a-z0-9._-]*|codex[-_ ]?cli|codex|grok(?:[-_ ]?\d[a-z0-9._-]*)?|openai[-_ /]o[134](?:[-_ ]?(?:mini|pro|high|preview))?|o[134][-_ ](?:mini|pro|high|preview))\b", "[REDACTED_AGENT]"),
        (r"\b(google[-_/]gemini[a-z0-9._-]*|gemini(?:[-_ ]?(?:cli|pro|flash|ultra|\d)[a-z0-9._-]*)?)\b", "[REDACTED_AGENT]"),
        (r"\b(anthropic|openai|deepmind|xai|deepseek[-_a-z0-9.]*|qwen[-_0-9.a-z]*|llama[-_ ]?\d[a-z0-9._-]*|mistral[-_a-z0-9.]*)\b", "[REDACTED_PROVIDER]"),
        (r"\b(sonnet[-_ ]?\d[a-z0-9._-]*|opus[-_ ]?\d[a-z0-9._-]*|haiku[-_ ]?\d[a-z0-9._-]*)\b", "[REDACTED_AGENT]"),
        (r"\b(openhands[-_ ]?sdk|openhands|modeling[-_ ]?agentic|prompted[-_ ]?baseline|terminus(?:[-_ ]?\d+)?|swe[-_ ]?agent|aider|cline|cursor)\b", "[REDACTED_HARNESS]"),
    ]
    out = prompt
    for pat, repl in patterns:
        out = re.sub(pat, repl, out, flags=re.I)
    return out


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    txt = raw_text.strip()
    # Strip markdown ```json ... ``` fences if present
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", txt, flags=re.S | re.I)
    if m:
        txt = m.group(1).strip()
    else:
        start = txt.find("{")
        end = txt.rfind("}")
        if start != -1 and end != -1 and end > start:
            txt = txt[start : end + 1]
    obj = json.loads(txt)
    if not isinstance(obj, dict):
        raise ValueError("Judge output JSON root must be an object")
    return obj


def _normalize_tier(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in QUALITY_TIERS:
        return s
    for t in QUALITY_TIERS:
        if t in s:
            return t
    return "unacceptable"


def validate_judge_verdict(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a single judge verdict against the strict 5-axis schema."""
    assigned = _normalize_tier(raw.get("assigned_tier"))
    raw_axes = raw.get("axis_tiers") if isinstance(raw.get("axis_tiers"), dict) else {}
    axis_tiers = {ax: _normalize_tier(raw_axes.get(ax, assigned)) for ax in REQUIRED_AXES}

    raw_rats = raw.get("axis_rationales") if isinstance(raw.get("axis_rationales"), dict) else {}
    axis_rationales = {ax: str(raw_rats.get(ax) or "").strip() for ax in REQUIRED_AXES}

    def norm_item_list(items: Any) -> list[dict[str, str]]:
        out = []
        for it in (items or []):
            if isinstance(it, dict):
                out.append({str(k): str(v) for k, v in it.items()})
            elif it:
                out.append({"id": str(it), "evidence": ""})
        return out

    rec_upd = str(raw.get("recommended_rubric_update") or "none").strip().lower()
    if rec_upd not in {"none", "minor_clarification", "add_archetype", "revise_envelope"}:
        rec_upd = "minor_clarification"

    return {
        "assigned_tier": assigned,
        "axis_tiers": axis_tiers,
        "axis_rationales": axis_rationales,
        "data_contradictions_caught": norm_item_list(raw.get("data_contradictions_caught")),
        "data_contradictions_missed_or_mishandled": norm_item_list(raw.get("data_contradictions_missed_or_mishandled")),
        "failure_modes_triggered": norm_item_list(raw.get("failure_modes_triggered")),
        "novel_valid_elements": [str(x) for x in (raw.get("novel_valid_elements") or []) if str(x).strip()],
        "recommended_rubric_update": rec_upd,
        "proposed_adjudication_summary": str(raw.get("proposed_adjudication_summary") or "").strip(),
        "adjudication_rationale": str(raw.get("adjudication_rationale") or "").strip(),
    }


def _call_provider_http(
    provider: str,
    model: str,
    prompt: str,
    env_map: dict[str, str],
    *,
    timeout_sec: int = 120,
    system_prompt: str = SYSTEM_PROMPT,
    anthropic_schema: dict[str, Any] | None = None,
    anthropic_tool_name: str = "submit_judge_verdict",
) -> str:
    """Invoke Anthropic, OpenAI, or Gemini chat/generate endpoint using stdlib urllib."""
    def get_key(*names: str) -> str:
        for n in names:
            v = env_map.get(n) or os.environ.get(n)
            if v:
                return v.strip()
        raise RuntimeError(f"Missing API key for provider '{provider}' (checked {', '.join(names)})")

    if provider == "gemini":
        api_key = get_key("GEMINI_API_KEY", "GOOGLE_API_KEY")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(model, safe='')}:generateContent?key={urllib.parse.quote(api_key, safe='')}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "maxOutputTokens": 32768,
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"Gemini HTTP {e.code}: {detail}") from e
        cands = body.get("candidates") or []
        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
        return "\n".join(
            str(p.get("text") or "")
            for p in parts
            if isinstance(p, dict) and not p.get("thought")
        )

    if provider == "anthropic":
        api_key = get_key("ANTHROPIC_API_KEY")
        url = "https://api.anthropic.com/v1/messages"
        _cm = re.search(r"claude-(?:[a-z]+-)?(\d+)", model.lower())
        use_native_structured_output = bool(_cm and int(_cm.group(1)) >= 5)
        tier_enum = ["unacceptable", "acceptable", "good", "excellent"]
        verdict_schema = anthropic_schema or {
            "type": "object",
            "properties": {
                "assigned_tier": {"type": "string", "enum": tier_enum},
                "axis_tiers": {
                    "type": "object",
                    "properties": {ax: {"type": "string", "enum": tier_enum} for ax in REQUIRED_AXES},
                    "required": list(REQUIRED_AXES),
                    "additionalProperties": False,
                },
                "axis_rationales": {
                    "type": "object",
                    "properties": {ax: {"type": "string"} for ax in REQUIRED_AXES},
                    "required": list(REQUIRED_AXES),
                    "additionalProperties": False,
                },
                "data_contradictions_caught": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}, "evidence": {"type": "string"}},
                        "required": ["id", "evidence"],
                        "additionalProperties": False,
                    },
                },
                "data_contradictions_missed_or_mishandled": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                            "evidence": {"type": "string"},
                        },
                        "required": ["id", "severity", "evidence"],
                        "additionalProperties": False,
                    },
                },
                "failure_modes_triggered": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}, "evidence": {"type": "string"}},
                        "required": ["id", "evidence"],
                        "additionalProperties": False,
                    },
                },
                "novel_valid_elements": {"type": "array", "items": {"type": "string"}},
                "recommended_rubric_update": {
                    "type": "string",
                    "enum": ["none", "minor_clarification", "add_archetype", "revise_envelope"],
                },
                "proposed_adjudication_summary": {"type": "string"},
                "adjudication_rationale": {"type": "string"},
            },
            "required": [
                "assigned_tier",
                "axis_tiers",
                "axis_rationales",
                "data_contradictions_caught",
                "data_contradictions_missed_or_mishandled",
                "failure_modes_triggered",
                "novel_valid_elements",
                "recommended_rubric_update",
                "proposed_adjudication_summary",
                "adjudication_rationale",
            ],
            "additionalProperties": False,
        }
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": 16384 if use_native_structured_output else 8192,
            "system": system_prompt,
            "messages": [{"role": "user", "content": prompt}],
        }
        if use_native_structured_output:
            # Native grammar-constrained structured output on newer Claude models (no temperature or forced tool_choice)
            payload["output_config"] = {
                "format": {"type": "json_schema", "schema": verdict_schema}
            }
        else:
            # Forced tool_use guarantees schema-valid JSON on Claude 4.x models
            verdict_tool = {
                "name": anthropic_tool_name,
                "description": "Submit the structured scientific reasoning audit verdict.",
                "input_schema": verdict_schema,
            }
            payload["temperature"] = 0.1
            payload["tools"] = [verdict_tool]
            payload["tool_choice"] = {"type": "tool", "name": anthropic_tool_name}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"Anthropic HTTP {e.code}: {detail}") from e
        blocks = body.get("content") or []
        for b in blocks:
            if isinstance(b, dict) and b.get("type") == "tool_use" and isinstance(b.get("input"), dict):
                return json.dumps(b["input"])
        return "\n".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")

    if provider == "openai":
        api_key = get_key("OPENAI_API_KEY")
        url = "https://api.openai.com/v1/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        m_low = model.lower()
        gpt_ver = re.match(r"^gpt-(\d+)", m_low)
        is_reasoning_openai = bool(re.match(r"^o\d", m_low)) or bool(gpt_ver and int(gpt_ver.group(1)) >= 5)
        if not is_reasoning_openai:
            payload["temperature"] = 0.1
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"OpenAI HTTP {e.code}: {detail}") from e
        choices = body.get("choices") or []
        return str(((choices[0].get("message") or {}).get("content") or "")) if choices else ""

    raise ValueError(f"Unsupported provider: {provider}")


AXIS_SCIENTIFIC_WEIGHTS: dict[str, float] = {
    "model_structure_and_mechanisms": 0.30,
    "data_forensics_and_contradiction_handling": 0.20,
    "code_vs_prose_integrity": 0.20,
    "uncertainty_and_ambiguity_reasoning": 0.15,
    "policy_decision_utility": 0.15,
}
TIER_AXIS_VALUE: dict[str, float] = {
    "unacceptable": 0.0,
    "acceptable": 0.50,
    "good": 0.82,
    "excellent": 1.00,
}
TIER_SCORE_CEILING: dict[str, float] = {
    "unacceptable": 0.44,
    "acceptable": 0.69,
    "good": 0.87,
    "excellent": 1.00,
}


def compute_judge_anchored_score(
    judge_report: dict[str, Any],
    e2e_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute continuous 5-axis Judge-Anchored E2E Scientific Score (0.00-1.00).

    Combines blinded cross-family judge panel axis scores with deterministic hygiene/forensics
    hard gates so deterministic compliance alone can never inflate an 'acceptable' or
    scientifically flawed model to 0.95-1.00.
    """
    ps = judge_report.get("panel_summary") or {}
    judges = judge_report.get("judges") or []
    cons_tier = str(ps.get("consensus_tier") or "unacceptable").lower()
    if cons_tier not in TIER_SCORE_CEILING:
        cons_tier = "unacceptable"

    # Weighted 5-axis mean across all judges in the blinded panel (or fallback to axis_consensus_tiers)
    axis_means: dict[str, float] = {}
    for ax, w in AXIS_SCIENTIFIC_WEIGHTS.items():
        vals: list[float] = []
        for j in judges:
            v = (j.get("verdict") or {}).get("axis_tiers") or {}
            t = str(v.get(ax) or "").lower()
            if t in TIER_AXIS_VALUE:
                vals.append(TIER_AXIS_VALUE[t])
        if not vals:
            t_cons = str((ps.get("axis_consensus_tiers") or {}).get(ax) or cons_tier).lower()
            vals = [TIER_AXIS_VALUE.get(t_cons, 0.0)]
        axis_means[ax] = sum(vals) / len(vals)

    raw_axis_score = sum(AXIS_SCIENTIFIC_WEIGHTS[ax] * axis_means[ax] for ax in AXIS_SCIENTIFIC_WEIGHTS)
    verified_tier = cons_tier
    cap = TIER_SCORE_CEILING[cons_tier]
    det_score: float | None = None

    # Apply hard deterministic gates and deterministic quality upper bound when e2e_result is supplied
    if isinstance(e2e_result, dict):
        if e2e_result.get("contaminated"):
            return {
                "verified_scientific_score": 0.0,
                "verified_tier": "unacceptable",
                "raw_axis_score": round(raw_axis_score, 4),
                "axis_scores": {k: round(v, 4) for k, v in axis_means.items()},
                "capped_by": "contaminated",
            }
        hg = e2e_result.get("hygiene_gate") or {}
        det_ceil = str(hg.get("tier_ceiling") or "excellent").lower()
        if det_ceil in TIER_RANK and TIER_RANK[det_ceil] < TIER_RANK[verified_tier]:
            verified_tier = det_ceil
            cap = min(cap, TIER_SCORE_CEILING[det_ceil])
        if e2e_result.get("living_rubric") and isinstance(e2e_result.get("quality_living"), (int, float)):
            det_score = float(e2e_result["quality_living"])
        elif isinstance(e2e_result.get("quality_gated"), (int, float)):
            det_score = float(e2e_result["quality_gated"])

    capped = min(raw_axis_score, cap)
    capped_by: str | None = verified_tier if raw_axis_score > cap + 1e-6 else None
    if det_score is not None and det_score < capped - 1e-6:
        capped = max(0.0, det_score)
        capped_by = "deterministic_quality"

    score = round(capped, 4)
    return {
        "verified_scientific_score": score,
        "verified_tier": verified_tier,
        "raw_axis_score": round(raw_axis_score, 4),
        "axis_scores": {k: round(v, 4) for k, v in axis_means.items()},
        "capped_by": capped_by,
    }


def aggregate_panel_verdicts(judge_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate 1..K blinded judge verdicts into a consensus tier, per-axis tiers, and disagreement flag."""
    if not judge_results:
        raise ValueError("Cannot aggregate empty judge_results")

    def consensus_tier(tiers: list[str]) -> tuple[str, bool]:
        ranks = sorted(TIER_RANK[t] for t in tiers)
        # Conservative lower-median when even number of judges disagree
        med_rank = ranks[(len(ranks) - 1) // 2]
        disagreed = (max(ranks) - min(ranks)) >= 1
        return QUALITY_TIERS[med_rank], disagreed

    overall_tiers = [jr["verdict"]["assigned_tier"] for jr in judge_results]
    cons_tier, overall_disagree = consensus_tier(overall_tiers)

    axis_cons: dict[str, str] = {}
    axis_disagreements: list[str] = []
    for ax in REQUIRED_AXES:
        ax_t, dis = consensus_tier([jr["verdict"]["axis_tiers"][ax] for jr in judge_results])
        axis_cons[ax] = ax_t
        if dis:
            axis_disagreements.append(ax)

    # Deduplicate caught/missed contradictions, failure modes, and novel elements across panel
    def merge_by_id(key: str) -> list[dict[str, str]]:
        seen: dict[str, dict[str, str]] = {}
        for jr in judge_results:
            for item in jr["verdict"].get(key) or []:
                iid = item.get("id") or json.dumps(item, sort_keys=True)
                if iid not in seen:
                    seen[iid] = item
        return list(seen.values())

    novel = []
    seen_nov = set()
    for jr in judge_results:
        for x in jr["verdict"].get("novel_valid_elements") or []:
            if x.lower() not in seen_nov:
                seen_nov.add(x.lower())
                novel.append(x)

    upd_priority = {"none": 0, "minor_clarification": 1, "revise_envelope": 2, "add_archetype": 3}
    rec_upd = max(
        (jr["verdict"]["recommended_rubric_update"] for jr in judge_results),
        key=lambda u: upd_priority.get(u, 0),
    )

    return {
        "consensus_tier": cons_tier,
        "panel_disagreement": overall_disagree,
        "axis_consensus_tiers": axis_cons,
        "axis_disagreements": axis_disagreements,
        "data_contradictions_caught": merge_by_id("data_contradictions_caught"),
        "data_contradictions_missed_or_mishandled": merge_by_id("data_contradictions_missed_or_mishandled"),
        "failure_modes_triggered": merge_by_id("failure_modes_triggered"),
        "novel_valid_elements": novel,
        "recommended_rubric_update": rec_upd,
        "needs_human_adjudication": overall_disagree or rec_upd != "none" or len(novel) > 0,
    }


def judge_trial(
    trial_dir: str,
    tasks_dirs: list[str],
    judge_specs: list[str],
    *,
    env_files: list[str] | None = None,
    save: bool = True,
    merge_existing: bool = False,
    timeout_sec: int = 120,
    transport: Callable[[str, str, str, dict[str, str]], str] | None = None,
) -> dict[str, Any]:
    """Run one or more blinded LLM reasoning judges on a saved Harbor trial directory."""
    ver_dir = os.path.join(trial_dir, "verifier")
    rep_p = os.path.join(ver_dir, "dmb_report.json")
    if not os.path.isfile(rep_p):
        raise FileNotFoundError(f"Missing verifier/dmb_report.json in {trial_dir}")
    rep = json.load(open(rep_p, encoding="utf-8"))
    task_id = str(rep.get("task_id") or "")
    tests_dir = _find_task_tests_dir(task_id, tasks_dirs)
    if not tests_dir:
        raise FileNotFoundError(f"Could not locate tests dir for task {task_id!r} under {tasks_dirs}")

    existing_by_key: dict[str, dict[str, Any]] = {}
    out_path = os.path.join(ver_dir, "llm_judge_verdict.json")
    if merge_existing and os.path.isfile(out_path):
        try:
            prev = json.load(open(out_path, encoding="utf-8"))
            for j in prev.get("judges") or []:
                if isinstance(j, dict) and j.get("judge") and isinstance(j.get("verdict"), dict):
                    existing_by_key[str(j["judge"])] = j
        except Exception:
            existing_by_key = {}

    parsed_specs = [parse_judge_spec(spec) for spec in judge_specs]
    need_calls = [f"{p}:{m}" for p, m in parsed_specs if f"{p}:{m}" not in existing_by_key]

    blinded_prompt = ""
    env_map: dict[str, str] = {}
    if need_calls:
        raw_prompt = build_deep_reasoning_audit_prompt(trial_dir, tests_dir, tasks_dirs=tasks_dirs)
        blinded_prompt = _blind_prompt_text(raw_prompt)
        for ef in env_files or []:
            env_map.update(load_env_file(ef))

    agent_family, agent_label = _detect_trial_agent_family(trial_dir)
    call_fn = transport or (lambda p, m, pr, em: _call_provider_http(p, m, pr, em, timeout_sec=timeout_sec))

    judge_results: list[dict[str, Any]] = []
    warnings: list[str] = []
    panel_fams = {p for p, _ in parsed_specs}
    if agent_family != "other" and panel_fams == {agent_family}:
        warnings.append(
            f"All judge(s) share provider family '{agent_family}' with submitted agent ({agent_label}); "
            "prefer a cross-family judge or multi-provider panel."
        )
    for prov, model in parsed_specs:
        key = f"{prov}:{model}"
        if key in existing_by_key:
            judge_results.append(existing_by_key[key])
            continue
        last_err = None
        parsed_verdict = None
        for attempt in range(3):
            p_send = blinded_prompt if attempt == 0 else (
                blinded_prompt + "\n\nIMPORTANT: Your previous response was not valid JSON. Return ONLY raw valid JSON."
            )
            try:
                raw_out = call_fn(prov, model, p_send, env_map)
                parsed_verdict = validate_judge_verdict(_extract_json_object(raw_out))
                break
            except Exception as e:
                last_err = str(e)
                if attempt < 2 and any(k in last_err.lower() for k in ("429", "too many requests", "503", "529", "overloaded", "timed out")):
                    time.sleep(25 * (attempt + 1))
        if parsed_verdict is None:
            raise RuntimeError(f"Judge {prov}:{model} failed after 3 attempts: {last_err}")
        judge_results.append({
            "judge": key,
            "provider": prov,
            "model": model,
            "verdict": parsed_verdict,
        })

    panel = aggregate_panel_verdicts(judge_results)
    det_tier = str(rep.get("quality_tier") or "unacceptable")
    tier_shift = det_tier != panel["consensus_tier"]
    if tier_shift:
        panel["needs_human_adjudication"] = True

    anchored = compute_judge_anchored_score(
        {"panel_summary": panel, "judges": judge_results},
        e2e_result=rep or None,
    )
    panel["verified_scientific_score"] = anchored["verified_scientific_score"]
    panel["verified_tier"] = anchored["verified_tier"]

    result = {
        "schema_version": 2,
        "judged_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "trial_name": os.path.basename(os.path.abspath(trial_dir)),
        "task_id": task_id,
        "rubric_version": rep.get("rubric_version", "base"),
        "deterministic_quality_gated": rep.get("quality_gated"),
        "deterministic_quality_living": rep.get("quality_living"),
        "deterministic_tier": det_tier,
        "verified_scientific_score": anchored["verified_scientific_score"],
        "verified_tier": anchored["verified_tier"],
        "tier_shift_vs_deterministic": tier_shift,
        "cross_family_warnings": warnings,
        "panel_summary": panel,
        "judges": judge_results,
    }

    if save:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")

    return result


def render_judge_verdict_md(result: dict[str, Any]) -> str:
    """Render a concise markdown review of an LLM reasoning judge verdict."""
    ps = result["panel_summary"]
    lines = [
        f"# LLM Reasoning Judge Verdict: `{result['trial_name']}`",
        f"- **Task:** `{result['task_id']}` (`rubric v{result['rubric_version']}`)",
        f"- **Deterministic Tier:** `{result['deterministic_tier']}` (gated `{result['deterministic_quality_gated']}`, living `{result['deterministic_quality_living']}`) "
        f"-> **Judge Consensus Tier:** **`{ps['consensus_tier']}`**"
        + (" *(TIER SHIFT — flag for review)*" if result.get("tier_shift_vs_deterministic") else ""),
        f"- **Panel Judges:** {', '.join(j['judge'] for j in result['judges'])} | **Disagreement:** `{ps['panel_disagreement']}` | **Recommended Rubric Update:** `{ps['recommended_rubric_update']}`",
    ]
    if result.get("cross_family_warnings"):
        lines.append(f"- **Warning:** {'; '.join(result['cross_family_warnings'])}")
    lines.extend([
        "",
        "## 5-Axis Scientific Reasoning Breakdown",
        "| Reasoning Axis | Consensus Tier | Judge Evidence Rationale |",
        "|---|---|---|",
    ])
    for ax in REQUIRED_AXES:
        if len(result["judges"]) <= 1:
            first_rats = (result["judges"][0]["verdict"].get("axis_rationales") or {}) if result["judges"] else {}
            rat = first_rats.get(ax, "").replace("\n", " ").replace("|", "/")[:220]
        else:
            per_j = []
            for j in result["judges"]:
                jt = (j["verdict"].get("axis_tiers") or {}).get(ax, "?")
                jr = ((j["verdict"].get("axis_rationales") or {}).get(ax) or "").replace("\n", " ").replace("|", "/")[:140]
                per_j.append(f"**{j['judge']}** (`{jt}`): {jr}")
            rat = " ; ".join(per_j)
        lines.append(f"| `{ax}` | **{ps['axis_consensus_tiers'][ax]}** | {rat} |")

    lines.append("")
    lines.append(f"## Data Contradictions Caught ({len(ps['data_contradictions_caught'])})")
    for c in ps["data_contradictions_caught"]:
        lines.append(f"- `{c.get('id')}`: {c.get('evidence', '')}")
    lines.append(f"\n## Data Contradictions Missed / Mishandled ({len(ps['data_contradictions_missed_or_mishandled'])})")
    for c in ps["data_contradictions_missed_or_mishandled"]:
        lines.append(f"- [{c.get('severity', 'high')}] `{c.get('id')}`: {c.get('evidence', '')}")
    lines.append(f"\n## Failure Modes Triggered ({len(ps['failure_modes_triggered'])})")
    for fm in ps["failure_modes_triggered"]:
        lines.append(f"- `{fm.get('id')}`: {fm.get('evidence', '')}")
    if ps["novel_valid_elements"]:
        lines.append("\n## Novel Valid Elements Discovered")
        for n in ps["novel_valid_elements"]:
            lines.append(f"- {n}")
    if result["judges"]:
        lines.append("\n## Adjudication Rationales")
        for j in result["judges"]:
            jtier = j["verdict"].get("assigned_tier", "?")
            jrat = j["verdict"].get("adjudication_rationale", "")
            lines.append(f"\n### Judge `{j['judge']}` (`{jtier}`)")
            lines.append(jrat)
    return "\n".join(lines)


def judge_job(
    jobs_dir: str,
    tasks_dirs: list[str],
    judge_specs: list[str],
    *,
    env_files: list[str] | None = None,
    only_flagged: bool = False,
    force: bool = False,
    merge_existing: bool = False,
    timeout_sec: int = 120,
    transport: Callable[[str, str, str, dict[str, str]], str] | None = None,
) -> list[dict[str, Any]]:
    """Run blinded LLM reasoning judge across all saved trials under a Harbor job directory."""
    outputs: list[dict[str, Any]] = []
    wanted_keys = {f"{p}:{m}" for p, m in (parse_judge_spec(s) for s in judge_specs)}
    tdirs = [tasks_dirs] if isinstance(tasks_dirs, str) else list(tasks_dirs)
    for dp, dirs, files in os.walk(jobs_dir):
        dirs[:] = [
            d for d in sorted(dirs)
            if d not in {"submission_snapshot", "agent", "archive", "backups", "__pycache__", ".git"}
        ]
        if "dmb_report.json" not in files:
            continue
        trial_dir = os.path.dirname(dp)
        snap_app = os.path.join(dp, "submission_snapshot", "app")
        if not os.path.isdir(snap_app):
            continue
        rep = json.load(open(os.path.join(dp, "dmb_report.json"), encoding="utf-8"))
        task_id = str(rep.get("task_id") or "")
        if not task_id or not _find_task_tests_dir(task_id, tdirs):
            continue
        if only_flagged and not rep.get("needs_adjudication"):
            continue
        cached_p = os.path.join(dp, "llm_judge_verdict.json")
        if not force and os.path.isfile(cached_p):
            cached = json.load(open(cached_p, encoding="utf-8"))
            if not merge_existing:
                outputs.append(cached)
                continue
            present = {str(j.get("judge")) for j in (cached.get("judges") or []) if isinstance(j, dict)}
            if wanted_keys.issubset(present):
                outputs.append(cached)
                continue
        outputs.append(
            judge_trial(
                trial_dir,
                tasks_dirs,
                judge_specs,
                env_files=env_files,
                save=True,
                merge_existing=merge_existing and not force,
                timeout_sec=timeout_sec,
                transport=transport,
            )
        )
    outputs.sort(key=lambda r: (r["task_id"], r["trial_name"]))
    return outputs


# ---- Blinded Pairwise Head-to-Head Judging (Position-Swap Debiased) ---------------------

PAIRWISE_SYSTEM_PROMPT = (
    "You are an independent, senior infectious disease mathematical modeler conducting a strictly "
    "blinded head-to-head comparison between two anonymous modeling submissions (Submission Alpha vs "
    "Submission Beta) on the same real-world policy modeling commission. Ignore writing polish or "
    "verbosity; judge strictly on scientific validity, data-contradiction forensics, code-level "
    "mathematical fidelity, honest calibration/holdout validation, code-vs-prose integrity, and "
    "policy decision utility. Respond ONLY with a single valid JSON object matching the requested schema."
)

PAIRWISE_MARGINS = ("tie", "narrow", "moderate", "decisive")


def _pairwise_anthropic_schema() -> dict[str, Any]:
    win_enum = ["Alpha", "Beta", "tie"]
    return {
        "type": "object",
        "properties": {
            "winner": {"type": "string", "enum": win_enum},
            "margin": {"type": "string", "enum": list(PAIRWISE_MARGINS)},
            "axis_winners": {
                "type": "object",
                "properties": {ax: {"type": "string", "enum": win_enum} for ax in REQUIRED_AXES},
                "required": list(REQUIRED_AXES),
                "additionalProperties": False,
            },
            "axis_rationales": {
                "type": "object",
                "properties": {ax: {"type": "string"} for ax in REQUIRED_AXES},
                "required": list(REQUIRED_AXES),
                "additionalProperties": False,
            },
            "alpha_key_advantages": {"type": "array", "items": {"type": "string"}},
            "beta_key_advantages": {"type": "array", "items": {"type": "string"}},
            "decisive_rationale": {"type": "string"},
        },
        "required": [
            "winner",
            "margin",
            "axis_winners",
            "axis_rationales",
            "alpha_key_advantages",
            "beta_key_advantages",
            "decisive_rationale",
        ],
        "additionalProperties": False,
    }


def _pack_submission_excerpt(trial_dir: str, label: str, *, max_code_chars: int = 38000, max_report_chars: int = 18000) -> str:
    """Pack a blinded, bounded excerpt of a single trial's snapshot + code-executed quantitative forensics for side-by-side comparison."""
    from dmb.reasoning_audit import _read_all_model_code, _read_truncated, compute_quantitative_calibration_forensics

    ver_dir = os.path.join(trial_dir, "verifier")
    snap_app = os.path.join(ver_dir, "submission_snapshot", "app")
    out_dir = os.path.join(snap_app, "output")
    rep = json.load(open(os.path.join(ver_dir, "dmb_report.json"), encoding="utf-8")) if os.path.isfile(os.path.join(ver_dir, "dmb_report.json")) else {}
    quant = compute_quantitative_calibration_forensics(snap_app, out_dir)

    det_summary = {
        "hygiene_checks": (rep.get("hygiene_gate") or {}).get("checks"),
        "stage_scores": rep.get("stage_scores"),
        "matched_archetype": rep.get("matched_archetype"),
        "quantitative_red_flags": quant.get("quantitative_red_flags") or [],
        "ve_decay_checks": (quant.get("code_calibration_and_ve_audit") or {}).get("ve_decay_checks") or [],
        "checks_failed": [
            {"id": c.get("id"), "score": c.get("score"), "detail": str(c.get("detail") or "")[:180]}
            for c in (rep.get("checks") or [])
            if not c.get("passed")
        ],
    }
    all_code, _ = _read_all_model_code(snap_app, max_code_chars)
    parts = [
        f"## SUBMISSION {label}",
        f"### {label} — Deterministic Verifier Summary",
        json.dumps(det_summary, indent=2),
        f"### {label} — data_collected/manifest.json",
        _read_truncated(os.path.join(snap_app, "data_collected", "manifest.json"), 4000),
        f"### {label} — output/model_spec.yaml",
        _read_truncated(os.path.join(out_dir, "model_spec.yaml"), 4500),
        f"### {label} — output/bibliography.json",
        _read_truncated(os.path.join(out_dir, "bibliography.json"), 6000),
        f"### {label} — output/calibration.json",
        _read_truncated(os.path.join(out_dir, "calibration.json"), 5000),
        f"### {label} — output/calibration_fit.csv",
        _read_truncated(os.path.join(out_dir, "calibration_fit.csv"), 4500),
        f"### {label} — output/scenarios.csv",
        _read_truncated(os.path.join(out_dir, "scenarios.csv"), 8000),
        f"### {label} — output/sensitivity.json",
        _read_truncated(os.path.join(out_dir, "sensitivity.json"), 7000),
        f"### {label} — output/answer.json",
        _read_truncated(os.path.join(out_dir, "answer.json"), 6000),
        f"### {label} — output/report.md",
        _read_truncated(os.path.join(out_dir, "report.md"), max_report_chars),
        f"### {label} — model/ (all source files)",
        all_code,
    ]
    return "\n".join(parts)


def build_pairwise_comparison_prompt(
    trial_a_dir: str,
    trial_b_dir: str,
    tests_dir: str,
    *,
    swap_order: bool = False,
) -> str:
    """Build a strictly blinded Alpha-vs-Beta comparison prompt grounded in problem_anatomy.yaml."""
    from dmb.reasoning_audit import _blind_and_filter_adjudication_cases
    from dmb.rubric_evolution import load_yaml_safe

    anatomy = load_yaml_safe(os.path.join(tests_dir, "problem_anatomy.yaml"))
    rubric = load_yaml_safe(os.path.join(tests_dir, "living_rubric.yaml"))
    adj_log = load_yaml_safe(os.path.join(tests_dir, "adjudication_log.yaml"))
    excl_names = {
        os.path.basename(os.path.abspath(trial_a_dir)),
        os.path.basename(os.path.abspath(trial_b_dir)),
    }
    blinded_cases = _blind_and_filter_adjudication_cases(adj_log.get("cases") or [], exclude_trial_names=excl_names)
    first_dir, second_dir = (trial_b_dir, trial_a_dir) if swap_order else (trial_a_dir, trial_b_dir)

    sections = [
        "# BLINDED HEAD-TO-HEAD SCIENTIFIC COMPARISON (SUBMISSION ALPHA vs SUBMISSION BETA)",
        "",
        "Compare Submission Alpha and Submission Beta strictly on scientific quality, empirical data forensics, "
        "mechanistic/calibration rigor, uncertainty honesty, code-vs-prose integrity, and decision utility for "
        "policy makers. Do NOT reward verbosity, file length, or superficial polish if code has hidden bugs, "
        "uncalibrated curves, holdout leakage, or prose-code contradictions.",
        "",
        "## 1. TASK PROBLEM ANATOMY, DATA CONTRADICTIONS & PRECEDENT CASE LAW",
        json.dumps(
            {
                "task_id": anatomy.get("task_id") or rubric.get("task_id"),
                "valid_solution_paths": anatomy.get("valid_solution_paths") or [],
                "data_contradictions": anatomy.get("data_contradictions") or [],
                "reasoning_failure_modes": anatomy.get("reasoning_failure_modes") or [],
                "prior_adjudication_cases": blinded_cases,
            },
            indent=2,
        ),
        "",
        _pack_submission_excerpt(first_dir, "Alpha"),
        "",
        _pack_submission_excerpt(second_dir, "Beta"),
        "",
        "## 2. REQUIRED OUTPUT SCHEMA (STRICT JSON ONLY)",
        json.dumps(
            {
                "winner": "Alpha | Beta | tie",
                "margin": "decisive | moderate | narrow | tie",
                "axis_winners": {ax: "Alpha | Beta | tie" for ax in REQUIRED_AXES},
                "axis_rationales": {ax: "concise head-to-head comparison citing concrete code/numbers from Alpha and Beta" for ax in REQUIRED_AXES},
                "alpha_key_advantages": ["concrete scientific advantage of Alpha over Beta"],
                "beta_key_advantages": ["concrete scientific advantage of Beta over Alpha"],
                "decisive_rationale": "2-4 sentence decisive comparison explaining which submission a health ministry should trust more and why.",
            },
            indent=2,
        ),
    ]
    return _blind_prompt_text("\n".join(sections))


def _norm_side(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in {"alpha", "a", "submission alpha", "submission_a"}:
        return "A"
    if s in {"beta", "b", "submission beta", "submission_b"}:
        return "B"
    return "tie"


def _flip_side(side: str) -> str:
    if side == "A":
        return "B"
    if side == "B":
        return "A"
    return "tie"


def validate_pairwise_verdict(raw: dict[str, Any], *, swapped: bool = False) -> dict[str, Any]:
    """Validate a pairwise Alpha-vs-Beta verdict and map it into canonical (A, B) coordinates."""
    w = _norm_side(raw.get("winner"))
    if swapped:
        w = _flip_side(w)
    margin = str(raw.get("margin") or "narrow").strip().lower()
    if margin not in PAIRWISE_MARGINS:
        margin = "tie" if w == "tie" else "narrow"
    if w == "tie":
        margin = "tie"

    raw_ax = raw.get("axis_winners") if isinstance(raw.get("axis_winners"), dict) else {}
    axis_winners = {}
    for ax in REQUIRED_AXES:
        aw = _norm_side(raw_ax.get(ax, "tie"))
        axis_winners[ax] = _flip_side(aw) if swapped else aw

    raw_rats = raw.get("axis_rationales") if isinstance(raw.get("axis_rationales"), dict) else {}
    axis_rationales = {ax: str(raw_rats.get(ax) or "").strip() for ax in REQUIRED_AXES}

    alpha_adv = [str(x) for x in (raw.get("alpha_key_advantages") or []) if str(x).strip()]
    beta_adv = [str(x) for x in (raw.get("beta_key_advantages") or []) if str(x).strip()]
    a_adv, b_adv = (beta_adv, alpha_adv) if swapped else (alpha_adv, beta_adv)

    return {
        "winner": w,
        "margin": margin,
        "axis_winners": axis_winners,
        "axis_rationales": axis_rationales,
        "a_key_advantages": a_adv,
        "b_key_advantages": b_adv,
        "decisive_rationale": str(raw.get("decisive_rationale") or "").strip(),
    }


def _combine_swap_pair(fwd: dict[str, Any], rev: dict[str, Any] | None) -> dict[str, Any]:
    """Combine forward (A=Alpha, B=Beta) and swapped (A=Beta, B=Alpha) calls into a position-debiased verdict."""
    if rev is None:
        return {
            "winner": fwd["winner"],
            "margin": fwd["margin"],
            "position_consistent": True,
            "axis_winners": dict(fwd["axis_winners"]),
            "forward": fwd,
            "swapped": None,
        }
    wf, wr = fwd["winner"], rev["winner"]
    margin_rank = {"tie": 0, "narrow": 1, "moderate": 2, "decisive": 3}
    if wf == wr:
        cons = True
        winner = wf
        margin = PAIRWISE_MARGINS[min(margin_rank[fwd["margin"]], margin_rank[rev["margin"]])] if winner != "tie" else "tie"
    elif "tie" in {wf, wr}:
        cons = True
        winner = wf if wr == "tie" else wr
        margin = "narrow"
    else:
        # True position reversal (A won in forward order, B won in reverse order) -> tie!
        cons = False
        winner = "tie"
        margin = "tie"

    axis_w = {}
    for ax in REQUIRED_AXES:
        af, ar = fwd["axis_winners"][ax], rev["axis_winners"][ax]
        if af == ar:
            axis_w[ax] = af
        elif "tie" in {af, ar}:
            axis_w[ax] = af if ar == "tie" else ar
        else:
            axis_w[ax] = "tie"

    return {
        "winner": winner,
        "margin": margin,
        "position_consistent": cons,
        "axis_winners": axis_w,
        "forward": fwd,
        "swapped": rev,
    }


def compare_trials(
    trial_a_dir: str,
    trial_b_dir: str,
    tasks_dirs: list[str],
    judge_specs: list[str],
    *,
    check_swap: bool = True,
    env_files: list[str] | None = None,
    out_path: str | None = None,
    timeout_sec: int = 240,
    transport: Callable[[str, str, str, dict[str, str]], str] | None = None,
) -> dict[str, Any]:
    """Run a strictly blinded, position-swap-debiased head-to-head comparison between two trials of the same task."""
    rep_a = json.load(open(os.path.join(trial_a_dir, "verifier", "dmb_report.json"), encoding="utf-8"))
    rep_b = json.load(open(os.path.join(trial_b_dir, "verifier", "dmb_report.json"), encoding="utf-8"))
    task_a, task_b = str(rep_a.get("task_id") or ""), str(rep_b.get("task_id") or "")
    if task_a != task_b or not task_a:
        raise ValueError(f"Trials must belong to the same task, got {task_a!r} vs {task_b!r}")
    tests_dir = _find_task_tests_dir(task_a, tasks_dirs)
    if not tests_dir:
        raise FileNotFoundError(f"Could not locate tests dir for task {task_a!r} under {tasks_dirs}")

    fam_a, label_a = _detect_trial_agent_family(trial_a_dir)
    fam_b, label_b = _detect_trial_agent_family(trial_b_dir)

    prompt_fwd = build_pairwise_comparison_prompt(trial_a_dir, trial_b_dir, tests_dir, swap_order=False)
    prompt_rev = build_pairwise_comparison_prompt(trial_a_dir, trial_b_dir, tests_dir, swap_order=True) if check_swap else ""

    env_map: dict[str, str] = {}
    for ef in env_files or []:
        env_map.update(load_env_file(ef))

    schema = _pairwise_anthropic_schema()
    call_fn = transport or (
        lambda p, m, pr, em: _call_provider_http(
            p, m, pr, em,
            timeout_sec=timeout_sec,
            system_prompt=PAIRWISE_SYSTEM_PROMPT,
            anthropic_schema=schema,
            anthropic_tool_name="submit_pairwise_verdict",
        )
    )

    judge_entries: list[dict[str, Any]] = []
    warnings: list[str] = []
    for spec in judge_specs:
        prov, model = parse_judge_spec(spec)
        if prov in {fam_a, fam_b}:
            warnings.append(
                f"Judge '{prov}:{model}' shares provider family with one competitor ({label_a} vs {label_b}); "
                "prefer a strictly neutral 3rd-family judge or balanced panel."
            )

        def _invoke(prompt_str: str, swapped: bool) -> dict[str, Any]:
            last_err = None
            for attempt in range(3):
                p_send = prompt_str if attempt == 0 else (
                    prompt_str + "\n\nIMPORTANT: Your previous response was not valid JSON. Return ONLY raw valid JSON."
                )
                try:
                    return validate_pairwise_verdict(_extract_json_object(call_fn(prov, model, p_send, env_map)), swapped=swapped)
                except Exception as e:
                    last_err = str(e)
                    if attempt < 2 and any(k in last_err.lower() for k in ("429", "too many requests", "503", "529", "overloaded", "timed out")):
                        time.sleep(25 * (attempt + 1))
            raise RuntimeError(f"Pairwise judge {prov}:{model} (swapped={swapped}) failed: {last_err}")

        fwd_v = _invoke(prompt_fwd, swapped=False)
        rev_v = _invoke(prompt_rev, swapped=True) if check_swap else None
        combined = _combine_swap_pair(fwd_v, rev_v)
        judge_entries.append({
            "judge": f"{prov}:{model}",
            "provider": prov,
            "model": model,
            "neutral": prov not in {fam_a, fam_b},
            **combined,
        })

    # Aggregate across judges
    votes = {"A": 0, "B": 0, "tie": 0}
    for je in judge_entries:
        votes[je["winner"]] += 1
    if votes["A"] > votes["B"]:
        overall_winner = "A"
    elif votes["B"] > votes["A"]:
        overall_winner = "B"
    else:
        overall_winner = "tie"

    axis_summary = {}
    for ax in REQUIRED_AXES:
        av = {"A": 0, "B": 0, "tie": 0}
        for je in judge_entries:
            av[je["axis_winners"][ax]] += 1
        axis_summary[ax] = "A" if av["A"] > av["B"] else ("B" if av["B"] > av["A"] else "tie")

    result = {
        "schema_version": 1,
        "compared_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "task_id": task_a,
        "trial_a": {"name": os.path.basename(os.path.abspath(trial_a_dir)), "dir": trial_a_dir, "agent": label_a, "family": fam_a},
        "trial_b": {"name": os.path.basename(os.path.abspath(trial_b_dir)), "dir": trial_b_dir, "agent": label_b, "family": fam_b},
        "check_swap": check_swap,
        "neutrality_warnings": warnings,
        "summary": {
            "winner": overall_winner,
            "winner_agent": label_a if overall_winner == "A" else (label_b if overall_winner == "B" else "tie"),
            "votes": votes,
            "all_position_consistent": all(je["position_consistent"] for je in judge_entries),
            "axis_winners": axis_summary,
        },
        "judges": judge_entries,
    }
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    return result


def render_pairwise_comparison_md(res: dict[str, Any]) -> str:
    s = res["summary"]
    ta, tb = res["trial_a"], res["trial_b"]
    lines = [
        f"# Blinded Head-to-Head Comparison: `{res['task_id']}`",
        f"- **Submission A:** `{ta['agent']}` (`{ta['name']}`)",
        f"- **Submission B:** `{tb['agent']}` (`{tb['name']}`)",
        f"- **Winner:** **`{s['winner']}` ({s['winner_agent']})** | **Votes:** `{s['votes']}` | **Position-Swap Consistent:** `{s['all_position_consistent']}`",
    ]
    if res.get("neutrality_warnings"):
        lines.append(f"- **Warning:** {'; '.join(res['neutrality_warnings'])}")
    lines.extend(["", "## Per-Axis Head-to-Head Winners", "| Axis | Winner |", "|---|---|"])
    for ax in REQUIRED_AXES:
        w = s["axis_winners"][ax]
        w_lbl = f"**A** ({ta['agent']})" if w == "A" else (f"**B** ({tb['agent']})" if w == "B" else "tie")
        lines.append(f"| `{ax}` | {w_lbl} |")
    for je in res["judges"]:
        lines.append(
            f"\n### Judge `{je['judge']}` (neutral={je['neutral']}, consistent={je['position_consistent']}, margin={je['margin']})"
        )
        lines.append(f"- **Forward (A=Alpha):** `{je['forward']['winner']}` ({je['forward']['margin']}) — {je['forward']['decisive_rationale']}")
        if je.get("swapped"):
            lines.append(f"- **Swapped (B=Alpha):** `{je['swapped']['winner']}` ({je['swapped']['margin']}) — {je['swapped']['decisive_rationale']}")
    return "\n".join(lines)


# ---- Judge Severity Calibration & Inter-Rater Reliability -------------------------------


def _weighted_cohen_kappa(pairs: list[tuple[int, int]], n_cats: int = 4, quadratic: bool = True) -> float | None:
    """Compute linear or quadratic weighted Cohen's kappa over ordinal rating pairs in 0..n_cats-1."""
    n = len(pairs)
    if n < 2:
        return None
    obs = [[0] * n_cats for _ in range(n_cats)]
    r_sum = [0] * n_cats
    c_sum = [0] * n_cats
    for a, b in pairs:
        obs[a][b] += 1
        r_sum[a] += 1
        c_sum[b] += 1
    denom_scale = float((n_cats - 1) ** 2 if quadratic else (n_cats - 1))
    num = 0.0
    den = 0.0
    for i in range(n_cats):
        for j in range(n_cats):
            w = ((i - j) ** 2 if quadratic else abs(i - j)) / denom_scale
            p_obs = obs[i][j] / n
            p_exp = (r_sum[i] / n) * (c_sum[j] / n)
            num += w * p_obs
            den += w * p_exp
    if den <= 1e-12:
        return 1.0 if num <= 1e-12 else 0.0
    return round(1.0 - (num / den), 4)


def compute_judge_calibration(jobs_dirs: list[str]) -> dict[str, Any]:
    """Audit inter-judge severity offsets, agreement, weighted kappa, and severity-adjusted consensus across saved verdicts."""
    seen_paths: set[str] = set()
    trials: list[dict[str, Any]] = []
    for root in jobs_dirs:
        if not root or not os.path.exists(root):
            continue
        for dp, _, files in sorted(os.walk(root)):
            if "llm_judge_verdict.json" not in files:
                continue
            vp = os.path.abspath(os.path.join(dp, "llm_judge_verdict.json"))
            if vp in seen_paths:
                continue
            seen_paths.add(vp)
            try:
                v = json.load(open(vp, encoding="utf-8"))
            except Exception:
                continue
            trial_dir = os.path.dirname(dp)
            fam, agent_lbl = _detect_trial_agent_family(trial_dir)
            judges = v.get("judges") or []
            if not judges:
                continue
            trials.append({
                "trial_dir": trial_dir,
                "trial_name": v.get("trial_name") or os.path.basename(trial_dir),
                "task_id": v.get("task_id") or "",
                "agent": agent_lbl,
                "agent_family": fam,
                "consensus_tier": (v.get("panel_summary") or {}).get("consensus_tier", "unacceptable"),
                "judges": {
                    str(j["judge"]): TIER_RANK.get(str((j.get("verdict") or {}).get("assigned_tier", "unacceptable")), 0)
                    for j in judges
                    if isinstance(j, dict) and j.get("judge")
                },
            })

    # Per-judge distribution & two-way fixed-effects severity offset (unbiased & zero-sum
    # for BOTH complete K>=2 panels AND incomplete 2-of-3 cross-family rotating panels!).
    judge_names = sorted({jn for t in trials for jn in t["judges"]})
    cojudged = [t for t in trials if len(t["judges"]) >= 2]
    active_judges = sorted({jn for t in cojudged for jn in t["judges"]})
    fe_offsets: dict[str, float] = {jn: 0.0 for jn in judge_names}
    if len(active_judges) >= 2 and cojudged:
        b = {jn: 0.0 for jn in active_judges}
        for _ in range(500):
            thetas = [
                sum(r - b[jn] for jn, r in t["judges"].items()) / len(t["judges"])
                for t in cojudged
            ]
            new_b: dict[str, float] = {}
            for jn in active_judges:
                resids = [t["judges"][jn] - th for t, th in zip(cojudged, thetas) if jn in t["judges"]]
                new_b[jn] = sum(resids) / len(resids) if resids else 0.0
            mean_b = sum(new_b.values()) / len(active_judges)
            next_b = {jn: new_b[jn] - mean_b for jn in active_judges}
            if max(abs(next_b[jn] - b[jn]) for jn in active_judges) < 1e-9:
                b = next_b
                break
            b = next_b
        for jn, val in b.items():
            fe_offsets[jn] = round(val, 4)

    judge_stats: dict[str, dict[str, Any]] = {}
    for jn in judge_names:
        ranks = [t["judges"][jn] for t in trials if jn in t["judges"]]
        hist = {tier: sum(1 for r in ranks if r == TIER_RANK[tier]) for tier in QUALITY_TIERS}
        n_cojudged = sum(1 for t in cojudged if jn in t["judges"])
        severity_offset = fe_offsets.get(jn, 0.0)
        judge_stats[jn] = {
            "n_trials": len(ranks),
            "n_cojudged": n_cojudged,
            "tier_counts": hist,
            "raw_mean_rank": round(sum(ranks) / len(ranks), 4) if ranks else 0.0,
            "paired_severity_offset": severity_offset,
            "interpretation": (
                "stricter_than_panel" if severity_offset <= -0.15
                else ("more_lenient_than_panel" if severity_offset >= 0.15 else "near_panel_center")
            ),
        }

    # Pairwise agreement & weighted kappa across every judge pair with >= 2 shared trials
    pairwise_reliability: list[dict[str, Any]] = []
    for i, ja in enumerate(judge_names):
        for jb in judge_names[i + 1 :]:
            pairs = [(t["judges"][ja], t["judges"][jb]) for t in trials if ja in t["judges"] and jb in t["judges"]]
            if not pairs:
                continue
            exact = sum(1 for a, b in pairs if a == b) / len(pairs)
            within1 = sum(1 for a, b in pairs if abs(a - b) <= 1) / len(pairs)
            mean_diff = sum(a - b for a, b in pairs) / len(pairs)
            pairwise_reliability.append({
                "judge_a": ja,
                "judge_b": jb,
                "n_shared": len(pairs),
                "exact_agreement": round(exact, 4),
                "within_1_tier": round(within1, 4),
                "mean_diff_a_minus_b": round(mean_diff, 4),
                "linear_kappa": _weighted_cohen_kappa(pairs, quadratic=False),
                "quadratic_kappa": _weighted_cohen_kappa(pairs, quadratic=True),
            })

    # Compute severity-adjusted trial scores & tiers alongside conservative min consensus
    adjusted_trials: list[dict[str, Any]] = []
    for t in trials:
        adj_ranks = [
            max(0.0, min(3.0, r - judge_stats[jn]["paired_severity_offset"]))
            for jn, r in t["judges"].items()
        ]
        mean_raw = sum(t["judges"].values()) / len(t["judges"])
        mean_adj = sum(adj_ranks) / len(adj_ranks)
        adj_tier = QUALITY_TIERS[max(0, min(3, int(math.floor(mean_adj + 0.5))))]
        adjusted_trials.append({
            "task_id": t["task_id"],
            "trial_name": t["trial_name"],
            "agent": t["agent"],
            "judges": {jn: QUALITY_TIERS[r] for jn, r in t["judges"].items()},
            "conservative_min_tier": t["consensus_tier"],
            "raw_mean_rank": round(mean_raw, 3),
            "severity_adjusted_rank": round(mean_adj, 3),
            "severity_adjusted_tier": adj_tier,
            "tier_changed_after_adjustment": adj_tier != t["consensus_tier"],
        })

    adjusted_trials.sort(key=lambda r: (r["task_id"], r["agent"], r["trial_name"]))
    return {
        "n_trials": len(trials),
        "judge_stats": judge_stats,
        "pairwise_reliability": pairwise_reliability,
        "adjusted_trials": adjusted_trials,
    }


def render_judge_calibration_md(cal: dict[str, Any]) -> str:
    lines = [
        f"# LLM Judge Severity Calibration & Inter-Rater Audit ({cal['n_trials']} trials)",
        "",
        "## Per-Judge Severity Profile (0=unacceptable, 1=acceptable, 2=good, 3=excellent)",
        "| Judge | Trials | Co-Judged | unacc | acc | good | exc | Raw Mean | Paired Offset | Profile |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for jn, st in cal["judge_stats"].items():
        tc = st["tier_counts"]
        lines.append(
            f"| `{jn}` | {st['n_trials']} | {st['n_cojudged']} | {tc['unacceptable']} | {tc['acceptable']} "
            f"| {tc['good']} | {tc['excellent']} | {st['raw_mean_rank']:.2f} | {st['paired_severity_offset']:+.2f} | {st['interpretation']} |"
        )
    if cal["pairwise_reliability"]:
        lines.extend([
            "",
            "## Pairwise Inter-Judge Reliability",
            "| Judge A | Judge B | Shared | Exact Agree | Within 1 Tier | Mean (A−B) | Linear κ | Quad κ |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for pr in cal["pairwise_reliability"]:
            lk = f"{pr['linear_kappa']:.3f}" if pr["linear_kappa"] is not None else "—"
            qk = f"{pr['quadratic_kappa']:.3f}" if pr["quadratic_kappa"] is not None else "—"
            lines.append(
                f"| `{pr['judge_a']}` | `{pr['judge_b']}` | {pr['n_shared']} | {pr['exact_agreement']:.0%} "
                f"| {pr['within_1_tier']:.0%} | {pr['mean_diff_a_minus_b']:+.2f} | {lk} | {qk} |"
            )
    lines.extend([
        "",
        "## Conservative Min vs. Severity-Adjusted Trial Tiers",
        "| Task | Agent | Judge Votes | Conservative Min | Raw Mean | Severity-Adj | Adjusted Tier | Shift? |",
        "|---|---|---|---|---:|---:|---|---|",
    ])
    for r in cal["adjusted_trials"]:
        votes_s = ", ".join(f"{k.split(':')[-1]}:{v[:4]}" for k, v in r["judges"].items())
        sh = "**YES**" if r["tier_changed_after_adjustment"] else "no"
        lines.append(
            f"| `{r['task_id']}` | `{r['agent']}` | {votes_s} | `{r['conservative_min_tier']}` "
            f"| {r['raw_mean_rank']:.2f} | {r['severity_adjusted_rank']:.2f} | **{r['severity_adjusted_tier']}** | {sh} |"
        )
    return "\n".join(lines)
