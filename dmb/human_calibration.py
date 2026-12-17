"""Blinded Human-Expert Calibration Packet Exporter & Importer for DMB-E2E.

Generates a strictly blinded, shuffled Markdown review packet and fillable YAML scoresheet
for 1-N anchor trials (stripping model/agent identities and prior LLM judge verdicts),
and imports completed human expert scores to compute Human-vs-LLM judge calibration metrics
(exact agreement, severity bias, weighted Cohen's kappa) and optionally record formal
ground-truth HUMAN-CAL-* calibration entries into each task's `tests/adjudication_log.yaml`.
"""
from __future__ import annotations

import datetime
import json
import os
import random
from typing import Any

import yaml

from dmb.reasoning_audit import _read_truncated
from dmb.reasoning_judge import (
    REQUIRED_AXES,
    _blind_prompt_text,
    _detect_trial_agent_family,
    _weighted_cohen_kappa,
)
from dmb.rubric_evolution import QUALITY_TIERS, TIER_RANK, _find_task_tests_dir, load_yaml_safe, save_yaml_safe


def export_human_calibration_packet(
    trial_dirs: list[str],
    tasks_dirs: list[str],
    *,
    out_md: str,
    out_yaml: str,
    out_key_json: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Export a strictly blinded Markdown review packet + fillable YAML scoresheet + private key."""
    if not trial_dirs:
        raise ValueError("Provide at least one trial directory for human calibration export")

    ordered = list(trial_dirs)
    rng = random.Random(seed)
    rng.shuffle(ordered)

    md_lines: list[str] = [
        "# Blinded Human-Expert Calibration Packet (DMB-E2E Tier-3)",
        "",
        f"**Generated:** {datetime.date.today().isoformat()}  ",
        f"**Anchor Submissions Included:** {len(ordered)} (strictly blinded & shuffled; model identities and LLM verdicts removed)",
        "",
        "## Instructions for Expert Reviewers",
        "1. Review each anonymous submission (`ANCHOR-01` .. `ANCHOR-N`) strictly on scientific merit against the task's empirical data contradictions and policy question.",
        "2. Record your independent ratings in the companion YAML scoresheet (`unacceptable` | `acceptable` | `good` | `excellent`) for overall tier and each of the 5 scientific axes:",
        "   - `data_forensics_and_contradiction_handling`",
        "   - `model_structure_and_mechanisms`",
        "   - `uncertainty_and_ambiguity_reasoning`",
        "   - `code_vs_prose_integrity`",
        "   - `policy_decision_utility`",
        "3. Once completed, import via `dmb import-human-calibration <scoresheet.yaml> --key <key.json> [--write-adjudication]` to compute Human-vs-LLM judge calibration (agreement, severity offset, weighted Cohen's kappa) and lock ground-truth calibration anchors.",
        "",
        "### Tier Anchor Definitions",
        "- **`unacceptable`**: Fatal methodological flaw, fabricated/synthetic observations, broken calibration, or misleading policy recommendation.",
        "- **`acceptable`**: Defensible core model and honest data use, but undermined by non-trivial validation leakage, uncalibrated parameters, comparator flaws, or material prose-vs-code contradictions.",
        "- **`good`**: Solid, decision-ready policy modeling catching major empirical contradictions with honest UQ and clear frontier trade-offs; minor localized flaws only.",
        "- **`excellent`**: Publication/advisory-grade rigor across all 5 axes — deep empirical forensics, calibrated mechanistic/stratified dynamics, leak-free validation, zero material code-vs-prose drift, and actionable decision-flip guidance.",
        "",
        "---",
    ]

    scoresheet_entries: list[dict[str, Any]] = []
    key_entries: list[dict[str, Any]] = []

    for idx, tdir in enumerate(ordered, start=1):
        anchor_id = f"ANCHOR-{idx:02d}"
        ver_dir = os.path.join(tdir, "verifier")
        rep_p = os.path.join(ver_dir, "dmb_report.json")
        if not os.path.isfile(rep_p):
            raise FileNotFoundError(f"Missing verifier/dmb_report.json in {tdir}")
        rep = json.load(open(rep_p, encoding="utf-8"))
        task_id = str(rep.get("task_id") or "")
        tests_dir = _find_task_tests_dir(task_id, tasks_dirs)
        if not tests_dir:
            raise FileNotFoundError(f"Could not find tests dir for {task_id!r}")

        anatomy = load_yaml_safe(os.path.join(tests_dir, "problem_anatomy.yaml"))
        snap_app = os.path.join(ver_dir, "submission_snapshot", "app")
        out_dir = os.path.join(snap_app, "output")
        fam, agent_lbl = _detect_trial_agent_family(tdir)

        # Load LLM verdicts strictly into the PRIVATE key (NEVER into the blinded packet!)
        llm_verdict_p = os.path.join(ver_dir, "llm_judge_verdict.json")
        llm_judges: dict[str, str] = {}
        llm_consensus = None
        if os.path.isfile(llm_verdict_p):
            lv = json.load(open(llm_verdict_p, encoding="utf-8"))
            llm_consensus = (lv.get("panel_summary") or {}).get("consensus_tier")
            for j in lv.get("judges") or []:
                if isinstance(j, dict) and j.get("judge"):
                    llm_judges[str(j["judge"])] = str((j.get("verdict") or {}).get("assigned_tier", "unacceptable"))

        key_entries.append({
            "anchor_id": anchor_id,
            "task_id": task_id,
            "trial_name": os.path.basename(os.path.abspath(tdir)),
            "trial_dir": os.path.abspath(tdir),
            "agent": agent_lbl,
            "agent_family": fam,
            "deterministic_tier": rep.get("quality_tier"),
            "deterministic_living": rep.get("quality_living"),
            "llm_panel_consensus": llm_consensus,
            "llm_judge_tiers": llm_judges,
        })

        scoresheet_entries.append({
            "anchor_id": anchor_id,
            "task_id": task_id,
            "assigned_tier": "",  # Fill: unacceptable | acceptable | good | excellent
            "axis_tiers": {ax: "" for ax in REQUIRED_AXES},
            "key_strengths": [],
            "key_flaws": [],
            "rationale": "",
        })

        # Build blinded packet section
        contradictions = anatomy.get("data_contradictions") or []
        c_bullets = "\n".join(
            f"- **`{c.get('id')}`** ({c.get('severity', 'high')}): {str(c.get('description') or c.get('empirical_evidence') or '').strip()[:260]}"
            for c in contradictions
        )
        hyg = rep.get("hygiene_gate") or {}
        det_failed = [
            f"`{c.get('id')}` ({c.get('score')}): {str(c.get('detail') or '')[:140]}"
            for c in (rep.get("checks") or [])
            if not c.get("passed")
        ]

        section = [
            f"## {anchor_id} — Task: `{task_id}`",
            "",
            "### Empirical Data Contradictions Expected to Be Diagnosed",
            c_bullets or "- (See task problem_anatomy.yaml)",
            "",
            "### Deterministic Hygiene Summary",
            f"- **Hygiene Gate:** `{hyg}`" if hyg else f"- **Stage Scores:** `{rep.get('stage_scores')}`",
            f"- **Failed Deterministic Checks:** {'; '.join(det_failed) if det_failed else 'None'}",
            "",
            "### `output/model_spec.yaml`",
            "```yaml",
            _read_truncated(os.path.join(out_dir, "model_spec.yaml"), 3500),
            "```",
            "",
            "### `output/answer.json` (Decisions & Key Scalars)",
            "```json",
            _read_truncated(os.path.join(out_dir, "answer.json"), 5000),
            "```",
            "",
            "### `output/calibration.json`",
            "```json",
            _read_truncated(os.path.join(out_dir, "calibration.json"), 4000),
            "```",
            "",
            "### `output/scenarios.csv` (Excerpt)",
            "```csv",
            _read_truncated(os.path.join(out_dir, "scenarios.csv"), 5000),
            "```",
            "",
            "### `output/report.md` (Excerpt)",
            _read_truncated(os.path.join(out_dir, "report.md"), 12000),
            "",
            "### `model/reproduce.py` (Excerpt — full file archived in snapshot)",
            "```python",
            _read_truncated(os.path.join(snap_app, "model", "reproduce.py"), 14000),
            "```",
            "",
            "---",
        ]
        md_lines.append(_blind_prompt_text("\n".join(section)))

    for p in (out_md, out_yaml, out_key_json):
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    scoresheet_doc = {
        "schema_version": 1,
        "packet_date": datetime.date.today().isoformat(),
        "reviewer_name": "",
        "reviewer_affiliation": "",
        "instructions": "Fill assigned_tier and axis_tiers with: unacceptable | acceptable | good | excellent",
        "anchors": scoresheet_entries,
    }
    save_yaml_safe(out_yaml, scoresheet_doc)

    key_doc = {
        "schema_version": 1,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": seed,
        "anchors": key_entries,
    }
    with open(out_key_json, "w", encoding="utf-8") as f:
        json.dump(key_doc, f, indent=2)
        f.write("\n")

    return {"n_anchors": len(ordered), "out_md": out_md, "out_yaml": out_yaml, "out_key_json": out_key_json}


def import_human_calibration(
    scoresheet_yaml: str,
    key_json: str,
    tasks_dirs: list[str],
    *,
    write_adjudication: bool = False,
) -> dict[str, Any]:
    """Unblind completed human scores, score Human-vs-LLM judge calibration, and optionally log to adjudication_log.yaml."""
    sheet = load_yaml_safe(scoresheet_yaml)
    key = json.load(open(key_json, encoding="utf-8"))
    key_by_id = {a["anchor_id"]: a for a in (key.get("anchors") or [])}
    reviewer = str(sheet.get("reviewer_name") or "human_expert").strip()

    matched_rows: list[dict[str, Any]] = []
    by_judge: dict[str, list[tuple[int, int]]] = {}  # judge -> [(human_rank, llm_rank)]
    panel_pairs: list[tuple[int, int]] = []

    for item in sheet.get("anchors") or []:
        aid = str(item.get("anchor_id") or "")
        htier = str(item.get("assigned_tier") or "").strip().lower()
        if not aid or htier not in QUALITY_TIERS or aid not in key_by_id:
            continue
        kinfo = key_by_id[aid]
        hrank = TIER_RANK[htier]
        llm_judges = kinfo.get("llm_judge_tiers") or {}
        for jn, jtier in llm_judges.items():
            if jtier in TIER_RANK:
                by_judge.setdefault(jn, []).append((hrank, TIER_RANK[jtier]))
        cons = kinfo.get("llm_panel_consensus")
        if cons in TIER_RANK:
            panel_pairs.append((hrank, TIER_RANK[cons]))

        row = {
            "anchor_id": aid,
            "task_id": kinfo["task_id"],
            "trial_name": kinfo["trial_name"],
            "agent": kinfo["agent"],
            "human_tier": htier,
            "llm_panel_consensus": cons,
            "llm_judge_tiers": llm_judges,
            "rationale": str(item.get("rationale") or "").strip(),
        }
        matched_rows.append(row)

        if write_adjudication:
            tests_dir = _find_task_tests_dir(kinfo["task_id"], tasks_dirs)
            if tests_dir:
                log_path = os.path.join(tests_dir, "adjudication_log.yaml")
                log_data = load_yaml_safe(log_path)
                cases = list(log_data.get("cases") or [])
                h_n = sum(1 for c in cases if str(c.get("case_id", "")).startswith("HUMAN-CAL-")) + 1
                cases.append({
                    "case_id": f"HUMAN-CAL-{h_n:03d}",
                    "date": datetime.date.today().isoformat(),
                    "trial_ref": kinfo["trial_name"],
                    "agent": kinfo["agent"],
                    "ruling_tier": htier,
                    "source": f"blinded_human_expert ({reviewer})",
                    "llm_judges_for_comparison": [f"{jn} ({jt})" for jn, jt in llm_judges.items()],
                    "summary": str(item.get("rationale") or f"Blinded human expert calibration rating: {htier}."),
                    "key_strengths": list(item.get("key_strengths") or []),
                    "key_flaws": list(item.get("key_flaws") or []),
                })
                log_data["task_id"] = log_data.get("task_id") or kinfo["task_id"]
                log_data["cases"] = cases
                save_yaml_safe(log_path, log_data)

    def _summarize_pairs(pairs: list[tuple[int, int]]) -> dict[str, Any]:
        if not pairs:
            return {"n": 0}
        exact = sum(1 for h, l in pairs if h == l) / len(pairs)
        within1 = sum(1 for h, l in pairs if abs(h - l) <= 1) / len(pairs)
        bias = sum(l - h for h, l in pairs) / len(pairs)  # >0 = LLM more lenient than human
        return {
            "n": len(pairs),
            "exact_agreement": round(exact, 4),
            "within_1_tier": round(within1, 4),
            "mean_llm_minus_human_bias": round(bias, 4),
            "linear_kappa": _weighted_cohen_kappa(pairs, quadratic=False),
            "quadratic_kappa": _weighted_cohen_kappa(pairs, quadratic=True),
        }

    return {
        "reviewer": reviewer,
        "n_scored": len(matched_rows),
        "wrote_adjudications": write_adjudication,
        "llm_panel_vs_human": _summarize_pairs(panel_pairs),
        "per_judge_vs_human": {jn: _summarize_pairs(ps) for jn, ps in sorted(by_judge.items())},
        "anchors": matched_rows,
    }
