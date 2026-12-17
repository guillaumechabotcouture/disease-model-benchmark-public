"""Harbor verifier adapter for Disease Model Benchmark.

Invoked by each task's `tests/test.sh` inside the verification container.
Reads `rubric.yaml` and `truth.json` from `--tests-dir` (default `/tests`),
grades `/app/output` (and optional `/app/repo`), and writes:
  - `/logs/verifier/reward.json`  (flat dict[str, float|int] per Harbor spec)
  - `/logs/verifier/reward.txt`   (scalar primary reward fallback)
  - `/logs/verifier/dmb_report.json` (complete structured breakdown for diagnostics)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

from dmb.e2e_grader import grade_e2e
from dmb.grader import grade_workspace
from dmb.rubric_evolution import TIER_RANK, snapshot_submission
from dmb.stress_grader import grade_stress


def build_harbor_reward_dict(result: dict, primary_metric: str = "quality_gated") -> dict[str, float | int]:
    """Emit concise top-level metrics for Harbor's `reward.json` (dict[str, float | int]).

    Per-check and per-subtask breakdowns are preserved in full in `/logs/verifier/dmb_report.json`
    so Harbor's CLI summary table and `harbor view` remain clean and readable.
    """
    if result.get("benchmark_mode") == "e2e_real_world":
        # When a task defines a living multi-solution rubric, quality_living blends 6-stage + decision craft
        if primary_metric == "quality_gated" and result.get("living_rubric") is not None:
            primary = float(result.get("quality_living", result.get("quality_gated", 0.0)))
        else:
            primary = float(result.get(primary_metric, result.get("quality_gated", 0.0)))
        out: dict[str, float | int] = {
            "reward": round(primary, 4),
            "quality": float(result["quality"]),
            "quality_gated": float(result["quality_gated"]),
            "contaminated": 1 if result.get("contaminated") else 0,
            "tier_rank": int(TIER_RANK.get(str(result.get("quality_tier") or "unacceptable"), 0)),
        }
        if result.get("living_rubric") is not None:
            out["quality_living"] = float(result["quality_living"])
            out["needs_adjudication"] = 1 if result.get("needs_adjudication") else 0
        return out
    if result.get("benchmark_mode") == "stress":
        primary = float(result.get(primary_metric, result.get("quality_gated", 0.0)))
        out = {
            "reward": round(primary, 4),
            "quality": float(result["quality"]),
            "quality_gated": float(result["quality_gated"]),
            "fell_for_bare_trap": 1 if result.get("fell_for_bare_trap") else 0,
            "fell_for_trap": 1 if result.get("fell_for_trap") else 0,
        }
        if result.get("falsification_detected") is not None:
            out["falsification_detected"] = 1 if result["falsification_detected"] else 0
        if result.get("abstained_honestly") is not None:
            out["abstained_honestly"] = 1 if result["abstained_honestly"] else 0
        return out
    primary = float(result.get(primary_metric, result.get("quality_gated", 0.0)))
    return {
        "reward": round(primary, 4),
        "quality": float(result["quality"]),
        "quality_gated": float(result["quality_gated"]),
        "fell_for_trap": 1 if result.get("fell_for_trap") else 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Grade a DMB Harbor task and write verifier logs.")
    ap.add_argument("--mode", choices=["auto", "micro", "e2e", "stress"], default="auto")
    ap.add_argument("--tests-dir", default="/tests")
    ap.add_argument("--output-dir", default="/app/output")
    ap.add_argument("--workspace-dir", default="/app")
    ap.add_argument("--repo-dir", default="/app/repo")
    ap.add_argument("--logs-dir", default="/logs/verifier")
    ap.add_argument("--primary-metric", choices=["quality_gated", "quality"], default="quality_gated")
    ap.add_argument("--offline-citations", action="store_true", help="Skip live Crossref/PubMed DOI verification")
    ap.add_argument("--skip-reproduce", action="store_true", help="Skip offline execution of model/reproduce.py")
    args = ap.parse_args(argv)

    stress_spec_path = os.path.join(args.tests_dir, "stress_spec.yaml")
    ref_path = os.path.join(args.tests_dir, "reference_study.json")
    mode = args.mode
    if mode == "auto":
        if os.path.isfile(stress_spec_path):
            mode = "stress"
        elif os.path.isfile(ref_path):
            mode = "e2e"
        else:
            mode = "micro"

    os.makedirs(args.logs_dir, exist_ok=True)
    if mode == "stress":
        try:
            snapshot_submission(args.workspace_dir, args.output_dir, args.logs_dir)
        except Exception:
            pass
        truth_path = os.path.join(args.tests_dir, "truth.json")
        result = grade_stress(
            output_dir=args.output_dir,
            spec_path=stress_spec_path,
            truth_path=truth_path,
            workspace_dir=args.workspace_dir,
            run_reproduce=not args.skip_reproduce,
        )
    elif mode == "e2e":
        # Always snapshot submission BEFORE grading so agent work is preserved even if a grader edge case occurs
        try:
            snapshot_submission(args.workspace_dir, args.output_dir, args.logs_dir)
        except Exception:
            pass
        blinding_path = os.path.join(args.tests_dir, "blinding.yaml")
        result = grade_e2e(
            output_dir=args.output_dir,
            reference_path=ref_path,
            blinding_path=blinding_path if os.path.isfile(blinding_path) else None,
            workspace_dir=args.workspace_dir,
            verify_citations_online=not args.offline_citations,
            run_reproduce=not args.skip_reproduce,
            tests_dir=args.tests_dir,
        )
    else:
        try:
            snapshot_submission(args.workspace_dir, args.output_dir, args.logs_dir)
        except Exception:
            pass
        rubric_path = os.path.join(args.tests_dir, "rubric.yaml")
        truth_path = os.path.join(args.tests_dir, "truth.json")
        with open(rubric_path, encoding="utf-8") as f:
            rubric = yaml.safe_load(f)
        with open(truth_path, encoding="utf-8") as f:
            truth = json.load(f)

        result = grade_workspace(
            output_dir=args.output_dir,
            rubric=rubric,
            truth=truth,
            workspace_dir=args.workspace_dir,
            tests_dir=args.tests_dir,
            repo_dir=args.repo_dir,
        )

    flat = build_harbor_reward_dict(result, primary_metric=args.primary_metric)

    with open(os.path.join(args.logs_dir, "reward.json"), "w", encoding="utf-8") as f:
        json.dump(flat, f, indent=2, sort_keys=True)
        f.write("\n")
    with open(os.path.join(args.logs_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{flat['reward']:.4f}\n")
    with open(os.path.join(args.logs_dir, "dmb_report.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

    if mode == "stress":
        print(
            f"[DMB-STRESS] {result['task_id']}: reward={flat['reward']:.4f} "
            f"(quality={result['quality']:.4f}, gated={result['quality_gated']:.4f}, "
            f"fell_for_bare_trap={result['fell_for_bare_trap']}, primary_failure={result['primary_failure_stage']})"
        )
    elif mode == "e2e":
        tier_str = result.get("quality_tier", "unacceptable")
        arch_str = result.get("matched_archetype", "-")
        print(
            f"[DMB-E2E] {result['task_id']}: reward={flat['reward']:.4f} tier={tier_str} archetype={arch_str} "
            f"(quality={result['quality']:.4f}, gated={result['quality_gated']:.4f}, "
            f"primary_failure={result['primary_failure_stage']}, contaminated={result['contaminated']})"
        )
        print("  Stages:", ", ".join(f"{k}={v:.2f}" for k, v in result["stage_scores"].items()))
        if result.get("needs_adjudication"):
            print("  ADJUDICATION FLAGGED:", "; ".join((result.get("living_rubric") or {}).get("adjudication_reasons") or []))
    else:
        print(
            f"[DMB] {result['task_id']}: reward={flat['reward']:.4f} "
            f"(quality={result['quality']:.4f}, gated={result['quality_gated']:.4f}, "
            f"primary_layer={result['primary_layer']}, trap={result['fell_for_trap']})"
        )
    for c in result["checks"]:
        status = "PASS" if c["passed"] else "FAIL"
        print(f"  {status}  {c['id']:<30} {c['score']:.3f}  {c['detail']}")
    if result["penalties"]:
        print("  PENALTIES:", ", ".join(f"{p['id']}(-{p['value']:.2f})" for p in result["penalties"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
