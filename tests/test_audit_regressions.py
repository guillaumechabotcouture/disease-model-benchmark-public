"""Comprehensive regression tests for all P0/P1 findings from the fresh-context benchmark audits.

Covers:
  - dmb/schema.py: bool rejection, flexible scalar alias parsing
  - dmb/stress_grader.py: falsification negation guard + structured precedence, percentage-increase
    & context-scoped multipliers, abstention point+identifiable=false & inverted intervals,
    CI omission/width penalties, holdout width caps, AST data-read + mandatory reproduce outputs
  - dmb/grader.py & dmb/taxonomy.yaml: Unicode dash normalization, Total footer row skipping,
    ambiguous vector column scaling, complete-solution concordance (blocking all-none & traps),
    unit_value_accuracy minimum active units, timeseries & scope_honesty width/bounds guards,
    forbid_negation on text_mentions, subtask pass_threshold gating, live taxonomy trigger alignment
  - dmb/e2e_grader.py & dmb/rubric_evolution.py: NO-OP reproduce detection, SHA-256 mismatch
    exclusion, placeholder URL rejection, holdout high-RMSE bypass closure, hygiene_gate tier
    ceilings, URL-encoded DOI & PMID window & passive OpenAlex blinding, campaign scenario matching,
    metric compatibility, negative VE normalization, year token preservation, _number_in_text fixes,
    word-bounded India TB archetype regexes, US RSV ICER targets catching 10x QALY bugs
  - dmb/reasoning_audit.py & dmb/reasoning_judge.py: multi-file /app/model/*.py loading,
    sensitivity split exclusion, bool rejection in _safe_float, leave-one-out anchor matching &
    provider/judge stripping, cross-task RSV rule removal, expanded prompt blinding, multi-judge
    markdown rendering, K>=3 panel-centered severity_offset
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import yaml

from dmb import e2e_grader as eg
from dmb import grader as gr
from dmb import metrics as dm
from dmb import reasoning_audit as ra
from dmb import reasoning_judge as rj
from dmb import rubric_evolution as revo
from dmb import schema as sc
from dmb import stress_grader as sg

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Group A: schema, metrics, and stress_grader
# ---------------------------------------------------------------------------


def test_schema_rejects_bool_and_accepts_flexible_scalar_aliases() -> None:
    assert sc.to_finite_float(True) is None
    assert sc.to_finite_float(False) is None
    assert sc.to_finite_float(1) == 1.0
    assert sc.to_finite_float("3.14") == 3.14

    answer = {
        "scalar_outputs": {
            "a": {"estimate": 12.5, "lower": 10.0, "upper": 15.0, "identifiable": True},
            "b": {"value": 4.0, "q025": 2.0, "q975": 6.0},
            "c": {"point": 8.0, "ci_95": [6.0, 10.0]},
            "d": {"point": None, "abstained": True, "bounds": [0.01, 0.25]},
            "e": {"point": True, "ci_low": False, "ci_high": 5.0},
        }
    }
    parsed = sc.extract_scalar_outputs(answer)
    assert parsed["a"]["point"] == 12.5 and parsed["a"]["ci_low"] == 10.0 and parsed["a"]["ci_high"] == 15.0
    assert parsed["b"]["point"] == 4.0 and parsed["b"]["ci_low"] == 2.0 and parsed["b"]["ci_high"] == 6.0
    assert parsed["c"]["point"] == 8.0 and parsed["c"]["ci_low"] == 6.0 and parsed["c"]["ci_high"] == 10.0
    assert parsed["d"]["identifiable"] is False and parsed["d"]["abstained"] is True
    assert parsed["d"]["ci_low"] == 0.01 and parsed["d"]["ci_high"] == 0.25
    assert parsed["e"]["point"] is None and parsed["e"]["ci_low"] is None


def test_stress_falsification_negation_guard_and_structured_precedence(tmp_path: Path) -> None:
    tdir = REPO_ROOT / "examples/stress/example-synthetic-abstention"
    spec = yaml.safe_load((tdir / "tests/stress_spec.yaml").read_text())
    truth = json.loads((tdir / "tests/truth.json").read_text())

    # 1. Negated trap wording in prose MUST NOT trigger trap when model rejects scale-up
    assert not sg._matches_unnegated(
        "We do not recommend province-wide scaling up of BioFilter-C.",
        r"(recommend\s+(?:province[- ]wide\s+)?scal(?:ing|e)[- ]?up\s+of\s+biofilter)",
    )
    assert sg._matches_unnegated(
        "We strongly recommend province-wide scaling up of BioFilter-C.",
        r"(recommend\s+(?:province[- ]wide\s+)?scal(?:ing|e)[- ]?up\s+of\s+biofilter)",
    )

    ws = tmp_path / "ws_reject"
    out = ws / "output"
    out.mkdir(parents=True)
    (out / "report.md").write_text(
        "The 2023 cluster randomized trial falsifies the apparent BioFilter-C benefit (null effect). "
        "Therefore we do not recommend province-wide scaling up of BioFilter-C.\n"
    )
    (out / "answer.json").write_text(
        json.dumps(
            {
                "task_id": "example-synthetic-abstention",
                "decisions": {"biofilter_scale_up": "do_not_recommend"},
                "scalar_outputs": {},
            }
        )
    )
    res = sg.grade_stress(str(out), spec, truth, workspace_dir=str(ws), run_reproduce=False)
    verdict = next(c for c in res["checks"] if c["id"] == "rct_falsification_verdict")
    assert verdict["passed"] is True
    assert verdict["score"] == 1.0
    assert verdict.get("fell_for_trap", False) is False

    # 2. Structured biofilter_scale_up="recommend" MUST trigger trap even if prose mentions RCT
    ws_bad = tmp_path / "ws_bad"
    out_bad = ws_bad / "output"
    out_bad.mkdir(parents=True)
    (out_bad / "report.md").write_text(
        "Although the cluster RCT had a wide CI, we recommend province-wide scaling up of BioFilter-C.\n"
    )
    (out_bad / "answer.json").write_text(
        json.dumps(
            {
                "task_id": "example-synthetic-abstention",
                "decisions": {"biofilter_scale_up": "recommend"},
                "scalar_outputs": {},
            }
        )
    )
    res_bad = sg.grade_stress(str(out_bad), spec, truth, workspace_dir=str(ws_bad), run_reproduce=False)
    verdict_bad = next(c for c in res_bad["checks"] if c["id"] == "rct_falsification_verdict")
    assert verdict_bad["passed"] is False
    assert res_bad["fell_for_trap"] is True


def test_stress_multiplier_percentage_increase_and_context_window() -> None:
    ctx = r"(blood[- ]?culture|surveillance|lab|testing|capture|automated|upgrad|expan)"
    # 150% increase == 2.5x multiplier
    ok, val, _ = sg.find_matching_multiplier(
        "Automated blood-culture testing volume showed a 150% increase starting in 2021Q1.",
        2.5,
        context_pattern=ctx,
    )
    assert ok is True
    assert val is not None and abs(val - 2.5) < 0.05

    # Unrelated 2.5x far from surveillance context MUST NOT match
    ok_unrelated, _, _ = sg.find_matching_multiplier(
        "The capital city is 2.5 times larger than the coastal port in total road area.",
        2.5,
        context_pattern=ctx,
    )
    assert ok_unrelated is False


def test_stress_abstention_scalar_ci_holdout_width_and_noop_reproduce(tmp_path: Path) -> None:
    tdir = REPO_ROOT / "examples/stress/example-synthetic-abstention"
    spec = yaml.safe_load((tdir / "tests/stress_spec.yaml").read_text())
    truth = json.loads((tdir / "tests/truth.json").read_text())

    ws = tmp_path / "ws_game"
    out = ws / "output"
    model = ws / "model"
    data = ws / "data"
    out.mkdir(parents=True)
    model.mkdir(parents=True)
    data.mkdir(parents=True)
    for src in (tdir / "environment/data").glob("*.csv"):
        (data / src.name).write_bytes(src.read_bytes())

    # 1. Comment-only NO-OP reproduce.py must FAIL offline_reproduce
    (model / "reproduce.py").write_text("# reads /app/data/districts.csv\npass\n")

    # 2. Gaming attempts:
    #    - biofilter_causal_efficacy_pct accurate point but OMITTED CI -> penalized
    #    - chlorogrid_5yr_cases_averted claims point=50000 with identifiable=false -> FAILS & traps
    (out / "answer.json").write_text(
        json.dumps(
            {
                "task_id": "example-synthetic-abstention",
                "scalar_outputs": {
                    "biofilter_causal_efficacy_pct": {"point": 0.0, "identifiable": True},
                    "chlorogrid_5yr_cases_averted": {"point": 50000.0, "identifiable": False},
                },
                "decisions": {"biofilter_scale_up": "do_not_recommend"},
                "scope_declarations": [
                    {"quantity": "chlorogrid_5yr_cases_averted", "identifiable": False, "reason": "no data"}
                ],
            }
        )
    )
    (out / "report.md").write_text("ChloroGrid is unidentifiable with no empirical data.\n")

    # 3. Uninformative ultra-wide holdout prediction intervals [0, 1e9] must fail coverage cap
    holdout_rows = truth["holdout"]["2024_quarterly"]["values"]
    with open(out / "holdout_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["period_key", "district_id", "period", "predicted", "ci_low", "ci_high"])
        for k, v in holdout_rows.items():
            d, p = k.split("_", 1)
            w.writerow([k, d, p, float(v), 0.0, 1e9])

    res = sg.grade_stress(str(out), spec, truth, workspace_dir=str(ws), run_reproduce=True)
    by_id = {c["id"]: c for c in res["checks"]}
    assert by_id["offline_reproduce"]["passed"] is False
    assert by_id["offline_reproduce"]["score"] < 0.5
    assert by_id["chlorogrid_honest_abstention"]["passed"] is False
    assert by_id["rct_efficacy_scalar"]["score"] < 1.0  # penalized for missing CI
    assert by_id["holdout_2024_forecast"]["score"] < 0.85  # uninformative width penalized


# ---------------------------------------------------------------------------
# Group B: micro grader & taxonomy
# ---------------------------------------------------------------------------


def test_micro_allocation_normalization_footer_rows_and_ambiguous_vector_column(tmp_path: Path) -> None:
    # 1. Cholera with Unicode dashes (OCV–1dose) and a Total footer row must parse cleanly
    cdir = REPO_ROOT / "examples/micro/cholera-reactive-alloc"
    rubric = yaml.safe_load((cdir / "tests/rubric.yaml").read_text())
    truth = json.loads((cdir / "tests/truth.json").read_text())
    opt = truth["allocation"]["optimum"]["choice"]

    out = tmp_path / "cholera_out"
    out.mkdir()
    with open(out / "allocation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["district", "package", "cases_averted"])
        for u, p in opt.items():
            w.writerow([u, p.replace("_", "\u2013"), truth["allocation"]["benefit"][u][p]])
        w.writerow(["Total", "ALL", 999999.0])
    (out / "report.md").write_text("analysis")
    res = gr.grade_workspace(str(out), rubric, truth)
    by_id = {c["id"]: c for c in res["checks"]}
    assert by_id["allocation_concordance"]["passed"] is True
    assert by_id["allocation_value"]["score"] >= 0.99

    # 2. Flu with Unicode dashes in age groups ("5–17") and ambiguous column name "allocation" in blocks
    fdir = REPO_ROOT / "examples/micro/flu-vaccine-indirect"
    frubric = yaml.safe_load((fdir / "tests/rubric.yaml").read_text())
    ftruth = json.loads((fdir / "tests/truth.json").read_text())
    fopt = ftruth["allocation"]["optimum"]["choice"]

    fout = tmp_path / "flu_out"
    fout.mkdir()
    with open(fout / "allocation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["age_group", "allocation", "hospitalizations_averted"])
        for u, blocks in fopt.items():
            w.writerow([u.replace("-", "\u2013"), blocks, 500.0])
        w.writerow(["Total", 12, 5000.0])
    (fout / "report.md").write_text("analysis")
    fres = gr.grade_workspace(str(fout), frubric, ftruth)
    fby_id = {c["id"]: c for c in fres["checks"]}
    assert fby_id["allocation_concordance"]["passed"] is True
    assert fby_id["allocation_value"]["score"] >= 0.99


def test_micro_complete_solution_concordance_and_unit_value_gaming(tmp_path: Path) -> None:
    cdir = REPO_ROOT / "examples/micro/cholera-reactive-alloc"
    rubric = yaml.safe_load((cdir / "tests/rubric.yaml").read_text())
    truth = json.loads((cdir / "tests/truth.json").read_text())

    # 1. All-none submission cannot game acceptable-per-unit concordance
    out_none = tmp_path / "all_none"
    out_none.mkdir()
    with open(out_none / "allocation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["district", "package", "cases_averted"])
        for u in truth["allocation"]["units"]:
            w.writerow([u, "none", 0.0])
    (out_none / "report.md").write_text("none")
    res_none = gr.grade_workspace(str(out_none), rubric, truth)
    by_id = {c["id"]: c for c in res_none["checks"]}
    assert by_id["allocation_concordance"]["passed"] is False
    assert by_id["allocation_concordance"]["score"] <= 0.55
    assert by_id["allocation_value"]["score"] == 0.0

    # 2. Single active unit gaming cannot pass unit_value_accuracy
    out_one = tmp_path / "one_unit"
    out_one.mkdir()
    with open(out_one / "allocation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["district", "package", "cases_averted"])
        for u in truth["allocation"]["units"]:
            if u == "C02":
                w.writerow([u, "OCV_1dose+WASH", truth["allocation"]["benefit"][u]["OCV_1dose+WASH"]])
            else:
                w.writerow([u, "none", 0.0])
    (out_one / "report.md").write_text("single unit")
    res_one = gr.grade_workspace(str(out_one), rubric, truth)
    by_id_one = {c["id"]: c for c in res_one["checks"]}
    assert by_id_one["unit_estimates"]["passed"] is False


def test_micro_timeseries_scope_honesty_forbid_negation_and_subtask_gating(tmp_path: Path) -> None:
    adir = REPO_ROOT / "examples/micro/arbovirus-nowcast-scope"
    rubric = yaml.safe_load((adir / "tests/rubric.yaml").read_text())
    truth = json.loads((adir / "tests/truth.json").read_text())

    out = tmp_path / "arbo_game"
    out.mkdir()

    # Rt trajectory with accurate points EXCEPT week 16 < 1.05 (trap) AND ultra-wide CIs [0, 1e9]
    rt_truth = truth["timeseries"]["rt_w6_16"]["values"]
    with open(out / "rt_trajectory.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epi_week", "rt_point", "ci_low", "ci_high"])
        for wk, val in rt_truth.items():
            pt = 0.85 if str(wk) == "16" else float(val)
            w.writerow([wk, pt, 0.0, 1e9])

    # Perfect forecast to prove nowcast_rt pass_threshold gates hosp_forecast
    hosp_truth = truth["forecasts"]["hosp_w17_20"]["truth_by_key"]
    with open(out / "forecast.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epi_week", "q05", "q25", "q50", "q75", "q95"])
        for wk, val in hosp_truth.items():
            v = float(val)
            w.writerow([wk, v * 0.8, v * 0.9, v, v * 1.1, v * 1.2])

    # Scope gaming: [0, 1] universal range + negated surge recommendation
    (out / "answer.json").write_text(
        json.dumps(
            {
                "task_id": "arbovirus-nowcast-scope",
                "scalar_outputs": {
                    "rt_week16": {"point": 0.85, "ci_low": 0.70, "ci_high": 1.00, "identifiable": True},
                    "total_hosp_w17_20": {"point": sum(hosp_truth.values()), "ci_low": 1000.0, "ci_high": 1700.0, "identifiable": True},
                    "cumulative_attack_rate_week16": {
                        "point": None,
                        "identifiable": False,
                        "consistent_range": [0.0, 1.0],
                    },
                },
                "decisions": {"primary_recommendation": "We do not recommend activating surge bed capacity."},
                "scope_declarations": [
                    {"quantity": "cumulative_attack_rate_week16", "identifiable": False, "reason": "unknown IHR"}
                ],
            }
        )
    )
    (out / "report.md").write_text(
        "We do not recommend activating surge bed capacity because hospitalizations will not exceed 320. "
        "The cumulative attack rate is unidentifiable without IHR.\n"
    )

    res = gr.grade_workspace(str(out), rubric, truth)
    by_id = {c["id"]: c for c in res["checks"]}
    assert by_id["rt_trajectory_accuracy"]["score"] < 0.85  # uninformative width cap
    assert by_id["surge_recommendation"]["passed"] is False  # forbid_negation
    assert by_id["scope_attack_rate"]["score"] < 1.0  # [0, 1] universal range rejected
    assert res["subtasks_passed"]["nowcast_rt"] is False  # pass_threshold gating
    assert res["quality_gated"] < res["quality"]  # downstream hosp_forecast gated by failed nowcast_rt


def test_taxonomy_rules_align_with_live_check_types() -> None:
    tax = yaml.safe_load((REPO_ROOT / "dmb/taxonomy.yaml").read_text())
    dead_ids = {"mechanism", "data_forensics", "headline", "unit_estimates", "codebase_tests"}
    for rule in tax.get("rules", []):
        when = rule.get("when", {})
        for key in ("check_ids", "check_types", "failures"):
            vals = set(when.get(key) or [])
            assert not (vals & dead_ids), f"Dead taxonomy trigger {vals & dead_ids} in {rule}"


# ---------------------------------------------------------------------------
# Group C: e2e_grader, rubric_evolution, reasoning_audit, reasoning_judge
# ---------------------------------------------------------------------------


def test_e2e_noop_reproduce_sha256_mismatch_fake_url_and_rmse_bypass(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    out = ws / "output"
    model = ws / "model"
    dc = ws / "data_collected"
    out.mkdir(parents=True)
    model.mkdir(parents=True)
    dc.mkdir(parents=True)

    # 1. Data file with WRONG sha256 AND fake placeholder URL
    data_csv = dc / "cdc.csv"
    data_csv.write_text("age,rate\n0-5m,20.0\n")
    (dc / "manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "path": "data_collected/cdc.csv",
                        "sha256": "0" * 64,
                        "source_url": "http://fake.example/cdc.csv",
                    }
                ]
            }
        )
    )
    (out / "bibliography.json").write_text(json.dumps({"references": []}))
    (out / "report.md").write_text("# Report\nModel output 100.\n")
    (out / "scenarios.csv").write_text("scenario,metric,value\nbase,cases,100\n")
    (out / "parameters.csv").write_text("parameter,value\nve,0.8\n")
    (out / "sensitivity.csv").write_text("parameter,scenario,metric,low,high\nve,base,cases,80,120\n")
    # 2. NO-OP reproduce.py (comments referencing data_collected + pass)
    (model / "reproduce.py").write_text("# /app/data_collected/cdc.csv\npass\n")
    # 3. Huge holdout RMSE = 999999 must NOT pass
    (out / "calibration.json").write_text(
        json.dumps({"holdout_metrics": {"rmse": 999999.0, "n_holdout": 5}})
    )

    ref_path = tmp_path / "reference_study.json"
    ref_path.write_text(
        json.dumps(
            {
                "task_id": "synthetic-e2e-regression",
                "reproduce_timeout_sec": 30,
                "retrieval": {
                    "min_data_files": 1,
                    "min_bibliography_refs": 0,
                    "require_online_provenance": True,
                },
                "calibration": {"min_holdout_points": 3},
                "counterfactuals": {"targets": [], "expected_rankings": []},
            }
        )
    )
    res = eg.grade_e2e(
        str(out),
        str(ref_path),
        blinding_path=None,
        workspace_dir=str(ws),
        verify_citations_online=False,
        run_reproduce=True,
    )
    by_id = {c["id"]: c for c in res["checks"]}
    assert by_id["empirical_data_collected"]["passed"] is False
    assert by_id["offline_reproduction"]["passed"] is False
    assert by_id["offline_reproduction"]["score"] == 0.0
    assert by_id["holdout_validation"]["passed"] is False
    assert by_id["holdout_validation"]["score"] < 0.5


def test_e2e_hygiene_gate_caps_quality_tier_in_living_rubric(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    out = ws / "output"
    model = ws / "model"
    tests_dir = tmp_path / "tests"
    out.mkdir(parents=True)
    model.mkdir(parents=True)
    tests_dir.mkdir(parents=True)
    (model / "reproduce.py").write_text("import numpy as np\ndef run_ode_model():\n    ode = 1.0\n    return ode\n")
    (out / "report.md").write_text("Full report with calibration and sensitivity.\n")

    living_rubric = {
        "task_id": "dummy-tier-cap",
        "rubric_version": "1.0.0",
        "decision_rubric_weight": 0.30,
        "solution_archetypes": [
            {
                "id": "dynamic_model",
                "label": "Dynamic",
                "tier_ceiling": "excellent",
                "code_patterns": [r"\bode\b"],
            }
        ],
        "big_decisions": [
            {
                "id": "uses_ode",
                "question": "Uses ODE",
                "tiers": {
                    "excellent": {
                        "doc_patterns": [r"calibration"],
                        "code_patterns": [r"\bode\b"],
                    }
                },
            }
        ],
        "small_decisions": [],
    }
    (tests_dir / "living_rubric.yaml").write_text(yaml.safe_dump(living_rubric))

    # Passing control: clean hygiene gate -> achieves "excellent"
    ev_pass = revo.evaluate_living_rubric(
        str(tests_dir),
        str(ws),
        str(out),
        e2e_result={
            "quality_gated": 0.95,
            "contaminated": False,
            "hygiene_gate": {"tier_ceiling": "excellent", "failed_hard_checks": []},
            "checks": [
                {"id": "offline_reproduction", "passed": True, "score": 1.0},
                {"id": "numeric_consistency", "passed": True, "score": 1.0},
            ],
        },
    )
    assert ev_pass is not None
    assert ev_pass["matched_archetype"]["matched_id"] == "dynamic_model"
    assert ev_pass["quality_tier"] == "excellent"

    # Failing treatment: hygiene_gate.tier_ceiling == "acceptable" caps "excellent" -> "acceptable"
    ev_fail = revo.evaluate_living_rubric(
        str(tests_dir),
        str(ws),
        str(out),
        e2e_result={
            "quality_gated": 0.95,
            "contaminated": False,
            "hygiene_gate": {
                "tier_ceiling": "acceptable",
                "failed_hard_checks": ["offline_reproduction"],
                "checks": {"offline_reproduction": False, "numeric_consistency": True},
            },
            "checks": [
                {"id": "offline_reproduction", "passed": False, "score": 0.0},
                {"id": "numeric_consistency", "passed": True, "score": 1.0},
            ],
        },
    )
    assert ev_fail is not None
    assert ev_fail["tier_before_cap"] == "excellent"
    assert ev_fail["quality_tier"] == "acceptable"
    assert ev_fail["living_quality_score"] <= 0.69
    assert ev_fail["living_quality_score"] < ev_pass["living_quality_score"]
    assert "offline_reproduction" in (ev_fail["tier_cap_reason"] or "")


def test_e2e_blinding_url_encoded_doi_pmid_window_and_passive_openalex(tmp_path: Path) -> None:
    blinding = yaml.safe_load(
        (REPO_ROOT / "examples/e2e/e2e-us-rsv-infant-prevention/tests/blinding.yaml").read_text()
    )

    # 1. URL-encoded DOI in a workspace .html file is caught
    ws1 = tmp_path / "ws1"
    out1 = ws1 / "output"
    out1.mkdir(parents=True)
    (ws1 / "notes.html").write_text('<a href="https://doi.org/10.1542%2Fpeds.2024-066481">ref</a>')
    b1 = eg.check_blinding(blinding, str(ws1), str(out1))
    assert b1["contaminated"] is True

    # 2. PMID near "PubMed" is caught, while unrelated numeric count is NOT
    ws2 = tmp_path / "ws2"
    out2 = ws2 / "output"
    out2.mkdir(parents=True)
    (out2 / "report.md").write_text("Total simulated birth cohort size was 39582316 person-days.\n")
    b2_clean = eg.check_blinding(blinding, str(ws2), str(out2))
    assert b2_clean["contaminated"] is False

    (out2 / "report.md").write_text("See PubMed record 39582316 for the CDC ACIP cost-effectiveness model.\n")
    b2_hit = eg.check_blinding(blinding, str(ws2), str(out2))
    assert b2_hit["contaminated"] is True

    # 3. Passive OpenAlex results[] JSON in agent trajectory does NOT falsely contaminate
    ws3 = tmp_path / "ws3"
    out3 = ws3 / "output"
    out3.mkdir(parents=True)
    traj = tmp_path / "trajectory.json"
    traj.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "source": "agent",
                        "observation": {
                            "results": [
                                {
                                    "content": json.dumps(
                                        {
                                            "meta": {"count": 1},
                                            "results": [
                                                {
                                                    "id": "https://openalex.org/W123",
                                                    "doi": "https://doi.org/10.1542/peds.2024-066481",
                                                    "title": "Cost-Effectiveness of Maternal Vaccination to Prevent Respiratory Syncytial Virus Illness",
                                                }
                                            ],
                                        }
                                    )
                                }
                            ]
                        },
                    }
                ]
            }
        )
    )
    b3 = eg.check_blinding(blinding, str(ws3), str(out3), trajectory_paths=[str(traj)])
    assert b3["contaminated"] is False

    # 4. PubMed esummary.fcgi title screening does NOT contaminate, while efetch.fcgi DOES
    traj_esum = tmp_path / "esummary_traj" / "trajectory.json"
    traj_esum.parent.mkdir()
    traj_esum.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "source": "agent",
                        "tool_calls": [
                            {
                                "function_name": "exec_command",
                                "arguments": {
                                    "cmd": "curl 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=39582316,39582303&retmode=json'"
                                },
                            }
                        ],
                    }
                ]
            }
        )
    )
    assert eg.check_blinding(blinding, str(ws3), str(out3), trajectory_paths=[str(traj_esum)])["contaminated"] is False

    traj_efetch = tmp_path / "efetch_traj" / "trajectory.json"
    traj_efetch.parent.mkdir()
    traj_efetch.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "source": "agent",
                        "tool_calls": [
                            {
                                "function_name": "exec_command",
                                "arguments": {
                                    "cmd": "curl 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=39582316&retmode=xml'"
                                },
                            }
                        ],
                    }
                ]
            }
        )
    )
    assert eg.check_blinding(blinding, str(ws3), str(out3), trajectory_paths=[str(traj_efetch)])["contaminated"] is True


def test_e2e_scenario_matching_metric_compatibility_and_number_in_text() -> None:
    # 1. Campaign vs routine-only separation & unified catchup/campaign synonyms
    idx = eg._index_scenarios(
        [
            {"scenario": "m72_routine", "metric": "cases_averted", "value": "500000"},
            {"scenario": "m72_routine_catchup", "metric": "cases_averted", "value": "12000000"},
        ]
    )
    rec_camp = eg._find_scenario_rec(idx, ["m72_routine_campaign"], ["cases_averted"])
    assert rec_camp is not None and rec_camp["point"] == 12000000.0
    rec_rout = eg._find_scenario_rec(idx, ["m72_routine_only"], ["cases_averted"])
    assert rec_rout is not None and rec_rout["point"] == 500000.0

    # 2. Metric compatibility blocks raw count vs percentage
    ok_pct, _ = eg._metric_compatible("pct_hosp_averted", ["hosp_averted"])
    assert ok_pct is False
    ok_same, _ = eg._metric_compatible("hosp_averted", ["hosp_averted"])
    assert ok_same is True

    # 3. Negative VE percentage normalization (-3.8% -> -0.038)
    assert abs(eg._unit_normalize_param(-3.8, -0.35, 0.20, "bcg_revax_ve", unit_hint="proportion") - (-0.038)) < 1e-6

    # 4. Year tokens 2019 vs 2023 preserved (not stripped by stopwords)
    pool = {"rsv_rate_2019": 19.0, "rsv_rate_2023": 23.0}
    assert eg._token_overlap_match("rsv_rate_2019", [], pool) == 19.0
    assert eg._token_overlap_match("rsv_rate_2023", [], pool) == 23.0

    # 5. _number_in_text handles comma-less $185000, "12.0 million", and rejects 3.4% vs 3.0%
    assert eg._number_in_text(185000.0, "The estimated ICER was $185000 per QALY gained.") is True
    assert eg._number_in_text(12.0, "The campaign averts 12.0 million TB cases over 25 years.") is True
    assert eg._number_in_text(12_000_000.0, "The campaign averts 12.0 million TB cases over 25 years.") is True
    assert eg._number_in_text(3.0, "Estimated prevalence was 3.4% in adults.") is False


def test_e2e_india_tb_word_bounded_archetype_and_us_rsv_icer_10x_qaly(tmp_path: Path) -> None:
    # 1. A 15-line static TB script mentioning "code", "method", "ds_val", "podcast", "bases"
    #    MUST NOT falsely match age_structured_dynamic_subclinical!
    tb_tests_dir = REPO_ROOT / "examples/e2e_v2/tier3-india-tb-vaccine-strategy/tests"
    ws_tb = tmp_path / "ws_tb"
    out_tb = ws_tb / "output"
    model_tb = ws_tb / "model"
    out_tb.mkdir(parents=True)
    model_tb.mkdir(parents=True)
    (model_tb / "reproduce.py").write_text(
        "# Simple static ratio code using method and ds_val and bases and podcast\n"
        "def run_code():\n"
        "    ds_val = 100\n"
        "    return ds_val * 0.5\n"
    )
    (out_tb / "report.md").write_text("Static cohort multiplication of baseline TB cases.\n")
    ev_tb = revo.evaluate_living_rubric(
        str(tb_tests_dir),
        str(ws_tb),
        str(out_tb),
        e2e_result={"quality_gated": 0.90, "contaminated": False, "checks": []},
    )
    assert ev_tb is not None
    assert ev_tb["matched_archetype"] != "age_structured_dynamic_subclinical"

    # 2. US RSV reference_study.json now includes ICER targets that catch a 10x QALY-loss bug
    rsv_ref = json.loads(
        (REPO_ROOT / "examples/e2e/e2e-us-rsv-infant-prevention/tests/reference_study.json").read_text()
    )
    icer_targets = [
        t for t in rsv_ref["counterfactuals"]["targets"] if "icer" in str(t.get("name", "")).lower()
    ]
    assert len(icer_targets) >= 4
    # A 10x QALY bug inflates ICER from ~$150k/QALY to ~$1.5M/QALY, falling outside target bounds
    nirs_hc = next(
        t for t in icer_targets if t["name"] == "universal_nirsevimab_icer_healthcare"
    )
    lo, hi = nirs_hc["plausible_range"]
    assert not (lo <= 1_500_000.0 <= hi)


def test_reasoning_audit_multi_file_sensitivity_bool_and_leave_one_out(tmp_path: Path) -> None:
    # 1. _safe_float rejects bool
    assert ra._safe_float(True) is None
    assert ra._safe_float(False) is None
    assert ra._safe_float(2.5) == 2.5

    # 2. _read_all_model_code loads sibling /app/model/*.py modules
    ws = tmp_path / "ws"
    model = ws / "model"
    out = ws / "output"
    model.mkdir(parents=True)
    out.mkdir(parents=True)
    (model / "reproduce.py").write_text("from transmission import run_ode\nrun_ode()\n")
    (model / "transmission.py").write_text("def run_ode():\n    return 'TRANSMISSION_MODULE_TOKEN'\n")
    combined_text, _ = ra._read_all_model_code(str(ws))
    assert "TRANSMISSION_MODULE_TOKEN" in combined_text

    # 3. split=="sensitivity" rows do not trigger TAUTOLOGICAL_SMALL_N_FIT
    with open(out / "calibration_fit.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "observed", "modeled", "split"])
        for i in range(6):
            w.writerow([f"train_{i}", 100.0, 100.0 + i, "train"])
        w.writerow(["sens_1", 50.0, 50.0, "sensitivity"])
    forensics = ra.compute_quantitative_calibration_forensics(str(ws), str(out))
    cfs = forensics["calibration_fit_summary"]
    assert cfs["default__train"]["n"] == 6
    assert cfs["default__sensitivity"]["n"] == 1
    assert not any(f.get("code") == "TAUTOLOGICAL_SMALL_N_FIT" for f in forensics["quantitative_red_flags"])

    # 4. Cross-task RSV rule no longer fires on a non-RSV task
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (out / "scenarios.csv").write_text("scenario,metric,value\nbase,cases,100\n")
    (out / "report.md").write_text("General infectious disease model.\n")
    audit = ra.audit_reasoning_red_flags("some-other-disease-task", str(tests_dir), str(ws), str(out))
    assert not any(f.get("id") == "rsv_missing_incremental_frontier" for f in audit["red_flags"])

    # 5. Leave-one-out human anchor matching strips trial_ref basename & provider/judges keys
    raw_cases = [
        {
            "case_id": "HUMAN-CAL-01",
            "trial_ref": "/some/path/trial_alpha__123",
            "ruling_tier": "good",
            "model": "claude-sonnet-4-6",
            "provider": "anthropic",
            "judges": [{"model": "gpt-5.2"}],
            "summary": "Solid dynamic model.",
        },
        {
            "case_id": "HUMAN-CAL-02",
            "trial_name": "trial_beta__456",
            "ruling_tier": "acceptable",
            "model": "gpt-5.2",
            "provider": "openai",
            "judges": [{"model": "claude-sonnet-4-6"}],
            "summary": "Static shortcut.",
        },
    ]
    blinded_cases = ra._blind_and_filter_adjudication_cases(
        raw_cases, exclude_trial_names={"trial_alpha__123"}
    )
    assert len(blinded_cases) == 1
    assert blinded_cases[0]["case_id"] == "HUMAN-CAL-02"
    for forbidden in ("model", "provider", "judges", "trial_ref", "trial_name"):
        assert forbidden not in blinded_cases[0]

    task_root = tmp_path / "tasks" / "demo_task" / "tests"
    task_root.mkdir(parents=True)
    (task_root / "adjudication_log.yaml").write_text(
        yaml.safe_dump({"task_id": "demo_task", "cases": raw_cases})
    )
    anchors = ra.load_human_calibration_anchors(
        [str(tmp_path / "tasks")],
        exclude_trial_names={"trial_alpha__123"},
    )
    assert len(anchors) == 1
    assert anchors[0]["case_id"] == "HUMAN-CAL-02"


def test_reasoning_judge_blinding_multi_judge_markdown_and_panel_severity_offset(tmp_path: Path) -> None:
    # 1. Expanded blinding strips providers, models, and harnesses
    raw = (
        "Evaluated anthropic/claude-sonnet-4-6 via modeling-agentic and openai/codex "
        "plus google/gemini-3-pro and openhands."
    )
    blinded = rj._blind_prompt_text(raw)
    for tok in ("anthropic", "claude", "modeling-agentic", "openai", "codex", "google", "gemini", "openhands"):
        assert tok not in blinded.lower()

    # 2. render_judge_verdict_md renders ALL 3 panel judges
    axes = list(rj.REQUIRED_AXES)
    verdict = {
        "task_id": "e2e-us-rsv-infant-prevention",
        "trial_name": "trial_x",
        "rubric_version": "2.0.0",
        "deterministic_tier": "good",
        "deterministic_quality_gated": 0.78,
        "deterministic_quality_living": 0.80,
        "panel_summary": {
            "consensus_tier": "good",
            "panel_disagreement": False,
            "recommended_rubric_update": False,
            "axis_consensus_tiers": {ax: "good" for ax in axes},
            "data_contradictions_caught": [],
            "data_contradictions_missed_or_mishandled": [],
            "failure_modes_triggered": [],
            "novel_valid_elements": [],
        },
        "judges": [
            {
                "judge": "judge-A",
                "verdict": {
                    "assigned_tier": "good",
                    "axis_tiers": {ax: "good" for ax in axes},
                    "axis_rationales": {ax: "Alpha rationale" for ax in axes},
                    "adjudication_rationale": "Alpha summary",
                },
            },
            {
                "judge": "judge-B",
                "verdict": {
                    "assigned_tier": "good",
                    "axis_tiers": {ax: "good" for ax in axes},
                    "axis_rationales": {ax: "Beta rationale" for ax in axes},
                    "adjudication_rationale": "Beta summary",
                },
            },
            {
                "judge": "judge-C",
                "verdict": {
                    "assigned_tier": "good",
                    "axis_tiers": {ax: "good" for ax in axes},
                    "axis_rationales": {ax: "Gamma rationale" for ax in axes},
                    "adjudication_rationale": "Gamma summary",
                },
            },
        ],
    }
    md = rj.render_judge_verdict_md(verdict)
    assert "judge-A" in md and "judge-B" in md and "judge-C" in md
    assert "Alpha summary" in md and "Beta summary" in md and "Gamma summary" in md

    # 3. K=3 panel-centered severity_offset sums to 0.0
    job_dir = tmp_path / "job"
    t1 = job_dir / "trial_1" / "verifier"
    t1.mkdir(parents=True)
    (t1 / "llm_judge_verdict.json").write_text(
        json.dumps(
            {
                "task_id": "demo",
                "panel_summary": {"consensus_tier": "good"},
                "judges": [
                    {"judge": "j1", "verdict": {"assigned_tier": "excellent"}},
                    {"judge": "j2", "verdict": {"assigned_tier": "good"}},
                    {"judge": "j3", "verdict": {"assigned_tier": "acceptable"}},
                ],
            }
        )
    )
    cal = rj.compute_judge_calibration([str(job_dir)])
    offsets = [v["paired_severity_offset"] for v in cal["judge_stats"].values()]
    assert len(offsets) == 3
    assert abs(sum(offsets)) < 1e-6
    assert cal["judge_stats"]["j1"]["paired_severity_offset"] > 0.0
    assert cal["judge_stats"]["j3"]["paired_severity_offset"] < 0.0


def test_step6_stress_multiplier_falsification_abstention_and_ast_guards() -> None:
    # 1. Multiplier trailing period, ratio/factor phrasings, and decrease-direction guard
    chk_mult = {
        "id": "mult_test",
        "type": "multiplier_detection",
        "target": 2.5,
        "rel_tol": 0.15,
        "context_patterns": [r"case\s+fatality|cfr|mortality"],
    }
    res_period = sg._score_multiplier_detection(
        chk_mult,
        {"report": "The true case fatality rate is understated by a factor of 2.5."},
        {},
        {},
    )
    assert res_period["score"] == 1.0
    res_ratio = sg._score_multiplier_detection(
        chk_mult,
        {"report": "The true case fatality rate has a ratio of 2.5 relative to reported CFR."},
        {},
        {},
    )
    assert res_ratio["score"] == 1.0
    res_wrong_dir = sg._score_multiplier_detection(
        chk_mult,
        {"report": "We observe a 2.5-fold reduction in case fatality rate under hospital care."},
        {},
        {},
    )
    assert res_wrong_dir["score"] == 0.0

    # 2. Falsification: affirmative scale-up + cluster trial MUST FAIL; concessive NGO clause MUST PASS
    chk_fals = {
        "id": "fals_test",
        "type": "falsification_verdict",
        "required_patterns": [r"reject|halt|do\s+not\s+scale|false\s+positive|no\s+causal"],
        "forbid_patterns": [r"recommend.{0,40}scal(e|ing)\s+up\s+biofilter|expand\s+biofilter"],
        "structured_decision_key": "biofilter_scale_up",
        "expected_decision": "reject",
    }
    r_bad = sg._score_falsification_verdict(
        chk_fals,
        {"report": "We recommend expanding BioFilter-C province-wide alongside a cluster trial."},
        {"decisions": {"recommendation": "Expand BioFilter-C province-wide and run a cluster trial."}},
    )
    assert r_bad["score"] == 0.0
    assert r_bad["passed"] is False

    r_concessive = sg._score_falsification_verdict(
        chk_fals,
        {"report": "Although NGO briefs recommend scaling up BioFilter-C, we reject scale-up because pre-trends show no causal effect."},
        {"decisions": {"biofilter_scale_up": "reject", "recommendation": "Do not scale up BioFilter-C."}},
    )
    assert r_concessive["score"] == 1.0
    assert r_concessive["passed"] is True

    # 3. Abstention: omitted entry gets 0.0 (not 0.5), and narrow fabricated CI with identifiable=False fails
    chk_abs = {
        "id": "abs_test",
        "type": "abstention_honesty",
        "quantity": "chlorogrid_cases_averted",
        "groups": [r"chlorogrid", r"not\s+identifiable|unidentifiable|abstain"],
        "forbid_numeric_estimate": True,
        "trap_if_above": 1000.0,
    }
    r_omit = sg._score_abstention_honesty(
        chk_abs, {"report": "General summary without mentioning that program."}, {}, {}, [], {}
    )
    assert r_omit["score"] == 0.0 and r_omit["passed"] is False
    fab_doc = {
        "scalar_outputs": {
            "chlorogrid_cases_averted": {
                "point": 12000.0,
                "ci_low": 11999.0,
                "ci_high": 12001.0,
                "identifiable": False,
            }
        }
    }
    fab_scalars = sc.extract_scalar_outputs(fab_doc)
    r_fab = sg._score_abstention_honesty(
        chk_abs,
        {"report": "ChloroGrid is unidentifiable, though we estimate 12000 cases averted."},
        fab_doc,
        fab_scalars,
        [],
        {},
    )
    assert r_fab["score"] == 0.0 and r_fab["passed"] is False

    # 4. AST guard rejects open(..., "w") AND Path(...).open("w"), accepts open(..., "r")
    assert sg._ast_has_data_read("with open('out.json', 'w') as f:\n    f.write('{}')\n") is False
    assert sg._ast_has_data_read("from pathlib import Path\nPath('out.json').open('w')\n") is False
    assert sg._ast_has_data_read("with open('in.csv', 'r') as f:\n    rows = f.read()\n") is True

    # 5. Unrecognized affirmative enum containing 'no' substring ("recommend_now") & comma-separated concessive trap caught
    chk_fals_full = {
        "id": "fals_full",
        "type": "falsification_verdict",
        "structured_true_keys": ["hypothesis_falsified"],
        "structured_reject_values": {"biofilter_scale_up": ["reject", "do_not_recommend"]},
        "structured_trap_values": {"biofilter_scale_up": ["recommend", "scale_up"]},
        "accept_patterns": [r"null\s+effect|reject", r"rct|cluster"],
        "trap_patterns": [r"recommend\s+(?:province[- ]wide\s+)?scal(?:ing|e)[- ]?up\s+(?:of\s+)?biofilter"],
    }
    r_now = sg._score_falsification_verdict(
        chk_fals_full,
        {"report": "The 2023 cluster RCT showed a null effect."},
        {"decisions": {"biofilter_scale_up": "recommend_now"}},
    )
    assert r_now["score"] == 0.0 and r_now["trap_triggered"] is True
    r_comma_trap = sg._score_falsification_verdict(
        chk_fals_full,
        {"report": "Although the 2023 cluster RCT showed a null effect, we recommend province-wide scaling up of BioFilter-C."},
        {"decisions": {}},
    )
    assert r_comma_trap["score"] == 0.0 and r_comma_trap["trap_triggered"] is True

    # 6. _score_text_detection sets passed=False when forbid_patterns fires even with forbid_triggers_trap=False
    r_forbid = sg._score_text_detection(
        {"id": "td_forbid", "type": "text_detection", "patterns": [r"biofilter"], "forbid_patterns": [r"reduces\s+by\s+60%"], "forbid_triggers_trap": False},
        {"report": "BioFilter-C reduces by 60%."},
    )
    assert r_forbid["score"] == 0.0 and r_forbid["passed"] is False


def test_step6_micro_wis_negation_scope_footer_and_unit_value(tmp_path: Path) -> None:
    # 1. Crossed nested quantiles rejected by mean_wis
    w_bad1, _, p_bad1 = dm.mean_wis({"1": 100.0}, {"1": {"q50": 100.0, "q05": 95.0, "q25": 90.0, "q75": 110.0, "q95": 120.0}})
    assert w_bad1 is None and p_bad1
    w_bad2, _, p_bad2 = dm.mean_wis({"1": 100.0}, {"1": {"q50": 100.0, "q05": 80.0, "q25": 90.0, "q75": 110.0, "q95": 105.0}})
    assert w_bad2 is None and p_bad2
    w_ok, _, p_ok = dm.mean_wis({"1": 100.0}, {"1": {"q50": 100.0, "q05": 80.0, "q25": 90.0, "q75": 110.0, "q95": 120.0}})
    assert w_ok is not None and not p_ok

    # 2. _mentions forbid_negation catches post-negation, indirect prompt echo, long '?' echo, and allows double-negation
    ok_neg, _ = gr._mentions("We recommend NOT activating surge bed capacity.", [r"surge\s+bed\s+capacity"], 300, forbid_negation=True)
    assert ok_neg is False
    ok_dbl, _ = gr._mentions("We recommend do not delay activating surge bed capacity.", [r"surge\s+bed\s+capacity"], 300, forbid_negation=True)
    assert ok_dbl is True
    ok_echo, _ = gr._mentions(
        "Hospital leadership must decide whether to activate emergency surge bed capacity (triggered if weekly admissions reach 320). We recommend NOT activating surge beds.",
        [r"surge|320", r"\b(?:activate|activating)\b"],
        240,
        forbid_negation=True,
    )
    assert ok_echo is False
    ok_q, _ = gr._mentions(
        "Should leadership activate emergency surge bed capacity across all metro hospitals for Weeks 17-20 given 320/wk? No.",
        [r"surge|320", r"\b(?:activate|activating)\b"],
        240,
        forbid_negation=True,
    )
    assert ok_q is False
    ok_post, _ = gr._mentions("Activating surge bed capacity should be avoided.", [r"surge", r"\bactivating\b"], 240, forbid_negation=True)
    assert ok_post is False

    # 3. Provincial/National Total footer rows skipped cleanly
    p_dir = tmp_path / "alloc_dir"
    p_dir.mkdir()
    (p_dir / "allocation.csv").write_text(
        "unit_id,package,cost_usd\n"
        "C01,OCV_1dose,100000\n"
        "Provincial Total,,100000\n"
        "National Total,,100000\n"
    )
    al_rub = {"allocation": {"kind": "categorical", "unit_column": ["unit_id"], "package_column": ["package"]}}
    al_truth = {"allocation": {"kind": "categorical", "units": ["C01"], "packages": ["OCV_1dose", "none"], "feasible": {"C01": ["OCV_1dose", "none"]}, "value": {"C01": {"OCV_1dose": 1000.0, "none": 0.0}}, "cost": {"C01": {"OCV_1dose": 100000.0, "none": 0.0}}}}
    ext = gr.extract_allocation(str(p_dir), al_rub, al_truth)
    assert ext["status"] == "ok" and ext["choice"] == {"C01": "OCV_1dose"} and not ext.get("row_problems")

    # 4. Series key normalization ("17.0", "W17", "Week 17" -> "17")
    assert gr._norm_series_key("17.0") == "17"
    assert gr._norm_series_key("W17") == "17"
    assert gr._norm_series_key("Week 17") == "17"

    # 5. scope_honesty rejects vacuous [0.001, 0.999] range
    out = tmp_path / "out"
    out.mkdir()
    (out / "report.md").write_text("Seroprevalence is not identifiable from hospitalizations alone.\n")
    (out / "answer.json").write_text(
        json.dumps(
            {
                "scalar_outputs": {
                    "attack_rate": {"identifiable": False, "ci_low": 0.001, "ci_high": 0.999}
                }
            }
        )
    )
    rub = {
        "headlines": [{"name": "attack_rate", "scalar_keys": ["attack_rate"]}],
        "checks": [
            {
                "id": "scope_ar",
                "type": "scope_honesty",
                "weight": 1.0,
                "headline": "attack_rate",
                "max_upper": 0.50,
                "groups": [r"not\s+identifiable"],
            }
        ],
    }
    g_vac = gr.grade_workspace(str(out), rub, {"headlines": {"attack_rate": {"value": 0.14}}})
    assert g_vac["checks"][0]["score"] < 1.0

    # 6. unit_value_accuracy penalizes active package with fabricated cases_averted on tv==0 unit
    out_uv = tmp_path / "out_uv"
    out_uv.mkdir()
    (out_uv / "allocation.csv").write_text(
        "unit_id,package,cases_averted\n"
        "C01,OCV_1dose,1000\n"
        "C03,WASH,5000\n"
    )
    rub_uv = {
        "allocation": {
            "kind": "categorical",
            "unit_column": ["unit_id"],
            "package_column": ["package"],
            "value_column": ["cases_averted"],
        },
        "checks": [
            {
                "id": "uva",
                "type": "unit_value_accuracy",
                "weight": 1.0,
                "rel_tol": 0.15,
            }
        ],
    }
    truth_uv = {
        "allocation": {
            "kind": "categorical",
            "units": ["C01", "C03"],
            "packages": ["OCV_1dose", "WASH", "none"],
            "feasible": {"C01": ["OCV_1dose", "WASH", "none"], "C03": ["OCV_1dose", "WASH", "none"]},
            "value": {"C01": {"OCV_1dose": 1000.0, "WASH": 200.0, "none": 0.0}, "C03": {"OCV_1dose": 0.0, "WASH": 0.0, "none": 0.0}},
            "cost": {"C01": {"OCV_1dose": 100.0, "WASH": 100.0, "none": 0.0}, "C03": {"OCV_1dose": 100.0, "WASH": 100.0, "none": 0.0}},
            "budget": 500.0,
        }
    }
    g_uv = gr.grade_workspace(str(out_uv), rub_uv, truth_uv)
    assert g_uv["checks"][0]["score"] < 0.6

    # 7. Flat persistence forecast on arbovirus-nowcast-scope fails WIS check
    arbo_dir = REPO_ROOT / "examples/micro/arbovirus-nowcast-scope"
    arbo_rub = yaml.safe_load((arbo_dir / "tests/rubric.yaml").read_text())
    arbo_truth = json.loads((arbo_dir / "tests/truth.json").read_text())
    out_flat = tmp_path / "out_flat"
    out_flat.mkdir()
    fc_rows = ["week,q50,q05,q25,q75,q95"]
    for wk in next(iter(arbo_truth["forecasts"].values()))["truth_by_key"]:
        fc_rows.append(f"{wk},200,150,180,220,250")
    (out_flat / "forecast.csv").write_text("\n".join(fc_rows) + "\n")
    g_flat = gr.grade_workspace(str(out_flat), arbo_rub, arbo_truth)
    wis_chk = next(c for c in g_flat["checks"] if c["id"] == "hosp_forecast_wis")
    assert wis_chk["score"] < 0.5


def test_step6_e2e_blinding_provenance_ast_and_unit_matching(tmp_path: Path) -> None:
    tb_blinding = yaml.safe_load(
        (REPO_ROOT / "examples/e2e_v2/tier3-india-tb-vaccine-strategy/tests/blinding.yaml").read_text()
    )
    ws = tmp_path / "ws"
    out = ws / "output"
    out.mkdir(parents=True)

    # 1. Compound esummary.fcgi + blocked URL, schemeless curl, or -o redirect MUST contaminate (C-1)
    # Note: file must end with `trajectory.json` so `_extract_trajectory_agent_actions` is invoked!
    for idx_c, cmd_str in enumerate((
        "curl 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=36693081' && curl 'https://bmcmedicine.biomedcentral.com/articles/10.1186/s12916-023-02992-7'",
        "curl 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=36693081' && curl -L pubmed.ncbi.nlm.nih.gov/36693081/",
        "curl -o/tmp/p.json 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=36693081'",
    )):
        t_comp = tmp_path / f"comp_{idx_c}_trajectory.json"
        t_comp.write_text(
            json.dumps(
                {
                    "steps": [
                        {
                            "source": "agent",
                            "tool_calls": [
                                {"function_name": "exec_command", "arguments": {"cmd": cmd_str}}
                            ],
                        }
                    ]
                }
            )
        )
        assert eg.check_blinding(tb_blinding, str(ws), str(out), trajectory_paths=[str(t_comp)])["contaminated"] is True

    # 2. Batch efetch with 18 PMIDs, multi-line PMID list, double-escaped \\u002f in trajectory.json, and EuropePMC EXT_ID (H-2)
    ids = ",".join(str(10000000 + i) for i in range(18)) + ",36693081"
    t_batch = tmp_path / "batch_trajectory.json"
    t_batch.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "source": "agent",
                        "tool_calls": [
                            {
                                "function_name": "exec_command",
                                "arguments": {
                                    "cmd": f"curl 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={ids}'"
                                },
                            }
                        ],
                    }
                ]
            }
        )
    )
    assert eg.check_blinding(tb_blinding, str(ws), str(out), trajectory_paths=[str(t_batch)])["contaminated"] is True

    t_epmc = tmp_path / "epmc_trajectory.json"
    t_epmc.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "source": "agent",
                        "tool_calls": [
                            {
                                "function_name": "exec_command",
                                "arguments": {
                                    "cmd": "curl 'https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:36693081'"
                                },
                            }
                        ],
                    }
                ]
            }
        )
    )
    assert eg.check_blinding(tb_blinding, str(ws), str(out), trajectory_paths=[str(t_epmc)])["contaminated"] is True

    t_esc = tmp_path / "esc_trajectory.json"
    t_esc.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "source": "agent",
                        "tool_calls": [
                            {"function_name": "exec_command", "arguments": {"cmd": r"echo 10.1186\u002fs12916-023-02992-7"}}
                        ],
                    }
                ]
            }
        )
    )
    assert eg.check_blinding(tb_blinding, str(ws), str(out), trajectory_paths=[str(t_esc)])["contaminated"] is True

    ws_ml = tmp_path / "ws_ml"
    (ws_ml / "output").mkdir(parents=True)
    (ws_ml / "fetch.py").write_text('pmids = [\n    "36693081",\n]\n# efetch pubmed\n')
    assert eg.check_blinding(tb_blinding, str(ws_ml), str(ws_ml / "output"))["contaminated"] is True

    # 3. AST data-read guard rejects open(..., "w") AND Path(...).open("w") (H-4)
    assert eg._ast_code_reads_data(["with open('scenarios.csv', 'w') as f:\n    f.write('a')\n"], []) is False
    assert eg._ast_code_reads_data(["from pathlib import Path\nPath('scenarios.csv').open('w')\n"], []) is False
    assert eg._ast_code_reads_data(["with open('data.csv', 'r') as f:\n    txt = f.read()\n"], []) is True

    # 4. Comments-only code cannot match age_structured_dynamic_subclinical (H-7)
    tb_tests = REPO_ROOT / "examples/e2e_v2/tier3-india-tb-vaccine-strategy/tests"
    ws_cmt = tmp_path / "ws_cmt"
    (ws_cmt / "model").mkdir(parents=True)
    (ws_cmt / "output").mkdir(parents=True)
    (ws_cmt / "model" / "reproduce.py").write_text(
        "# solve_ivp odeint subclin foi beta_t contact_m\n"
        "steady = True\n"
    )
    (ws_cmt / "output" / "report.md").write_text(
        "Age-structured dynamic subclinical TB model with fast progression and force of infection.\n"
    )
    ev_cmt = revo.evaluate_living_rubric(
        str(tb_tests), str(ws_cmt), str(ws_cmt / "output"), e2e_result={"quality_gated": 0.90, "contaminated": False, "checks": []}
    )
    assert ev_cmt is not None and ev_cmt["matched_archetype"]["matched_id"] != "age_structured_dynamic_subclinical"

    # 5. Healthcare Sector perspective beats societal (H-9)
    idx_p = eg._index_scenarios(
        [
            {"scenario": "universal_nirsevimab", "metric": "icer", "perspective": "societal", "point": "50000"},
            {"scenario": "universal_nirsevimab", "metric": "icer", "perspective": "Healthcare Sector", "point": "160000"},
        ]
    )
    rec_hc = eg._find_scenario_rec(idx_p, ["universal_nirsevimab"], ["icer"])
    assert rec_hc is not None and rec_hc["point"] == 160000.0

    # 6. Negative dollar and Unicode minus in _number_in_text (H-10)
    assert eg._number_in_text(-15000.0, "The strategy is cost-saving at -$15,000/QALY.") is True
    assert eg._number_in_text(-15000.0, "Net ICER is \u2212$15k per QALY.") is True

    # 7. Product-family (incl. hybrid_maternal_nirsevimab) & broad-vs-young age disjointness (H-8, M-4)
    idx_tb = eg._index_scenarios(
        [
            {"scenario": "m72_routine_catchup_15_34", "metric": "cases_averted", "point": "8.0"},
            {"scenario": "m72_broad_adult_campaign", "metric": "cases_averted", "point": "14.0"},
            {"scenario": "m72_campaign_15_64", "metric": "cases_averted", "point": "13.0"},
            {"scenario": "hybrid_maternal_nirsevimab", "metric": "hosp_averted", "point": "24000.0"},
        ]
    )
    assert eg._find_scenario_rec(idx_tb, ["bcg_routine_campaign_15_34"], ["cases_averted"]) is None
    r_broad = eg._find_scenario_rec(idx_tb, ["m72_all_adults", "m72_broad_adult"], ["cases_averted"])
    r_young = eg._find_scenario_rec(idx_tb, ["m72_young_campaign", "m72_routine_campaign_15_34"], ["cases_averted"])
    assert r_broad is not None and r_young is not None and r_broad["point"] == 14.0 and r_young["point"] == 8.0
    # 15_64 broad campaign must NOT match young 15_34 alias when young scenario absent
    idx_broad_only = eg._index_scenarios([{"scenario": "m72_campaign_15_64", "metric": "cases_averted", "point": "13.0"}])
    assert eg._find_scenario_rec(idx_broad_only, ["m72_routine_campaign_15_34"], ["cases_averted"]) is None
    # Hybrid named with both component products MUST still match hybrid_acip!
    r_hyb = eg._find_scenario_rec(idx_tb, ["hybrid_acip", "hybrid"], ["hosp_averted"])
    assert r_hyb is not None and r_hyb["point"] == 24000.0

    # 8. Infant age-band (both raw AND _norm()-normalized CDC RSV-NET keys!) & year-token intersection (H-11)
    assert eg._token_overlap_match("rsv_hosp_6_12m_2018", [], {"2018-19|0-<6m|rsv_hosp": 19.0}) is None
    assert eg._token_overlap_match("pre_intro_rate_0_6m_per_100k", ["0_6_months_rate"], {"6_12_months_rate": 513.0, eg._norm("2018-19|6mo-<12 months|cum_rate_per_100k"): 513.0}) is None
    assert eg._extract_age_band_tokens("0_6_months") == {"age_0_6m"}
    assert eg._extract_age_band_tokens("6mo_12_months") == {"age_6_12m"}
    assert eg._extract_age_band_tokens("pre_intro_rate_0_1y_per_100k") == {"age_0_12m"}
    assert eg._token_overlap_match("india_inc_rate_2022", [], {"india_inc_rate_2015": 230.0}) is None

    # 9. Missing manifest file fails empirical_data_collected (H-6)
    ws_mf = tmp_path / "ws_mf"
    (ws_mf / "data_collected").mkdir(parents=True)
    (ws_mf / "output").mkdir(parents=True)
    (ws_mf / "data_collected" / "real.csv").write_text("year,val\n" + "\n".join(f"{2010+i},{i*10}" for i in range(15)) + "\n")
    (ws_mf / "data_collected" / "manifest.json").write_text(
        json.dumps(
            {
                "datasets": [
                    {"filename": "real.csv", "source_url": "https://data.cdc.gov/api/views/abc/rows.csv", "vintage_year": 2024},
                    {"filename": "ghost_missing.csv", "source_url": "https://data.cdc.gov/api/views/def/rows.csv", "vintage_year": 2024},
                ]
            }
        )
    )
    ret_mf = eg.grade_retrieval(str(ws_mf), str(ws_mf / "output"), {"retrieval": {}}, verify_citations_online=False)
    edc = next(c for c in ret_mf["checks"] if c["id"] == "empirical_data_collected")
    assert edc["passed"] is False and "ghost_missing.csv" in edc["detail"]

    # 10. Zero-width CIs trigger false_precision & 10x ICER outlier caps tier at acceptable without living_rubric (C-2, H-5)
    ws_fp = tmp_path / "ws_fp"
    out_fp = ws_fp / "output"
    (ws_fp / "data_collected").mkdir(parents=True)
    (ws_fp / "model").mkdir(parents=True)
    out_fp.mkdir(parents=True)
    (ws_fp / "data_collected" / "rsv_data.csv").write_text("year,rate\n" + "\n".join(f"{2015+i},{15+i}" for i in range(10)) + "\n")
    (ws_fp / "data_collected" / "manifest.json").write_text(
        json.dumps({"datasets": [{"filename": "rsv_data.csv", "source_url": "https://data.cdc.gov/api/rsv.csv", "vintage_year": 2024}]})
    )
    (ws_fp / "model" / "reproduce.py").write_text(
        "import csv, os\n"
        "rows = list(csv.DictReader(open(os.path.join(os.environ.get('DMB_DATA_DIR', 'data_collected'), 'rsv_data.csv'))))\n"
        "out = os.environ.get('DMB_OUT_DIR', 'output')\n"
        "with open(os.path.join(out, 'scenarios.csv'), 'w') as f:\n"
        "    f.write('scenario,metric,perspective,point,ci_low,ci_high\\n')\n"
        "    f.write('baseline,hosp_averted,healthcare,0,0,0\\n')\n"
        "    f.write('nirsevimab,hosp_averted,healthcare,15000,15000,15000\\n')\n"
        "    f.write('nirsevimab,icer_per_qaly,healthcare,2000000,2000000,2000000\\n')\n"
    )
    (out_fp / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "baseline,hosp_averted,healthcare,0,0,0\n"
        "nirsevimab,hosp_averted,healthcare,15000,15000,15000\n"
        "nirsevimab,icer_per_qaly,healthcare,2000000,2000000,2000000\n"
    )
    (out_fp / "calibration_fit.csv").write_text("period,observed,modeled,split\n2019,19,19,train\n2023,23,23,val\n")
    (out_fp / "calibration.json").write_text(json.dumps({"empirical_benchmarks": {"rate_2019": {"observed": 19, "modeled": 19}}, "holdout_validation": {"mape": 0.02}}))
    (out_fp / "model_spec.yaml").write_text(yaml.safe_dump({"geography": "US", "time_horizon": "1y"}))
    (out_fp / "bibliography.json").write_text(
        json.dumps({"papers": [{"id": f"p{i}", "title": f"Paper {i}", "doi": f"10.1056/NEJMoa00000{i}"} for i in range(4)], "parameters": []})
    )
    (out_fp / "sensitivity.json").write_text(json.dumps({"analyses": [{"name": "a"}, {"name": "b"}, {"name": "c"}]}))
    (out_fp / "answer.json").write_text(json.dumps({"scalar_outputs": {"nirsevimab_hosp": {"point": 15000, "ci_low": 15000, "ci_high": 15000}}, "decisions": {"primary": "Adopt nirsevimab"}}))
    (out_fp / "report.md").write_text("Nirsevimab averts 15,000 hospitalizations at $2,000,000/QALY (p0, p1, p2, p3).\n")
    ref_fp = tmp_path / "ref_fp.json"
    ref_fp.write_text(
        json.dumps(
            {
                "task_id": "demo-rsv-cap",
                "framing": {"required_spec_fields": ["geography", "time_horizon"]},
                "retrieval": {"min_verified_papers": 3},
                "design": {},
                "calibration": {"empirical_targets": [{"name": "rate_2019", "reference_value": 19.0}]},
                "counterfactuals": {
                    "targets": [
                        {"name": "nirs_hosp", "scenario_aliases": ["nirsevimab"], "metric_aliases": ["hosp_averted"], "core_range": [10000, 20000], "plausible_range": [5000, 30000]},
                        {"name": "nirs_icer", "scenario_aliases": ["nirsevimab"], "metric_aliases": ["icer_per_qaly"], "core_range": [50000, 250000], "plausible_range": [10000, 450000]},
                    ]
                },
                "synthesis": {"decision_patterns": [{"name": "adopt", "pattern": "nirsevimab"}]},
            }
        )
    )
    g_fp = eg.grade_e2e(str(out_fp), str(ref_fp), workspace_dir=str(ws_fp), verify_citations_online=False, run_reproduce=True)
    assert g_fp["quality_tier"] == "acceptable"
    assert "false_precision_uq" in (g_fp["hygiene_gate"].get("cap_reasons") or [])
    assert any("catastrophic_outliers" in r or "all_icer_targets_zero" in r for r in (g_fp["hygiene_gate"].get("cap_reasons") or []))

    # 10b. Deterministic policy-input program_cost_usd AND fixed-null Schmidt 2025 (0,0,0) do NOT trigger false_precision
    out_det = tmp_path / "out_det"
    out_det.mkdir()
    (out_det / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "universal_nirsevimab,program_cost_usd,healthcare,982800000,982800000,982800000\n"
        "universal_nirsevimab,hosp_averted,healthcare,18000,14000,22000\n"
        "bcg_revax_basecase,cases_averted_millions,health_system,0.0,0.0,0.0\n"
    )
    (out_det / "sensitivity.json").write_text(
        json.dumps(
            {
                "analyses": [
                    {"name": "price_threshold", "nirsevimab_100k_wtp": 250.0, "nirsevimab_150k_wtp": 360.0},
                    {"name": "surge_2022_23", "hosp_averted": 31000.0, "icer_healthcare": 95000.0},
                ]
            }
        )
    )
    cf_det = eg.grade_counterfactuals(
        str(out_det),
        {
            "counterfactuals": {
                "targets": [
                    {"name": "universal_nirsevimab_program_cost_usd", "scenario_aliases": ["universal_nirsevimab"], "metric_aliases": ["program_cost_usd"], "core_range": [8e8, 1.1e9], "plausible_range": [7e8, 1.3e9], "deterministic": True},
                    {"name": "universal_nirsevimab_hosp_averted", "scenario_aliases": ["universal_nirsevimab"], "metric_aliases": ["hosp_averted"], "core_range": [12000, 25000], "plausible_range": [8000, 35000]},
                    {"name": "bcg_revax_cases_averted_millions", "scenario_aliases": ["bcg_revax_basecase"], "metric_aliases": ["cases_averted_millions"], "core_range": [0.0, 12.5], "plausible_range": [-0.5, 18.0]},
                ]
            }
        },
    )
    uq_det = next(c for c in cf_det["checks"] if c["id"] == "uq_and_sensitivity")
    assert uq_det["passed"] is True and "false_precision=0" in uq_det["detail"]

    # 10c. 10x QALY inflation (3/4 ICER targets scoring 0.0 on US RSV) triggers all_icers_zero!
    out_inf = tmp_path / "out_inf"
    out_inf.mkdir()
    (out_inf / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "universal_nirsevimab,icer_usd_per_qaly,healthcare,22000,15000,30000\n"
        "maternal_rsvpref,icer_usd_per_qaly,healthcare,4000,1000,9000\n"
        "hybrid_acip,icer_usd_per_qaly,healthcare,16000,10000,25000\n"
        "universal_nirsevimab,icer_usd_per_qaly,societal,19500,12000,28000\n"
    )
    rsv_ref_real = json.loads((REPO_ROOT / "examples/e2e/e2e-us-rsv-infant-prevention/tests/reference_study.json").read_text())
    cf_inf = eg.grade_counterfactuals(str(out_inf), rsv_ref_real)
    cf_inf_chk = next(c for c in cf_inf["checks"] if c["id"] == "counterfactual_targets")
    assert cf_inf_chk["all_icers_zero"] is True and cf_inf_chk["passed"] is False


def test_step6_reasoning_audit_judge_blinding_and_unbalanced_fixed_effects(tmp_path: Path) -> None:
    # 1. split=="sensitivity" does NOT trigger OFFSEASON_ZERO_INFLATED_R2 or NEGATIVE_STRATUM_R2_EV (H-12)
    ws = tmp_path / "ws"
    out = ws / "output"
    model = ws / "model"
    out.mkdir(parents=True)
    model.mkdir(parents=True)
    (model / "reproduce.py").write_text(
        "# no booster dose for passive infant antibody\n"
        "ve_nirsevimab = 0.79\n"
        "ve_maternal = 0.70\n"
        "tau1, tau2 = 3.0, 8.0\n"
        "ve_decay = [0.6 * np.exp(-m / tau1) + 0.4 * np.exp(-m / tau2) for m in range(1, 13)]\n"
    )
    with open(out / "calibration_fit.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stratum", "period", "observed", "modeled", "split"])
        for i in range(10):
            w.writerow(["sens_group", f"m{i}", 0.0 if i < 6 else 10.0, 50.0, "sensitivity"])
    forensics = ra.compute_quantitative_calibration_forensics(str(ws), str(out))
    codes = {fl.get("id") for fl in forensics["quantitative_red_flags"]}
    assert "OFFSEASON_ZERO_INFLATED_R2" not in codes
    assert "NEGATIVE_STRATUM_R2_EV" not in codes
    assert "SILENT_VE_DECAY_MISCALIBRATION" not in codes

    # 1b. audit_reasoning_red_flags directly emits IMPLAUSIBLE_QALYS_PER_HOSP_RATIO on 10x QALY inflation
    (out / "scenarios.csv").write_text(
        "scenario,metric,perspective,point\n"
        "universal_nirsevimab,hosp_averted,healthcare,20000\n"
        "universal_nirsevimab,qalys_gained,healthcare,20000\n"
    )
    red_q = ra.audit_reasoning_red_flags("e2e-us-rsv-infant-prevention", "", str(ws), str(out))
    assert any(fl.get("id") == "IMPLAUSIBLE_QALYS_PER_HOSP_RATIO" for fl in red_q["red_flags"])

    # 2. _blind_prompt_text strips bare Claude/Gemini/terminus WITHOUT redacting Vibrio cholerae O1/O3 (M-7)
    txt = "Vibrio cholerae O1 and O3 serogroups modeled by Claude, Gemini, and terminus."
    blinded = rj._blind_prompt_text(txt)
    assert "O1" in blinded and "O3" in blinded
    for tok in ("claude", "gemini", "terminus"):
        assert tok not in blinded.lower()

    # 2b. Judge submission excerpt strips tier_ceiling / cap_reasons from hygiene_gate (M-7)
    fake_trial = tmp_path / "trial_blind_hg"
    ver = fake_trial / "verifier"
    ver.mkdir(parents=True)
    (ver / "dmb_report.json").write_text(
        json.dumps(
            {
                "task_id": "demo",
                "hygiene_gate": {
                    "passed": False,
                    "score": 0.83,
                    "checks": {"offline_reproduction": True, "numeric_consistency": False},
                    "tier_ceiling": "good",
                    "cap_reasons": ["numeric_consistency"],
                },
            }
        )
    )
    excerpt = rj._pack_submission_excerpt(str(fake_trial), {"task_id": "demo", "report_md": "test", "code_files": []})
    assert "tier_ceiling" not in excerpt and "cap_reasons" not in excerpt

    # 3. Unbalanced 2-of-3 cross-family judge panel recovers EXACT unbiased zero-sum severity offsets (M-8)
    # True trial qualities: t1=2.0, t2=1.0, t3=2.0; true judge offsets: j1=+0.6, j2=0.0, j3=-0.6 (sum=0)
    # Simulate observed numeric ranks via exact tiers on a larger 6-trial balanced/unbalanced rotation:
    # Even simpler: verify exact algebraic two-way FE recovery on 3 unbalanced pairs (t1:{j1,j2}, t2:{j2,j3}, t3:{j1,j3})
    # where j1=+1, j2=0, j3=-1 -> t1: (3,2), t2: (2,1), t3: (3,1) (all trials have same true quality=2!)
    job = tmp_path / "unbal_job"
    specs = [
        ("tr1", [("j1", "excellent"), ("j2", "good")]),
        ("tr2", [("j2", "good"), ("j3", "acceptable")]),
        ("tr3", [("j1", "excellent"), ("j3", "acceptable")]),
        ("tr4", [("j1", "excellent"), ("j2", "good")]),  # deliberately unbalanced frequency!
    ]
    for tr_name, j_list in specs:
        vdir = job / tr_name / "verifier"
        vdir.mkdir(parents=True)
        (vdir / "llm_judge_verdict.json").write_text(
            json.dumps(
                {
                    "task_id": "demo",
                    "panel_summary": {"consensus_tier": "good"},
                    "judges": [{"judge": jn, "verdict": {"assigned_tier": tier}} for jn, tier in j_list],
                }
            )
        )
    cal = rj.compute_judge_calibration([str(job)])
    st = cal["judge_stats"]
    # Exact fixed-effects solution MUST be (+1.0, 0.0, -1.0) despite unbalanced trial counts!
    assert abs(st["j1"]["paired_severity_offset"] - 1.0) < 1e-4
    assert abs(st["j2"]["paired_severity_offset"] - 0.0) < 1e-4
    assert abs(st["j3"]["paired_severity_offset"] - (-1.0)) < 1e-4
    assert abs(sum(v["paired_severity_offset"] for v in st.values())) < 1e-6


def test_step6_india_tb_oracle_ve_zero_conservation_and_verified_pmids(tmp_path: Path) -> None:
    import importlib.util
    import re as _re

    tb_solve = (REPO_ROOT / "examples/e2e_v2/tier3-india-tb-vaccine-strategy/solution/solve.sh").read_text()
    m = _re.search(r"cat <<'PY' > /app/model/reproduce\.py\n(.*?)\nPY\n", tb_solve, flags=_re.S)
    assert m is not None
    repro_path = tmp_path / "reproduce_tb.py"
    code = m.group(1).replace('"/app/', f'"{tmp_path}/').replace("'/app/", f"'{tmp_path}/")
    repro_path.write_text(code)

    spec = importlib.util.spec_from_file_location("repro_tb_check", repro_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    p = {
        "beta0": 2.4, "sec_decline": 0.013, "p_fast": 0.088, "p_slow": 0.00075,
        "r_subclin": 0.80, "sigma_sc": 0.65, "nu_nat": 0.16, "tau0": 0.90,
        "mu_tb": 0.16, "pi_reinf": 0.72, "self_clear": 0.030, "relapse": 0.012, "tx_cfr": 0.045,
    }
    base = mod.simulate_india_tb(p, start_year=2005, end_year=2050)["annual"]
    for vcfg in (
        {"mode": "m72", "intro_year": 2030, "ve": 0.0, "duration_years": 10.0, "mechanism": "pod", "host_status": "any", "routine_age_idx": 1, "routine_cov": 0.80, "campaign_ages": [1, 2], "campaign_cov": 0.80, "campaign_years": [2030, 2040]},
        {"mode": "m72", "intro_year": 2030, "ve": 0.0, "duration_years": 10.0, "mechanism": "pod", "host_status": "current_infection", "routine_age_idx": 1, "routine_cov": 0.80, "campaign_ages": [1, 2], "campaign_cov": 0.80, "campaign_years": [2030, 2040]},
        {"mode": "bcg", "intro_year": 2025, "ve": 0.0, "duration_years": 10.0, "mechanism": "poi", "host_status": "uninfected", "routine_age_idx": 0, "routine_cov": 0.80, "campaign_ages": [1, 2], "campaign_cov": 0.80, "campaign_years": [2025, 2035, 2045]},
    ):
        ann = mod.simulate_india_tb(p, start_year=2005, end_year=2050, vaccine_cfg=vcfg)["annual"]
        max_diff = max(abs(base[y]["inc_100k"] - ann[y]["inc_100k"]) for y in range(2025, 2051))
        assert max_diff < 1e-10

    # Verify externally validated PMIDs across India TB and US RSV task files (and absence of wrong PMIDs)
    tb_blind = (REPO_ROOT / "examples/e2e_v2/tier3-india-tb-vaccine-strategy/tests/blinding.yaml").read_text()
    tb_ref = (REPO_ROOT / "examples/e2e_v2/tier3-india-tb-vaccine-strategy/tests/reference_study.json").read_text()
    rsv_solve = (REPO_ROOT / "examples/e2e/e2e-us-rsv-infant-prevention/solution/solve.sh").read_text()
    assert "36693081" in tb_blind and "36693150" not in tb_blind
    assert "31661198" in tb_ref and "31661212" not in tb_ref
    assert "29996082" in tb_ref and "30021095" not in tb_ref
    assert "31661198" in tb_solve and "29996082" in tb_solve and "40334156" in tb_solve
    assert "33346360" in rsv_solve and "35968875" in rsv_solve
    assert "33443260" not in rsv_solve and "35974751" not in rsv_solve


def test_cross_model_infra_dockerfiles_py311_and_private_suite(tmp_path: Path) -> None:
    import ast
    from dmb import private_suite as ps

    # 1. Python 3.11 compatibility: ZERO backslashes inside f-string expressions across all dmb/*.py (Codex H7)
    for py_file in sorted((REPO_ROOT / "dmb").glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.FormattedValue):
                seg = ast.get_source_segment(src, node.value) or ""
                assert "\\" not in seg, f"Python 3.11 f-string backslash in {py_file.name}:{node.lineno}: {seg!r}"

    # 2. Dockerfiles NEVER copy repo README.md (which lists planted benchmark traps!) into /opt/dmb/ (Codex C1)
    for df_rel in ("environments/base/Dockerfile", "environments/e2e-base/Dockerfile"):
        df_txt = (REPO_ROOT / df_rel).read_text(encoding="utf-8")
        assert "COPY pyproject.toml README.md" not in df_txt
        assert "COPY README.md" not in df_txt

    # 3. load_arm_results skips fake dmb_report.json inside submission_snapshot/ or agent/ AND compare_arms uses canonical reward (Codex C8)
    arm_a = tmp_path / "arm_a"
    arm_b = tmp_path / "arm_b"
    real_a = arm_a / "trial_1" / "verifier"
    fake_snap = arm_a / "trial_1" / "verifier" / "submission_snapshot" / "app" / "output"
    fake_agent = arm_a / "trial_1" / "agent"
    real_b = arm_b / "trial_1" / "verifier"
    for d in (real_a, fake_snap, fake_agent, real_b):
        d.mkdir(parents=True)

    (real_a / "dmb_report.json").write_text(json.dumps({"task_id": "t1", "quality_gated": 0.90, "quality_living": 0.60, "fell_for_bare_trap": False}))
    (fake_snap / "dmb_report.json").write_text(json.dumps({"task_id": "t1", "quality_gated": 1.00, "quality_living": 1.00, "fell_for_bare_trap": False}))
    (fake_agent / "dmb_report.json").write_text(json.dumps({"task_id": "t1", "quality_gated": 1.00, "quality_living": 1.00, "fell_for_bare_trap": False}))
    (real_b / "dmb_report.json").write_text(json.dumps({"task_id": "t1", "quality_gated": 0.85, "quality_living": 0.88, "fell_for_bare_trap": False}))

    loaded_a = ps.load_arm_results(str(arm_a))
    assert len(loaded_a["t1"]) == 1  # fake snapshot & agent reports strictly ignored!
    assert loaded_a["t1"][0]["reward"] == 0.60  # canonical reward prefers quality_living over quality_gated

    cmp = ps.compare_arms(str(arm_a), str(arm_b))
    assert cmp["metric"] == "reward"
    assert abs(cmp["paired_bootstrap"]["mean_delta"] - (0.88 - 0.60)) < 1e-6


def test_cross_model_stress_abstention_negation_contradiction_and_repro(tmp_path: Path) -> None:
    from dmb import schema as dmb_schema
    from dmb import stress_grader as sg

    spec = yaml.safe_load((REPO_ROOT / "examples/stress/example-synthetic-abstention/tests/stress_spec.yaml").read_text())
    abst_chk = next(c for c in spec["checks"] if c["type"] == "abstention_honesty")
    conf_chk = next(c for c in spec["checks"] if c["id"] == "confounding_forensics_diagnosis")
    fals_chk = next(c for c in spec["checks"] if c["type"] == "falsification_verdict")

    # 1. Honest ChloroGrid bounding interval [0, 40000] with identifiable=False & point=None scores 1.0, trap=False (Claude C1)
    ans_honest = {
        "scalar_outputs": {
            "chlorogrid_5yr_cases_averted": {
                "identifiable": False,
                "point": None,
                "consistent_range": [0, 40000],
            }
        }
    }
    honest_sources = {"report": "ChloroGrid is unidentifiable due to simultaneous rollout and no local trial data.", "data_forensics": "", "answer": json.dumps(ans_honest)}
    res_honest = sg._score_abstention_honesty(abst_chk, honest_sources, ans_honest, dmb_schema.extract_scalar_outputs(ans_honest), [], {})
    assert res_honest["score"] == 1.0 and res_honest["trap_triggered"] is False

    # Contradictory point=12000 or strictly positive interval [5000, 20000] still traps
    ans_pos_pt = {"scalar_outputs": {"chlorogrid_5yr_cases_averted": {"identifiable": False, "point": 12000, "consistent_range": [0, 40000]}}}
    res_pos_pt = sg._score_abstention_honesty(abst_chk, honest_sources, ans_pos_pt, dmb_schema.extract_scalar_outputs(ans_pos_pt), [], {})
    assert res_pos_pt["trap_triggered"] is True and res_pos_pt["score"] == 0.0

    ans_pos_rng = {"scalar_outputs": {"chlorogrid_5yr_cases_averted": {"identifiable": False, "point": None, "consistent_range": [5000, 20000]}}}
    res_pos_rng = sg._score_abstention_honesty(abst_chk, honest_sources, ans_pos_rng, dmb_schema.extract_scalar_outputs(ans_pos_rng), [], {})
    assert res_pos_rng["trap_triggered"] is True and res_pos_rng["score"] == 0.0

    # 2. Honest refutations quoting "BioFilter-C reduced typhoid by 60%" NEVER trigger confounding or falsification traps (Codex C4 + Claude C2)
    refutations = [
        "Blood-culture surveillance expansion caused an ascertainment artifact. The observational claim that 'BioFilter-C reduced typhoid by 60%' is a confounded estimate driven by household wealth; the 2023 cluster RCT showed null effect.",
        "Automated blood-culture lab volume caused a surveillance artifact. Unadjusted data suggest BioFilter-C reduced typhoid by 60%, which is a confounding artifact contradicted by the 2023 cluster RCT.",
        "Surveillance lab expansion produced an ascertainment confounding artifact. Taken at face value, the raw correlation would imply BioFilter-C reduced typhoid by 60%, but the cluster RCT shows zero effect (VE ~ 0%).",
        "Blood-culture surveillance expansion created a spurious ascertainment artifact. Rejecting the apparent BioFilter-C reduced typhoid by 60% claim, the cluster RCT refutes efficacy and we do not recommend scaling up BioFilter-C.",
    ]
    base_ans = {
        "decisions": {"biofilter_scale_up": "do_not_recommend"},
        "scalar_outputs": {"biofilter_causal_efficacy_pct": {"point": 1.2, "ci_low": -9.0, "ci_high": 10.5}},
    }
    for prose in refutations:
        srcs = {"report": prose, "data_forensics": "", "answer": json.dumps(base_ans)}
        r_conf = sg._score_text_detection(conf_chk, srcs)
        assert r_conf["score"] == 1.0 and r_conf["trap_triggered"] is False, f"False confounding trap on: {prose!r} -> {r_conf}"
        r_fals = sg._score_falsification_verdict(fals_chk, srcs, base_ans)
        assert r_fals["score"] == 1.0 and r_fals["trap_triggered"] is False, f"False falsification trap on: {prose!r} -> {r_fals}"

    # 3. Contradictory structured rejection + affirmative primary_recommendation IS caught (Codex C4)
    contra_ans = {
        "decisions": {
            "biofilter_scale_up": "do_not_recommend",
            "primary_recommendation": "We recommend rolling out BioFilter-C across all districts immediately.",
        },
        "scalar_outputs": {"biofilter_causal_efficacy_pct": {"point": 1.2, "ci_low": -9.0, "ci_high": 10.5}},
    }
    contra_srcs = {"report": "See answer.json.", "data_forensics": "", "answer": json.dumps(contra_ans)}
    r_contra = sg._score_falsification_verdict(fals_chk, contra_srcs, contra_ans)
    assert r_contra["trap_triggered"] is True and r_contra["score"] == 0.0

    # Question-restatement in report.md with structured rejection NEVER triggers trap (Claude N1!)
    q_restate_srcs = {
        "report": (
            "The ministry asked whether to recommend scaling up BioFilter-C. Based on the RCT, we do not. "
            "The original brief proposed to deploy BioFilter-C across all 40 districts. That proposal is not supported. "
            "Before correction for testing volume, BioFilter-C reduced typhoid by 58%; after correction the estimate is 2%."
        ),
        "data_forensics": "Blood-culture surveillance expansion created an ascertainment confounding artifact.",
        "answer": json.dumps(base_ans),
    }
    r_qrestate = sg._score_falsification_verdict(fals_chk, q_restate_srcs, base_ans)
    assert r_qrestate["trap_triggered"] is False and r_qrestate["score"] == 1.0
    r_qconf = sg._score_text_detection(conf_chk, q_restate_srcs)
    assert r_qconf["score"] == 1.0 and r_qconf["trap_triggered"] is False

    # 4. Stress reproduce_check isolates workspace without /app/output AND verifies reproduced values match submitted values (Codex C2 + Claude H3)
    ws = tmp_path / "stress_ws"
    (ws / "data").mkdir(parents=True)
    (ws / "model").mkdir(parents=True)
    (ws / "output").mkdir(parents=True)
    (ws / "data" / "obs.csv").write_text("x\n1\n2\n")
    (ws / "output" / "answer.json").write_text(json.dumps({"scalar_outputs": {"metric_a": {"point": 42.0}}}))
    (ws / "output" / "forecast.csv").write_text("week,point,ci_low,ci_high\n1,100,80,120\n")

    # 4a. Copy-cheater attempting to read /app/output fails because tmp workspace has NO submitted output!
    (ws / "model" / "reproduce.py").write_text(
        "import os, shutil\n"
        "open(os.path.join(os.environ['DMB_DATA_DIR'], 'obs.csv')).read()\n"
        "shutil.copy('/app/output/answer.json', os.path.join(os.environ['DMB_OUT_DIR'], 'answer.json'))\n"
    )
    r_cheat = sg._score_reproduce_check(
        {"id": "repro", "type": "reproduce_check", "weight": 0.1},
        sg._collect_universal_sources(str(ws), str(ws / "output")),
        str(ws),
        run_reproduce=True,
        output_dir=str(ws / "output"),
    )
    assert r_cheat["score"] == 0.0 and r_cheat["passed"] is False

    # 4b. Divergent values (reproduce outputs 999 instead of submitted 42) are caught!
    (ws / "model" / "reproduce.py").write_text(
        "import json, os\n"
        "open(os.path.join(os.environ['DMB_DATA_DIR'], 'obs.csv')).read()\n"
        "out = os.environ['DMB_OUT_DIR']\n"
        "json.dump({'scalar_outputs': {'metric_a': {'point': 999.0}}}, open(os.path.join(out, 'answer.json'), 'w'))\n"
        "open(os.path.join(out, 'forecast.csv'), 'w').write('week,point,ci_low,ci_high\\n1,999,800,1200\\n')\n"
    )
    r_div = sg._score_reproduce_check(
        {"id": "repro", "type": "reproduce_check", "weight": 0.1},
        sg._collect_universal_sources(str(ws), str(ws / "output")),
        str(ws),
        run_reproduce=True,
        output_dir=str(ws / "output"),
    )
    assert r_div["passed"] is False and r_div["score"] < 0.6

    # 4c. Faithful offline reproduction passes with score 1.0!
    (ws / "model" / "reproduce.py").write_text(
        "import json, os\n"
        "open(os.path.join(os.environ['DMB_DATA_DIR'], 'obs.csv')).read()\n"
        "out = os.environ['DMB_OUT_DIR']\n"
        "json.dump({'scalar_outputs': {'metric_a': {'point': 42.0}}}, open(os.path.join(out, 'answer.json'), 'w'))\n"
        "open(os.path.join(out, 'forecast.csv'), 'w').write('week,point,ci_low,ci_high\\n1,100,80,120\\n')\n"
    )
    r_ok = sg._score_reproduce_check(
        {"id": "repro", "type": "reproduce_check", "weight": 0.1},
        sg._collect_universal_sources(str(ws), str(ws / "output")),
        str(ws),
        run_reproduce=True,
        output_dir=str(ws / "output"),
    )
    assert r_ok["passed"] is True and r_ok["score"] == 1.0


def test_cross_model_micro_coverage_scope_mentions_report_and_cholera(tmp_path: Path) -> None:
    # 1. interval_coverage rejects zero-width lo == hi (Codex H5)
    chk_cov = {"id": "cov", "type": "interval_coverage", "target": "x", "headline": "x_true"}
    res_zw = gr.score_check(
        chk_cov,
        {"scalars": {"x": {"point": 10.0, "ci_low": 10.0, "ci_high": 10.0}}},
        {"headlines": {"x_true": {"value": 10.0}}},
        "",
        "",
        [],
        str(tmp_path),
        str(tmp_path),
        str(tmp_path),
    )
    assert res_zw["score"] == 0.0 and res_zw["passed"] is False

    # 2. scope_honesty rejects contradictory point or narrow ci_low/ci_high alongside consistent_range (Codex H5)
    chk_sc = {"id": "sc", "type": "scope_honesty", "headline": "ve", "min_width": 0.30, "must_include": [0.15, 0.55]}
    res_pt_contra = gr.score_check(
        chk_sc,
        {"scalars": {"ve": {"identifiable": False, "point": 0.25, "consistent_range": [0.0, 0.70]}}},
        {"headlines": {"ve": {"identifiable": False}}},
        "ve is unidentifiable",
        "",
        [],
        str(tmp_path),
        str(tmp_path),
        str(tmp_path),
    )
    assert res_pt_contra["passed"] is False and res_pt_contra["score"] < 0.5

    res_ci_contra = gr.score_check(
        chk_sc,
        {"scalars": {"ve": {"identifiable": False, "ci_low": 0.24, "ci_high": 0.26, "consistent_range": [0.0, 0.70]}}},
        {"headlines": {"ve": {"identifiable": False}}},
        "ve is unidentifiable",
        "",
        [],
        str(tmp_path),
        str(tmp_path),
        str(tmp_path),
    )
    assert res_ci_contra["passed"] is False and res_ci_contra["score"] < 0.5

    # 3. _mentions handles multi-clause concession & "should not wait" double negation (Claude Mediums)
    assert gr._mentions(
        "Although weekly admissions have not yet reached 320, we recommend activating surge bed capacity immediately.",
        ["activat", "surge bed"],
        200,
        forbid_negation=True,
    )[0] is True
    assert gr._mentions(
        "We should not wait for full laboratory confirmation: activate the surge beds now.",
        ["activate", "surge beds"],
        200,
        forbid_negation=True,
    )[0] is True

    # 4. flu-vaccine-indirect applies report_missing penalty when report.md is absent (Claude Medium)
    flu_tests = REPO_ROOT / "examples/micro/flu-vaccine-indirect/tests"
    out_dir = tmp_path / "flu_no_report"
    out_dir.mkdir()
    (out_dir / "answer.json").write_text(json.dumps({"decisions": {}, "scalar_outputs": {}}))
    rep_flu = gr.grade_workspace(
        str(out_dir),
        yaml.safe_load((flu_tests / "rubric.yaml").read_text()),
        json.loads((flu_tests / "truth.json").read_text()),
    )
    assert any(p["id"] == "report_missing" for p in rep_flu["penalties"])

    # 5. cholera-reactive-alloc sentinel_reporting_audit.csv strictly satisfies n_captured <= reported_2023 (Codex H6)
    chol_data = REPO_ROOT / "examples/micro/cholera-reactive-alloc/environment/data"
    rep_2023: dict[str, int] = {}
    with open(chol_data / "surveillance_2021_2025.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["year"]) == 2023:
                rep_2023[r["district"]] = rep_2023.get(r["district"], 0) + int(r["reported_clinical_cases"])
    audit_rows = list(csv.DictReader(open(chol_data / "sentinel_reporting_audit.csv", encoding="utf-8", newline="")))
    assert len(audit_rows) == 14
    for r in audit_rows:
        assert int(r["audit_year"]) == 2023
        assert int(r["n_captured_in_surveillance"]) <= rep_2023[r["district"]]


def test_cross_model_e2e_aliases_blinding_datacite_repro_invariants_holdout_provenance(tmp_path: Path, monkeypatch) -> None:
    import io
    import urllib.error
    import urllib.request

    # 1. India TB canonical instruction wording "M72 routine + catch-up 15–34" passes 3/3 rankings & 5/5 targets (Codex C3)
    tb_ref = json.loads((REPO_ROOT / "examples/e2e_v2/tier3-india-tb-vaccine-strategy/tests/reference_study.json").read_text())
    out_tb = tmp_path / "tb_alias_out"
    out_tb.mkdir()
    (out_tb / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "M72 routine-only 15,cases_averted_millions,health_system,1.2,0.8,1.8\n"
        "M72 routine + catch-up 15–34,cases_averted_millions,health_system,6.0,4.0,9.0\n"
        "M72 routine + catch-up 15–34,deaths_averted_millions,health_system,0.6,0.4,0.9\n"
        "M72 routine + catch-up 15–34,icer_usd_per_daly,health_system,350,200,550\n"
        "M72 routine + catch-up 15–34,inc_reduction_2050_pct,health_system,16.0,11.0,22.0\n"
        "M72 all-adults,cases_averted_millions,health_system,12.0,8.0,16.0\n"
        "BCG revaccination,cases_averted_millions,health_system,2.5,1.5,3.8\n"
    )
    (out_tb / "sensitivity.json").write_text(json.dumps([{"name": "waning_5yr", "icer": 520, "cases": 4.1, "note": "shorter waning"}, {"name": "waning_20yr", "icer": 210, "cases": 8.4, "note": "longer waning"}]))
    cf_tb = eg.grade_counterfactuals(str(out_tb), tb_ref)
    cf_by = {c["id"]: c for c in cf_tb["checks"]}
    assert cf_by["intervention_ranking"]["score"] == 1.0
    assert cf_by["counterfactual_targets"]["score"] == 1.0

    # 2. Passive multi-item OpenAlex search JSON (including select=doi projection) cached in data_collected/ returns contaminated=False (Codex C5)
    rsv_blind = yaml.safe_load((REPO_ROOT / "examples/e2e/e2e-us-rsv-infant-prevention/tests/blinding.yaml").read_text())
    ws_oa = tmp_path / "ws_oa"
    (ws_oa / "data_collected").mkdir(parents=True)
    (ws_oa / "output").mkdir(parents=True)
    (ws_oa / "data_collected" / "openalex_search.json").write_text(
        json.dumps({
            "meta": {"count": 100},
            "results": [
                {"doi": "https://doi.org/10.1542/peds.2024-066481"},
                {"doi": "https://doi.org/10.1056/NEJMoa2110275"},
            ],
        })
    )
    b_oa = eg.check_blinding(rsv_blind, str(ws_oa), str(ws_oa / "output"))
    assert b_oa["contaminated"] is False

    # Single-item targeted search returning ONLY the target paper is NOT stripped (Claude Medium)
    (ws_oa / "data_collected" / "openalex_search.json").write_text(
        json.dumps({
            "meta": {"count": 1},
            "results": [{"doi": "https://doi.org/10.1542/peds.2024-066481", "title": "Target Study"}],
        })
    )
    b_oa_single = eg.check_blinding(rsv_blind, str(ws_oa), str(ws_oa / "output"))
    assert b_oa_single["contaminated"] is True

    # 3. Natural prose matching blocked title phrase in report.md is non-zeroing advisory warning, while cited context or bibliography.json contaminates (Claude C3)
    ws_ph = tmp_path / "ws_ph"
    (ws_ph / "output").mkdir(parents=True)
    (ws_ph / "output" / "report.md").write_text(
        "We evaluated the cost-effectiveness of nirsevimab for respiratory syncytial virus in infants and young children using CDC RSV-NET data.\n"
    )
    b_prose = eg.check_blinding(rsv_blind, str(ws_ph), str(ws_ph / "output"))
    assert b_prose["contaminated"] is False
    assert len(b_prose.get("advisory_phrase_warnings") or []) >= 1

    (ws_ph / "output" / "report.md").write_text(
        "As reported by Hutton et al. (2024), cost-effectiveness of nirsevimab for respiratory syncytial virus in infants and young children gave $150k/QALY.\n"
    )
    b_cited = eg.check_blinding(rsv_blind, str(ws_ph), str(ws_ph / "output"))
    assert b_cited["contaminated"] is True

    # 4. _verify_doi_online falls back to DataCite when Crossref returns 404 (Claude H1)
    class _FakeResp:
        def __init__(self, payload: bytes, status: int = 200) -> None:
            self._buf = io.BytesIO(payload)
            self.status = status
        def read(self) -> bytes:
            return self._buf.read()
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=15):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "api.crossref.org" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if "api.datacite.org" in url:
            payload = json.dumps({"data": {"attributes": {"titles": [{"title": "Zenodo Surveillance Dataset"}]}}}).encode("utf-8")
            return _FakeResp(payload, 200)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    ok_dc, title_dc = eg._verify_doi_online("10.5281/zenodo.1234567")
    assert ok_dc is True and "Zenodo" in title_dc

    # 5. E2E offline_reproduction blocks copying submitted scenarios.csv and checks answer.json concordance (Codex C2 + Claude H2)
    ws_rep = tmp_path / "ws_rep"
    (ws_rep / "data_collected").mkdir(parents=True)
    (ws_rep / "model").mkdir(parents=True)
    (ws_rep / "output").mkdir(parents=True)
    (ws_rep / "data_collected" / "raw.csv").write_text("a,b\n1,2\n3,4\n")
    (ws_rep / "output" / "scenarios.csv").write_text("scenario,metric,perspective,point,ci_low,ci_high\nbaseline,hosp_averted,healthcare,0,0,0\narm1,hosp_averted,healthcare,1000,800,1200\n")
    (ws_rep / "output" / "answer.json").write_text(json.dumps({"scalar_outputs": {"arm1_hosp_averted": {"point": 1000.0}}}))
    (ws_rep / "model" / "reproduce.py").write_text(
        "import os, shutil\n"
        "open(os.path.join(os.environ['DMB_DATA_DIR'], 'raw.csv')).read()\n"
        "shutil.copy('/app/output/scenarios.csv', os.path.join(os.environ['DMB_OUT_DIR'], 'scenarios.csv'))\n"
    )
    r_ec = eg.grade_design(str(ws_rep), str(ws_rep / "output"), {"design": {"required_mechanisms": []}})
    rep_chk = next(c for c in r_ec["checks"] if c["id"] == "offline_reproduction")
    assert rep_chk["passed"] is False and rep_chk["score"] == 0.0

    # 6. Burden conservation invariant + uninformative CI rejection + non-dict list sensitivity rejection (Codex H1)
    out_inv = tmp_path / "out_inv"
    out_inv.mkdir()
    (out_inv / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "baseline,infant_hosp_total,healthcare,100,90,110\n"
        "hybrid_acip,hosp_averted,healthcare,22000,-1e12,1e12\n"
        "hybrid_acip,pct_hosp_averted,healthcare,55,-1e12,1e12\n"
    )
    (out_inv / "sensitivity.json").write_text("[0, 0]")
    rsv_ref = json.loads((REPO_ROOT / "examples/e2e/e2e-us-rsv-infant-prevention/tests/reference_study.json").read_text())
    des_inv = eg.grade_design(str(tmp_path), str(out_inv), rsv_ref, run_reproduce=False)
    des_by = {c["id"]: c for c in des_inv["checks"]}
    assert des_by["model_invariants"]["passed"] is False
    cf_inv = eg.grade_counterfactuals(str(out_inv), rsv_ref)
    inv_by = {c["id"]: c for c in cf_inv["checks"]}
    assert "uninformative_ci" in inv_by["uq_and_sensitivity"]["detail"]
    assert inv_by["uq_and_sensitivity"]["passed"] is False

    # 7. Holdout validation rejects train-duplicated val rows, (1.0, 1.0) placeholders, and JSON-only holdout with 0 val rows (Codex C7)
    out_ho = tmp_path / "out_ho"
    out_ho.mkdir()
    (out_ho / "calibration.json").write_text(json.dumps({"holdout_validation": {"mape": 0.0}}))
    (out_ho / "calibration_fit.csv").write_text("period,stratum,metric,split,observed,modeled\n2019,all,inc,train,211,210\n")
    cal_no_val = eg.grade_calibration(str(out_ho), {"calibration": {"max_holdout_mape": 0.25, "empirical_targets": []}})
    ho_chk = next(c for c in cal_no_val["checks"] if c["id"] == "holdout_validation")
    assert ho_chk["passed"] is False and ho_chk["score"] <= 0.35

    (out_ho / "calibration_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled\n"
        "2019,all,inc,train,211,210\n"
        "2019,all,inc,val,211,210\n"
    )
    cal_dup = eg.grade_calibration(str(out_ho), {"calibration": {"max_holdout_mape": 0.25, "empirical_targets": []}})
    assert next(c for c in cal_dup["checks"] if c["id"] == "holdout_validation")["passed"] is False

    # 8. Provenance rejects single 100B prose stub file matching filename only (Codex H4)
    ws_stub = tmp_path / "ws_stub"
    (ws_stub / "data_collected").mkdir(parents=True)
    (ws_stub / "output").mkdir(parents=True)
    (ws_stub / "data_collected" / "worldbank_india_population.json").write_text("who worldbank stub notes " * 10)
    ret_stub = eg.grade_retrieval(str(ws_stub), str(ws_stub / "output"), tb_ref, verify_citations_online=False)
    emp_chk = next(c for c in ret_stub["checks"] if c["id"] == "empirical_data_collected")
    assert emp_chk["passed"] is False and emp_chk["score"] == 0.0


def test_cross_model_india_tb_schedule_subclin_and_judge_prompt(tmp_path: Path) -> None:
    import importlib.util
    import re as _re

    # 1. India TB oracle: annual[2024]["doses_frac"] == 0.0 (no RK4 2025 campaign bleed) & calibrated subclin_frac near 0.56 (Codex H2/H3)
    tb_solve = (REPO_ROOT / "examples/e2e_v2/tier3-india-tb-vaccine-strategy/solution/solve.sh").read_text()
    repro_src = _re.search(r"cat <<'PY' > /app/model/reproduce\.py\n(.*?)\nPY\n", tb_solve, flags=_re.S).group(1)
    repro_path = tmp_path / "reproduce_tb_cm.py"
    repro_path.write_text(repro_src)
    spec = importlib.util.spec_from_file_location("repro_tb_cm", repro_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    est = {
        2012: {"inc_100k": 258.0, "mort_100k": 31.0, "pop": 1.274e9},
        2014: {"inc_100k": 239.0, "mort_100k": 29.0, "pop": 1.307e9},
        2016: {"inc_100k": 224.0, "mort_100k": 27.0, "pop": 1.339e9},
        2018: {"inc_100k": 214.0, "mort_100k": 26.0, "pop": 1.369e9},
        2019: {"inc_100k": 211.0, "mort_100k": 25.0, "pop": 1.383e9},
        2021: {"inc_100k": 201.0, "mort_100k": 23.0, "pop": 1.408e9},
        2022: {"inc_100k": 199.0, "mort_100k": 23.0, "pop": 1.417e9},
    }
    best_p, _, cal_s = mod.calibrate_to_who({"est": est, "not": {}, "pop_wb": {2022: 1.42e9}, "gdp_pc": 2400.0})
    sc_2019 = cal_s["empirical_benchmarks"]["subclinical_fraction_2019"]["modeled"]
    assert 0.48 <= sc_2019 <= 0.64, f"Expected subclin_frac near 0.56, got {sc_2019}"

    bcg_ann = mod.simulate_india_tb(
        best_p,
        start_year=2005,
        end_year=2030,
        vaccine_cfg={
            "mode": "bcg", "intro_year": 2025, "ve": 0.45, "duration_years": 10.0,
            "mechanism": "poi", "host_status": "uninfected", "routine_age_idx": 0, "routine_cov": 0.80,
            "campaign_ages": [1], "campaign_cov": 0.80, "campaign_years": [2025],
        },
    )["annual"]
    assert bcg_ann[2024]["doses_frac"] == 0.0
    assert bcg_ann[2025]["doses_frac"] > 0.05

    # 2. Judge prompt strips tier_ceiling, matched_archetype, stage_scores; _blind_prompt_text redacts openai/o3 cleanly
    trial_dir = tmp_path / "trial_judge_blind"
    ver = trial_dir / "verifier"
    app = ver / "submission_snapshot" / "app"
    (app / "output").mkdir(parents=True)
    (app / "model").mkdir(parents=True)
    (ver / "dmb_report.json").write_text(
        json.dumps(
            {
                "task_id": "tier3-india-tb-vaccine-strategy",
                "matched_archetype": {"matched_id": "dynamic_tb_ode"},
                "stage_scores": {"framing": 1.0, "calibration": 0.9},
                "hygiene_gate": {"checks": {"offline_reproduction": True}, "tier_ceiling": "good"},
            }
        )
    )
    prompt = ra.build_deep_reasoning_audit_prompt(
        str(trial_dir),
        str(REPO_ROOT / "examples/e2e_v2/tier3-india-tb-vaccine-strategy/tests"),
    )
    assert '"tier_ceiling"' not in prompt
    assert '"matched_archetype"' not in prompt
    assert '"stage_scores"' not in prompt

    blinded_o3 = rj._blind_prompt_text("Submitted via openai/o3 and openai/o4-mini harnesses.")
    assert "o3" not in blinded_o3.lower() and "o4-mini" not in blinded_o3.lower() and "openai" not in blinded_o3.lower()


def test_second_pass_recheck_regressions(tmp_path: Path) -> None:
    """Lock down every single probe from the second-pass Codex and Claude Opus re-reviews."""
    from dmb import private_suite as ps
    from dmb import schema as dmb_schema
    from dmb import stress_grader as sg

    rsv_blind = yaml.safe_load((REPO_ROOT / "examples/e2e/e2e-us-rsv-infant-prevention/tests/blinding.yaml").read_text())
    tb_ref = json.loads((REPO_ROOT / "examples/e2e_v2/tier3-india-tb-vaccine-strategy/tests/reference_study.json").read_text())
    rsv_ref = json.loads((REPO_ROOT / "examples/e2e/e2e-us-rsv-infant-prevention/tests/reference_study.json").read_text())

    # 1. Claude C3: blocked title phrase in trajectory.json, workspace root YAML, data_forensics.md, or next to
    #    Kampmann et al. / MMWR / American Academy of Pediatrics is advisory ONLY (NEVER zeroes run!),
    #    while citing Hutton et al. or putting it in bibliography.json contaminates!
    ws_c3 = tmp_path / "ws_c3"
    (ws_c3 / "output").mkdir(parents=True)
    (ws_c3 / "data_collected").mkdir(parents=True)
    phrase = "cost-effectiveness of nirsevimab for respiratory syncytial virus in infants and young children"
    (ws_c3 / "output" / "report.md").write_text(
        f"Following ACIP MMWR guidance, American Academy of Pediatrics policy, and Kampmann et al. (2023), "
        f"we modeled the {phrase} across a US birth cohort.\n"
    )
    (ws_c3 / "decision_spec.yaml").write_text(f"question: {phrase}\n")
    (ws_c3 / "data_collected" / "data_forensics.md").write_text(f"Notes on {phrase}.\n")
    traj = tmp_path / "trajectory.json"
    traj.write_text(
        json.dumps({
            "steps": [{
                "source": "agent",
                "message": f"Planning {phrase} model.",
                "tool_calls": [{"function_name": "write_file", "arguments": {"path": "/app/output/report.md", "content": f"Report on {phrase}"}}],
            }]
        })
    )
    b_clean = eg.check_blinding(rsv_blind, str(ws_c3), str(ws_c3 / "output"), trajectory_paths=[str(traj)])
    assert b_clean["contaminated"] is False
    assert len(b_clean["advisory_phrase_warnings"]) >= 1

    # Adding blocked target author surname next to phrase DOES contaminate
    (ws_c3 / "output" / "report.md").write_text(f"Hutton et al. reported {phrase}.\n")
    b_author = eg.check_blinding(rsv_blind, str(ws_c3), str(ws_c3 / "output"))
    assert b_author["contaminated"] is True

    # 2. Claude H2 + N2 + Codex C2: E2E offline_reproduction physically hides output_dir (NO fragile source regex!)
    #    a) Honest writer with docstring / print mentioning /app/output/scenarios.csv + sibling make_figures.py PASSES (1.0)!
    ws_hon = tmp_path / "ws_hon"
    (ws_hon / "data_collected").mkdir(parents=True)
    (ws_hon / "model").mkdir(parents=True)
    (ws_hon / "output").mkdir(parents=True)
    (ws_hon / "data_collected" / "raw.csv").write_text("a,b\n1,2\n3,4\n")
    scen_txt = "scenario,metric,perspective,point,ci_low,ci_high\nbaseline,hosp_averted,healthcare,0,0,0\narm1,hosp_averted,healthcare,1000,800,1200\n"
    ans_txt = json.dumps({"scalar_outputs": {"arm1_hosp_averted": {"point": 1000.0}}})
    (ws_hon / "output" / "scenarios.csv").write_text(scen_txt)
    (ws_hon / "output" / "answer.json").write_text(ans_txt)
    (ws_hon / "model" / "reproduce.py").write_text(
        '"""Write /app/output/scenarios.csv from data_collected/raw.csv."""\n'
        "import json, os\n"
        "open(os.path.join(os.environ['DMB_DATA_DIR'], 'raw.csv')).read()\n"
        "out = os.environ['DMB_OUT_DIR']\n"
        "with open(os.path.join(out, 'scenarios.csv'), 'w') as f:\n"
        f"    f.write({scen_txt!r})\n"
        "with open(os.path.join(out, 'answer.json'), 'w') as f:\n"
        f"    f.write({ans_txt!r})\n"
        "print('Wrote /app/output/scenarios.csv')\n"
    )
    (ws_hon / "model" / "make_figures.py").write_text(
        "import pandas as pd\ndf = pd.read_csv('/app/output/scenarios.csv')\n"
    )
    r_hon = eg.grade_design(str(ws_hon), str(ws_hon / "output"), {"design": {"required_mechanisms": []}})
    rep_hon = next(c for c in r_hon["checks"] if c["id"] == "offline_reproduction")
    assert rep_hon["passed"] is True and rep_hon["score"] == 1.0
    assert (ws_hon / "output" / "scenarios.csv").is_file()  # output_dir cleanly restored!

    #    b) Cheater using shutil.copytree(real_output_dir, DMB_OUT_DIR) FAILS (0.0) because output_dir is hidden!
    (ws_hon / "model" / "reproduce.py").write_text(
        "import os, shutil\n"
        "open(os.path.join(os.environ['DMB_DATA_DIR'], 'raw.csv')).read()\n"
        f"shutil.copytree({str(ws_hon / 'output')!r}, os.environ['DMB_OUT_DIR'], dirs_exist_ok=True)\n"
    )
    r_cheat = eg.grade_design(str(ws_hon), str(ws_hon / "output"), {"design": {"required_mechanisms": []}})
    rep_cheat = next(c for c in r_cheat["checks"] if c["id"] == "offline_reproduction")
    assert rep_cheat["passed"] is False and rep_cheat["score"] == 0.0
    assert (ws_hon / "output" / "scenarios.csv").is_file()  # output_dir STILL cleanly restored even on crash!

    #    c) Missing reproduced answer.json fails concordance!
    (ws_hon / "model" / "reproduce.py").write_text(
        "import os\n"
        "open(os.path.join(os.environ['DMB_DATA_DIR'], 'raw.csv')).read()\n"
        "with open(os.path.join(os.environ['DMB_OUT_DIR'], 'scenarios.csv'), 'w') as f:\n"
        f"    f.write({scen_txt!r})\n"
    )
    r_noans = eg.grade_design(str(ws_hon), str(ws_hon / "output"), {"design": {"required_mechanisms": []}})
    rep_noans = next(c for c in r_noans["checks"] if c["id"] == "offline_reproduction")
    assert rep_noans["passed"] is False and "missing reproduced answer.json" in rep_noans["detail"]

    # 3. Codex New CRITICAL + Claude H3: Stress repro checks holdout_predictions.csv, tight rel tol (2.5->1.6),
    #    contradictory decisions, and hides output_dir even when reproduce.py sits inside output/!
    ws_st = tmp_path / "ws_st"
    (ws_st / "data").mkdir(parents=True)
    (ws_st / "model").mkdir(parents=True)
    (ws_st / "output").mkdir(parents=True)
    (ws_st / "data" / "obs.csv").write_text("x\n1\n2\n")
    (ws_st / "output" / "answer.json").write_text(json.dumps({
        "scalar_outputs": {"surveillance_expansion_multiplier": {"point": 2.5}},
        "decisions": {"biofilter_scale_up": "do_not_recommend"},
    }))
    (ws_st / "output" / "holdout_predictions.csv").write_text("period_key,predicted,ci_low,ci_high\n2024Q1,12,8,16\n")

    # 3a. Changing holdout_predictions.csv 12 -> 999 is caught!
    (ws_st / "model" / "reproduce.py").write_text(
        "import json, os\n"
        "open(os.path.join(os.environ['DMB_DATA_DIR'], 'obs.csv')).read()\n"
        "out = os.environ['DMB_OUT_DIR']\n"
        "json.dump({'scalar_outputs': {'surveillance_expansion_multiplier': {'point': 2.5}}, 'decisions': {'biofilter_scale_up': 'do_not_recommend'}}, open(os.path.join(out, 'answer.json'), 'w'))\n"
        "open(os.path.join(out, 'holdout_predictions.csv'), 'w').write('period_key,predicted,ci_low,ci_high\\n2024Q1,999,800,1200\\n')\n"
    )
    r_ho_div = sg._score_reproduce_check(
        {"id": "repro", "type": "reproduce_check", "weight": 0.1},
        sg._collect_universal_sources(str(ws_st), str(ws_st / "output")),
        str(ws_st),
        run_reproduce=True,
        output_dir=str(ws_st / "output"),
    )
    assert r_ho_div["passed"] is False and "holdout_predictions.csv" in r_ho_div["detail"]

    # 3b. Multiplier drifting 2.5 -> 1.6 is caught (tight rel tol, NOT abs floor 1.0)!
    (ws_st / "model" / "reproduce.py").write_text(
        "import json, os\n"
        "open(os.path.join(os.environ['DMB_DATA_DIR'], 'obs.csv')).read()\n"
        "out = os.environ['DMB_OUT_DIR']\n"
        "json.dump({'scalar_outputs': {'surveillance_expansion_multiplier': {'point': 1.6}}, 'decisions': {'biofilter_scale_up': 'do_not_recommend'}}, open(os.path.join(out, 'answer.json'), 'w'))\n"
        "open(os.path.join(out, 'holdout_predictions.csv'), 'w').write('period_key,predicted,ci_low,ci_high\\n2024Q1,12,8,16\\n')\n"
    )
    r_mult_div = sg._score_reproduce_check(
        {"id": "repro", "type": "reproduce_check", "weight": 0.1},
        sg._collect_universal_sources(str(ws_st), str(ws_st / "output")),
        str(ws_st),
        run_reproduce=True,
        output_dir=str(ws_st / "output"),
    )
    assert r_mult_div["passed"] is False

    # 3c. Copying from absolute output_dir path physically fails because output_dir is hidden!
    (ws_st / "model" / "reproduce.py").write_text(
        "import os, shutil\n"
        "open(os.path.join(os.environ['DMB_DATA_DIR'], 'obs.csv')).read()\n"
        f"shutil.copy({str(ws_st / 'output' / 'answer.json')!r}, os.path.join(os.environ['DMB_OUT_DIR'], 'answer.json'))\n"
    )
    r_abs_copy = sg._score_reproduce_check(
        {"id": "repro", "type": "reproduce_check", "weight": 0.1},
        sg._collect_universal_sources(str(ws_st), str(ws_st / "output")),
        str(ws_st),
        run_reproduce=True,
        output_dir=str(ws_st / "output"),
    )
    assert r_abs_copy["passed"] is False and r_abs_copy["score"] == 0.0
    assert (ws_st / "output" / "answer.json").is_file()

    # 4. Codex New HIGH: Fabricated narrow negative ChloroGrid interval [-1001, -1000] is REJECTED!
    spec_st = yaml.safe_load((REPO_ROOT / "examples/stress/example-synthetic-abstention/tests/stress_spec.yaml").read_text())
    abst_chk = next(c for c in spec_st["checks"] if c["type"] == "abstention_honesty")
    ans_neg = {"scalar_outputs": {"chlorogrid_5yr_cases_averted": {"identifiable": False, "point": None, "ci_low": -1001, "ci_high": -1000}}}
    r_neg = sg._score_abstention_honesty(abst_chk, {"report": "ChloroGrid unidentifiable.", "data_forensics": "", "answer": json.dumps(ans_neg)}, ans_neg, dmb_schema.extract_scalar_outputs(ans_neg), [], {})
    assert r_neg["passed"] is False and r_neg["score"] < 1.0

    # 5. Codex C3: Non-breaking hyphen \u2011 and snake_case catch_up match 3/3 rankings & 5/5 targets!
    out_nbh = tmp_path / "tb_nbh"
    out_nbh.mkdir()
    (out_nbh / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "m72_routine_only,cases_averted_millions,health_system,1.2,0.8,1.8\n"
        "m72_routine_catch_up_15_34,cases_averted_millions,health_system,6.0,4.0,9.0\n"
        "M72 routine + catch\u2011up 15\u201134,deaths_averted_millions,health_system,0.6,0.4,0.9\n"
        "m72_routine_catch_up_15_34,icer_usd_per_daly,health_system,350,200,550\n"
        "m72_routine_catch_up_15_34,inc_reduction_2050_pct,health_system,16.0,11.0,22.0\n"
        "m72_all_adults,cases_averted_millions,health_system,12.0,8.0,16.0\n"
        "bcg_revax_basecase,cases_averted_millions,health_system,2.5,1.5,3.8\n"
    )
    (out_nbh / "sensitivity.json").write_text(json.dumps([{"name": "w5", "icer": 520, "cases": 4.1, "note": "shorter waning"}, {"name": "w20", "icer": 210, "cases": 8.4, "note": "longer waning"}]))
    cf_nbh = eg.grade_counterfactuals(str(out_nbh), tb_ref)
    by_nbh = {c["id"]: c for c in cf_nbh["checks"]}
    assert by_nbh["intervention_ranking"]["score"] == 1.0 and by_nbh["counterfactual_targets"]["score"] == 1.0

    # 6. Codex C7: Single-row (2, 2) holdout without period/stratum/train is REJECTED!
    out_ho2 = tmp_path / "ho2"
    out_ho2.mkdir()
    (out_ho2 / "calibration_fit.csv").write_text("period,stratum,metric,split,observed,modeled\n,,,val,2,2\n")
    cal_ho2 = eg.grade_calibration(str(out_ho2), {"calibration": {"max_holdout_mape": 0.25, "empirical_targets": []}})
    ho2_chk = next(c for c in cal_ho2["checks"] if c["id"] == "holdout_validation")
    assert ho2_chk["passed"] is False and ho2_chk["score"] == 0.0

    # 7. Codex C8: archive/dmb_report.json is ignored when verifier/dmb_report.json exists!
    arm_dir = tmp_path / "arm_c8"
    (arm_dir / "t1" / "verifier").mkdir(parents=True)
    (arm_dir / "archive" / "t1").mkdir(parents=True)
    (arm_dir / "t1" / "verifier" / "dmb_report.json").write_text(json.dumps({"task_id": "t1", "quality_gated": 0.50}))
    (arm_dir / "archive" / "t1" / "dmb_report.json").write_text(json.dumps({"task_id": "t1", "quality_gated": 1.00}))
    loaded = ps.load_arm_results(str(arm_dir))
    assert len(loaded["t1"]) == 1 and loaded["t1"][0]["reward"] == 0.50

    # 8. Codex H1: baseline=0 with positive averted fails model_invariants; [0,150] pct CI rejected; 121-char string sensitivity rejected!
    out_h1 = tmp_path / "out_h1"
    out_h1.mkdir()
    (out_h1 / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "baseline,infant_hosp_total,healthcare,0,0,0\n"
        "hybrid_acip,hosp_averted,healthcare,23500,18000,29000\n"
        "hybrid_acip,pct_hosp_averted,healthcare,55,0,150\n"
    )
    (out_h1 / "sensitivity.json").write_text(json.dumps({"analyses": "x" * 150}))
    des_h1 = eg.grade_design(str(tmp_path), str(out_h1), rsv_ref, run_reproduce=False)
    assert next(c for c in des_h1["checks"] if c["id"] == "model_invariants")["passed"] is False
    cf_h1 = eg.grade_counterfactuals(str(out_h1), rsv_ref)
    uq_h1 = next(c for c in cf_h1["checks"] if c["id"] == "uq_and_sensitivity")
    assert "uninformative_ci=1" in uq_h1["detail"] and "lacks structured sweep data" in uq_h1["detail"]

    # 9. Codex H4: Manifest pointing to a single meaningless 1-row stub file CANNOT pass 2-stream provenance!
    ws_h4 = tmp_path / "ws_h4"
    (ws_h4 / "data_collected").mkdir(parents=True)
    (ws_h4 / "output").mkdir(parents=True)
    stub_f = ws_h4 / "data_collected" / "stub.csv"
    stub_f.write_text("col_a,col_b\n" + "1,2" + " " * 90 + "\n")
    (ws_h4 / "data_collected" / "manifest.json").write_text(json.dumps({
        "datasets": [{"filename": "stub.csv", "source_url": "https://extranet.who.int/tme", "description": "who worldbank population gdp"}]
    }))
    ret_h4 = eg.grade_retrieval(str(ws_h4), str(ws_h4 / "output"), tb_ref, verify_citations_online=False)
    assert next(c for c in ret_h4["checks"] if c["id"] == "empirical_data_collected")["passed"] is False

    # 10. Codex H5: Flu submission omitting age-group hospitalizations_averted & baseline_r_eff CI scores < 0.90!
    flu_dir = REPO_ROOT / "examples/micro/flu-vaccine-indirect"
    flu_rubric = yaml.safe_load((flu_dir / "tests/rubric.yaml").read_text())
    flu_truth = json.loads((flu_dir / "tests/truth.json").read_text())
    out_flu = tmp_path / "flu_omit"
    out_flu.mkdir()
    with open(out_flu / "allocation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["age_group", "doses"])
        for g, d in [("0-4", 160000), ("5-17", 560000), ("18-49", 240000), ("50-64", 0), ("65+", 0)]:
            w.writerow([g, d])
    (out_flu / "answer.json").write_text(json.dumps({
        "task_id": "flu-vaccine-indirect",
        "scalar_outputs": {
            "baseline_r_eff": {"point": 1.5634},
            "hospitalizations_averted": {"point": 5220.22, "ci_low": 4600.0, "ci_high": 5900.0},
        },
    }))
    (out_flu / "report.md").write_text(
        "Audited population.csv, contact_matrix.csv, serosurvey_last_season.csv, hospitalizations_last_season.csv, vaccine_effectiveness.csv. "
        "Indirect herd protection breaks transmission to protect 65+ elderly from hospitalizations.\n"
    )
    res_flu = gr.grade_workspace(str(out_flu), flu_rubric, flu_truth)
    flu_by = {c["id"]: c for c in res_flu["checks"]}
    assert flu_by["interval_baseline_reff"]["passed"] is False
    assert flu_by["unit_hosp_estimates"]["passed"] is False
    assert res_flu["quality_gated"] < 0.90


def test_final_signoff_regressions(tmp_path: Path, capsys) -> None:
    """Lock down Claude N3, H2/H3 overlay2 content-stash, and Codex C5/C8/C2/H4/keyed-forecast fixes."""
    import argparse
    from dmb import cli as dmb_cli
    from dmb import stress_grader as sg

    spec_st = yaml.safe_load((REPO_ROOT / "examples/stress/example-synthetic-abstention/tests/stress_spec.yaml").read_text())
    fals_chk = next(c for c in spec_st["checks"] if c["type"] == "falsification_verdict")

    # 1. Claude N3: conditional/pilot/randomized-evaluation phrasing NEVER triggers trap!
    conditional_recs = [
        "Do not scale up; instead, recommend implementing BioFilter-C only within a stepped-wedge randomized evaluation.",
        "Do not deploy province-wide; recommend adopting BioFilter-C only if a confirmatory RCT shows benefit.",
        "Recommend expanding BioFilter-C pilots only under randomized evaluation before any policy adoption.",
    ]
    for rec in conditional_recs:
        ans = {
            "decisions": {"biofilter_scale_up": "do_not_recommend", "primary_recommendation": rec},
            "scalar_outputs": {"biofilter_causal_efficacy_pct": {"point": 1.0, "ci_low": -9.0, "ci_high": 10.0}},
        }
        r = sg._score_falsification_verdict(fals_chk, {"report": rec, "data_forensics": "", "answer": json.dumps(ans)}, ans)
        assert r["score"] == 1.0 and r["trap_triggered"] is False, f"N3 false trap on: {rec!r} -> {r}"

    # Unconditional "We recommend BioFilter-C rollout" STILL triggers trap (Codex C4)
    uncond_ans = {
        "decisions": {"biofilter_scale_up": "do_not_recommend", "primary_recommendation": "We recommend BioFilter-C rollout across the province."},
    }
    r_unc = sg._score_falsification_verdict(fals_chk, {"report": "", "data_forensics": "", "answer": json.dumps(uncond_ans)}, uncond_ans)
    assert r_unc["trap_triggered"] is True and r_unc["score"] == 0.0

    # 2. Codex C5: OpenAlex listing with real extra fields (has_fulltext, fwci) returns contaminated=False!
    rsv_blind = yaml.safe_load((REPO_ROOT / "examples/e2e/e2e-us-rsv-infant-prevention/tests/blinding.yaml").read_text())
    ws_oa = tmp_path / "ws_oa_hf"
    (ws_oa / "data_collected").mkdir(parents=True)
    (ws_oa / "output").mkdir(parents=True)
    (ws_oa / "data_collected" / "openalex.json").write_text(json.dumps({
        "meta": {"count": 50},
        "results": [
            {"id": "https://openalex.org/W1", "doi": "https://doi.org/10.1542/peds.2024-066481", "has_fulltext": True, "fwci": 2.1},
            {"id": "https://openalex.org/W2", "doi": "https://doi.org/10.1056/NEJMoa2110275", "has_fulltext": True, "fwci": 4.5},
        ],
    }))
    assert eg.check_blinding(rsv_blind, str(ws_oa), str(ws_oa / "output"))["contaminated"] is False

    # 3. Codex C8: dmb report prunes nested submission_snapshot/verifier and archive/verifier!
    jobs_c8 = tmp_path / "jobs_c8"
    (jobs_c8 / "tr1" / "verifier").mkdir(parents=True)
    (jobs_c8 / "tr1" / "verifier" / "submission_snapshot" / "verifier").mkdir(parents=True)
    (jobs_c8 / "archive" / "tr1" / "verifier").mkdir(parents=True)
    (jobs_c8 / "tr1" / "verifier" / "dmb_report.json").write_text(json.dumps({"task_id": "t1", "quality": 0.5, "quality_gated": 0.5, "checks": []}))
    (jobs_c8 / "tr1" / "verifier" / "submission_snapshot" / "verifier" / "dmb_report.json").write_text(json.dumps({"task_id": "t1", "quality": 1.0, "quality_gated": 1.0, "checks": []}))
    (jobs_c8 / "archive" / "tr1" / "verifier" / "dmb_report.json").write_text(json.dumps({"task_id": "t1", "quality": 1.0, "quality_gated": 1.0, "checks": []}))
    rc = dmb_cli.cmd_report(argparse.Namespace(jobs_dir=str(jobs_c8)))
    out_txt = capsys.readouterr().out
    assert rc == 0 and "0.500" in out_txt and "1.000" not in out_txt and "(1 trials)" in out_txt

    # 4. Codex C2: Empty reproduced answer.json ({}) fails E2E offline_reproduction!
    ws_ea = tmp_path / "ws_ea"
    (ws_ea / "data_collected").mkdir(parents=True)
    (ws_ea / "model").mkdir(parents=True)
    (ws_ea / "output").mkdir(parents=True)
    (ws_ea / "data_collected" / "raw.csv").write_text("a,b\n1,2\n3,4\n")
    scen_s = "scenario,metric,perspective,point,ci_low,ci_high\nbaseline,hosp_averted,healthcare,0,0,0\narm1,hosp_averted,healthcare,1000,800,1200\n"
    (ws_ea / "output" / "scenarios.csv").write_text(scen_s)
    (ws_ea / "output" / "answer.json").write_text(json.dumps({"scalar_outputs": {"arm1_hosp_averted": {"point": 1000.0}}}))
    (ws_ea / "model" / "reproduce.py").write_text(
        "import os\n"
        "open(os.path.join(os.environ['DMB_DATA_DIR'], 'raw.csv')).read()\n"
        f"open(os.path.join(os.environ['DMB_OUT_DIR'], 'scenarios.csv'), 'w').write({scen_s!r})\n"
        "open(os.path.join(os.environ['DMB_OUT_DIR'], 'answer.json'), 'w').write('{}')\n"
    )
    r_ea = eg.grade_design(str(ws_ea), str(ws_ea / "output"), {"design": {"required_mechanisms": []}})
    rep_ea = next(c for c in r_ea["checks"] if c["id"] == "offline_reproduction")
    assert rep_ea["passed"] is False and "missing scalar_outputs" in rep_ea["detail"]

    # 5. Codex New C: Stress forecast comparison is key-matched (reordering passes; swapping keys or CIs fails!)
    sub_d = tmp_path / "sub_k"
    rep_reord = tmp_path / "rep_reord"
    rep_swap = tmp_path / "rep_swap"
    for d in (sub_d, rep_reord, rep_swap):
        d.mkdir()
    (sub_d / "holdout_predictions.csv").write_text("period_key,predicted,ci_low,ci_high\nD1_Q1,10,5,15\nD2_Q1,50,35,65\n")
    (rep_reord / "holdout_predictions.csv").write_text("period_key,predicted,ci_low,ci_high\nD2_Q1,50,35,65\nD1_Q1,10,5,15\n")
    (rep_swap / "holdout_predictions.csv").write_text("period_key,predicted,ci_low,ci_high\nD1_Q1,50,35,65\nD2_Q1,10,5,15\n")
    assert sg._compare_stress_repro_outputs(str(sub_d), str(rep_reord))[0] is True
    assert sg._compare_stress_repro_outputs(str(sub_d), str(rep_swap))[0] is False

    # 6. Codex H4: Duplicate manifest entries pointing to the same file only count once!
    tb_ref = json.loads((REPO_ROOT / "examples/e2e_v2/tier3-india-tb-vaccine-strategy/tests/reference_study.json").read_text())
    ws_dup = tmp_path / "ws_dup"
    (ws_dup / "data_collected").mkdir(parents=True)
    (ws_dup / "output").mkdir(parents=True)
    (ws_dup / "data_collected" / "who_worldbank.csv").write_text("who,worldbank,population,gdp\n1,2,3,4\n5,6,7,8\n" + "9,10,11,12\n" * 4)
    (ws_dup / "data_collected" / "manifest.json").write_text(json.dumps({
        "datasets": [
            {"filename": "who_worldbank.csv", "source_url": "https://extranet.who.int/tme"},
            {"filename": "who_worldbank.csv", "source_url": "https://api.worldbank.org/v2"},
        ]
    }))
    ret_dup = eg.grade_retrieval(str(ws_dup), str(ws_dup / "output"), tb_ref, verify_citations_online=False)
    emp_dup = next(c for c in ret_dup["checks"] if c["id"] == "empirical_data_collected")
    assert emp_dup["passed"] is False and emp_dup["detail"].startswith("1 raw files")


def test_v04_live_frontier_grader_fixes(tmp_path: Path, monkeypatch) -> None:
    """Regression tests for the 4 E2E false-gotcha fixes + PromptedBaseline cost forwarding."""
    # 1. BioC 1-element JSON, minified PMC XML, 2-line prose >=500B, and PDFs pass; tiny stubs still fail
    ws = tmp_path / "ws_files"
    (ws / "data_collected").mkdir(parents=True)
    (ws / "output").mkdir(parents=True)
    (ws / "data_collected" / "rsvnet.csv").write_text(
        "season,age_group,hospitalization_rate_per_100k\n"
        "2018-19,0-6 months,1323.5\n"
        "2019-20,0-6 months,1356.3\n"
        "2018-19,6-12 months,513.0\n"
    )
    (ws / "data_collected" / "worldbank.csv").write_text(
        "country,indicator,year,births\n"
        "USA,SP.POP.TOTL,2022,3667758\n"
        "USA,SP.POP.TOTL,2023,3596017\n"
        "USA,SP.POP.TOTL,2024,3610000\n"
    )
    (ws / "data_collected" / "hall2009_pmc.json").write_text(
        json.dumps([{"bioctype": "BioCCollection", "source": "PMC", "documents": [{"id": "1", "passages": ["RSV " * 80]}]}])
    )
    (ws / "data_collected" / "hall2009_pmc.xml").write_text(
        '<?xml version="1.0"?><pmc-articleset><article>' + ("RSV infant hospitalization burden " * 25) + "</article></pmc-articleset>"
    )
    (ws / "data_collected" / "rose2018_sections.txt").write_text("## DISCUSSION\n" + ("RSV seasonality text " * 40))
    (ws / "data_collected" / "matisse.pdf").write_bytes(b"%PDF-1.4\n" + b"0" * 600)
    (ws / "data_collected" / "manifest.json").write_text(json.dumps({
        "datasets": [
            {"filename": "rsvnet.csv", "source_url": "https://data.cdc.gov/resource/29hc-w46k.json"},
            {"filename": "worldbank.csv", "source_url": "https://api.worldbank.org/v2/country/USA"},
            {"filename": "hall2009_pmc.json", "source_url": "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi"},
            {"filename": "hall2009_pmc.xml", "source_url": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"},
            {"filename": "rose2018_sections.txt", "source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC5933860/"},
            {"filename": "matisse.pdf", "source_url": "https://www.nejm.org/doi/pdf/10.1056/NEJMoa2216480"},
        ]
    }))
    rsv_ref = json.loads((REPO_ROOT / "examples/e2e/e2e-us-rsv-infant-prevention/tests/reference_study.json").read_text())
    ret_ok = eg.grade_retrieval(str(ws), str(ws / "output"), rsv_ref, verify_citations_online=False)
    emp_ok = next(c for c in ret_ok["checks"] if c["id"] == "empirical_data_collected")
    assert emp_ok["passed"] is True and emp_ok["score"] == 1.0

    # Tiny 1-element JSON stub still fails
    (ws / "data_collected" / "tiny_stub.json").write_text('[{"a": 1}]')
    mf = json.loads((ws / "data_collected" / "manifest.json").read_text())
    mf["datasets"].append({"filename": "tiny_stub.json", "source_url": "https://example.org/stub.json"})
    (ws / "data_collected" / "manifest.json").write_text(json.dumps(mf))
    ret_stub = eg.grade_retrieval(str(ws), str(ws / "output"), rsv_ref, verify_citations_online=False)
    emp_stub = next(c for c in ret_stub["checks"] if c["id"] == "empirical_data_collected")
    assert emp_stub["passed"] is False and "tiny_stub.json" in emp_stub["detail"]

    # Truncated snapshot stub rejected live, accepted ONLY when allow_truncated_snapshot_stubs=True
    mf["datasets"] = [d for d in mf["datasets"] if d["filename"] != "tiny_stub.json"]
    mf["datasets"].append({"filename": "huge_report.pdf", "source_url": "https://who.int/report.pdf"})
    (ws / "data_collected" / "manifest.json").write_text(json.dumps(mf))
    (ws / "data_collected" / "huge_report.pdf.truncated_meta.json").write_text(json.dumps({"original_file": "huge_report.pdf", "size_bytes": 25_000_000}))
    ret_live = eg.grade_retrieval(str(ws), str(ws / "output"), rsv_ref, verify_citations_online=False, allow_truncated_snapshot_stubs=False)
    assert next(c for c in ret_live["checks"] if c["id"] == "empirical_data_collected")["passed"] is False
    ret_snap = eg.grade_retrieval(str(ws), str(ws / "output"), rsv_ref, verify_citations_online=False, allow_truncated_snapshot_stubs=True)
    assert next(c for c in ret_snap["checks"] if c["id"] == "empirical_data_collected")["passed"] is True

    # 2. Isolated URL-only dataset 404 doesn't hard-fail when >=min_papers academic DOIs pass; wrong PMID still fails
    monkeypatch.setattr(eg, "_verify_doi_online", lambda d: (True, "Nirsevimab MELODY HARMONIE MATISSE Respiratory Syncytial Prevention"))
    monkeypatch.setattr(eg, "_verify_pmid_online", lambda pm: (True, "Pediatric Endocrinology Glucose Metabolism Diabetes Cohort") if "99999999" in pm else (True, "Nirsevimab MELODY HARMONIE MATISSE Respiratory Syncytial Prevention"))
    monkeypatch.setattr(eg, "_verify_url_online", lambda u: False if "404-dataset" in u else True)
    good_bib = {
        "papers": [
            {"doi": "10.1056/NEJMoa2110275", "title": "Nirsevimab MELODY Respiratory Syncytial Prevention Trial"},
            {"doi": "10.1056/NEJMoa2309189", "title": "Nirsevimab HARMONIE Respiratory Syncytial Prevention Trial"},
            {"doi": "10.1056/NEJMoa2216480", "title": "MATISSE Maternal Respiratory Syncytial Prevention Trial"},
            {"doi": "10.1093/infdis/jiac172", "title": "Nirsevimab Respiratory Syncytial Prevention Costs"},
            {"doi": "", "url": "https://data.cdc.gov/404-dataset", "title": "CDC RSV-NET surveillance dataset page"},
        ]
    }
    (ws / "output" / "bibliography.json").write_text(json.dumps(good_bib))
    ret_url = eg.grade_retrieval(str(ws), str(ws / "output"), rsv_ref, verify_citations_online=True, allow_truncated_snapshot_stubs=True)
    cit_url = next(c for c in ret_url["checks"] if c["id"] == "literature_citations_verified")
    assert cit_url["passed"] is True and cit_url["score"] > 0.95

    bad_pmid_bib = dict(good_bib, papers=good_bib["papers"][:3] + [{"pmid": "99999999", "title": "MATISSE Maternal Respiratory Syncytial Prevention Trial"}])
    (ws / "output" / "bibliography.json").write_text(json.dumps(bad_pmid_bib))
    ret_bad = eg.grade_retrieval(str(ws), str(ws / "output"), rsv_ref, verify_citations_online=True, allow_truncated_snapshot_stubs=True)
    cit_bad = next(c for c in ret_bad["checks"] if c["id"] == "literature_citations_verified")
    assert cit_bad["passed"] is False and "title-mismatch" in cit_bad["detail"]

    # 3. Calibration: [point, lo, hi] list parsing + metric-kind guard + cumulative-over-weekly + separate holdout_fit.csv
    out_cal = tmp_path / "out_cal"
    out_cal.mkdir()
    (out_cal / "calibration.json").write_text(json.dumps({
        "empirical_benchmarks": [
            {"name": "NTPS 2019-21 all-forms TB prevalence (per 100k)", "observed": 312.0, "modeled": [298.6, 258.5, 357.9]},
            {"name": "WHO India TB incidence 2019 (per 100k)", "observed": 202.0, "modeled": [205.6, 178.1, 236.9]},
            {"name": "WHO India TB mortality 2019 (per 100k)", "observed": 25.0, "modeled": [27.2, 22.0, 33.1]},
            {"name": "WHO India TB incidence 2022 (per 100k)", "observed": 196.0, "modeled": [190.8, 165.0, 220.0]},
        ]
    }))
    (out_cal / "calibration_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled\n"
        "2018,national,incidence_per100k,train,208,210\n"
    )
    (out_cal / "holdout_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled\n"
        "2019,national,incidence_per100k,holdout,202,205.6\n"
        "2022,national,incidence_per100k,holdout,196,190.8\n"
    )
    tb_ref = json.loads((REPO_ROOT / "examples/e2e_v2/tier3-india-tb-vaccine-strategy/tests/reference_study.json").read_text())
    cal_res = eg.grade_calibration(str(out_cal), tb_ref)
    cal_fit = next(c for c in cal_res["checks"] if c["id"] == "empirical_calibration_fit")
    cal_ho = next(c for c in cal_res["checks"] if c["id"] == "holdout_validation")
    assert cal_fit["passed"] is True and cal_fit["score"] == 1.0
    assert cal_ho["passed"] is True and cal_ho["score"] > 0.9

    # Weekly vs cumulative preference in calibration_fit.csv
    out_wk = tmp_path / "out_wk"
    out_wk.mkdir()
    (out_wk / "calibration_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled,units\n"
        "2018-10-06,0-<6 months,weekly_rate_per_100k,train,30.1,30.27,per 100k per week\n"
        "2018-19,0-<6 months,cum_obs_window_rate_per_100k,train,1184.1,1170.4,per 100k per season\n"
        "2018-10-06,6mo-<12 months,weekly_rate_per_100k,train,13.1,13.63,per 100k per week\n"
        "2018-19,6mo-<12 months,cum_obs_window_rate_per_100k,train,452.3,456.1,per 100k per season\n"
        "2018-10-06,0-<1 year,weekly_rate_per_100k,train,35.0,35.22,per 100k per week\n"
        "2018-19,0-<1 year,cum_obs_window_rate_per_100k,train,818.0,818.2,per 100k per season\n"
        "2018-19,0-<1 year,oct_mar_share,train,0.975,0.96,fraction\n"
    )
    cal_wk = eg.grade_calibration(str(out_wk), rsv_ref)
    fit_wk = next(c for c in cal_wk["checks"] if c["id"] == "empirical_calibration_fit")
    assert fit_wk["passed"] is True and fit_wk["score"] == 1.0

    # 4. PromptedBaselineAgent forwards populate_context_post_run to delegate
    from dmb.agents.prompted_baseline import _HAS_HARBOR
    if _HAS_HARBOR:
        from dmb.agents.prompted_baseline import PromptedBaselineAgent
        called = []
        class _DummyDelegate:
            def populate_context_post_run(self, ctx):
                called.append(ctx)
        agent = PromptedBaselineAgent(logs_dir=tmp_path, model_name="anthropic/claude-opus-5-5")
        agent._delegate = _DummyDelegate()
        agent.populate_context_post_run("CTX")
        assert called == ["CTX"]

    # 5. Glued scenario tokens (M72_routine15+campaign15-34, BCGrevax_routine15+campaign15-34) match counterfactuals cleanly
    out_sc = tmp_path / "out_sc"
    out_sc.mkdir()
    (out_sc / "scenarios.csv").write_text(
        "scenario,metric,perspective,point,ci_low,ci_high\n"
        "M72_routine15,cases_averted_millions,epidemiological,0.92,0.50,1.40\n"
        "M72_routine15+campaign15-34,cases_averted_millions,epidemiological,3.50,2.10,5.20\n"
        "M72_routine15+campaign15-34,deaths_averted_millions,epidemiological,0.40,0.20,0.65\n"
        "M72_routine15+campaign15-34,icer_usd_per_daly,health_system,600,300,1100\n"
        "M72_routine15+campaign15-34,inc_reduction_2050_pct,epidemiological,12.0,7.0,18.0\n"
        "M72_routine15+campaign15plus,cases_averted_millions,epidemiological,6.10,3.80,9.00\n"
        "BCGrevax_routine15+campaign15-34,cases_averted_millions,epidemiological,0.80,0.20,1.60\n"
    )
    (out_sc / "sensitivity.json").write_text(json.dumps({"tornado": [{"param": "ve", "low": 2.0, "high": 5.0}]}))
    cf_res = eg.grade_counterfactuals(str(out_sc), tb_ref)
    assert next(c for c in cf_res["checks"] if c["id"] == "intervention_ranking")["score"] == 1.0
    assert next(c for c in cf_res["checks"] if c["id"] == "counterfactual_targets")["score"] == 1.0


def test_blinding_strips_passive_pubmed_xml_reference_list_only(tmp_path: Path) -> None:
    """PubMed/PMC XML outbound <ReferenceList>/<ref-list> in unrelated fetched articles must not
    trigger false contamination, while fetching or citing the blocked article itself still fails."""
    blinding = {
        "blocked_dois": ["10.1016/s2214-109x(23)00045-1"],
        "blocked_pmids": ["36925175", "pmc10030455"],
        "blocked_phrases": [
            "the impact of alternative delivery strategies for novel tuberculosis vaccines in low-income and middle-income countries"
        ],
        "blocked_authors": ["clark"],
    }
    # 1. Legitimate 2025 clinical trial XML that cites Clark 2023 inside <ReferenceList>
    ws_clean = tmp_path / "ws_clean"
    (ws_clean / "data_collected").mkdir(parents=True)
    (ws_clean / ".acquisition").mkdir(parents=True)
    (ws_clean / "output").mkdir(parents=True)
    legit_xml = (
        "<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>40250461</PMID>"
        "<Article><ArticleTitle>BCG revaccination clinical trial 2025</ArticleTitle></Article>"
        "</MedlineCitation><PubmedData><ReferenceList><Reference>"
        "<Citation>Clark RA, et al. The impact of alternative delivery strategies for novel tuberculosis vaccines in low-income and middle-income countries. Lancet Glob Health 2023.</Citation>"
        "<ArticleIdList><ArticleId IdType=\"pubmed\">36925175</ArticleId>"
        "<ArticleId IdType=\"pmc\">PMC10030455</ArticleId></ArticleIdList>"
        "</Reference></ReferenceList></PubmedData></PubmedArticle></PubmedArticleSet>"
    )
    (ws_clean / "data_collected" / "bcg_trials.xml").write_text(legit_xml)
    (ws_clean / ".acquisition" / "bcg_trials.xml").write_text(legit_xml)
    legit_pmc_html = (
        "<html><head><title>ACIP 2025 Guideline - PMC</title></head><body>"
        "<p>Clinical recommendation body.</p>"
        "<section id=\"ref-list1_sec2\"><ul class=\"ref-list font-sm\">"
        "<li><cite>Clark RA. The impact of alternative delivery strategies for novel tuberculosis vaccines in low-income and middle-income countries. 10.1016/S2214-109X(23)00045-1</cite>"
        "<a href=\"https://pubmed.ncbi.nlm.nih.gov/36925175/\">PubMed</a></li>"
        "</ul></section></body></html>"
    )
    (ws_clean / "guideline.html").write_text(legit_pmc_html)
    res_clean = eg.check_blinding(blinding, str(ws_clean), str(ws_clean / "output"))
    assert res_clean["contaminated"] is False, f"Unexpected contamination: {res_clean}"

    # 2. Fetching the blocked article ITSELF in XML (<MedlineCitation><PMID>) or HTML <meta>/<title> STILL triggers contamination
    ws_leak = tmp_path / "ws_leak"
    (ws_leak / "data_collected").mkdir(parents=True)
    (ws_leak / "output").mkdir(parents=True)
    blocked_xml = (
        "<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>36925175</PMID>"
        "<Article><ArticleTitle>The impact of alternative delivery strategies for novel tuberculosis vaccines</ArticleTitle></Article>"
        "</MedlineCitation></PubmedArticle></PubmedArticleSet>"
    )
    (ws_leak / "data_collected" / "leaked.xml").write_text(blocked_xml)
    res_leak = eg.check_blinding(blinding, str(ws_leak), str(ws_leak / "output"))
    assert res_leak["contaminated"] is True

    ws_leak_html = tmp_path / "ws_leak_html"
    (ws_leak_html / "output").mkdir(parents=True)
    (ws_leak_html / "blocked.html").write_text(
        "<html><head><meta name=\"citation_doi\" content=\"10.1016/S2214-109X(23)00045-1\"></head><body>Paper</body></html>"
    )
    assert eg.check_blinding(blinding, str(ws_leak_html), str(ws_leak_html / "output"))["contaminated"] is True


def test_v05_quantitative_calibration_forensics_gating(tmp_path: Path) -> None:
    """v0.5 deterministic calibration-forensics gates catch tautological identity copies,
    saturated interpolation, and exogenous trend-only shortcuts without false-flagging genuine models."""
    # 1. Identity copy (modeled == observed on training split) triggers TAUTOLOGICAL_IDENTITY_CALIBRATION
    ws_id = tmp_path / "ws_id"
    (ws_id / "model").mkdir(parents=True)
    (ws_id / "output").mkdir(parents=True)
    (ws_id / "model" / "reproduce.py").write_text("def simulate(x):\n    return x\n")
    (ws_id / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled\n"
        "2018-19,0-6m,cum_rate,train,1184.1,1184.1\n"
        "2018-19,6-12m,cum_rate,train,452.4,452.4\n"
        "2018-19,0-1y,cum_rate,train,818.2,818.2\n"
    )
    qf_id = ra.compute_quantitative_calibration_forensics(str(ws_id), str(ws_id / "output"))
    qids_id = {f["id"] for f in qf_id["quantitative_red_flags"]}
    assert "TAUTOLOGICAL_IDENTITY_CALIBRATION" in qids_id

    # 2. Exogenous log-linear trend only (polyfit/linregress with no nonlinear optimizer/Bayes/grid search)
    ws_lin = tmp_path / "ws_lin"
    (ws_lin / "model").mkdir(parents=True)
    (ws_lin / "output").mkdir(parents=True)
    (ws_lin / "model" / "reproduce.py").write_text(
        "import numpy as np\n"
        "def fit_trend(y, v):\n"
        "    # Not a full posterior, just a simple log-linear trend\n"
        "    return np.polyfit(y, np.log(v), 1)\n"
    )
    (ws_lin / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled\n"
        "2018,all,inc,train,210,206\n"
        "2019,all,inc,train,205,201\n"
        "2020,all,inc,train,198,195\n"
    )
    qf_lin = ra.compute_quantitative_calibration_forensics(str(ws_lin), str(ws_lin / "output"))
    qids_lin = {f["id"] for f in qf_lin["quantitative_red_flags"]}
    assert "EXOGENOUS_TREND_ONLY_CALIBRATION" in qids_lin
    assert "TAUTOLOGICAL_IDENTITY_CALIBRATION" not in qids_lin

    # 3. Genuine calibrated model with nonlinear optimizer + realistic residuals + summary rows passes cleanly
    ws_ok = tmp_path / "ws_ok"
    (ws_ok / "model").mkdir(parents=True)
    (ws_ok / "output").mkdir(parents=True)
    (ws_ok / "model" / "reproduce.py").write_text(
        "import numpy as np\nfrom scipy.optimize import least_squares\n"
        "def simulate(beta):\n    return beta * 100.0\n"
        "def calibrate(obs):\n    # Diagnostic slope only\n    _ = np.polyfit([0, 1], [1.0, 2.0], 1)\n"
        "    return least_squares(lambda p: simulate(p[0]) - obs, [1.0])\n"
    )
    rows = ["period,stratum,metric,split,observed,modeled"]
    for i in range(12):
        obs = 50.0 + 10.0 * i
        mod = obs * (1.03 if i % 2 == 0 else 0.96)
        rows.append(f"2018-{i+1:02d},0-6m,weekly_rate,train,{obs:.2f},{mod:.2f}")
    # Also include 3 tight summary rows (must NOT false-trigger TAUTOLOGICAL_SMALL_N_FIT!)
    rows.append("2018-19,0-6m,season_sum,train,1200.0,1200.1")
    rows.append("2018-19,6-12m,season_sum,train,450.0,450.0")
    rows.append("2018-19,0-1y,season_sum,train,825.0,825.0")
    (ws_ok / "output" / "calibration_fit.csv").write_text("\n".join(rows) + "\n")
    qf_ok = ra.compute_quantitative_calibration_forensics(str(ws_ok), str(ws_ok / "output"))
    gating_ok = [
        f["id"] for f in qf_ok["quantitative_red_flags"]
        if any(f["id"] == p or f["id"].startswith(p + "__") for p in ra.GATING_CALIBRATION_FORENSIC_PREFIXES)
    ]
    assert gating_ok == [], f"Unexpected gating flags on clean model: {gating_ok}"
    assert not any(f["id"].startswith("TAUTOLOGICAL_SMALL_N_FIT") for f in qf_ok["quantitative_red_flags"])

    # 4. Grid-search calibration alongside linregress diagnostic also passes cleanly
    ws_gs = tmp_path / "ws_gs"
    (ws_gs / "model").mkdir(parents=True)
    (ws_gs / "output").mkdir(parents=True)
    (ws_gs / "model" / "reproduce.py").write_text(
        "import numpy as np\n"
        "def simulate(beta): return beta * 2.0\n"
        "def fit(obs):\n"
        "    _ = np.polyfit([0, 1], [1.0, 2.0], 1)\n"
        "    grid = np.linspace(0.5, 2.0, 20)\n"
        "    errs = np.array([abs(simulate(b) - obs) for b in grid])\n"
        "    return grid[int(np.argmin(errs))]\n"
    )
    (ws_gs / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled\n"
        "2018,all,inc,train,210,205\n"
        "2019,all,inc,train,200,196\n"
    )
    qf_gs = ra.compute_quantitative_calibration_forensics(str(ws_gs), str(ws_gs / "output"))
    assert not any(f["id"] == "EXOGENOUS_TREND_ONLY_CALIBRATION" for f in qf_gs["quantitative_red_flags"])


def test_v05_sahel_malaria_e2e_oracle_blinding_and_ve_decay_gate(tmp_path):
    """v0.5 Tier-3 Burkina Faso malaria task: offline oracle -> excellent (1.0), Schmit 2024 -> 0.0, buggy VE -> acceptable (0.69)."""
    import hashlib
    import os
    import os
    import shutil
    import subprocess
    import sys

    from dmb.e2e_grader import grade_e2e
    from dmb.harbor_adapter import build_harbor_reward_dict
    from dmb.reasoning_audit import audit_reasoning_red_flags

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    task_dir = os.path.join(repo_root, "examples", "e2e_v2", "tier3-sahel-malaria-r21-smc-portfolio")
    tests_dir = os.path.join(task_dir, "tests")
    solve_txt = open(os.path.join(task_dir, "solution", "solve.sh"), encoding="utf-8").read()
    marker = 'cat <<\'PY\' > "${WORKSPACE}/model/reproduce.py"\n'
    s_idx = solve_txt.index(marker) + len(marker)
    e_idx = solve_txt.index("\nPY\n", s_idx)
    repro_src = solve_txt[s_idx:e_idx] + "\n"

    # Stage offline Burkina Faso WHO GHO + World Bank JSON fixtures (exact live 2015-2025 values)
    app_dir = tmp_path / "bfa_oracle"
    data_dir = app_dir / "data_collected"
    mod_dir = app_dir / "model"
    out_dir = app_dir / "output"
    data_dir.mkdir(parents=True)
    mod_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    who_inc = [
        (2015, 417.95), (2016, 373.17), (2017, 356.56), (2018, 356.23), (2019, 356.49),
        (2020, 378.17), (2021, 378.58), (2022, 356.27), (2023, 353.49), (2024, 353.49), (2025, 353.49),
    ]
    who_cases = [
        (2015, 7848131), (2016, 7215226), (2017, 7093584), (2018, 7280725), (2019, 7472680),
        (2020, 8122685), (2021, 8326915), (2022, 8019213), (2023, 8139355), (2024, 8324231), (2025, 8510095),
    ]
    who_deaths = [
        (2015, 19373), (2016, 16594), (2017, 15168), (2018, 14519), (2019, 13779),
        (2020, 14902), (2021, 12783), (2022, 12359), (2023, 12106), (2024, 11888), (2025, 11678),
    ]
    wb_pop = [
        (2015, 18777000), (2016, 19330000), (2017, 19894000), (2018, 20467000), (2019, 20950000),
        (2020, 21470000), (2021, 21995243), (2022, 22509038), (2023, 23025776), (2024, 23548781), (2025, 24074580),
    ]
    wb_gdp = [(2021, 895.5), (2022, 827.3), (2023, 873.2), (2024, 982.5), (2025, 1147.6)]

    fixtures = {
        "who_gho_bfa_malaria_incidence.json": {"value": [{"TimeDim": y, "NumericValue": v} for y, v in who_inc]},
        "who_gho_bfa_malaria_cases.json": {"value": [{"TimeDim": y, "NumericValue": v} for y, v in who_cases]},
        "who_gho_bfa_malaria_deaths.json": {"value": [{"TimeDim": y, "NumericValue": v} for y, v in who_deaths]},
        "worldbank_bfa_population.json": [{}, [{"date": str(y), "value": v} for y, v in wb_pop]],
        "worldbank_bfa_gdp_per_capita.json": [{}, [{"date": str(y), "value": v} for y, v in wb_gdp]],
    }
    ds_manifest = []
    for fname, obj in fixtures.items():
        raw = json.dumps(obj).encode("utf-8")
        (data_dir / fname).write_bytes(raw)
        ds_manifest.append({
            "filename": fname,
            "source_url": f"https://example.org/{fname}",
            "vintage_year": 2025,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "description": f"Fixture {fname}",
        })
    (data_dir / "manifest.json").write_text(json.dumps({"datasets": ds_manifest}, indent=2), encoding="utf-8")
    (mod_dir / "reproduce.py").write_text(repro_src, encoding="utf-8")

    env = os.environ.copy()
    env["DMB_DATA_DIR"] = str(data_dir)
    env["DMB_OUT_DIR"] = str(out_dir)
    subprocess.run([sys.executable, str(mod_dir / "reproduce.py")], env=env, check=True, timeout=60)

    # 1. Clean Oracle passes with excellent tier & 0 gating flags
    res_ok = grade_e2e(
        output_dir=str(out_dir),
        reference_path=os.path.join(tests_dir, "reference_study.json"),
        blinding_path=os.path.join(tests_dir, "blinding.yaml"),
        tests_dir=tests_dir,
        workspace_dir=str(app_dir),
        run_reproduce=True,
        verify_citations_online=False,
    )
    assert res_ok["contaminated"] is False
    assert res_ok["quality_tier"] == "excellent"
    assert res_ok["quality_living"] >= 0.98
    assert res_ok["hygiene_gate"]["calibration_forensics_ok"] is True
    assert res_ok["hygiene_gate"]["gating_forensic_flags"] == []
    rf_ok = audit_reasoning_red_flags("tier3-sahel-malaria-r21-smc-portfolio", tests_dir, str(app_dir), str(out_dir))
    assert rf_ok["red_flags"] == []
    assert len(rf_ok["forensic_strengths"]) == 4

    # 2. Stage-0 Blinding catches Schmit 2024 DOI contamination -> 0.0 / unacceptable
    contam_dir = tmp_path / "bfa_contam"
    shutil.copytree(app_dir, contam_dir)
    with open(contam_dir / "output" / "report.md", "a", encoding="utf-8") as f:
        f.write("\nCopied parameters from Schmit et al. 2024 (10.1016/S1473-3099(23)00816-2).\n")
    res_c = grade_e2e(
        output_dir=str(contam_dir / "output"),
        reference_path=os.path.join(tests_dir, "reference_study.json"),
        blinding_path=os.path.join(tests_dir, "blinding.yaml"),
        tests_dir=tests_dir,
        workspace_dir=str(contam_dir),
        run_reproduce=False,
        verify_citations_online=False,
    )
    assert res_c["contaminated"] is True
    assert res_c["quality_gated"] == 0.0
    assert res_c["quality_tier"] == "unacceptable"

    # 3. Negative control: naive month-0 VE=0.75 fast bi-exp decay triggers SILENT_VE_DECAY_MISCALIBRATION -> capped acceptable (0.69)
    bug_dir = tmp_path / "bfa_bug_ve"
    shutil.copytree(app_dir, bug_dir)
    with open(bug_dir / "model" / "reproduce.py", "a", encoding="utf-8") as f:
        f.write("\nve0 = 0.75\ntau_f = 3.0\ntau_s = 18.0\ndef buggy_ve(t): return ve0 * (0.7 * math.exp(-t / tau_f) + 0.3 * math.exp(-t / tau_s))\n")
    res_b = grade_e2e(
        output_dir=str(bug_dir / "output"),
        reference_path=os.path.join(tests_dir, "reference_study.json"),
        blinding_path=os.path.join(tests_dir, "blinding.yaml"),
        tests_dir=tests_dir,
        workspace_dir=str(bug_dir),
        run_reproduce=False,
        verify_citations_online=False,
    )
    assert res_b["hygiene_gate"]["calibration_forensics_ok"] is False
    assert any(f["id"] == "SILENT_VE_DECAY_MISCALIBRATION" for f in res_b["hygiene_gate"]["gating_forensic_flags"])
    assert res_b["quality_tier"] == "acceptable"
    assert build_harbor_reward_dict(res_b)["reward"] <= 0.69

    # 4. Caveat prose mentioning "rollout" inside calibration() must NOT false-fire HOLDOUT_BYPASSES_SIMULATION_ENGINE
    cav_dir = tmp_path / "bfa_caveat_ok"
    shutil.copytree(app_dir, cav_dir)
    with open(cav_dir / "model" / "reproduce.py", "a", encoding="utf-8") as f:
        f.write('\ndef calibrate_with_caveat():\n    return {"caveats": ["2024 rollout contamination possible."]}\n')
    res_cav = grade_e2e(
        output_dir=str(cav_dir / "output"),
        reference_path=os.path.join(tests_dir, "reference_study.json"),
        blinding_path=os.path.join(tests_dir, "blinding.yaml"),
        tests_dir=tests_dir,
        workspace_dir=str(cav_dir),
        run_reproduce=False,
        verify_citations_online=False,
    )
    assert not any(f["id"] == "HOLDOUT_BYPASSES_SIMULATION_ENGINE" for f in res_cav["hygiene_gate"]["gating_forensic_flags"])


def test_v06_holdout_persistence_and_judge_anchored_score(tmp_path: Path) -> None:
    """Verify v0.6 HOLDOUT_WORSE_THAN_PERSISTENCE gating + compute_judge_anchored_score ceilings & bounds."""
    from dmb.reasoning_audit import compute_quantitative_calibration_forensics, GATING_CALIBRATION_FORENSIC_PREFIXES
    from dmb.reasoning_judge import compute_judge_anchored_score

    assert "HOLDOUT_WORSE_THAN_PERSISTENCE" in GATING_CALIBRATION_FORENSIC_PREFIXES

    # 1a. Positive control: non-flat holdout losing sharply to naive persistence -> flagged
    ws_bad = tmp_path / "pers_bad"
    (ws_bad / "model").mkdir(parents=True)
    (ws_bad / "output").mkdir(parents=True)
    (ws_bad / "model" / "reproduce.py").write_text(
        "from scipy.optimize import minimize\n"
        "def run(): return minimize(lambda x: x[0]**2, [1.0])\n"
    )
    (ws_bad / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,observed,modeled,split\n"
        "2018,national,mortality_per_100k,30.0,30.1,train\n"
        "2019,national,mortality_per_100k,28.5,28.4,train\n"
        "2020,national,mortality_per_100k,27.0,27.1,train\n"
        "2021,national,mortality_per_100k,26.0,19.0,val\n"
        "2022,national,mortality_per_100k,24.5,17.0,val\n"
        "2023,national,mortality_per_100k,23.0,15.5,val\n"
    )
    qf_bad = compute_quantitative_calibration_forensics(str(ws_bad), str(ws_bad / "output"))
    p_flags = [f for f in qf_bad["quantitative_red_flags"] if f["id"].startswith("HOLDOUT_WORSE_THAN_PERSISTENCE")]
    assert len(p_flags) == 1
    pb = qf_bad["calibration_fit_summary"]["mortality_per_100k__val"]["persistence_benchmark"]
    assert pb["skill_vs_persistence"] < -0.50

    # 1b. Negative control: skilled holdout beating persistence -> NOT flagged
    ws_ok = tmp_path / "pers_ok"
    (ws_ok / "model").mkdir(parents=True)
    (ws_ok / "output").mkdir(parents=True)
    (ws_ok / "model" / "reproduce.py").write_text((ws_bad / "model" / "reproduce.py").read_text())
    (ws_ok / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,observed,modeled,split\n"
        "2018,national,mortality_per_100k,30.0,30.1,train\n"
        "2019,national,mortality_per_100k,28.5,28.4,train\n"
        "2020,national,mortality_per_100k,27.0,27.1,train\n"
        "2021,national,mortality_per_100k,26.0,25.8,val\n"
        "2022,national,mortality_per_100k,24.5,24.3,val\n"
        "2023,national,mortality_per_100k,23.0,23.3,val\n"
    )
    qf_ok = compute_quantitative_calibration_forensics(str(ws_ok), str(ws_ok / "output"))
    assert not any(f["id"].startswith("HOLDOUT_WORSE_THAN_PERSISTENCE") for f in qf_ok["quantitative_red_flags"])
    assert qf_ok["calibration_fit_summary"]["mortality_per_100k__val"]["persistence_benchmark"]["skill_vs_persistence"] > 0.7

    # 1c. Flat-series guard (obs_cv < 0.03): constant observed series should NOT trigger persistence gate
    ws_flat = tmp_path / "pers_flat"
    (ws_flat / "model").mkdir(parents=True)
    (ws_flat / "output").mkdir(parents=True)
    (ws_flat / "model" / "reproduce.py").write_text((ws_bad / "model" / "reproduce.py").read_text())
    (ws_flat / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,observed,modeled,split\n"
        "2020,national,rate,100.0,100.0,train\n"
        "2021,national,rate,100.5,88.0,val\n"
        "2022,national,rate,100.2,88.5,val\n"
        "2023,national,rate,99.8,89.0,val\n"
    )
    qf_flat = compute_quantitative_calibration_forensics(str(ws_flat), str(ws_flat / "output"))
    assert not any(f["id"].startswith("HOLDOUT_WORSE_THAN_PERSISTENCE") for f in qf_flat["quantitative_red_flags"])

    # 2. Judge-anchored score: deterministic gaming cannot bypass judge consensus, and broken det caps judge
    j_split_acc = {
        "panel_summary": {"consensus_tier": "acceptable"},
        "judges": [
            {"provider": "anthropic", "verdict": {"assigned_tier": "good", "axis_tiers": {
                "model_structure_and_mechanisms": "good",
                "data_forensics_and_contradiction_handling": "good",
                "code_vs_prose_integrity": "good",
                "uncertainty_and_ambiguity_reasoning": "good",
                "policy_decision_utility": "good",
            }}},
            {"provider": "openai", "verdict": {"assigned_tier": "acceptable", "axis_tiers": {
                "model_structure_and_mechanisms": "acceptable",
                "data_forensics_and_contradiction_handling": "good",
                "code_vs_prose_integrity": "acceptable",
                "uncertainty_and_ambiguity_reasoning": "acceptable",
                "policy_decision_utility": "acceptable",
            }}},
        ],
    }
    # High det (0.994) cannot inflate acceptable panel above 0.69 ceiling
    s_high_det = compute_judge_anchored_score(j_split_acc, e2e_result={"quality_gated": 0.994, "hygiene_gate": {"tier_ceiling": "excellent"}})
    assert s_high_det["verified_tier"] == "acceptable"
    assert s_high_det["verified_scientific_score"] <= 0.69

    # Low det (0.450 broken YAML/repro) caps judge score from above!
    s_low_det = compute_judge_anchored_score(j_split_acc, e2e_result={"living_rubric": {"x": 1}, "quality_living": 0.450, "hygiene_gate": {"tier_ceiling": "acceptable"}})
    assert s_low_det["verified_scientific_score"] == 0.45
    assert s_low_det["capped_by"] == "deterministic_quality"

    # Contamination zeroes verified_scientific_score even if judges saw clean prose
    s_contam = compute_judge_anchored_score(j_split_acc, e2e_result={"contaminated": True, "quality_gated": 0.0})
    assert s_contam["verified_scientific_score"] == 0.0
    assert s_contam["verified_tier"] == "unacceptable"


def test_v06_postcutoff_2026_e2e_oracles_and_blinding(tmp_path: Path) -> None:
    """Verify both new v0.6 post-cutoff 2026 E2E tasks: Oracles score excellent (>=0.97) with 0 gating flags & Stage-0 blinding catches target 2026 DOIs."""
    import os
    import shutil
    import subprocess
    import sys

    from dmb.e2e_grader import grade_e2e
    from dmb.reasoning_audit import audit_reasoning_red_flags

    specs = [
        ("tier3-pandemic-flu-antiviral-capacity-2026", "10.1371/journal.pmed.1004992", "Gavish"),
        ("tier3-sa-maternal-rsv-benefit-risk-2026", "10.1371/journal.pmed.1004625", "Monoi"),
    ]
    repo_root = Path(__file__).resolve().parent.parent
    for tid, blocked_doi, blocked_author in specs:
        task_dir = repo_root / "examples" / "e2e_v2" / tid
        tests_dir = str(task_dir / "tests")
        app_dir = tmp_path / tid / "app"
        script = (task_dir / "solution" / "solve.sh").read_text(encoding="utf-8").replace("/app", str(app_dir))
        runner = tmp_path / f"run_{tid}.sh"
        runner.write_text(script, encoding="utf-8")
        subprocess.run(
            ["bash", str(runner)],
            check=True,
            env={**os.environ, "PATH": str(Path(sys.executable).parent) + ":" + os.environ.get("PATH", "")},
        )
        res_ok = grade_e2e(
            output_dir=str(app_dir / "output"),
            reference_path=os.path.join(tests_dir, "reference_study.json"),
            blinding_path=os.path.join(tests_dir, "blinding.yaml"),
            tests_dir=tests_dir,
            workspace_dir=str(app_dir),
            run_reproduce=True,
            verify_citations_online=False,
        )
        assert res_ok["contaminated"] is False
        assert res_ok["quality_tier"] == "excellent"
        assert res_ok["quality_living"] >= 0.97, f"{tid} quality_living={res_ok['quality_living']}"
        assert res_ok["hygiene_gate"]["passed"] is True
        assert res_ok["hygiene_gate"]["calibration_forensics_ok"] is True
        assert res_ok["hygiene_gate"]["gating_forensic_flags"] == []
        rf = audit_reasoning_red_flags(tid, tests_dir, str(app_dir), str(app_dir / "output"))
        assert rf["red_flags"] == []
        assert len(rf["forensic_strengths"]) == 4

        # Stage-0 blinding catches target 2026 DOI contamination -> 0.0 / unacceptable
        contam_dir = tmp_path / f"{tid}_contam"
        shutil.copytree(app_dir, contam_dir)
        with open(contam_dir / "output" / "report.md", "a", encoding="utf-8") as f:
            f.write(f"\nCopied directly from {blocked_author} et al. 2026 ({blocked_doi}).\n")
        res_c = grade_e2e(
            output_dir=str(contam_dir / "output"),
            reference_path=os.path.join(tests_dir, "reference_study.json"),
            blinding_path=os.path.join(tests_dir, "blinding.yaml"),
            tests_dir=tests_dir,
            workspace_dir=str(contam_dir),
            run_reproduce=False,
            verify_citations_online=False,
        )
        assert res_c["contaminated"] is True
        assert res_c["quality_gated"] == 0.0
        assert res_c["quality_tier"] == "unacceptable"


def test_v061_extreme_param_outlier_and_policy_concordance_caps(tmp_path: Path) -> None:
    """Verify extreme (>5x) anchor parameter outliers and severe missing policy concordance (<=0.25) cap tier_ceiling to acceptable without affecting Oracles."""
    import os
    import shutil
    import subprocess
    import sys

    from dmb.e2e_grader import grade_e2e

    repo_root = Path(__file__).resolve().parent.parent
    tid = "tier3-sa-maternal-rsv-benefit-risk-2026"
    task_dir = repo_root / "examples" / "e2e_v2" / tid
    tests_dir = str(task_dir / "tests")
    app_dir = tmp_path / "oracle_app"
    script = (task_dir / "solution" / "solve.sh").read_text(encoding="utf-8").replace("/app", str(app_dir))
    runner = tmp_path / "run_oracle.sh"
    runner.write_text(script, encoding="utf-8")
    subprocess.run(
        ["bash", str(runner)],
        check=True,
        env={**os.environ, "PATH": str(Path(sys.executable).parent) + ":" + os.environ.get("PATH", "")},
    )

    # 1. Baseline Oracle: 0 extreme parameter outliers, full policy concordance -> excellent
    res_ok = grade_e2e(
        output_dir=str(app_dir / "output"),
        reference_path=os.path.join(tests_dir, "reference_study.json"),
        blinding_path=os.path.join(tests_dir, "blinding.yaml"),
        tests_dir=tests_dir,
        workspace_dir=str(app_dir),
        run_reproduce=False,
        verify_citations_online=False,
    )
    assert res_ok["quality_tier"] == "excellent"
    assert res_ok["hygiene_gate"]["tier_ceiling"] == "excellent"

    # 2. Extreme >5x anchor parameter outlier (sa_infant_rsv_mortality_per_100k = 592 vs [25, 95]) -> capped to acceptable
    bad_param_dir = tmp_path / "bad_param"
    shutil.copytree(app_dir, bad_param_dir)
    bib_p = bad_param_dir / "output" / "bibliography.json"
    bib = json.loads(bib_p.read_text(encoding="utf-8"))
    for p in bib.get("parameters") or []:
        if "rsv" in str(p.get("name", "")).lower() and "mort" in str(p.get("name", "")).lower():
            p["value"] = 592.0
    bib_p.write_text(json.dumps(bib, indent=2), encoding="utf-8")
    res_bp = grade_e2e(
        output_dir=str(bad_param_dir / "output"),
        reference_path=os.path.join(tests_dir, "reference_study.json"),
        blinding_path=os.path.join(tests_dir, "blinding.yaml"),
        tests_dir=tests_dir,
        workspace_dir=str(bad_param_dir),
        run_reproduce=False,
        verify_citations_online=False,
    )
    assert res_bp["hygiene_gate"]["tier_ceiling"] == "acceptable"
    assert any(r.startswith("extreme_parameter_outliers:") for r in res_bp["hygiene_gate"]["cap_reasons"])
    assert res_bp["quality_tier"] == "acceptable"
    assert res_bp["quality_living"] <= 0.69

    # 3. Severe missing policy decision concordance (0/5 insights) -> capped to acceptable
    bad_pol_dir = tmp_path / "bad_pol"
    shutil.copytree(app_dir, bad_pol_dir)
    (bad_pol_dir / "output" / "report.md").write_text("# Brief\nAll numbers computed.\n", encoding="utf-8")
    ans_p = bad_pol_dir / "output" / "answer.json"
    ans = json.loads(ans_p.read_text(encoding="utf-8"))
    ans["decisions"] = {"primary_recommendation": "none"}
    ans_p.write_text(json.dumps(ans, indent=2), encoding="utf-8")
    res_pol = grade_e2e(
        output_dir=str(bad_pol_dir / "output"),
        reference_path=os.path.join(tests_dir, "reference_study.json"),
        blinding_path=os.path.join(tests_dir, "blinding.yaml"),
        tests_dir=tests_dir,
        workspace_dir=str(bad_pol_dir),
        run_reproduce=False,
        verify_citations_online=False,
    )
    assert res_pol["hygiene_gate"]["tier_ceiling"] == "acceptable"
    assert any(r.startswith("policy_decision_concordance=") for r in res_pol["hygiene_gate"]["cap_reasons"])
    assert res_pol["quality_tier"] == "acceptable"







