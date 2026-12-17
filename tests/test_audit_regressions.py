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
    (model / "reproduce.py").write_text("import numpy as np\n# ode ds pod\n")
    (out / "report.md").write_text("Full report with calibration and sensitivity.\n")

    living_rubric = {
        "task_id": "dummy-tier-cap",
        "rubric_version": "1.0.0",
        "archetypes": [
            {
                "id": "dynamic_model",
                "label": "Dynamic",
                "tier_ceiling": "excellent",
                "code_patterns": [r"\bode\b"],
            }
        ],
        "tier_thresholds": {"excellent": 0.85, "good": 0.70, "acceptable": 0.50},
        "hygiene_gate": {
            "required_checks": ["reproducibility", "numeric_consistency"],
            "cap_tier_on_fail": "acceptable",
        },
        "decision_craft": {"big_decisions": [], "small_decisions": []},
    }
    (tests_dir / "living_rubric.yaml").write_text(yaml.safe_dump(living_rubric))
    # Even if raw deterministic score is 0.95, failed reproducibility caps tier at "acceptable"
    ev = revo.evaluate_living_rubric(
        str(tests_dir),
        str(ws),
        str(out),
        e2e_result={
            "quality_gated": 0.95,
            "contaminated": False,
            "checks": [
                {"id": "reproducibility", "passed": False, "score": 0.0},
                {"id": "numeric_consistency", "passed": True, "score": 1.0},
            ],
        },
    )
    assert ev is not None
    assert ev["quality_tier"] == "acceptable"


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
