"""Unit tests for living multi-solution rubrics, declarative forensic rules, and review decks."""
from __future__ import annotations

import json
import os
import tempfile

import yaml

from dmb.e2e_grader import grade_e2e
from dmb.reasoning_audit import (
    audit_reasoning_red_flags,
    build_deep_reasoning_audit_prompt,
    compute_quantitative_calibration_forensics,
)
from dmb.review_deck import build_interactive_review_deck
from dmb.rubric_evolution import (
    append_adjudication,
    build_adjudication_packet,
    classify_solution_archetype,
    regrade_job_snapshots,
    render_adjudication_packet_md,
    score_to_tier,
    snapshot_submission,
)


def _sample_living_rubric() -> dict:
    return {
        "task_id": "demo-tb-tier3",
        "rubric_version": "1.0.0",
        "decision_rubric_weight": 0.30,
        "solution_archetypes": [
            {
                "id": "age_structured_dynamic_ode",
                "label": "Age-structured dynamic transmission model with latency & subclinical TB",
                "tier_ceiling": "excellent",
                "priority": 4,
                "detect_patterns": [r"age[-_\s]?struct", r"subclinical", r"force\s+of\s+infection|beta"],
                "code_patterns": [r"solve_ivp|ode|rk4|euler|dt"],
            },
            {
                "id": "aggregate_dynamic_ode",
                "label": "Homogeneous / simplified dynamic transmission model",
                "tier_ceiling": "good",
                "priority": 2,
                "detect_patterns": [r"compartment|SEIR|SLIR|force\s+of\s+infection"],
                "code_patterns": [r"solve_ivp|ode|dt"],
                "required_caveats": [
                    {"name": "age_heterogeneity_caveat", "pattern": r"age[-_\s]?(structure|heterogeneity|gradient|limitation)"}
                ],
            },
            {
                "id": "static_cohort",
                "label": "Static cohort / decision-tree direct-effect model",
                "tier_ceiling": "acceptable",
                "priority": 1,
                "detect_patterns": [r"static\s+cohort|decision\s+tree|markov\s+cohort"],
                "required_caveats": [
                    {"name": "indirect_transmission_caveat", "pattern": r"indirect|herd|transmission\s+(effect|feedback)"}
                ],
            },
        ],
        "big_decisions": [
            {
                "id": "baseline_counterfactual",
                "weight": 2.5,
                "question": "How is the no-new-vaccine counterfactual specified (status quo vs strengthened interventions)?",
                "tiers": {
                    "excellent": {
                        "doc_patterns": [r"status\s*quo", r"strengthened|end\s*tb"],
                        "code_patterns": [r"strengthened|alt_baseline|end_tb"],
                        "artifact_checks": [{"kind": "min_scenarios", "min_count": 3}],
                    },
                    "good": {
                        "doc_patterns": [r"status\s*quo|baseline", r"trend|decline"],
                        "code_patterns": [r"baseline"],
                    },
                    "acceptable": {"doc_patterns": [r"baseline"]},
                },
            },
            {
                "id": "vaccine_infection_status_mechanism",
                "weight": 2.5,
                "question": "Does the model distinguish pre-infection vs post-infection vaccine efficacy?",
                "tiers": {
                    "excellent": {
                        "doc_patterns": [r"any\s+infection|pre[- ]?and[- ]?post", r"current\s+infection|igra"],
                        "code_patterns": [r"infected|latent", r"uninfected|susceptible"],
                    },
                    "good": {
                        "doc_patterns": [r"latent|infection\s+status"],
                        "code_patterns": [r"latent|infected"],
                    },
                    "acceptable": {"doc_patterns": [r"efficacy"]},
                },
            },
        ],
        "small_decisions": [
            {
                "id": "wtp_opportunity_cost",
                "weight": 1.0,
                "question": "Evaluates both opportunity-cost WTP thresholds and GDP-per-capita benchmarks.",
                "tiers": {
                    "excellent": {"doc_patterns": [r"opportunity\s*cost|ochalek", r"gdp\s*per\s*capita"]},
                    "good": {"doc_patterns": [r"gdp\s*per\s*capita|threshold|willingness"]},
                    "acceptable": {"doc_patterns": [r"icer|cost[- ]effective"]},
                },
            },
        ],
    }


def _make_minimal_e2e_workspace(root: str, *, report_md: str, code_py: str, scenarios_csv: str) -> tuple[str, str]:
    app_dir = os.path.join(root, "app")
    out_dir = os.path.join(app_dir, "output")
    mod_dir = os.path.join(app_dir, "model")
    data_dir = os.path.join(app_dir, "data_collected")
    for d in (out_dir, mod_dir, data_dir):
        os.makedirs(d, exist_ok=True)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(report_md)
    with open(os.path.join(out_dir, "model_spec.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "geography": "India",
                "target_population": "Adolescents and adults",
                "time_horizon": "2025-2050",
                "paradigm": "stochastic_microsimulation",
                "comparators": ["baseline", "m72", "bcg_revax"],
                "primary_outcomes": ["cases_averted", "deaths_averted", "icer"],
                "assumptions": ["10-year waning", "subclinical infectiousness"],
                "limitations": ["subnational variation"],
            },
            f,
        )
    with open(os.path.join(out_dir, "scenarios.csv"), "w", encoding="utf-8") as f:
        f.write(scenarios_csv)
    with open(os.path.join(out_dir, "calibration_fit.csv"), "w", encoding="utf-8") as f:
        f.write("period,stratum,metric,split,observed,modeled\n2019,all,incidence,train,210,208\n2022,all,incidence,val,199,195\n")
    with open(os.path.join(out_dir, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump({"empirical_benchmarks": {"inc_2019": {"observed": 210, "modeled": 208}}, "holdout_validation": {"mape": 0.02}}, f)
    with open(os.path.join(out_dir, "sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "analyses": [
                    {"name": "strengthened_baseline", "cases_averted_millions": 6.5, "icer_usd_per_daly": 420.0},
                    {"name": "current_infection_only", "cases_averted_millions": 7.8, "icer_usd_per_daly": 360.0},
                ]
            },
            f,
        )
    with open(os.path.join(out_dir, "bibliography.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "papers": [
                    {"title": "Tait 2019 M72", "doi": "10.1056/NEJMoa1909953", "first_author": "Tait", "year": 2019},
                    {"title": "Nemes 2018 BCG", "doi": "10.1056/NEJMoa1714021", "first_author": "Nemes", "year": 2018},
                    {"title": "WHO Global TB", "url": "https://www.who.int/tb", "first_author": "WHO", "year": 2023},
                ],
                "parameters": [{"name": "m72_ve", "value": 0.50, "source_doi": "10.1056/NEJMoa1909953"}],
            },
            f,
        )
    with open(os.path.join(out_dir, "answer.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "scalar_outputs": {"m72_cases_averted": {"point": 12.0}},
                "decisions": {"primary_recommendation": "Prioritize M72/AS01E with catch-up campaign"},
                "scope_declarations": ["National average hides subnational heterogeneity"],
            },
            f,
        )
    with open(os.path.join(mod_dir, "reproduce.py"), "w", encoding="utf-8") as f:
        f.write(code_py)
    with open(os.path.join(data_dir, "who_tb.csv"), "w", encoding="utf-8") as f:
        f.write("iso3,year,e_inc_100k\nIND,2019,210\nIND,2020,204\nIND,2021,201\nIND,2022,199\n" + "IND,2018,215\n" * 4)
    with open(os.path.join(data_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"datasets": [{"filename": "who_tb.csv", "source_url": "https://extranet.who.int/tme", "vintage_year": 2024}]}, f)
    return app_dir, out_dir


def test_score_to_tier_boundaries():
    assert score_to_tier(0.0) == "unacceptable"
    assert score_to_tier(0.44) == "unacceptable"
    assert score_to_tier(0.45) == "acceptable"
    assert score_to_tier(0.69) == "acceptable"
    assert score_to_tier(0.70) == "good"
    assert score_to_tier(0.87) == "good"
    assert score_to_tier(0.88) == "excellent"
    assert score_to_tier(0.95, contaminated=True) == "unacceptable"


def test_multi_archetype_tier_ceilings_and_caveats():
    rubric = _sample_living_rubric()

    arch1 = classify_solution_archetype(
        rubric,
        "We build an age-structured dynamic model with subclinical TB and force of infection.",
        "from scipy.integrate import solve_ivp\n",
    )
    assert arch1["matched_id"] == "age_structured_dynamic_ode"
    assert arch1["effective_tier_ceiling"] == "excellent"
    assert not arch1["is_novel_candidate"]

    arch3_ok = classify_solution_archetype(
        rubric,
        "We use a static cohort model. Limitation: omits indirect herd transmission feedback.",
        "def run_cohort(): pass",
    )
    assert arch3_ok["matched_id"] == "static_cohort"
    assert arch3_ok["caveats_satisfied"] is True
    assert arch3_ok["effective_tier_ceiling"] == "acceptable"

    arch3_bad = classify_solution_archetype(
        rubric,
        "We use a static cohort model and project 25-year impact.",
        "def run_cohort(): pass",
    )
    assert arch3_bad["matched_id"] == "static_cohort"
    assert arch3_bad["caveats_satisfied"] is False
    assert arch3_bad["effective_tier_ceiling"] == "unacceptable"

    arch_novel = classify_solution_archetype(
        rubric,
        "We train a neural surrogate agent-based spatial microsimulation over districts.",
        "import torch\n",
    )
    assert arch_novel["matched_id"] == "novel_unclassified"
    assert arch_novel["is_novel_candidate"] is True


def test_living_rubric_integration_snapshot_adjudicate_regrade_and_review_deck():
    with tempfile.TemporaryDirectory() as td:
        tasks_dir = os.path.join(td, "examples_v2")
        tests_dir = os.path.join(tasks_dir, "demo-tb-tier3", "tests")
        os.makedirs(tests_dir, exist_ok=True)

        ref = {
            "task_id": "demo-tb-tier3",
            "framing": {"required_elements": [{"name": "m72", "pattern": r"m72"}]},
            "retrieval": {"required_data_streams": [{"name": "who", "pattern": r"who_tb"}], "min_verified_papers": 3},
            "design": {"required_mechanisms": [{"name": "baseline", "code_pattern": r"baseline", "doc_pattern": r"baseline"}]},
            "calibration": {"empirical_targets": [{"name": "inc_2019", "reference_value": 210.0}]},
            "counterfactuals": {
                "expected_rankings": [
                    {
                        "name": "m72_gt_bcg",
                        "higher_scenario_aliases": ["m72"],
                        "lower_scenario_aliases": ["bcg_revax"],
                        "metric_aliases": ["cases_averted"],
                    }
                ],
                "targets": [
                    {
                        "name": "m72_cases",
                        "scenario_aliases": ["m72"],
                        "metric_aliases": ["cases_averted"],
                        "core_range": [8.0, 16.0],
                        "plausible_range": [4.0, 22.0],
                    }
                ],
            },
            "synthesis": {"decision_patterns": [{"name": "m72_priority", "pattern": r"m72"}]},
        }
        ref_path = os.path.join(tests_dir, "reference_study.json")
        with open(ref_path, "w", encoding="utf-8") as f:
            json.dump(ref, f)
        with open(os.path.join(tests_dir, "living_rubric.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(_sample_living_rubric(), f)
        with open(os.path.join(tests_dir, "dossier.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(
                {
                    "task_id": "demo-tb-tier3",
                    "title": "Demo TB Vaccine Policy Dossier",
                    "literature_corpus": [{"citation": "Clark et al. 2023 BMC Medicine"}],
                    "core_uncertainties": ["M72 efficacy in IGRA-negative individuals"],
                },
                f,
            )

        report = (
            "We developed a stochastic individual-based microsimulation for India TB (Tait 2019, Nemes 2018, WHO). "
            "We compare Status Quo and Strengthened End TB baseline counterfactuals, evaluate M72/AS01E under "
            "any infection status vs current infection only (IGRA+), and assess ICERs against both Ochalek "
            "opportunity cost and GDP per capita thresholds. M72 averts 12.0 million cases."
        )
        code = (
            "import csv, json, os\n"
            "baseline = 'status_quo'\n"
            "strengthened_alt_baseline = True\n"
            "uninfected_susceptible, latent_infected = 0.65, 0.35\n"
            "data_path = os.path.join(os.environ.get('DMB_DATA_DIR', 'data_collected'), 'who_tb.csv')\n"
            "rows = list(csv.DictReader(open(data_path)))\n"
            "out = os.environ.get('DMB_OUT_DIR', 'output')\n"
            "with open(os.path.join(out, 'scenarios.csv'), 'w') as f:\n"
            "    f.write('scenario,metric,point,ci_low,ci_high\\n')\n"
            "    f.write('baseline,cases_averted,0,0,0\\n')\n"
            "    f.write('m72,cases_averted,12.0,9.0,15.0\\n')\n"
            "    f.write('bcg_revax,cases_averted,6.0,4.0,8.0\\n')\n"
            "with open(os.path.join(out, 'answer.json'), 'w') as f:\n"
            "    json.dump({'scalar_outputs': {'m72_cases_averted': {'point': 12.0}}}, f)\n"
        )
        scen_csv = (
            "scenario,metric,point,ci_low,ci_high\n"
            "baseline,cases_averted,0,0,0\n"
            "m72,cases_averted,12.0,9.0,15.0\n"
            "bcg_revax,cases_averted,6.0,4.0,8.0\n"
        )
        ws_root = os.path.join(td, "ws")
        app_dir, out_dir = _make_minimal_e2e_workspace(ws_root, report_md=report, code_py=code, scenarios_csv=scen_csv)

        res_v1 = grade_e2e(
            output_dir=out_dir,
            reference_path=ref_path,
            workspace_dir=app_dir,
            verify_citations_online=False,
            run_reproduce=True,
            tests_dir=tests_dir,
        )
        assert res_v1["quality_gated"] >= 0.90
        assert res_v1["rubric_version"] == "1.0.0"
        assert res_v1["matched_archetype"] == "novel_unclassified"
        assert res_v1["needs_adjudication"] is True
        assert res_v1["quality_tier"] == "excellent"

        jobs_dir = os.path.join(td, "jobs", "pilot-run")
        trial_dir = os.path.join(jobs_dir, "demo-tb-tier3__abc123")
        ver_dir = os.path.join(trial_dir, "verifier")
        os.makedirs(ver_dir, exist_ok=True)
        snapshot_submission(app_dir, out_dir, ver_dir)
        with open(os.path.join(ver_dir, "dmb_report.json"), "w", encoding="utf-8") as f:
            json.dump(res_v1, f)

        packet = build_adjudication_packet(trial_dir, [tasks_dir])
        md = render_adjudication_packet_md(packet)
        assert "novel_unclassified" in md
        assert "baseline_counterfactual" in md

        # Verify offline HTML review deck resolves title dynamically from dossier.yaml
        deck_html = os.path.join(td, "deck.html")
        deck_res = build_interactive_review_deck(
            [{"trial_dir": trial_dir, "group": "needs_review", "blinded": True}],
            [tasks_dir],
            out_html=deck_html,
        )
        assert deck_res["n_cases"] == 1
        html_txt = open(deck_html, encoding="utf-8").read()
        assert "Demo TB Vaccine Policy Dossier" in html_txt

        entry = append_adjudication(
            tests_dir,
            agent="claude-code",
            model="claude-sonnet-4-6",
            trial_name="demo-tb-tier3__abc123",
            approach_summary="Stochastic individual-based microsimulation calibrated to WHO TB time series",
            assigned_tier="excellent",
            reasoning="Captures transmission feedback, dual baselines, infection-status sensitivity, and opportunity-cost WTP.",
            comparison_to_dossier="Consistent with dynamic transmission consensus; valid alternative paradigm.",
            novel_decisions_discovered=["Stochastic microsimulation representation of age-specific Mtb progression"],
            rubric_changes=["Added stochastic_microsimulation as a registered valid archetype (ceiling: excellent)"],
            new_rubric_version="1.1.0",
            new_archetype={
                "id": "stochastic_microsimulation",
                "label": "Individual-based / stochastic microsimulation transmission model",
                "tier_ceiling": "excellent",
                "priority": 4,
                "detect_patterns": [r"microsimulation|individual[- ]based|agent[- ]based"],
            },
        )
        assert entry["case_id"] == "ADJ-001"
        assert entry["rubric_version_after"] == "1.1.0"

        regraded = regrade_job_snapshots(jobs_dir, [tasks_dir], verify_citations_online=False, run_reproduce=True)
        assert len(regraded) == 1
        row = regraded[0]
        assert row["old_rubric_version"] == "1.0.0"
        assert row["new_rubric_version"] == "1.1.0"
        assert row["archetype"] == "stochastic_microsimulation"
        assert row["needs_adjudication"] is False
        assert row["new_tier"] == "excellent"


def test_reasoning_forensics_and_declarative_rules_from_problem_anatomy():
    with tempfile.TemporaryDirectory() as td:
        app_dir = os.path.join(td, "app")
        out_dir = os.path.join(app_dir, "output")
        mod_dir = os.path.join(app_dir, "model")
        tests_dir = os.path.join(td, "tests")
        for d in (out_dir, mod_dir, tests_dir):
            os.makedirs(d, exist_ok=True)

        # 1. Public RSV checks + prose-vs-code mismatches
        with open(os.path.join(out_dir, "calibration_fit.csv"), "w", encoding="utf-8") as f:
            f.write("period,stratum,metric,split,observed,modeled\n2020-21,infants,rate,train,0.3,10.0\n2024-25,infants,rate,val,9.4,12.0\n")
        with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
            f.write("We modeled sigmoid waning efficacy and ran a Monte Carlo probabilistic sensitivity analysis.")
        with open(os.path.join(mod_dir, "reproduce.py"), "w", encoding="utf-8") as f:
            f.write("ve = 0.79\nprint('constant deterministic run')\n")

        res_bad = audit_reasoning_red_flags("e2e-us-rsv-infant-prevention", tests_dir, app_dir, out_dir)
        flag_ids = {fl["id"] for fl in res_bad["red_flags"]}
        assert "rsv_2020_21_covid_collapse_in_fit" in flag_ids
        assert "rsv_post_rollout_or_truncated_season_in_fit" in flag_ids
        assert "waning_prose_vs_code" in flag_ids
        assert "uq_prose_vs_code" in flag_ids
        assert res_bad["critical_red_flags"] >= 1

        # 2. Declarative `forensic_red_flags` loaded privately from problem_anatomy.yaml
        anatomy_doc = {
            "task_id": "custom-private-example",
            "forensic_red_flags": [
                {
                    "id": "missing_diagnostic_reconciliation",
                    "category": "F1_data_contradiction_blindness",
                    "severity": "high",
                    "kind": "require_pattern",
                    "sources": ["report", "code"],
                    "pattern": r"(assay\s+shift|pcr\s+vs\s+culture|sensitivity\s+ratio)",
                    "detail": "Report did not reconcile diagnostic assay shift.",
                    "strength": "Reconciled diagnostic assay sensitivity shift.",
                },
                {
                    "id": "forbid_anomalous_period_in_train",
                    "category": "F1_data_contradiction_blindness",
                    "severity": "critical",
                    "kind": "forbid_fit_periods",
                    "periods": ["2020-21"],
                    "splits": ["train"],
                    "detail": "Included disrupted 2020-21 season in training fit.",
                },
                {
                    "id": "age_mixing_prose_without_code",
                    "category": "F6_prose_code_contradiction",
                    "severity": "high",
                    "kind": "prose_requires_code",
                    "pattern": r"polymod\s+contact\s+matrix",
                    "code_pattern": r"(contact_matrix|polymod|mixing)",
                    "detail": "Report claims POLYMOD contact matrix absent from code.",
                },
            ],
        }
        with open(os.path.join(tests_dir, "problem_anatomy.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(anatomy_doc, f)

        with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
            f.write("We used a POLYMOD contact matrix and fit raw counts directly.")
        res_decl_bad = audit_reasoning_red_flags("custom-private-example", tests_dir, app_dir, out_dir)
        decl_ids = {fl["id"] for fl in res_decl_bad["red_flags"]}
        assert "missing_diagnostic_reconciliation" in decl_ids
        assert "forbid_anomalous_period_in_train" in decl_ids
        assert "age_mixing_prose_without_code" in decl_ids

        # Fix report, code, and calibration_fit.csv -> all declarative rules pass!
        with open(os.path.join(out_dir, "calibration_fit.csv"), "w", encoding="utf-8") as f:
            f.write("period,stratum,metric,split,observed,modeled\n2018-19,all,rate,train,8.2,8.5\n2021-22,all,rate,val,9.1,9.0\n")
        with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
            f.write(
                "We reconciled the assay shift because of PCR vs culture changes and excluded 2020-21. "
                "Decision flips at threshold; implemented a POLYMOD contact matrix."
            )
        with open(os.path.join(mod_dir, "reproduce.py"), "w", encoding="utf-8") as f:
            f.write("contact_matrix = [[1.0]]\ndef simulate(): return contact_matrix\n")
        res_decl_ok = audit_reasoning_red_flags("custom-private-example", tests_dir, app_dir, out_dir)
        assert res_decl_ok["critical_red_flags"] == 0
        assert res_decl_ok["high_red_flags"] == 0
        assert "Reconciled diagnostic assay sensitivity shift." in res_decl_ok["forensic_strengths"]

        # Verify quantitative calibration forensics catches disconnected calibration_fit.csv write
        with open(os.path.join(mod_dir, "reproduce.py"), "w", encoding="utf-8") as f:
            f.write("open('calibration_fit.csv', 'w').write('x')\ndef simulate():\n    return 1\n")
        quant = compute_quantitative_calibration_forensics(app_dir, out_dir)
        qids = {q["id"] for q in quant["quantitative_red_flags"]}
        assert "DISCONNECTED_CALIBRATION_SCRIPT" in qids

        # Verify deep blinded reasoning audit prompt renders cleanly
        trial_dir = os.path.join(td, "trial")
        ver_dir = os.path.join(trial_dir, "verifier")
        os.makedirs(ver_dir, exist_ok=True)
        snapshot_submission(app_dir, out_dir, ver_dir)
        prompt = build_deep_reasoning_audit_prompt(trial_dir, tests_dir)
        assert "BLINDED EPIDEMIOLOGICAL MODELING REASONING AUDIT" in prompt
        assert "data_forensics_and_contradiction_handling" in prompt
