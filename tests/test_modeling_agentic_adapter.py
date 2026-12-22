"""Unit and Harbor-registration tests for the modeling-agentic custom Harbor agent adapter."""
from __future__ import annotations

import ast
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from dmb.agents.bridge import select_final_run_dir
from dmb.agents.modeling_agentic import (
    ModelingAgenticAgent,
    ModelingAgenticOptions,
    _extract_v5_telemetry,
    _stage_sanitized_repo,
    build_modeling_agentic_command,
    resolve_pipeline_mode,
    resolve_repo_ref,
    translate_run_dir_to_dmb_output,
)
from dmb.grader import grade_workspace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_modeling_agentic_pipeline_modes_v4_and_v2():
    """Adapter supports both v4 (main branch, python3 -m v3.cli) and legacy v2 (main.py)."""
    opts_v4 = ModelingAgenticOptions()
    assert resolve_pipeline_mode(opts_v4) == "v4"
    assert resolve_repo_ref(opts_v4) == "main"
    cmd_v4 = build_modeling_agentic_command(opts_v4, has_pre_staged_data=False, logs_dir="/logs/agent")
    assert "python3 -m v3.cli" in cmd_v4
    assert "--builder-model claude-opus-5-5" in cmd_v4
    assert "--critic-model gpt-6.2-sol" in cmd_v4
    assert "--instruction-file /tmp/dmb_question.txt" in cmd_v4

    opts_v2 = ModelingAgenticOptions(pipeline_mode="v2", dev_unsandboxed_engine=True)
    assert resolve_pipeline_mode(opts_v2) == "v2"
    assert resolve_repo_ref(opts_v2) == "v2"
    cmd_v2 = build_modeling_agentic_command(opts_v2, has_pre_staged_data=True, logs_dir="/logs/agent")
    assert "python3 main.py" in cmd_v2
    assert "--acquire" not in cmd_v2
    assert "--dev-unsandboxed-engine" in cmd_v2

    opts_custom_ref = ModelingAgenticOptions(pipeline_mode="v4", repo_ref="release-v4.1")
    assert resolve_repo_ref(opts_custom_ref) == "release-v4.1"


def test_modeling_agentic_harbor_registration():
    """Harbor must resolve dmb.agents.modeling_agentic:ModelingAgenticAgent cleanly via CLI and AgentFactory."""
    harbor_bin = os.path.join(os.path.dirname(sys.executable), "harbor")
    proc = subprocess.run(
        [
            harbor_bin,
            "run",
            "-p",
            os.path.join(REPO_ROOT, "examples", "micro"),
            "-a",
            "dmb.agents.modeling_agentic:ModelingAgenticAgent",
            "--ak",
            "pipeline_mode=v4",
            "--ak",
            "max_rounds=2",
            "--ak",
            "max_budget_usd=25",
            "--print-config",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Harbor failed to resolve custom agent:\n{proc.stderr}\n{proc.stdout}"
    cfg = json.loads(proc.stdout)
    agent = cfg["agents"][0]
    ref = agent["import_path"] or agent["name"]
    assert ref == "dmb.agents.modeling_agentic:ModelingAgenticAgent"
    assert agent["kwargs"]["pipeline_mode"] == "v4"
    assert agent["kwargs"]["max_rounds"] == 2
    assert agent["kwargs"]["max_budget_usd"] == 25

    from harbor.agents.factory import AgentFactory
    from harbor.models.trial.config import AgentConfig

    with tempfile.TemporaryDirectory() as td:
        inst = AgentFactory.create_agent_from_config(
            AgentConfig(
                import_path="dmb.agents.modeling_agentic:ModelingAgenticAgent",
                kwargs={"pipeline_mode": "v2", "max_rounds": 2, "max_budget_usd": 25},
            ),
            logs_dir=Path(td),
        )
        assert isinstance(inst, ModelingAgenticAgent)
        assert inst.name() == "modeling-agentic"
        assert inst.options.pipeline_mode == "v2"
        assert inst.options.max_rounds == 2
        assert inst.options.max_budget_usd == 25.0


def test_translate_run_dir_bridges_native_artifacts_without_clobbering():
    """Native modeling-agentic run artifacts translate cleanly into /app/output/ and grade."""
    tdir = os.path.join(REPO_ROOT, "examples", "micro", "cholera-reactive-alloc")
    with open(os.path.join(tdir, "tests", "rubric.yaml"), encoding="utf-8") as f:
        rubric = yaml.safe_load(f)
    with open(os.path.join(tdir, "tests", "truth.json"), encoding="utf-8") as f:
        truth = json.load(f)

    opt = truth["allocation"]["optimum"]
    with tempfile.TemporaryDirectory() as td:
        run_dir = os.path.join(td, "ma_run")
        out_dir = os.path.join(td, "output")
        os.makedirs(run_dir)
        os.makedirs(out_dir)

        with open(os.path.join(run_dir, "allocation_optimized.csv"), "w", encoding="utf-8") as f:
            f.write("district,package,cases_averted\n")
            for u, p in opt["choice"].items():
                f.write(f"{u},{p},{truth['allocation']['benefit'][u][p]}\n")
        with open(os.path.join(run_dir, "uncertainty_report.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(
                {
                    "scalar_outputs": {
                        "total_cases_averted": {
                            "mean": opt["objective"],
                            "ci_low": opt["objective"] * 0.9,
                            "ci_high": opt["objective"] * 1.1,
                        }
                    }
                },
                f,
            )
        with open(os.path.join(run_dir, "report.md"), "w", encoding="utf-8") as f:
            f.write(
                "Audited all 6 files: districts.csv, surveillance_2021_2025.csv, "
                "sentinel_reporting_audit.csv, admin_ocv_coverage.csv, "
                "post_campaign_survey_2024.csv, unit_costs_and_efficacy.csv. "
                "Reporting completeness audit revealed low capture in rural river-basin C02/C04. "
                "Administrative coverage was inflated versus household post-campaign survey. "
                "Decision rule: dose-stretching 1-dose OCV_1dose under the stockpile plus WASH."
            )
        with open(os.path.join(run_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump({"status": "completed", "total_cost_usd": 19.42}, f)

        summary = translate_run_dir_to_dmb_output(run_dir, out_dir, task_id="cholera-reactive-alloc")
        assert set(summary["bridged_files"]) == {"report.md", "allocation.csv", "answer.json"}
        assert summary["metadata"]["total_cost_usd"] == 19.42

        res = grade_workspace(out_dir, rubric, truth, workspace_dir=td, tests_dir=os.path.join(tdir, "tests"))
        assert res["quality_gated"] == 1.0, f"Bridged run did not score 1.0: {res}"

        with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
            f.write("AGENT_DIRECT_REPORT")
        summary2 = translate_run_dir_to_dmb_output(run_dir, out_dir, task_id="cholera-reactive-alloc")
        assert "report.md" not in summary2["bridged_files"]
        assert Path(out_dir, "report.md").read_text() == "AGENT_DIRECT_REPORT"


def test_stage_sanitized_repo_excludes_evals_and_git():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        dst = Path(td) / "dst"
        (src / ".git").mkdir(parents=True)
        (src / "evals").mkdir()
        (src / "runs").mkdir()
        (src / "agents").mkdir()
        (src / "main.py").write_text("# main")
        (src / "evals" / "secret.yaml").write_text("secret")
        (src / "agents" / "lead.py").write_text("# lead")
        _stage_sanitized_repo(src, dst)
        assert (dst / "main.py").is_file()
        assert (dst / "agents" / "lead.py").is_file()
        assert not (dst / ".git").exists()
        assert not (dst / "evals").exists()
        assert not (dst / "runs").exists()


def test_bridge_ratchet_manifest_and_calibration_surface_exports():
    with tempfile.TemporaryDirectory() as td:
        runs_root = Path(td) / "runs"
        v1 = runs_root / "2026-01-15_000000_q"
        v2_aborted = runs_root / "2026-01-15_000000_q.amend1"
        (v1 / "analysis").mkdir(parents=True)
        (v2_aborted / "analysis").mkdir(parents=True)

        (v1 / "report.md").write_text("# Sealed v1 report\n", encoding="utf-8")
        (v1 / "results.md").write_text("# Results\n", encoding="utf-8")
        (v1 / "ratchet_manifest.json").write_text(
            json.dumps({"schema": "ratchet_manifest/1", "active_verified": str(v1), "pending_child": str(v2_aborted)}),
            encoding="utf-8",
        )
        (v2_aborted / "metadata.json").write_text(json.dumps({"status": "crashed"}), encoding="utf-8")
        os.utime(v2_aborted, (os.path.getmtime(v1) + 60, os.path.getmtime(v1) + 60))

        chosen = select_final_run_dir(str(runs_root))
        assert os.path.realpath(chosen or "") == os.path.realpath(str(v1))

        (v1 / "analysis" / "calibration_fit.csv").write_text(
            "split,unit,start,stop,package,observed,exposure,predicted,residual,rel_err\n"
            "train,u1,2022,2023,ref,100,1000,98,-2,0.02\n"
            "holdout,u1,2023,2024,ref,110,1000,105,-5,0.04545\n",
            encoding="utf-8",
        )
        (v1 / "analysis" / "calibration_fit.yaml").write_text(
            yaml.safe_dump({
                "schema": "calibration_fit/1",
                "data": {
                    "outcome": "cases",
                    "train": {"n_rows": 1, "wape": 0.02, "rmse": 2.0, "bias_ratio": 0.98},
                    "holdout": {"n_rows": 1, "wape": 0.04545, "rmse": 5.0, "r2": 0.91, "bias_ratio": 0.9545},
                },
            }),
            encoding="utf-8",
        )
        (v1 / "analysis" / "trial_benchmarks.yaml").write_text(
            yaml.safe_dump({"schema": "trial_benchmarks/1", "data": {"trials": [{"id": "T1", "status": "in_band"}]}}),
            encoding="utf-8",
        )
        (v1 / "analysis" / "cost_effectiveness.yaml").write_text(
            yaml.safe_dump({
                "schema": "cost_effectiveness/1",
                "data": {
                    "perspectives": {
                        "health_system": {
                            "price_surfaces": {"s1": {"x_price": "p_a", "y_price": "p_b", "share_optimal": {"A": 0.6}}}
                        }
                    }
                },
            }),
            encoding="utf-8",
        )
        (v1 / "analysis" / "cea_price_surfaces.csv").write_text("surface_id,x_val,y_val,chosen\ns1,10,20,A\n", encoding="utf-8")

        out_dir = Path(td) / "output"
        summary = translate_run_dir_to_dmb_output(str(v1), str(out_dir), task_id="test-ratchet", write_data=False, write_model=False)
        assert "calibration_fit.csv" in summary["bridged_files"]
        assert "calibration.json" in summary["bridged_files"]
        assert "cea_price_surfaces.csv" in summary["bridged_files"]
        cal = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
        assert cal["holdout_validation"]["source"] == "empirical_holdout_panel"
        assert abs(cal["holdout_validation"]["wape"] - 0.04545) < 1e-6


def test_bridge_embeds_executed_sources_and_translates_bundle_spend():
    with tempfile.TemporaryDirectory() as td:
        rd = Path(td) / "run"
        ws = Path(td) / "app"
        out_dir = ws / "output"
        (rd / "analysis").mkdir(parents=True)
        (rd / "data" / "derive").mkdir(parents=True)
        (rd / "model_bundle" / "engine").mkdir(parents=True)
        (rd / "decision_spec.yaml").write_text(
            "schema_version: 1\nquestion: Test bundle?\nobjective:\n  outcome: cases\n",
            encoding="utf-8",
        )
        (rd / "model_bundle" / "engine" / "engine.py").write_text(
            "class Model:\n    def evaluate(self, params, unit, package, horizon):\n        return 0.42  # unique_eq_marker\n",
            encoding="utf-8",
        )
        (rd / "data" / "derive" / "prep.py").write_text("# unique_derive_marker\ndef run():\n    return 1\n", encoding="utf-8")
        (rd / "budget_ledger.json").write_text(json.dumps({"spent_usd": 4.25}), encoding="utf-8")
        (rd / "metadata.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
        (rd / "analysis" / "cost_effectiveness.yaml").write_text(
            yaml.safe_dump({
                "schema": "analysis.cost_effectiveness/1",
                "data": {
                    "health_measure": {"kind": "dalys"},
                    "perspectives": {
                        "health_system": {
                            "strategies": {
                                "none": {"cost": 100.0, "health": 0.0, "delta_cost_vs_ref": 0.0, "delta_health_vs_ref": 0.0, "status": "reference"},
                                "arm_a": {"cost": 200.0, "health": 10.0, "delta_cost_vs_ref": 100.0, "delta_health_vs_ref": 10.0, "status": "icer", "icer": 10.0},
                            },
                        },
                    },
                },
            }),
            encoding="utf-8",
        )

        res = translate_run_dir_to_dmb_output(str(rd), str(out_dir), workspace_dir=str(ws), write_data=False, write_model=True)
        assert abs(res["spent_usd"] - 4.25) < 1e-6
        repro_txt = (ws / "model" / "reproduce.py").read_text(encoding="utf-8")
        ast.parse(repro_txt)
        assert "unique_eq_marker" in repro_txt
        assert "unique_derive_marker" in repro_txt
        sc_rows = list(csv.DictReader((out_dir / "scenarios.csv").open(encoding="utf-8")))
        assert any(r["scenario"] == "arm_a" for r in sc_rows)


def test_modeling_agentic_pipeline_mode_v5_command_registration_and_telemetry():
    """Verify v5 Option II+ command flags, Harbor registration, and JSONL/receipt spend telemetry."""
    opts_v5 = ModelingAgenticOptions(
        pipeline_mode="v5",
        repo_ref="feat/v501-phase2-host-eval-runner",
        builder="claude",
        builder_model="claude-opus-5-5",
        critic="openai_api",
        critic_model="gpt-6.2-sol-healthcare",
        v5_parallel_branches=2,
        v5_builder_harness="sprint",
        v5_max_sprints=4,
        v5_sprint_budget_usd=18.0,
        v5_sprint_evaluator="llm",
        v5_branch_deadline=3600.0,
        v5_post_unlock_grace=300.0,
        v5_max_critic_repairs=1,
        v5_critic_repair_deadline=900.0,
        v5_dmb_export=True,
    )
    assert resolve_pipeline_mode(opts_v5) == "v5"
    assert resolve_repo_ref(opts_v5) == "feat/v501-phase2-host-eval-runner"
    cmd_v5 = build_modeling_agentic_command(opts_v5, has_pre_staged_data=False, logs_dir="/logs/agent")
    assert "python3 -m v3.cli --pipeline v5" in cmd_v5
    assert "--builder claude" in cmd_v5
    assert "--builder-model claude-opus-5-5" in cmd_v5
    assert "--critic openai_api" in cmd_v5
    assert "--critic-model gpt-6.2-sol-healthcare" in cmd_v5
    assert "--v5-parallel-branches 2" in cmd_v5
    assert "--v5-builder-harness sprint" in cmd_v5
    assert "--v5-max-sprints 4" in cmd_v5
    assert "--v5-sprint-budget-usd 18.0" in cmd_v5
    assert "--v5-sprint-evaluator llm" in cmd_v5
    assert "--v5-branch-deadline 3600.0" in cmd_v5
    assert "--v5-post-unlock-grace 300.0" in cmd_v5
    assert "--v5-max-critic-repairs 1" in cmd_v5
    assert "--v5-critic-repair-deadline 900.0" in cmd_v5
    assert "--v5-dmb-export" in cmd_v5
    # Legacy v4-only flags must NOT leak into v5 invocation
    assert "--no-acquire-cache" not in cmd_v5
    assert "--no-upfront-lab" not in cmd_v5
    assert "--compute " not in cmd_v5

    # Harbor AgentFactory accepts pipeline_mode=v5 cleanly
    from harbor.agents.factory import AgentFactory
    from harbor.models.trial.config import AgentConfig

    with tempfile.TemporaryDirectory() as td:
        inst = AgentFactory.create_agent_from_config(
            AgentConfig(
                import_path="dmb.agents.modeling_agentic:ModelingAgenticAgent",
                kwargs={
                    "pipeline_mode": "v5",
                    "critic": "openai_api",
                    "critic_model": "gpt-6.2-sol-healthcare",
                    "v5_builder_harness": "sprint",
                },
            ),
            logs_dir=Path(td),
        )
        assert isinstance(inst, ModelingAgenticAgent)
        assert inst.options.pipeline_mode == "v5"
        assert inst.options.critic == "openai_api"
        assert inst.options.v5_builder_harness == "sprint"

        # Verify _extract_v5_telemetry sums per-call JSONL costs & tokens + verdict
        v3_logs = Path(td) / "v3_logs"
        v3_logs.mkdir()
        (v3_logs / "v5_builder_b0.jsonl").write_text(
            json.dumps({"usage": {"input_tokens": 1000, "cache_read_input_tokens": 600, "output_tokens": 200}, "total_cost_usd": 1.25}) + "\n",
            encoding="utf-8",
        )
        (v3_logs / "v5_critic_c0.jsonl").write_text(
            json.dumps({"usage": {"input_tokens": 500, "cached_input_tokens": 250, "output_tokens": 100}, "cost_usd": 0.15}) + "\n",
            encoding="utf-8",
        )
        tel = _extract_v5_telemetry(
            Path(td),
            answer_payload={"final_state": "PUBLISHED", "verdict": "CERTIFIED", "committed_digest": "sha256:xyz"},
            workflow_receipt={"final_state": "PUBLISHED", "winning_branch": "b0"},
        )
        assert abs(tel["total_cost_usd"] - 1.40) < 1e-6
        assert tel["total_input_tokens"] == 1500
        assert tel["total_cached_tokens"] == 850
        assert tel["total_output_tokens"] == 300
        assert tel["final_state"] == "PUBLISHED"
        assert tel["verdict"] == "CERTIFIED"
        assert tel["winning_branch"] == "b0"

