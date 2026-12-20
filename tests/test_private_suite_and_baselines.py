"""Unit tests for private suite manifests, paired statistics, CLI interop, and prompted baseline wrapper."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from dmb import cli
from dmb.agents.prompted_baseline import (
    EPIDEMIOLOGIST_BEST_PRACTICES_PROMPT,
    PROMPT_VERSION,
    PromptedBaselineAgent,
    get_rung_metadata,
    prompt_sha256,
    wrap_instruction,
)
from dmb.private_suite import (
    compare_arms,
    compute_pareto_summary,
    create_suite_manifest,
    exact_mcnemar_test,
    paired_bootstrap_ci,
    paired_wilcoxon_test,
    render_comparison_md,
    verify_suite_manifest,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES_DIR = os.path.join(REPO_ROOT, "examples")


# ---- Cryptographic Suite Manifest Tests --------------------------------------------------


def test_suite_manifest_create_and_verify_public_examples():
    with tempfile.TemporaryDirectory() as td:
        mpath = os.path.join(td, "manifest.sha256.json")
        m = create_suite_manifest(EXAMPLES_DIR, out_path=mpath, suite_name="public-11")
        assert m["n_tasks"] == 11
        assert m["task_kinds"] == {"e2e": 1, "e2e_v2": 4, "micro": 4, "stress": 2}
        assert len(m["suite_sha256"]) == 64

        v = verify_suite_manifest(EXAMPLES_DIR, mpath)
        assert v["valid"] is True
        assert v["suite_sha256_match"] is True
        assert v["modified_files"] == []
        assert v["missing_tasks"] == []


def test_suite_manifest_detects_tampering_and_cli_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        suite = os.path.join(td, "locked_suite")
        t1 = os.path.join(suite, "task-alpha")
        os.makedirs(os.path.join(t1, "tests"))
        open(os.path.join(t1, "instruction.md"), "w", encoding="utf-8").write("Original brief\n")
        open(os.path.join(t1, "tests", "truth.json"), "w", encoding="utf-8").write('{"x": 1}\n')

        mpath = os.path.join(td, "locked.manifest.sha256.json")
        rc_c = cli.main(["manifest", "create", suite, "--out", mpath, "--suite-name", "locked-test"])
        assert rc_c == 0
        rc_v1 = cli.main(["manifest", "verify", suite, "--manifest", mpath])
        assert rc_v1 == 0

        # Mutate 1 byte in tests/truth.json -> verification must fail!
        open(os.path.join(t1, "tests", "truth.json"), "w", encoding="utf-8").write('{"x": 2}\n')
        ver = verify_suite_manifest(suite, mpath)
        assert ver["valid"] is False
        assert ver["suite_sha256_match"] is False
        assert len(ver["modified_files"]) == 1
        assert ver["modified_files"][0]["file"] == "tests/truth.json"
        rc_v2 = cli.main(["manifest", "verify", suite, "--manifest", mpath])
        assert rc_v2 == 1


# ---- Paired Statistical Tests & Pareto Analytics -----------------------------------------


def test_statistical_primitives_bootstrap_mcnemar_wilcoxon_pareto():
    a = [0.40, 0.50, 0.45, 0.60, 0.55, 0.42, 0.48, 0.52, 0.50, 0.46]
    b = [0.85, 0.90, 0.88, 0.92, 0.80, 0.84, 0.86, 0.91, 0.89, 0.83]

    boot = paired_bootstrap_ci(a, b, n_resamples=2000, seed=7)
    assert boot["n"] == 10
    assert boot["mean_delta"] > 0.35
    assert boot["ci_low"] > 0.30
    assert boot["p_value"] < 0.01

    # Identical arms -> delta=0, p=1
    boot_eq = paired_bootstrap_ci(a, a, n_resamples=500, seed=7)
    assert boot_eq["mean_delta"] == 0.0
    assert boot_eq["p_value"] == 1.0

    # Exact McNemar: 0 A-only, 8 B-only -> exact 2-sided binomial p = 2 * (0.5**8) = 0.0078125
    mc = exact_mcnemar_test([False] * 10, [True] * 8 + [False] * 2)
    assert mc["n10_a_only"] == 0
    assert mc["n01_b_only"] == 8
    assert abs(mc["exact_p_value"] - 0.0078125) < 1e-6

    mc_tie = exact_mcnemar_test([True, False], [True, False])
    assert mc_tie["exact_p_value"] == 1.0

    wx = paired_wilcoxon_test(a, b)
    assert wx["p_value"] < 0.01
    wx_eq = paired_wilcoxon_test(a, a)
    assert wx_eq["p_value"] == 1.0

    pareto = compute_pareto_summary([
        {"arm": "Dominated", "mean_metric": 0.60, "mean_cost_usd": 20.0},
        {"arm": "FastCheap", "mean_metric": 0.72, "mean_cost_usd": 5.0},
        {"arm": "Frontier", "mean_metric": 0.92, "mean_cost_usd": 18.0},
    ])
    by_name = {p["arm"]: p for p in pareto}
    assert by_name["FastCheap"]["pareto_optimal"] is True
    assert by_name["Frontier"]["pareto_optimal"] is True
    assert by_name["Dominated"]["pareto_optimal"] is False
    assert set(by_name["Dominated"]["dominated_by"]) == {"FastCheap", "Frontier"}


def test_compare_arms_and_cli_compare():
    with tempfile.TemporaryDirectory() as td:
        arm_a = os.path.join(td, "jobs_bare")
        arm_b = os.path.join(td, "jobs_prompted")
        for i in range(1, 9):
            tid = f"task-{i:02d}"
            # Arm A: lower scores, traps on odd tasks, $4 cost
            ver_a = os.path.join(arm_a, f"{tid}__t1", "verifier")
            os.makedirs(ver_a)
            json.dump(
                {"task_id": tid, "quality": 0.55, "quality_gated": 0.50, "fell_for_bare_trap": (i % 2 == 1)},
                open(os.path.join(ver_a, "dmb_report.json"), "w", encoding="utf-8"),
            )
            json.dump({"agent_result": {"cost_usd": 4.0}}, open(os.path.join(arm_a, f"{tid}__t1", "result.json"), "w", encoding="utf-8"))

            # Arm B: higher scores, zero traps, $6 cost
            ver_b = os.path.join(arm_b, f"{tid}__t1", "verifier")
            os.makedirs(ver_b)
            json.dump(
                {"task_id": tid, "quality": 0.92, "quality_gated": 0.90, "fell_for_bare_trap": False},
                open(os.path.join(ver_b, "dmb_report.json"), "w", encoding="utf-8"),
            )
            json.dump({"agent_result": {"cost_usd": 6.0}}, open(os.path.join(arm_b, f"{tid}__t1", "result.json"), "w", encoding="utf-8"))

        res = compare_arms(arm_a, arm_b, arm_names=("Bare", "Prompted"), n_bootstrap=2000, seed=42)
        assert res["n_paired_tasks"] == 8
        assert res["paired_bootstrap"]["mean_delta"] == pytest.approx(0.40, abs=1e-4)
        assert res["mcnemar_pass_rate"]["rate_a"] == 0.0
        assert res["mcnemar_pass_rate"]["rate_b"] == 1.0
        assert res["mcnemar_pass_rate"]["exact_p_value"] < 0.01
        assert res["mcnemar_trap_avoidance"]["rate_a"] == 0.5
        assert res["mcnemar_trap_avoidance"]["rate_b"] == 1.0
        assert res["cost_bootstrap"]["mean_delta"] == pytest.approx(2.0, abs=1e-4)

        md = render_comparison_md(res)
        assert "Quality vs Cost Pareto Summary" in md
        assert "Exact McNemar Pass-Rate Test" in md

        out_json = os.path.join(td, "cmp.json")
        rc = cli.main(["compare", arm_a, arm_b, "--arm-names", "Bare", "Prompted", "--bootstrap", "1000", "--out", out_json])
        assert rc == 0
        assert os.path.isfile(out_json)


def test_cli_dmb_private_tasks_dir_env_resolution(monkeypatch):
    with tempfile.TemporaryDirectory() as td:
        priv = os.path.join(td, "private_tasks")
        os.makedirs(os.path.join(priv, "stress", "priv-demo", "tests"))
        monkeypatch.setenv("DMB_PRIVATE_TASKS_DIR", priv)
        roots = cli.resolve_task_roots(kind="stress")
        assert os.path.abspath(os.path.join(priv, "stress")) in roots
        found = cli._find_task_dir("priv-demo", kind="stress")
        assert found == os.path.abspath(os.path.join(priv, "stress", "priv-demo"))


# ---- 3-Rung Prompted Baseline Wrapper Tests ----------------------------------------------


def test_prompted_baseline_helpers_and_harbor_delegation():
    assert PROMPT_VERSION == "1.0.0"
    h1 = prompt_sha256()
    h2 = prompt_sha256(EPIDEMIOLOGIST_BEST_PRACTICES_PROMPT)
    assert h1 == h2 and len(h1) == 64

    wrapped_pre = wrap_instruction("Evaluate vaccine strategy X.", prompt_position="prepend")
    assert wrapped_pre.index("Data Forensics") < wrapped_pre.index("Evaluate vaccine strategy X.")
    wrapped_post = wrap_instruction("Evaluate vaccine strategy X.", prompt_position="append")
    assert wrapped_post.index("Evaluate vaccine strategy X.") < wrapped_post.index("Data Forensics")

    meta = get_rung_metadata("codex", model_name="openai/gpt-5")
    assert meta["rung"] == "rung2_prompted_epidemiologist"
    assert meta["prompt_version"] == PROMPT_VERSION
    assert meta["prompt_sha256"] == h1

    from harbor.agents.factory import AgentFactory
    from harbor.models.agent.context import AgentContext
    from harbor.models.trial.config import AgentConfig

    with tempfile.TemporaryDirectory() as td:
        for base_ag, model_str in (
            ("claude-code", "anthropic/claude-sonnet-4-6"),
            ("codex", "openai/gpt-5"),
            ("gemini-cli", "gemini/gemini-2.5-pro"),
            ("openhands", "deepseek/deepseek-reasoner"),
            ("aider", "deepseek/deepseek-chat"),
        ):
            inst = AgentFactory.create_agent_from_config(
                AgentConfig(
                    import_path="dmb.agents.prompted_baseline:PromptedBaselineAgent",
                    model_name=model_str,
                    kwargs={"base_agent": base_ag},
                ),
                logs_dir=Path(td),
            )
            assert isinstance(inst, PromptedBaselineAgent)
            assert inst.name() == "prompted-baseline"
            assert inst.version() == PROMPT_VERSION
            assert inst.options.base_agent == base_ag

        # Verify run() delegates wrapped prompt & stamps rung provenance onto AgentContext
        captured: dict[str, str] = {}

        class _FakeDelegate:
            async def setup(self, environment):
                captured["setup"] = "ok"

            async def run(self, instruction, environment, context):
                captured["instruction"] = instruction
                context.cost_usd = 1.25

        agent = PromptedBaselineAgent(
            logs_dir=Path(td),
            model_name="anthropic/claude-sonnet-4-6",
            base_agent="claude-code",
        )
        agent._delegate = _FakeDelegate()  # type: ignore[assignment]
        ctx = AgentContext()
        asyncio.run(agent.setup(None))  # type: ignore[arg-type]
        asyncio.run(agent.run("Bare task instruction.", None, ctx))  # type: ignore[arg-type]

        assert captured["setup"] == "ok"
        assert "Bare task instruction." in captured["instruction"]
        assert "Senior Epidemiological Modeler Operating Protocol" in captured["instruction"]
        assert ctx.cost_usd == 1.25
        assert ctx.metadata["rung"] == "rung2_prompted_epidemiologist"
        assert ctx.metadata["prompt_sha256"] == h1

        # Unsupported base_agent raises ValueError cleanly
        bad_agent = PromptedBaselineAgent(logs_dir=Path(td), base_agent="unsupported-agent")
        with pytest.raises(ValueError):
            bad_agent._get_delegate()
