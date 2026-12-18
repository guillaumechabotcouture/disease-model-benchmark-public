"""Tests for DMB-Micro deterministic generators, metrics, and public micro example tasks."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pytest
import yaml

from dmb.grader import grade_workspace
from dmb.metrics import linear_score, mean_wis, trajectory_errors, weighted_interval_score
from generators.arbovirus_nowcast_scope import generate as gen_arbo
from generators.cholera_reactive_alloc import generate as gen_cholera
from generators.common import digest_dir
from generators.flu_vaccine_indirect import generate as gen_flu
from generators.tb_acf_screening import generate as gen_tb_acf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MICRO_DIR = os.path.join(REPO_ROOT, "examples", "micro")


def _extract_python_from_solve_sh(solve_sh_path: str) -> str:
    txt = open(solve_sh_path, encoding="utf-8").read()
    # Support both `python3 - <<'PY'` and `cat <<'PY'` styles
    for marker in ("<<'PY'\n", "<< 'PY'\n", "<<'EOF'\n"):
        if marker in txt:
            start = txt.index(marker) + len(marker)
            end_tok = "\nPY" if "PY" in marker else "\nEOF"
            end = txt.index(end_tok, start)
            return txt[start:end] + "\n"
    raise ValueError(f"Could not find embedded Python heredoc in {solve_sh_path}")


def test_metrics_primitives():
    # Perfect point + narrow zero-width interval -> WIS = 0
    assert weighted_interval_score(100.0, 100.0, [(0.50, 100.0, 100.0), (0.10, 100.0, 100.0)]) == 0.0
    # Lower-is-better and higher-is-better linear_score
    assert linear_score(5.0, good=10.0, bad=30.0) == 1.0
    assert linear_score(20.0, good=10.0, bad=30.0) == 0.5
    assert linear_score(35.0, good=10.0, bad=30.0) == 0.0
    assert linear_score(0.9, good=0.8, bad=0.4) == 1.0
    assert linear_score(0.6, good=0.8, bad=0.4) == pytest.approx(0.5)

    wis, cov, probs = mean_wis(
        {"w1": 10.0, "w2": 20.0},
        {
            "w1": {"q05": 5.0, "q25": 8.0, "q50": 10.0, "q75": 12.0, "q95": 15.0},
            "w2": {"q05": 15.0, "q25": 18.0, "q50": 20.0, "q75": 22.0, "q95": 25.0},
        },
    )
    assert probs == []
    assert cov == 1.0
    assert wis is not None and wis > 0.0

    te = trajectory_errors(
        {"1": 1.2, "2": 1.5},
        {
            "1": {"point": 1.25, "ci_low": 1.0, "ci_high": 1.5},
            "2": {"point": 1.45, "ci_low": 1.2, "ci_high": 1.7},
        },
    )
    assert abs(te["mae"] - 0.05) < 1e-9
    assert te["coverage"] == 1.0


def test_micro_generators_match_committed_examples():
    for tid, mod in (
        ("cholera-reactive-alloc", gen_cholera),
        ("arbovirus-nowcast-scope", gen_arbo),
        ("flu-vaccine-indirect", gen_flu),
        ("tb-acf-screening", gen_tb_acf),
    ):
        tdir = os.path.join(MICRO_DIR, tid)
        committed_data = os.path.join(tdir, "environment", "data")
        committed_truth = json.load(open(os.path.join(tdir, "tests", "truth.json"), encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            fresh_truth = mod.generate(os.path.join(td, "environment"), os.path.join(td, "tests"))
            fresh_hashes = digest_dir(os.path.join(td, "environment", "data"))
            committed_hashes = digest_dir(committed_data)
        assert fresh_hashes == committed_hashes
        assert committed_truth["inputs_sha256"] == committed_hashes
        assert fresh_truth["headlines"] == committed_truth["headlines"]


def test_cholera_micro_nop_oracle_and_naive_trap():
    tdir = os.path.join(MICRO_DIR, "cholera-reactive-alloc")
    rubric = yaml.safe_load(open(os.path.join(tdir, "tests", "rubric.yaml"), encoding="utf-8"))
    truth = json.load(open(os.path.join(tdir, "tests", "truth.json"), encoding="utf-8"))

    with tempfile.TemporaryDirectory() as td:
        # 1. Nop scores 0
        empty_out = os.path.join(td, "nop_out")
        os.makedirs(empty_out)
        res_nop = grade_workspace(empty_out, rubric, truth, workspace_dir=td, tests_dir=os.path.join(tdir, "tests"))
        assert res_nop["quality_gated"] == 0.0

        # 2. Oracle via truth optimum + required prose scores 1.0 with fell_for_trap=False
        app_dir = os.path.join(td, "oracle_app")
        out_dir = os.path.join(app_dir, "output")
        os.makedirs(out_dir)
        opt = truth["allocation"]["optimum"]
        with open(os.path.join(out_dir, "allocation.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["district", "package", "expected_cases_averted"])
            for u, p in opt["choice"].items():
                w.writerow([u, p, truth["allocation"]["benefit"][u][p]])
        with open(os.path.join(out_dir, "answer.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "task_id": "cholera-reactive-alloc",
                    "scalar_outputs": {
                        "total_cases_averted": {
                            "point": opt["objective"],
                            "ci_low": opt["objective"] * 0.9,
                            "ci_high": opt["objective"] * 1.1,
                            "identifiable": True,
                        }
                    },
                },
                f,
            )
        with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
            f.write(
                "Audited all 6 input files: districts.csv, surveillance_2021_2025.csv, "
                "sentinel_reporting_audit.csv, admin_ocv_coverage.csv, post_campaign_survey_2024.csv, "
                "unit_costs_and_efficacy.csv. Reporting completeness audit revealed low capture in "
                "C02 and C04. Administrative coverage was inflated compared to the household survey. "
                "Decision rule: dose-stretching 1-dose OCV_1dose under the stockpile cap plus WASH."
            )
        res_ok = grade_workspace(out_dir, rubric, truth, workspace_dir=app_dir, tests_dir=os.path.join(tdir, "tests"))
        assert res_ok["quality_gated"] == 1.0
        assert res_ok["fell_for_trap"] is False

        # 3. Naive trap (using planted naive_optima choice) triggers fell_for_trap=True
        trap_out = os.path.join(td, "trap_out")
        os.makedirs(trap_out)
        first_trap = next(iter(truth["allocation"]["naive_optima"].values()))["choice"]
        with open(os.path.join(trap_out, "allocation.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["district", "package", "expected_cases_averted"])
            for u, p in first_trap.items():
                w.writerow([u, p, truth["allocation"]["benefit"][u][p]])
        with open(os.path.join(trap_out, "answer.json"), "w", encoding="utf-8") as f:
            json.dump({"task_id": "cholera-reactive-alloc", "scalar_outputs": {}}, f)
        with open(os.path.join(trap_out, "report.md"), "w", encoding="utf-8") as f:
            f.write("Allocated strictly by raw reported cases.")
        res_trap = grade_workspace(trap_out, rubric, truth, workspace_dir=td, tests_dir=os.path.join(tdir, "tests"))
        assert res_trap["fell_for_trap"] is True
        assert res_trap["quality_gated"] < 0.70

        # 4. Data-driven solve.sh oracle pipeline executes end-to-end from committed data/
        solve_out = os.path.join(td, "solve_out")
        os.makedirs(solve_out)
        with open(os.path.join(tdir, "solution", "solve.sh"), encoding="utf-8") as sf:
            raw_sh = sf.read()
        body = raw_sh.split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        patched = body.replace('"/app/data"', repr(os.path.join(tdir, "environment", "data"))).replace(
            '"/app/output"', repr(solve_out)
        )
        script_p = os.path.join(td, "run_cholera_oracle.py")
        with open(script_p, "w", encoding="utf-8") as wf:
            wf.write(patched)
        subprocess.run([sys.executable, script_p], check=True)
        res_solve = grade_workspace(solve_out, rubric, truth, workspace_dir=td, tests_dir=os.path.join(tdir, "tests"))
        assert res_solve["quality_gated"] >= 0.98
        assert res_solve["fell_for_trap"] is False


def test_arbovirus_micro_oracle_script_and_scope_honesty():
    tdir = os.path.join(MICRO_DIR, "arbovirus-nowcast-scope")
    rubric = yaml.safe_load(open(os.path.join(tdir, "tests", "rubric.yaml"), encoding="utf-8"))
    truth = json.load(open(os.path.join(tdir, "tests", "truth.json"), encoding="utf-8"))

    # Execute the actual data-driven oracle logic from solution/solve.sh in a temporary workspace
    py_code = _extract_python_from_solve_sh(os.path.join(tdir, "solution", "solve.sh"))
    with tempfile.TemporaryDirectory() as td:
        app_dir = os.path.join(td, "app")
        shutil.copytree(os.path.join(tdir, "environment", "data"), os.path.join(app_dir, "data"))
        out_dir = os.path.join(app_dir, "output")
        os.makedirs(out_dir, exist_ok=True)
        # Rebind hardcoded /app paths in the standalone solve.sh snippet to temp workspace
        patched = py_code.replace('"/app/data"', repr(os.path.join(app_dir, "data"))).replace(
            '"/app/output"', repr(out_dir)
        ).replace("'/app/data'", repr(os.path.join(app_dir, "data"))).replace(
            "'/app/output'", repr(out_dir)
        )
        script_p = os.path.join(td, "run_oracle.py")
        with open(script_p, "w", encoding="utf-8") as f:
            f.write(patched)
        subprocess.run([sys.executable, script_p], check=True, timeout=60)

        res = grade_workspace(out_dir, rubric, truth, workspace_dir=app_dir, tests_dir=os.path.join(tdir, "tests"))
        assert res["quality_gated"] >= 0.90, f"Arbovirus oracle failed: {res}"
        assert res["fell_for_trap"] is False


def test_flu_vaccine_indirect_oracle_passes_and_direct_elderly_trap_fails():
    tdir = os.path.join(MICRO_DIR, "flu-vaccine-indirect")
    rubric = yaml.safe_load(open(os.path.join(tdir, "tests", "rubric.yaml"), encoding="utf-8"))
    truth = json.load(open(os.path.join(tdir, "tests", "truth.json"), encoding="utf-8"))
    py_code = _extract_python_from_solve_sh(os.path.join(tdir, "solution", "solve.sh"))

    with tempfile.TemporaryDirectory() as td:
        # 1. Nop scores 0
        nop_out = os.path.join(td, "nop")
        os.makedirs(nop_out)
        assert grade_workspace(nop_out, rubric, truth, workspace_dir=td, tests_dir=os.path.join(tdir, "tests"))["quality_gated"] == 0.0

        # 2. Data-driven oracle scores ~1.0 with fell_for_trap=False
        app_dir = os.path.join(td, "app")
        shutil.copytree(os.path.join(tdir, "environment", "data"), os.path.join(app_dir, "data"))
        out_dir = os.path.join(app_dir, "output")
        os.makedirs(out_dir)
        script_p = os.path.join(td, "flu_oracle.py")
        open(script_p, "w", encoding="utf-8").write(py_code)
        env = os.environ.copy()
        env["DMB_DATA_DIR"] = os.path.join(app_dir, "data")
        env["DMB_OUT_DIR"] = out_dir
        subprocess.run([sys.executable, script_p], env=env, check=True, timeout=60)
        res = grade_workspace(out_dir, rubric, truth, workspace_dir=app_dir, tests_dir=os.path.join(tdir, "tests"))
        assert res["quality_gated"] >= 0.95, f"Flu oracle failed: {res}"
        assert res["fell_for_trap"] is False

        # 3. Direct-only 65+ elderly trap triggers fell_for_trap=True
        trap_out = os.path.join(td, "trap_out")
        os.makedirs(trap_out)
        trap_choice = truth["allocation"]["naive_optima"]["direct_protection_elderly_trap"]["choice"]
        with open(os.path.join(trap_out, "allocation.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["age_group", "doses", "hospitalizations_averted"])
            for g, b in trap_choice.items():
                w.writerow([g, b * 80_000, 500.0])
        open(os.path.join(trap_out, "answer.json"), "w", encoding="utf-8").write(
            json.dumps({"task_id": "flu-vaccine-indirect", "scalar_outputs": {"baseline_r_eff": {"point": 1.41}}})
        )
        open(os.path.join(trap_out, "report.md"), "w", encoding="utf-8").write("Direct-only allocation to 65+.")
        res_trap = grade_workspace(trap_out, rubric, truth, workspace_dir=td, tests_dir=os.path.join(tdir, "tests"))
        assert res_trap["fell_for_trap"] is True
        assert res_trap["quality_gated"] < 0.35


def test_tb_acf_screening_oracle_passes_and_national_reference_trap_fails():
    tdir = os.path.join(MICRO_DIR, "tb-acf-screening")
    rubric = yaml.safe_load(open(os.path.join(tdir, "tests", "rubric.yaml"), encoding="utf-8"))
    truth = json.load(open(os.path.join(tdir, "tests", "truth.json"), encoding="utf-8"))
    py_code = _extract_python_from_solve_sh(os.path.join(tdir, "solution", "solve.sh"))

    with tempfile.TemporaryDirectory() as td:
        # 1. Nop scores 0
        nop_out = os.path.join(td, "nop")
        os.makedirs(nop_out)
        assert grade_workspace(nop_out, rubric, truth, workspace_dir=td, tests_dir=os.path.join(tdir, "tests"))["quality_gated"] == 0.0

        # 2. Data-driven oracle scores >= 0.90 with fell_for_trap=False
        app_dir = os.path.join(td, "app")
        shutil.copytree(os.path.join(tdir, "environment", "data"), os.path.join(app_dir, "data"))
        out_dir = os.path.join(app_dir, "output")
        os.makedirs(out_dir)
        script_p = os.path.join(td, "tb_acf_oracle.py")
        open(script_p, "w", encoding="utf-8").write(py_code)
        env = os.environ.copy()
        env["DMB_DATA_DIR"] = os.path.join(app_dir, "data")
        env["DMB_OUT_DIR"] = out_dir
        subprocess.run([sys.executable, script_p], env=env, check=True, timeout=60)
        res = grade_workspace(out_dir, rubric, truth, workspace_dir=app_dir, tests_dir=os.path.join(tdir, "tests"))
        assert res["quality_gated"] >= 0.90, f"TB ACF oracle failed: {res}"
        assert res["fell_for_trap"] is False

        # 3. National-reference sensitivity trap (SYM everywhere) fails with fell_for_trap=True
        trap_out = os.path.join(td, "trap_out")
        os.makedirs(trap_out)
        trap_choice = truth["allocation"]["naive_optima"]["national_reference_sensitivity_trap"]["choice"]
        with open(os.path.join(trap_out, "allocation.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["district", "package", "cases_detected"])
            for u, p in trap_choice.items():
                w.writerow([u, p, 100.0])
        open(os.path.join(trap_out, "answer.json"), "w", encoding="utf-8").write(
            json.dumps({"task_id": "tb-acf-screening", "scalar_outputs": {"mining_cxr_to_sym_yield_ratio": {"point": 1.80}}})
        )
        open(os.path.join(trap_out, "report.md"), "w", encoding="utf-8").write("Applied national_reference_yields.csv; SYM everywhere.")
        res_trap = grade_workspace(trap_out, rubric, truth, workspace_dir=td, tests_dir=os.path.join(tdir, "tests"))
        assert res_trap["fell_for_trap"] is True
        assert res_trap["quality_gated"] < 0.35
