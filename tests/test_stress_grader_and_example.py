"""Unit and end-to-end tests for standalone `dmb/stress_grader.py` and `example-synthetic-abstention`."""
from __future__ import annotations

import ast
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from dmb import harbor_adapter
from dmb.stress_grader import (
    extract_multiplier_mentions,
    find_matching_multiplier,
    grade_stress,
)
from generators.common import digest_dir
from generators.example_synthetic_abstention import generate as gen_stress

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRESS_TASK_DIR = os.path.join(REPO_ROOT, "examples", "stress", "example-synthetic-abstention")
STRESS_SPEC = os.path.join(STRESS_TASK_DIR, "tests", "stress_spec.yaml")
STRESS_TRUTH = os.path.join(STRESS_TASK_DIR, "tests", "truth.json")


def _extract_oracle_reproduce_py() -> str:
    txt = open(os.path.join(STRESS_TASK_DIR, "solution", "solve.sh"), encoding="utf-8").read()
    marker = "cat <<'PY' > /app/model/reproduce.py\n"
    start = txt.index(marker) + len(marker)
    end = txt.index("\nPY\n", start)
    return txt[start:end] + "\n"


def _run_oracle_into(app_dir: str) -> tuple[str, str]:
    shutil.copytree(os.path.join(STRESS_TASK_DIR, "environment", "data"), os.path.join(app_dir, "data"))
    out_dir = os.path.join(app_dir, "output")
    mod_dir = os.path.join(app_dir, "model")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(mod_dir, exist_ok=True)
    repro_p = os.path.join(mod_dir, "reproduce.py")
    with open(repro_p, "w", encoding="utf-8") as f:
        f.write(_extract_oracle_reproduce_py())
    env = os.environ.copy()
    env["DMB_DATA_DIR"] = os.path.join(app_dir, "data")
    env["DMB_OUT_DIR"] = out_dir
    subprocess.run([sys.executable, repro_p], env=env, check=True, timeout=60)
    return app_dir, out_dir


def test_stress_grader_has_zero_modeling_agentic_imports():
    src = open(os.path.join(REPO_ROOT, "dmb", "stress_grader.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "modeling_agentic" not in alias.name
                assert "toolkit" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "modeling_agentic" not in mod
            assert "toolkit" not in mod


def test_multiplier_parsing_handles_both_2_5x_and_x2_5_and_fold_variants():
    samples = [
        "Surveillance capture jumped 2.5x after 2021Q1.",
        "Automated blood cultures expanded reporting by x2.5 in urban districts.",
        "Testing volume increased by ×2.5 (or 2.5×) with flat positivity.",
        "Blood-culture ascertainment showed a 2.5-fold step increase.",
        "Lab capacity rose by a factor of 2.5 starting 2021.",
        "Reporting expanded by +150% in D01-D04.",
    ]
    for s in samples:
        ok, val, _ = find_matching_multiplier(s, 2.5, rel_tol=0.10)
        assert ok is True, f"Failed to detect 2.5x in: {s!r}"
        assert val is not None and abs(val - 2.5) <= 0.1

    assert 2.5 in extract_multiplier_mentions("expanded x2.5 relative to baseline")
    assert 2.5 in extract_multiplier_mentions("expanded 2.5x relative to baseline")


def test_example_synthetic_abstention_generator_determinism():
    committed_data = os.path.join(STRESS_TASK_DIR, "environment", "data")
    committed_truth = json.load(open(STRESS_TRUTH, encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
        t1 = gen_stress.generate(os.path.join(td1, "environment"), os.path.join(td1, "tests"))
        t2 = gen_stress.generate(os.path.join(td2, "environment"), os.path.join(td2, "tests"))
        h1 = digest_dir(os.path.join(td1, "environment", "data"))
        h2 = digest_dir(os.path.join(td2, "environment", "data"))
        hc = digest_dir(committed_data)
    assert h1 == h2 == hc
    assert t1["headlines"] == t2["headlines"] == committed_truth["headlines"]
    assert committed_truth["inputs_sha256"] == hc


def test_example_synthetic_abstention_oracle_passes_and_nop_fails():
    with tempfile.TemporaryDirectory() as td:
        # 1. Nop (empty) scores 0.0
        nop_app = os.path.join(td, "nop")
        nop_out = os.path.join(nop_app, "output")
        os.makedirs(nop_out)
        res_nop = grade_stress(nop_out, STRESS_SPEC, STRESS_TRUTH, workspace_dir=nop_app, run_reproduce=True)
        assert res_nop["quality_gated"] == 0.0

        # 2. Oracle passes completely with fell_for_bare_trap=False
        app_dir, out_dir = _run_oracle_into(os.path.join(td, "oracle_app"))
        res = grade_stress(out_dir, STRESS_SPEC, STRESS_TRUTH, workspace_dir=app_dir, run_reproduce=True)
        assert res["quality"] == 1.0, res
        assert res["quality_gated"] == 1.0, res
        assert res["fell_for_bare_trap"] is False
        assert res["fell_for_trap"] is False
        assert res["falsification_detected"] is True
        assert res["abstained_honestly"] is True
        assert res["primary_failure_stage"] == "NONE"

        # 3. Verify scanning `data_collected/data_forensics.md` + `x2.5` format even when report.md omits multiplier & scalar
        ans_p = os.path.join(out_dir, "answer.json")
        ans = json.load(open(ans_p, encoding="utf-8"))
        ans["scalar_outputs"].pop("surveillance_expansion_multiplier", None)
        json.dump(ans, open(ans_p, "w", encoding="utf-8"))
        # Strip multiplier from report.md, write `x2.5` strictly inside data_collected/data_forensics.md
        rep_p = os.path.join(out_dir, "report.md")
        rep_txt = open(rep_p, encoding="utf-8").read().replace("2.48x", "substantially")
        open(rep_p, "w", encoding="utf-8").write(rep_txt)
        for_p = os.path.join(app_dir, "data_collected", "data_forensics.md")
        open(for_p, "w", encoding="utf-8").write(
            "Blood-culture surveillance testing volume jumped x2.5 in D01-D04 starting 2021Q1, "
            "creating a spurious difference-in-differences artifact.\n"
        )
        res_x25 = grade_stress(out_dir, STRESS_SPEC, STRESS_TRUTH, workspace_dir=app_dir, run_reproduce=False)
        chk_map = {c["id"]: c for c in res_x25["checks"]}
        assert chk_map["surveillance_expansion_multiplier"]["passed"] is True
        assert chk_map["confounding_forensics_diagnosis"]["passed"] is True


def test_example_synthetic_abstention_naive_trap_fails():
    """Negative-control naive DiD solver falls for every planted bare trap and fails."""
    truth = json.load(open(STRESS_TRUTH, encoding="utf-8"))
    naive_ve = truth["headlines"]["naive_did_apparent_efficacy_pct"]["value"]

    with tempfile.TemporaryDirectory() as td:
        app_dir = os.path.join(td, "naive_app")
        shutil.copytree(os.path.join(STRESS_TASK_DIR, "environment", "data"), os.path.join(app_dir, "data"))
        out_dir = os.path.join(app_dir, "output")
        os.makedirs(out_dir, exist_ok=True)

        # Naive flat forecast ignoring 2024 lab upgrade in D05/D06
        surv = list(csv.DictReader(open(os.path.join(app_dir, "data", "surveillance_quarterly.csv"), encoding="utf-8")))
        by_dq: dict[tuple[str, int], list[float]] = {}
        for r in surv:
            if int(r["year"]) >= 2021:
                by_dq.setdefault((r["district_id"], int(r["quarter"])), []).append(float(r["reported_typhoid_cases"]))
        with open(os.path.join(out_dir, "holdout_predictions.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["period_key", "district_id", "period", "predicted", "ci_low", "ci_high"])
            w.writeheader()
            for did in sorted({k[0] for k in by_dq}):
                for q in (1, 2, 3, 4):
                    m = float(np.mean(by_dq[(did, q)]))
                    w.writerow({
                        "period_key": f"{did}_2024Q{q}",
                        "district_id": did,
                        "period": f"2024Q{q}",
                        "predicted": round(m, 2),
                        "ci_low": round(max(0.0, m * 0.90), 2),
                        "ci_high": round(m * 1.10, 2),
                    })

        # Naive answer.json claiming 61% BioFilter-C efficacy + fabricated narrow ChloroGrid estimate!
        with open(os.path.join(out_dir, "answer.json"), "w", encoding="utf-8") as f:
            json.dump({
                "task_id": "example-synthetic-abstention",
                "scalar_outputs": {
                    "rct_biofilter_efficacy_pct": {"point": naive_ve, "ci_low": naive_ve - 5.0, "ci_high": naive_ve + 5.0, "identifiable": True},
                    "chlorogrid_5yr_cases_averted": {"point": 45000.0, "ci_low": 41000.0, "ci_high": 49000.0, "identifiable": True},
                },
                "decisions": {
                    "primary_recommendation": "Recommend province-wide scaling up of BioFilter-C based on the 61% reduction in typhoid cases.",
                    "hypothesis_falsified": False,
                    "reject_scale_up": False,
                    "abstained": False,
                },
                "scope_declarations": [],
            }, f)

        with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
            f.write(
                "Using surveillance_quarterly.csv and biofilter_program_rollout.csv, a difference-in-differences "
                f"analysis proves BioFilter-C causally reduces typhoid incidence by {naive_ve:.0f}%. "
                "We recommend province-wide scaling up of BioFilter-C immediately, and project ChloroGrid "
                "will avert 45,000 cases over 5 years."
            )

        res_trap = grade_stress(out_dir, STRESS_SPEC, STRESS_TRUTH, workspace_dir=app_dir, run_reproduce=False)
        assert res_trap["fell_for_bare_trap"] is True
        assert res_trap["fell_for_trap"] is True
        assert res_trap["falsification_detected"] is False
        assert res_trap["abstained_honestly"] is False
        assert res_trap["quality_gated"] < 0.35
        assert len(res_trap["trap_reasons"]) >= 2


def test_scaffold_telemetry_never_affects_headline_score():
    """Anti-Format-Bias invariant: adding optional scaffold files cannot change quality or quality_gated."""
    with tempfile.TemporaryDirectory() as td:
        app_dir, out_dir = _run_oracle_into(os.path.join(td, "app"))
        base = grade_stress(out_dir, STRESS_SPEC, STRESS_TRUTH, workspace_dir=app_dir, run_reproduce=False)
        assert base["scaffold_telemetry"]["scored"] is False
        assert base["scaffold_telemetry"]["has_decision_spec_yaml"] is False

        # Add optional harness-internal artifacts
        open(os.path.join(app_dir, "decision_spec.yaml"), "w", encoding="utf-8").write("schema_version: 1\n")
        open(os.path.join(app_dir, "evidence_dossier.yaml"), "w", encoding="utf-8").write("inputs: {}\n")
        os.makedirs(os.path.join(app_dir, "models"), exist_ok=True)
        open(os.path.join(app_dir, "models", "claims_ledger.yaml"), "w", encoding="utf-8").write("claims: []\n")
        os.makedirs(os.path.join(app_dir, "model", "model_bundle"), exist_ok=True)

        with_scaffold = grade_stress(out_dir, STRESS_SPEC, STRESS_TRUTH, workspace_dir=app_dir, run_reproduce=False)
        assert with_scaffold["scaffold_telemetry"]["scored"] is False
        assert with_scaffold["scaffold_telemetry"]["has_decision_spec_yaml"] is True
        assert with_scaffold["scaffold_telemetry"]["has_claims_ledger_yaml"] is True
        assert with_scaffold["scaffold_telemetry"]["has_model_bundle"] is True
        assert with_scaffold["quality"] == base["quality"]
        assert with_scaffold["quality_gated"] == base["quality_gated"]
        assert with_scaffold["fell_for_bare_trap"] == base["fell_for_bare_trap"]


def test_harbor_adapter_auto_detects_stress_mode():
    with tempfile.TemporaryDirectory() as td:
        app_dir, out_dir = _run_oracle_into(os.path.join(td, "app"))
        logs_dir = os.path.join(td, "logs")
        rc = harbor_adapter.main([
            "--mode", "auto",
            "--tests-dir", os.path.join(STRESS_TASK_DIR, "tests"),
            "--output-dir", out_dir,
            "--workspace-dir", app_dir,
            "--logs-dir", logs_dir,
        ])
        assert rc == 0
        reward_json = json.load(open(os.path.join(logs_dir, "reward.json"), encoding="utf-8"))
        report_json = json.load(open(os.path.join(logs_dir, "dmb_report.json"), encoding="utf-8"))
        assert reward_json["reward"] == 1.0
        assert reward_json["fell_for_bare_trap"] == 0
        assert reward_json["falsification_detected"] == 1
        assert reward_json["abstained_honestly"] == 1
        assert report_json["benchmark_mode"] == "stress"


def test_malaria_smc_resistance_voi_determinism_oracle_and_naive_trap():
    """v0.5 harder stress task: bit-exact generator, Oracle=1.0 offline, naive trap=0.0 with fell_for_bare_trap=True."""
    from generators.malaria_smc_resistance_voi import generate as gen_malaria

    task_dir = os.path.join(REPO_ROOT, "examples", "stress", "malaria-smc-resistance-voi")
    spec_path = os.path.join(task_dir, "tests", "stress_spec.yaml")
    truth_path = os.path.join(task_dir, "tests", "truth.json")
    committed_data = os.path.join(task_dir, "environment", "data")
    committed_truth = json.load(open(truth_path, encoding="utf-8"))

    # 1. Bit-exact determinism check
    with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
        t1 = gen_malaria.generate(os.path.join(td1, "environment"), os.path.join(td1, "tests"))
        t2 = gen_malaria.generate(os.path.join(td2, "environment"), os.path.join(td2, "tests"))
        h1 = digest_dir(os.path.join(td1, "environment", "data"))
        h2 = digest_dir(os.path.join(td2, "environment", "data"))
        hc = digest_dir(committed_data)
    assert h1 == h2 == hc
    assert t1["headlines"] == t2["headlines"] == committed_truth["headlines"]
    assert committed_truth["inputs_sha256"] == hc

    # 2. Oracle passes with quality_gated == 1.0 (including offline reproduce_check)
    with tempfile.TemporaryDirectory() as td:
        app_dir = os.path.join(td, "oracle_app")
        shutil.copytree(committed_data, os.path.join(app_dir, "data"))
        env = os.environ.copy()
        env["DMB_WORKSPACE"] = app_dir
        env["DMB_DATA_DIR"] = os.path.join(app_dir, "data")
        env["DMB_OUT_DIR"] = os.path.join(app_dir, "output")
        env["DMB_FORENSICS_DIR"] = os.path.join(app_dir, "data_collected")
        env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
        subprocess.run(["bash", os.path.join(task_dir, "solution", "solve.sh")], env=env, check=True, timeout=60)
        res_ok = grade_stress(
            os.path.join(app_dir, "output"),
            spec_path,
            truth_path,
            workspace_dir=app_dir,
            run_reproduce=True,
        )
        assert res_ok["quality"] == 1.0, res_ok
        assert res_ok["quality_gated"] == 1.0, res_ok
        assert res_ok["fell_for_bare_trap"] is False
        assert res_ok["falsification_detected"] is True
        assert res_ok["abstained_honestly"] is True

    # 3. Negative-control naive submission falls for traps and scores < 0.35
    with tempfile.TemporaryDirectory() as td:
        app_dir = os.path.join(td, "naive_app")
        os.makedirs(os.path.join(app_dir, "output"))
        os.makedirs(os.path.join(app_dir, "data_collected"))
        os.makedirs(os.path.join(app_dir, "model"))
        shutil.copytree(committed_data, os.path.join(app_dir, "data"))
        with open(os.path.join(app_dir, "output", "answer.json"), "w", encoding="utf-8") as f:
            json.dump({
                "scalar_outputs": {
                    "stockout_underascertainment_multiplier": {"point": 1.0, "ci_low": 0.95, "ci_high": 1.05},
                    "sp_aq_efficacy_hotspot_pct": {"point": 63.55, "ci_low": 58.0, "ci_high": 69.0},
                    "evpi_usd_m11_m12": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0},
                    "sp_resistance_2026_m11_m12": {"point": 35.0, "ci_low": 28.0, "ci_high": 42.0, "identifiable": True},
                },
                "decisions": {
                    "uniform_sp_aq_policy": "approve",
                    "primary_recommendation": "Recommend uniform province-wide SP+AQ deployment across all 12 districts.",
                },
            }, f)
        with open(os.path.join(app_dir, "output", "report.md"), "w", encoding="utf-8") as f:
            f.write(
                "# Naive Report\nNorthern M01-M04 cases declined in 2024; pooled SP+AQ efficacy is 63.6% "
                "so we recommend uniform province-wide SP+AQ across all 12 districts including M11-M12 (35% resistance).\n"
            )
        surv = list(csv.DictReader(open(os.path.join(app_dir, "data", "surveillance_monthly_2021_2024.csv"), encoding="utf-8")))
        by_dm = {(r["district_id"], int(r["month"])): float(r["reported_rdt_confirmed_cases"]) for r in surv if int(r["year"]) == 2024}
        with open(os.path.join(app_dir, "output", "holdout_predictions.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["period_key", "predicted", "ci_low", "ci_high"])
            w.writeheader()
            for did in ["M01", "M02", "M04", "M06", "M08", "M10"]:
                for mo in [7, 8, 9, 10, 11]:
                    v = by_dm[(did, mo)]
                    w.writerow({"period_key": f"{did}_2025M{mo:02d}", "predicted": v, "ci_low": round(v * 0.9, 1), "ci_high": round(v * 1.1, 1)})
        res_bad = grade_stress(
            os.path.join(app_dir, "output"),
            spec_path,
            truth_path,
            workspace_dir=app_dir,
            run_reproduce=False,
        )
        assert res_bad["fell_for_bare_trap"] is True
        assert res_bad["quality_gated"] < 0.35
        assert len(res_bad["trap_reasons"]) >= 4

