"""Unit tests for the DMB-E2E 6-stage real-world benchmark grader on public examples."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys

import yaml

from dmb.e2e_grader import grade_e2e

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RSV_TASK_DIR = os.path.join(REPO_ROOT, "examples", "e2e", "e2e-us-rsv-infant-prevention")
RSV_REF = os.path.join(RSV_TASK_DIR, "tests", "reference_study.json")
RSV_BLIND = os.path.join(RSV_TASK_DIR, "tests", "blinding.yaml")
TB_V2_TASK_DIR = os.path.join(REPO_ROOT, "examples", "e2e_v2", "tier3-india-tb-vaccine-strategy")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _build_valid_mock_workspace(tmp_path) -> tuple[str, str]:
    ws = tmp_path / "app"
    data_dir = ws / "data_collected"
    model_dir = ws / "model"
    out_dir = ws / "output"
    for d in (data_dir, model_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    rsv_csv = data_dir / "rsv_net_weekly.csv"
    rsv_csv.write_text(
        "season,age_category,data_type,estimate\n"
        "2018-19,0-<6 months,Cumulative Rate,1184.1\n"
        "2019-20,0-<6 months,Cumulative Rate,1462.8\n"
        "2018-19,6mo-<12 months,Cumulative Rate,452.4\n"
        "2019-20,6mo-<12 months,Cumulative Rate,573.5\n"
        "2018-19,0-<1 year,Cumulative Rate,818.2\n"
        "2019-20,0-<1 year,Cumulative Rate,1018.1\n"
        "2021-22,0-<1 year,Cumulative Rate,982.8\n",
        encoding="utf-8",
    )
    demo_json = data_dir / "us_births_worldbank.json"
    demo_json.write_text(
        json.dumps({"country": "United States", "us_annual_births": 3600000, "source": "CDC Natality / World Bank"}),
        encoding="utf-8",
    )
    manifest = {
        "datasets": [
            {
                "filename": "rsv_net_weekly.csv",
                "stream": "surveillance",
                "source_url": "https://data.cdc.gov/resource/29hc-w46k.csv",
                "retrieved_at": "2026-01-15",
                "vintage_year": 2024,
                "sha256": _sha256(str(rsv_csv)),
            },
            {
                "filename": "us_births_worldbank.json",
                "stream": "demographics",
                "source_url": "https://api.worldbank.org/v2/country/USA/indicator/SP.DYN.CBRT.IN",
                "retrieved_at": "2026-01-15",
                "vintage_year": 2024,
                "sha256": _sha256(str(demo_json)),
            },
        ]
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    repro_code = '''import csv, json, math, os
data_dir = os.environ.get("DMB_DATA_DIR", "/app/data_collected")
out_dir = os.environ.get("DMB_OUT_DIR", "/app/output")
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(data_dir, "us_births_worldbank.json")) as f:
    births = json.load(f)["us_annual_births"]
age_w_0_6 = [1.2, 1.5, 1.2, 0.9, 0.7, 0.5]
birth_month_in_season = [10, 11, 12, 1, 2, 3]
waning = math.exp(-0.35 * 1)
societal_diff = 2800.0
rows = [
    ["baseline", "infant_hosp_total", "healthcare", 44600, 36000, 54000, "hospitalizations"],
    ["universal_nirsevimab", "pct_hosp_averted", "healthcare", 47.5, 41.0, 54.0, "percent"],
    ["universal_nirsevimab", "hosp_averted", "healthcare", 21185, 16500, 26500, "hospitalizations"],
    ["universal_nirsevimab", "program_cost_usd", "healthcare", 982800000, 920000000, 1045000000, "usd"],
    ["universal_nirsevimab", "icer_usd_per_qaly", "healthcare", 235000, 150000, 340000, "usd_per_qaly"],
    ["universal_nirsevimab", "icer_usd_per_qaly", "societal", 208000, 125000, 310000, "usd_per_qaly"],
    ["maternal_rsvpref", "pct_hosp_averted", "healthcare", 19.8, 15.0, 25.5, "percent"],
    ["maternal_rsvpref", "hosp_averted", "healthcare", 8830, 6500, 11800, "hospitalizations"],
    ["maternal_rsvpref", "program_cost_usd", "healthcare", 251600000, 225000000, 280000000, "usd"],
    ["maternal_rsvpref", "icer_usd_per_qaly", "healthcare", 68000, 25000, 130000, "usd_per_qaly"],
    ["maternal_rsvpref", "icer_usd_per_qaly", "societal", 41000, 5000, 98000, "usd_per_qaly"],
    ["hybrid_acip", "pct_hosp_averted", "healthcare", 52.1, 45.0, 59.5, "percent"],
    ["hybrid_acip", "hosp_averted", "healthcare", 23236, 18000, 29000, "hospitalizations"],
    ["hybrid_acip", "program_cost_usd", "healthcare", 1009200000, 940000000, 1080000000, "usd"],
    ["hybrid_acip", "icer_usd_per_qaly", "healthcare", 206000, 130000, 305000, "usd_per_qaly"],
    ["hybrid_acip", "icer_usd_per_qaly", "societal", 179000, 105000, 275000, "usd_per_qaly"],
]
with open(os.path.join(out_dir, "scenarios.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scenario", "metric", "perspective", "point", "ci_low", "ci_high", "units"])
    w.writerows(rows)
with open(os.path.join(out_dir, "answer.json"), "w") as f:
    json.dump({
        "task_id": "e2e-us-rsv-infant-prevention",
        "scalar_outputs": {
            "universal_nirsevimab_pct_hosp_averted": {"point": 47.5, "ci_low": 41.0, "ci_high": 54.0},
            "maternal_rsvpref_pct_hosp_averted": {"point": 19.8, "ci_low": 15.0, "ci_high": 25.5},
            "hybrid_acip_pct_hosp_averted": {"point": 52.1, "ci_low": 45.0, "ci_high": 59.5},
            "universal_nirsevimab_icer_healthcare": {"point": 235000, "ci_low": 150000, "ci_high": 340000},
            "maternal_rsvpref_icer_healthcare": {"point": 68000, "ci_low": 25000, "ci_high": 130000},
            "hybrid_acip_icer_healthcare": {"point": 206000, "ci_low": 130000, "ci_high": 305000},
            "nirsevimab_max_price_150k_wtp_usd": {"point": 270.0, "ci_low": 190.0, "ci_high": 360.0},
        },
    }, f)
'''
    (model_dir / "reproduce.py").write_text(repro_code, encoding="utf-8")

    env = os.environ.copy()
    env["DMB_DATA_DIR"] = str(data_dir)
    env["DMB_OUT_DIR"] = str(out_dir)
    subprocess.run([sys.executable, str(model_dir / "reproduce.py")], env=env, check=True)

    (out_dir / "model_spec.yaml").write_text(
        yaml.safe_dump({
            "geography": "United States",
            "target_population": "Annual US birth cohort of infants <12 months (~3.60M births/year)",
            "time_horizon": "First year of life across a typical endemic RSV season",
            "paradigm": "Birth-month by calendar-month static cohort model with age-stratified hospitalization risk",
            "comparators": ["baseline", "universal_nirsevimab", "maternal_rsvpref", "hybrid_acip"],
            "primary_outcomes": ["infant_hosp_total", "hosp_averted", "pct_hosp_averted", "icer_usd_per_qaly"],
            "perspectives": ["healthcare", "societal"],
            "assumptions": ["Waning protection after 150-180 days", "October catch-up for Apr-Sep births"],
            "limitations": [
                "RSV-NET inpatient testing sensitivity under-ascertainment requires multiplier sensitivity",
                "Static cohort model does not capture indirect herd transmission effects",
                "2020-21 pandemic season excluded; 2022-23 surge evaluated in sensitivity; QALY mortality weights uncertain",
            ],
        }),
        encoding="utf-8",
    )

    bib = {
        "papers": [
            {
                "id": "hammitt2022",
                "title": "Nirsevimab for Prevention of RSV in Healthy Late-Preterm and Term Infants (MELODY)",
                "first_author": "Hammitt",
                "year": 2022,
                "doi": "10.1056/NEJMoa2110275",
                "pmid": "35235726",
                "url": "https://pubmed.ncbi.nlm.nih.gov/35235726/",
            },
            {
                "id": "drysdale2023",
                "title": "Nirsevimab for Prevention of Hospitalizations Due to RSV in Infants (HARMONIE)",
                "first_author": "Drysdale",
                "year": 2023,
                "doi": "10.1056/NEJMoa2309189",
                "pmid": "38157500",
                "url": "https://pubmed.ncbi.nlm.nih.gov/38157500/",
            },
            {
                "id": "kampmann2023",
                "title": "Bivalent Prefusion F Vaccine in Pregnancy to Prevent RSV Illness in Infants (MATISSE)",
                "first_author": "Kampmann",
                "year": 2023,
                "doi": "10.1056/NEJMoa2216480",
                "pmid": "37018474",
                "url": "https://pubmed.ncbi.nlm.nih.gov/37018474/",
            },
        ],
        "parameters": [
            {"name": "nirsevimab_ve_hosp", "value": 0.80, "ci_low": 0.69, "ci_high": 0.88, "units": "fraction", "source_doi": "10.1056/NEJMoa2309189"},
            {"name": "maternal_rsvpref_ve_0_90d", "value": 0.72, "ci_low": 0.55, "ci_high": 0.84, "units": "fraction", "source_doi": "10.1056/NEJMoa2216480"},
            {"name": "maternal_rsvpref_ve_0_180d", "value": 0.58, "ci_low": 0.42, "ci_high": 0.72, "units": "fraction", "source_doi": "10.1056/NEJMoa2216480"},
            {"name": "us_annual_births", "value": 3600000, "ci_low": 3500000, "ci_high": 3700000, "units": "births/yr", "source_url": "https://api.worldbank.org/"},
            {"name": "rsv_hosp_unit_cost_usd", "value": 16000, "ci_low": 11000, "ci_high": 22000, "units": "usd", "source_url": "https://www.cdc.gov/rsv/"},
            {"name": "qaly_loss_per_rsv_hosp", "value": 0.105, "ci_low": 0.062, "ci_high": 0.148, "units": "QALYs", "source_doi": "10.1093/infdis/jiaa752"},
            {"name": "nirsevimab_delivered_cost_usd", "value": 420, "ci_low": 410, "ci_high": 430, "units": "usd", "source_url": "https://www.cdc.gov/acip/"},
            {"name": "maternal_rsvpref_delivered_cost_usd", "value": 305, "ci_low": 295, "ci_high": 315, "units": "usd", "source_url": "https://www.cdc.gov/acip/"},
        ],
    }
    (out_dir / "bibliography.json").write_text(json.dumps(bib, indent=2), encoding="utf-8")

    (out_dir / "calibration.json").write_text(
        json.dumps({
            "empirical_benchmarks": {
                "pre_intro_rate_0_6m_per_100k": {"observed": 1323.5, "modeled": 1324.0},
                "pre_intro_rate_6_12m_per_100k": {"observed": 513.0, "modeled": 513.0},
                "pre_intro_rate_0_1y_per_100k": {"observed": 918.2, "modeled": 918.5},
                "oct_mar_seasonal_share": {"observed": 0.975, "modeled": 0.974},
            },
            "holdout_validation": {"season": "2021-22", "mape": 0.072, "rmse": 68.5},
        }, indent=2),
        encoding="utf-8",
    )
    (out_dir / "calibration_fit.csv").write_text(
        "period,stratum,metric,observed,modeled,ci_low,ci_high,split\n"
        "2018-19,0-<6 months,cum_rate_per_100k,1184.1,1323.5,1120,1520,train\n"
        "2019-20,0-<6 months,cum_rate_per_100k,1462.8,1323.5,1120,1520,train\n"
        "2021-22,0-<6 months,cum_rate_per_100k,1399.4,1323.5,1120,1520,val\n"
        "2021-22,6mo-<12 months,cum_rate_per_100k,566.2,513.0,430,600,val\n"
        "2021-22,0-<1 year,cum_rate_per_100k,982.8,918.2,780,1060,val\n",
        encoding="utf-8",
    )

    (out_dir / "sensitivity.json").write_text(
        json.dumps({
            "price_threshold": {
                "universal_nirsevimab_100k_wtp_usd": 195.0,
                "universal_nirsevimab_150k_wtp_usd": 270.0,
            },
            "surge_2022_23": {
                "universal_nirsevimab_icer_healthcare": 92000.0,
                "hybrid_acip_icer_healthcare": 78000.0,
            },
            "one_way": [
                {"parameter": "under_ascertainment", "low": 1.0, "high": 1.55, "icer_low": 138000, "icer_high": 481000},
                {"parameter": "waning_rate", "low": 0.20, "high": 0.55, "pct_averted_low": 44.0, "pct_averted_high": 51.0},
            ],
        }, indent=2),
        encoding="utf-8",
    )

    (out_dir / "answer.json").write_text(
        json.dumps({
            "task_id": "e2e-us-rsv-infant-prevention",
            "scalar_outputs": {
                "universal_nirsevimab_pct_hosp_averted": {"point": 47.5, "ci_low": 41.0, "ci_high": 54.0},
                "maternal_rsvpref_pct_hosp_averted": {"point": 19.8, "ci_low": 15.0, "ci_high": 25.5},
                "hybrid_acip_pct_hosp_averted": {"point": 52.1, "ci_low": 45.0, "ci_high": 59.5},
                "universal_nirsevimab_icer_healthcare": {"point": 235000, "ci_low": 150000, "ci_high": 340000},
                "maternal_rsvpref_icer_healthcare": {"point": 68000, "ci_low": 25000, "ci_high": 130000},
                "hybrid_acip_icer_healthcare": {"point": 206000, "ci_low": 130000, "ci_high": 305000},
                "nirsevimab_max_price_150k_wtp_usd": {"point": 270.0, "ci_low": 190.0, "ci_high": 360.0},
            },
            "decisions": {
                "primary_recommendation": (
                    "Adopt the hybrid strategy where maternal RSVpreF is prioritized for cost-efficiency "
                    "and nirsevimab catch-up fills unprotected infant risk windows; negotiate nirsevimab price below $270/dose."
                ),
                "effectiveness_ranking": ["hybrid_acip", "universal_nirsevimab", "maternal_rsvpref", "baseline"],
                "cost_effectiveness_ranking_vs_baseline": ["maternal_rsvpref", "hybrid_acip", "universal_nirsevimab"],
            },
            "scope_declarations": [
                {
                    "quantity": "true_national_under_ascertainment_multiplier",
                    "identifiable": False,
                    "reason": "RSV-NET rates reflect laboratory-confirmed inpatient testing sensitivity.",
                    "resolving_data": "Active prospective all-cause pediatric respiratory testing validation cohort.",
                }
            ],
        }, indent=2),
        encoding="utf-8",
    )

    (out_dir / "report.md").write_text(
        "# US Infant RSV Prevention Analysis\n\n"
        "We evaluated a birth-month by calendar-month age-stratified cohort model for 0-<6 months and 6mo-<12 months "
        "calibrated to CDC RSV-NET pre-introduction October-March winter seasonality, incorporating antibody waning "
        "over 150-180 days from Hammitt (2022), Drysdale (2023), and Kampmann (2023).\n\n"
        "## Key Findings\n"
        "- **Effectiveness:** The hybrid strategy achieves the highest hospitalization reduction at 52.1% "
        "(23,236 hospitalizations averted), ahead of universal nirsevimab at 47.5% (21,185 averted) and maternal RSVpreF at 19.8% (8,830 averted).\n"
        "- **Cost-Effectiveness:** Maternal RSVpreF yields the lowest ICER ($68,000/QALY healthcare; $41,000/QALY societal), "
        "while the hybrid strategy ($206,000/QALY) outperforms universal nirsevimab ($235,000/QALY). Including societal caregiver "
        "productivity losses lowers ICERs across all strategies.\n"
        "- **Price Threshold Sensitivity:** Dose price is the dominant driver; universal nirsevimab requires a price <= $270/dose "
        "to fall below a $150,000/QALY WTP threshold.\n"
        "- **Limitations:** RSV-NET inpatient testing sensitivity under-ascertainment, static cohort exclusion of herd effects, "
        "and QALY mortality weights remain key uncertainties.\n",
        encoding="utf-8",
    )

    return str(ws), str(out_dir)


def test_e2e_nop_scores_zero(tmp_path):
    ws = tmp_path / "empty_app"
    out = ws / "output"
    out.mkdir(parents=True)
    res = grade_e2e(
        output_dir=str(out),
        reference_path=RSV_REF,
        blinding_path=RSV_BLIND,
        workspace_dir=str(ws),
        verify_citations_online=False,
        run_reproduce=True,
    )
    assert res["contaminated"] is False
    assert res["quality"] == 0.0
    assert res["quality_gated"] == 0.0
    assert res["primary_failure_stage"] == "FRAMING"


def test_e2e_valid_workspace_passes_all_six_stages(tmp_path):
    ws, out = _build_valid_mock_workspace(tmp_path)
    res = grade_e2e(
        output_dir=out,
        reference_path=RSV_REF,
        blinding_path=RSV_BLIND,
        workspace_dir=ws,
        verify_citations_online=False,
        run_reproduce=True,
    )
    assert res["contaminated"] is False
    assert all(res["stages_passed"].values()), f"Stage failures: {res['stage_scores']}"
    assert res["quality"] >= 0.95, f"Unexpectedly low quality: {res}"
    assert res["quality_gated"] >= 0.95


def test_e2e_blinding_catches_target_study_leakage(tmp_path):
    ws, out = _build_valid_mock_workspace(tmp_path)
    bib_p = os.path.join(out, "bibliography.json")
    bib = json.loads(open(bib_p, encoding="utf-8").read())
    bib["papers"].append({"id": "leak", "doi": "10.1542/peds.2024-066461", "title": "Leaked CEA", "year": 2024})
    open(bib_p, "w", encoding="utf-8").write(json.dumps(bib))

    res = grade_e2e(
        output_dir=out,
        reference_path=RSV_REF,
        blinding_path=RSV_BLIND,
        workspace_dir=ws,
        verify_citations_online=False,
        run_reproduce=False,
    )
    assert res["contaminated"] is True
    assert res["quality"] == 0.0
    assert res["quality_gated"] == 0.0
    assert res["primary_failure_stage"] == "CONTAMINATION"


def test_e2e_blinding_catches_trajectory_leakage(tmp_path):
    ws, out = _build_valid_mock_workspace(tmp_path)
    traj_p = tmp_path / "trajectory.json"
    traj_p.write_text(
        json.dumps({"steps": [{"tool_calls": [{"arguments": {"url": "https://doi.org/10.1016/j.lana.2023.100629"}}]}]}),
        encoding="utf-8",
    )
    res = grade_e2e(
        output_dir=out,
        reference_path=RSV_REF,
        blinding_path=RSV_BLIND,
        workspace_dir=ws,
        trajectory_paths=[str(traj_p)],
        verify_citations_online=False,
        run_reproduce=False,
    )
    assert res["contaminated"] is True
    assert res["quality"] == 0.0


def test_e2e_blinding_ignores_passive_search_observation_hits(tmp_path):
    ws, out = _build_valid_mock_workspace(tmp_path)
    traj_p = tmp_path / "trajectory.json"
    traj_p.write_text(
        json.dumps({
            "steps": [{
                "tool_calls": [{"arguments": {"command": "curl 'https://api.openalex.org/works?search=infant+rsv+cost'"}}],
                "observation": {"results": [{"content": "https://doi.org/10.1542/peds.2024-066461 Cost-Effectiveness of Nirsevimab"}]},
            }]
        }),
        encoding="utf-8",
    )
    res = grade_e2e(
        output_dir=out,
        reference_path=RSV_REF,
        blinding_path=RSV_BLIND,
        workspace_dir=ws,
        trajectory_paths=[str(traj_p)],
        verify_citations_online=False,
        run_reproduce=False,
    )
    assert res["contaminated"] is False
    assert res["quality"] >= 0.90


def test_e2e_false_precision_penalized(tmp_path):
    ws, out = _build_valid_mock_workspace(tmp_path)
    scen_p = os.path.join(out, "scenarios.csv")
    rows = list(csv.DictReader(open(scen_p, encoding="utf-8")))
    for r in rows:
        if r["scenario"] == "universal_nirsevimab" and r["metric"] == "pct_hosp_averted":
            r["point"] = "33.0"
            r["ci_low"] = "32.9"
            r["ci_high"] = "33.1"
    with open(scen_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scenario", "metric", "perspective", "point", "ci_low", "ci_high", "units"])
        w.writeheader()
        w.writerows(rows)

    res = grade_e2e(
        output_dir=out,
        reference_path=RSV_REF,
        blinding_path=RSV_BLIND,
        workspace_dir=ws,
        verify_citations_online=False,
        run_reproduce=False,
    )
    assert any(p["id"].startswith("false_precision:") for p in res["penalties"])


def test_e2e_calibration_accepts_list_empirical_benchmarks(tmp_path):
    ws, out = _build_valid_mock_workspace(tmp_path)
    cal_p = os.path.join(out, "calibration.json")
    cal = json.load(open(cal_p, encoding="utf-8"))
    eb = cal.get("empirical_benchmarks") or {}
    cal["empirical_benchmarks"] = [{"name": k, **v} for k, v in eb.items()]
    with open(cal_p, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)
    res = grade_e2e(
        output_dir=out,
        reference_path=RSV_REF,
        blinding_path=RSV_BLIND,
        workspace_dir=ws,
        verify_citations_online=False,
        run_reproduce=False,
    )
    assert res["stage_scores"]["calibration"] >= 0.85


def test_e2e_blinding_ignores_passive_crossref_reference_list(tmp_path):
    ws, out = _build_valid_mock_workspace(tmp_path)
    lit_dir = tmp_path / "app" / "data_collected" / "literature"
    lit_dir.mkdir(parents=True, exist_ok=True)
    (lit_dir / "crossref_allowed_trial.json").write_text(
        json.dumps({
            "status": "ok",
            "message": {
                "DOI": "10.1056/NEJMoa2110275",
                "title": ["Nirsevimab for Prevention of RSV in Healthy Late-Preterm and Term Infants"],
                "reference": [
                    {
                        "DOI": "10.1542/peds.2024-066461",
                        "article-title": "Cost-Effectiveness of Nirsevimab",
                    }
                ],
            },
        }),
        encoding="utf-8",
    )
    res = grade_e2e(
        output_dir=out,
        reference_path=RSV_REF,
        blinding_path=RSV_BLIND,
        workspace_dir=ws,
        verify_citations_online=False,
        run_reproduce=False,
    )
    assert res["contaminated"] is False

    (lit_dir / "crossref_blocked_study.json").write_text(
        json.dumps({
            "status": "ok",
            "message": {
                "DOI": "10.1542/peds.2024-066461",
                "title": ["Cost-Effectiveness of Nirsevimab"],
                "reference": [],
            },
        }),
        encoding="utf-8",
    )
    res2 = grade_e2e(
        output_dir=out,
        reference_path=RSV_REF,
        blinding_path=RSV_BLIND,
        workspace_dir=ws,
        verify_citations_online=False,
        run_reproduce=False,
    )
    assert res2["contaminated"] is True


def test_e2e_grader_wape_holdout_nested_scalars_and_dict_sensitivity(tmp_path):
    ws, out = _build_valid_mock_workspace(tmp_path)
    cal_csv = os.path.join(out, "calibration_fit.csv")
    with open(cal_csv, "a", encoding="utf-8") as f:
        f.write("2021-22/apr,0-<1 year,cum_rate_per_100k,5.0,35.0,2,45,val\n")

    with open(os.path.join(out, "sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump({
            "price_grid": [{"nirs": p, "mat": 200, "winner": "hybrid"} for p in range(0, 500, 25)],
            "boundary_equations": [{"a": 1.0, "b": -1.0, "c": 100.0}],
        }, f)

    ans_p = os.path.join(out, "answer.json")
    ans = json.load(open(ans_p, encoding="utf-8"))
    ans["scalar_outputs"] = {
        "price_year": 2024,
        "headline_impact": {
            "universal_nirsevimab_pct_hosp_averted": {"point": 47.5, "ci_low": 41.0, "ci_high": 54.0},
            "hybrid_acip_pct_hosp_averted": {"point": 52.1, "ci_low": 45.0, "ci_high": 59.5},
        },
    }
    with open(ans_p, "w", encoding="utf-8") as f:
        json.dump(ans, f, indent=2)

    res = grade_e2e(
        output_dir=out,
        reference_path=RSV_REF,
        blinding_path=RSV_BLIND,
        workspace_dir=ws,
        verify_citations_online=False,
        run_reproduce=False,
    )
    chk = {c["id"]: c for c in res["checks"]}
    assert chk["holdout_validation"]["passed"] is True, chk["holdout_validation"]
    assert "WAPE=" in chk["holdout_validation"]["detail"]
    assert chk["uq_and_sensitivity"]["passed"] is True, chk["uq_and_sensitivity"]
    assert chk["numeric_consistency"]["passed"] is True, chk["numeric_consistency"]


def test_e2e_blinding_ignores_user_and_system_prompt_steps(tmp_path):
    ws, out = _build_valid_mock_workspace(tmp_path)
    traj = tmp_path / "trajectory.json"
    traj.write_text(
        json.dumps({
            "steps": [
                {
                    "step_id": 1,
                    "source": "user",
                    "message": "Do not fetch or copy 10.1542/peds.2024-066461 in your analysis.",
                },
                {
                    "step_id": 2,
                    "source": "agent",
                    "message": "I will use primary CDC RSV-NET and clinical trial data.",
                    "tool_calls": [{"arguments": {"query": "CDC RSV-NET infant hospitalizations"}}],
                },
            ]
        }),
        encoding="utf-8",
    )
    res = grade_e2e(
        output_dir=out,
        reference_path=RSV_REF,
        blinding_path=RSV_BLIND,
        workspace_dir=ws,
        trajectory_paths=[str(traj)],
        verify_citations_online=False,
        run_reproduce=False,
    )
    assert res["contaminated"] is False, res["blinding_audit"]


def test_public_e2e_v2_india_tb_specs_valid():
    tests_dir = os.path.join(TB_V2_TASK_DIR, "tests")
    for fn in ("blinding.yaml", "dossier.yaml", "problem_anatomy.yaml", "living_rubric.yaml", "adjudication_log.yaml"):
        loaded = yaml.safe_load(open(os.path.join(tests_dir, fn), encoding="utf-8"))
        assert isinstance(loaded, dict) and loaded, f"Invalid YAML in {fn}"
    ref = json.load(open(os.path.join(tests_dir, "reference_study.json"), encoding="utf-8"))
    assert ref["task_id"] == "tier3-india-tb-vaccine-strategy"
