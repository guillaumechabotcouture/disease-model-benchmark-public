"""Interactive Offline HTML Modeling Review Deck Generator for DMB-E2E Trials.

Compiles one or more saved Harbor trial snapshots into a self-contained, zero-CDN,
interactive HTML presentation deck structured around a senior epidemiologist's
calibration-first 7-step audit workflow:

  1. Question, Scope & Known Data Traps
  2. Data Forensics & Empirical Inputs
  3. Model Structure, Equations & Code Explorer
  4. Calibration Fit, Active-Season Slicing & Residuals (interactive SVG charts)
  5. Unfitted / Emergent Diagnostics & Sanity Checks
  6. Final Policy Answer, Efficiency Frontier & 95% UIs (interactive CE plane + table)
  7. Sensitivity Analysis, Bivariate Heatmaps, Robustness & Limitations

Includes a persistent interactive Feedback & Grading Dock (auto-saved to browser
localStorage) that exports a YAML scoresheet directly compatible with
`dmb import-human-calibration`.
"""
from __future__ import annotations

import ast
import csv
import datetime
import html
import io
import json
import math
import os
import random
import re
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from typing import Any

from dmb.reasoning_audit import (
    _read_csv_rows,
    _read_truncated,
    audit_reasoning_red_flags,
    compute_quantitative_calibration_forensics,
)
from dmb.reasoning_judge import _blind_prompt_text, _detect_trial_agent_family
from dmb.rubric_evolution import _find_task_tests_dir, load_yaml_safe

TASK_TITLES: dict[str, str] = {
    "tier3-india-tb-vaccine-strategy": "India TB Vaccine Strategy (M72/AS01E & BCG-Revaccination)",
    "e2e-us-rsv-infant-prevention": "U.S. Infant RSV Prevention (Nirsevimab & Maternal RSVpreF)",
}


def _humanize_task_id(task_id: str) -> str:
    """Convert a slug like 'tier3-india-tb-vaccine-strategy' into a readable title."""
    acronyms = {"tb", "rsv", "hiv", "hcv", "amr", "us", "usa", "uk", "who", "cdc", "e2e", "ocv", "cea"}
    parts = [p for p in re.split(r"[-_]+", str(task_id or "").strip()) if p]
    if parts and re.match(r"^(tier\d+|e2e|s\d+)$", parts[0], flags=re.I) and len(parts) > 1:
        parts = parts[1:]
    out = [p.upper() if p.lower() in acronyms else p.capitalize() for p in parts]
    return " ".join(out) if out else str(task_id)


def _resolve_task_title(task_id: str, tests_dir: str | None, dossier: dict[str, Any], anatomy: dict[str, Any]) -> str:
    """Resolve a human-readable task title dynamically from dossier.yaml, task.toml, or task_id."""
    for cand in (dossier.get("task_title"), dossier.get("title"), anatomy.get("task_title")):
        s = str(cand or "").strip()
        if s:
            return re.sub(r"^Multi-Paper Modeling Dossier:\s*", "", s, flags=re.I).strip()
    if tests_dir:
        toml_p = os.path.join(os.path.dirname(tests_dir), "task.toml")
        if os.path.isfile(toml_p):
            try:
                raw_t = open(toml_p, encoding="utf-8", errors="replace").read()
                m = re.search(r'^\s*title\s*=\s*"([^"]+)"', raw_t, flags=re.M)
                if m:
                    return m.group(1).strip()
            except OSError:
                pass
    return TASK_TITLES.get(task_id) or _humanize_task_id(task_id)


def _safe_float(val: Any) -> float | None:
    try:
        x = float(val)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None and ensure strict JSON-serializable primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_json(x) for x in obj]
    return str(obj)


def _blind_obj(obj: Any, enabled: bool) -> Any:
    if not enabled:
        return obj
    if isinstance(obj, str):
        return _blind_prompt_text(obj)
    if isinstance(obj, list):
        return [_blind_obj(x, enabled) for x in obj]
    if isinstance(obj, dict):
        return {k: _blind_obj(v, enabled) for k, v in obj.items()}
    return obj


def _split_report_sections(report_md: str) -> list[dict[str, str]]:
    """Split markdown report into top-level ## sections for contextual chapter display."""
    if not report_md.strip():
        return []
    sections: list[dict[str, str]] = []
    cur_title = "Overview"
    cur_lines: list[str] = []
    for line in report_md.splitlines():
        if re.match(r"^##\s+", line):
            if cur_lines and "".join(cur_lines).strip():
                sections.append({"title": cur_title, "body": "\n".join(cur_lines).strip()})
            cur_title = re.sub(r"^##\s+", "", line).strip()
            cur_lines = []
        else:
            cur_lines.append(line)
    if cur_lines and "".join(cur_lines).strip():
        sections.append({"title": cur_title, "body": "\n".join(cur_lines).strip()})
    return sections


def _extract_code_outline(code: str) -> list[dict[str, Any]]:
    """Extract top-level function definitions + line numbers from model/reproduce.py via AST."""
    if not code.strip():
        return []
    outline: list[dict[str, Any]] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            doc = (ast.get_docstring(node) or "").splitlines()
            first_doc = doc[0].strip()[:140] if doc else ""
            outline.append({
                "name": node.name,
                "start_line": int(node.lineno),
                "end_line": int(getattr(node, "end_lineno", node.lineno)),
                "doc": first_doc,
            })
    return outline


def _flatten_params(obj: Any, prefix: str = "", out: list[dict[str, str]] | None = None, limit: int = 80) -> list[dict[str, str]]:
    if out is None:
        out = []
    if len(out) >= limit:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if len(out) >= limit:
                break
            kp = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (int, float, str, bool)) or v is None:
                out.append({"key": kp, "value": f"{v:.4g}" if isinstance(v, float) else str(v)})
            elif isinstance(v, list) and len(v) <= 6 and all(isinstance(x, (int, float, str, bool)) for x in v):
                fmt = ", ".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in v)
                out.append({"key": kp, "value": f"[{fmt}]"})
            elif isinstance(v, dict):
                _flatten_params(v, kp, out, limit)
    return out


def _extract_bivariate_grids(sens: Any) -> list[dict[str, Any]]:
    """Detect and normalize 2D bivariate price-threshold strategy grids from sensitivity.json."""
    grids: list[dict[str, Any]] = []
    if not isinstance(sens, dict):
        return grids

    # Variant A (ANCHOR-04 style): bivariate_price_frontier.{persp}.{nirsevimab_prices_usd, maternal_prices_usd, optimal_strategy_grid_by_wtp}
    if "bivariate_price_frontier" in sens and isinstance(sens["bivariate_price_frontier"], dict):
        for persp, block in sens["bivariate_price_frontier"].items():
            if not isinstance(block, dict):
                continue
            x_vals = block.get("nirsevimab_prices_usd") or []
            y_vals = block.get("maternal_prices_usd") or []
            by_wtp = block.get("optimal_strategy_grid_by_wtp") or {}
            if x_vals and y_vals and isinstance(by_wtp, dict):
                for wtp, mat in by_wtp.items():
                    if isinstance(mat, list) and mat and isinstance(mat[0], list):
                        grids.append({
                            "title": f"Optimal Strategy ({persp}, WTP=${int(float(wtp)):,}/QALY)",
                            "x_label": "Nirsevimab Price ($/dose)",
                            "y_label": "Maternal RSVpreF Price ($/dose)",
                            "x_vals": x_vals,
                            "y_vals": y_vals,
                            "matrix": mat,
                        })

    # Variant B (Claude RSV style): bivariate_price_grid.{nirsevimab_price_usd, rsvpref_price_usd, strategies, optimal_index}
    if "bivariate_price_grid" in sens and isinstance(sens["bivariate_price_grid"], dict):
        bg = sens["bivariate_price_grid"]
        x_vals = bg.get("nirsevimab_price_usd") or bg.get("nirsevimab_prices_usd") or []
        y_vals = bg.get("rsvpref_price_usd") or bg.get("maternal_prices_usd") or []
        strats = bg.get("strategies") or []
        opt_idx = bg.get("optimal_index")
        idx_map: dict[str, Any] = {}
        if isinstance(opt_idx, dict):
            idx_map = opt_idx
        elif isinstance(opt_idx, list):
            idx_map = {f"{bg.get('perspective', 'payer')}_wtp{bg.get('wtp_usd_per_qaly', 100000)}": opt_idx}
        for label_k, raw_mat in list(idx_map.items())[:4]:
            if not (x_vals and y_vals and isinstance(raw_mat, list) and raw_mat and isinstance(raw_mat[0], list)):
                continue
            sx = max(1, len(x_vals) // 13)
            sy = max(1, len(y_vals) // 10)
            xs_sub = [x_vals[i] for i in range(0, len(x_vals), sx)]
            ys_sub = [y_vals[j] for j in range(0, len(y_vals), sy)]
            # Orientation: raw_mat[i][j] for x_vals[i], y_vals[j] -> transpose so rows=y_vals, cols=x_vals
            is_xy = len(raw_mat) == len(x_vals) and len(raw_mat[0]) == len(y_vals)
            mat = []
            for j in range(0, len(y_vals), sy):
                row = []
                for i in range(0, len(x_vals), sx):
                    c = raw_mat[i][j] if is_xy else raw_mat[j][i]
                    row.append(strats[int(c)] if (isinstance(c, int) and 0 <= c < len(strats)) else str(c))
                mat.append(row)
            grids.append({
                "title": f"Optimal Strategy Grid ({label_k})",
                "x_label": "Nirsevimab Price ($/dose)",
                "y_label": "Maternal RSVpreF Price ($/dose)",
                "x_vals": xs_sub,
                "y_vals": ys_sub,
                "matrix": mat,
            })

    # Variant C (Codex RSV style): bivariate_price_threshold.grid_by_perspective_and_wtp[persp][wtp].coefficients
    if "bivariate_price_threshold" in sens and isinstance(sens["bivariate_price_threshold"], dict):
        bpt = sens["bivariate_price_threshold"]
        gb = bpt.get("grid_by_perspective_and_wtp") or {}
        if isinstance(gb, dict):
            xs = list(range(50, 651, 50))
            ys = list(range(50, 451, 50))
            for persp, wtp_map in gb.items():
                if not isinstance(wtp_map, dict):
                    continue
                for wtp, block in list(wtp_map.items())[:2]:
                    coeffs = block.get("coefficients") if isinstance(block, dict) else None
                    if not isinstance(coeffs, dict) or not coeffs:
                        continue
                    mat = []
                    for py in ys:
                        row = []
                        for px in xs:
                            best_s, best_v = "", -1e30
                            for sname, cf in coeffs.items():
                                if not isinstance(cf, dict):
                                    continue
                                val = float(cf.get("intercept_usd") or 0.0) - float(cf.get("nirsevimab_doses") or 0.0) * px - float(cf.get("maternal_doses") or 0.0) * py
                                if val > best_v:
                                    best_v, best_s = val, str(sname)
                            row.append(best_s)
                        mat.append(row)
                    grids.append({
                        "title": f"Optimal Strategy ({persp}, WTP=${int(float(wtp)):,}/QALY)",
                        "x_label": "Nirsevimab Price ($/dose)",
                        "y_label": "Maternal RSVpreF Price ($/dose)",
                        "x_vals": xs,
                        "y_vals": ys,
                        "matrix": mat,
                    })
    return grids[:6]


def _extract_sensitivity_highlights(sens: Any) -> list[dict[str, Any]]:
    """Extract comparable numeric sensitivity rows (ICER / DALYs / QALYs / price thresholds) for interactive tornado bars."""
    items: list[dict[str, Any]] = []
    if not isinstance(sens, dict):
        return items

    def _pick_metric(d: dict[str, Any]) -> tuple[str, float] | None:
        # Priority order of decision-relevant metrics inside nested sensitivity dicts
        priorities = [
            ("icer_usd_per_daly", "ICER ($/DALY)"),
            ("icer_usd_per_qaly", "ICER ($/QALY)"),
            ("icer_public_payer_usd_per_daly", "Public-Payer ICER ($/DALY)"),
            ("icer_hs", "Health-System ICER ($/DALY)"),
            ("icer_vs_s1_usd_per_qaly", "ICER vs S1 ($/QALY)"),
            ("frontier_icer_usd_per_qaly", "Frontier ICER ($/QALY)"),
            ("nirsevimab_threshold_price_usd", "Ceiling Price ($/dose)"),
            ("threshold_price_usd", "Threshold Price ($)"),
            ("prob_ce_at_1xGDP", "P(CE at 1x GDP)"),
            ("dalys_averted_millions", "DALYs Averted (M)"),
            ("dalys_averted", "DALYs Averted"),
            ("hospitalizations_averted", "Hosp. Averted"),
            ("hosp_reduction_pct", "Hosp. Reduction (%)"),
            ("cases_averted_millions", "Cases Averted (M)"),
        ]
        def _num_or_point(val: Any) -> float | None:
            fv = _safe_float(val)
            if fv is not None:
                return fv
            if isinstance(val, dict):
                for pk in ("point", "median", "mean", "value", "base"):
                    fv2 = _safe_float(val.get(pk))
                    if fv2 is not None:
                        return fv2
            return None

        for k, label in priorities:
            if k in d:
                v = _num_or_point(d[k])
                if v is not None:
                    return label, v
        for k, v in d.items():
            kl = k.lower()
            if "icer" in kl or "threshold_price" in kl or "ceiling" in kl or "inmb" in kl:
                fv = _num_or_point(v)
                if fv is not None:
                    return k, fv
        return None

    for sec_key, sec_val in sens.items():
        if sec_key in {"meta", "notes", "psa", "probabilistic", "probabilistic_analysis", "bivariate_price_frontier", "bivariate_price_grid", "bivariate_price_threshold"}:
            continue
        if isinstance(sec_val, dict):
            for var_key, var_val in list(sec_val.items())[:25]:
                if isinstance(var_val, dict):
                    picked = _pick_metric(var_val)
                    if picked is None:
                        # Check 1 level deeper across standard perspectives or nested scenario dicts dynamically
                        for sub_k in ("health_system", "healthcare_payer", "payer", "public_payer", "societal", "scenarios"):
                            if sub_k in var_val and isinstance(var_val[sub_k], dict):
                                sub_obj = var_val[sub_k]
                                if sub_k == "scenarios":
                                    # Inspect non-baseline/reference scenarios first
                                    ordered_scens = sorted(
                                        sub_obj.items(),
                                        key=lambda kv: (1 if str(kv[0]).lower() in {"baseline", "reference", "status_quo", "none", "s0"} else 0, str(kv[0])),
                                    )
                                    for sk2, sv2 in ordered_scens:
                                        if isinstance(sv2, dict):
                                            hs = sv2.get("health_system") or sv2.get("healthcare_payer") or sv2.get("payer") or sv2
                                            if isinstance(hs, dict):
                                                picked = _pick_metric(hs)
                                                if picked:
                                                    picked = (f"{str(sk2).split('_')[0]} {picked[0]}", picked[1])
                                                    break
                                else:
                                    picked = _pick_metric(sub_obj)
                                if picked:
                                    break
                        if picked is None:
                            for sub_k, sub_obj in var_val.items():
                                if isinstance(sub_obj, dict):
                                    picked = _pick_metric(sub_obj)
                                    if picked:
                                        break
                    if picked:
                        items.append({
                            "group": sec_key,
                            "variant": str(var_key),
                            "metric": picked[0],
                            "value": round(picked[1], 3),
                        })
                elif _safe_float(var_val) is not None:
                    items.append({
                        "group": sec_key,
                        "variant": str(var_key),
                        "metric": sec_key,
                        "value": round(float(var_val), 3),
                    })
        elif isinstance(sec_val, list) and sec_val and isinstance(sec_val[0], dict):
            # e.g., sp9_threshold_sweep or price_curve
            for row in sec_val[:20]:
                picked = _pick_metric(row)
                lbl_k = next((k for k in row if any(t in k.lower() for t in ("sp9", "price", "scenario", "label", "name", "variant", "param"))), None)
                if picked and lbl_k:
                    items.append({
                        "group": sec_key,
                        "variant": f"{lbl_k}={row[lbl_k]}",
                        "metric": picked[0],
                        "value": round(picked[1], 3),
                    })
    return items[:120]


def _summarize_sensitivity_sections(sens: Any) -> list[dict[str, Any]]:
    """Build compact, human-readable tabular/structured representations for every top-level key in sensitivity.json."""
    sections: list[dict[str, Any]] = []
    if not isinstance(sens, dict):
        return sections
    for k, v in sens.items():
        if k in {"bivariate_price_frontier", "bivariate_price_grid", "bivariate_price_threshold"}:
            continue
        # Convert dict-of-dicts or list-of-dicts into clean table rows (capped to keep HTML crisp)
        rows: list[dict[str, str]] = []
        note = ""
        if isinstance(v, list):
            if v and isinstance(v[0], dict):
                cols = list(v[0].keys())[:8]
                for item in v[:25]:
                    rows.append({c: _fmt_cell(item.get(c)) for c in cols})
            else:
                note = "; ".join(str(x) for x in v[:12])
        elif isinstance(v, dict):
            # Check if values are flat scalars or nested dicts
            vals = list(v.values())
            if vals and all(isinstance(x, dict) for x in vals[:5]):
                # Collect union of flat scalar subkeys
                subkeys: list[str] = []
                for x in vals[:12]:
                    if isinstance(x, dict):
                        for sk, sv in x.items():
                            if sk not in subkeys and (isinstance(sv, (int, float, str, bool)) or sv is None):
                                subkeys.append(sk)
                if subkeys:
                    cols = ["variant"] + subkeys[:7]
                    for vk, vv in list(v.items())[:30]:
                        if isinstance(vv, dict):
                            r = {"variant": str(vk)}
                            for sk in subkeys[:7]:
                                r[sk] = _fmt_cell(vv.get(sk))
                            rows.append(r)
                else:
                    # Deeper nesting -> flatten concise key/value pairs per variant
                    for vk, vv in list(v.items())[:25]:
                        flat = _flatten_params(vv, limit=6)
                        rows.append({
                            "variant": str(vk),
                            "summary": " | ".join(f"{x['key']}={x['value']}" for x in flat),
                        })
            else:
                for vk, vv in list(v.items())[:30]:
                    rows.append({"parameter": str(vk), "value": _fmt_cell(vv)})
        else:
            note = str(v)

        sections.append({
            "key": k,
            "label": k.replace("_", " ").title(),
            "rows": rows,
            "note": note,
        })
    return sections[:24]


def _fmt_cell(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        if not math.isfinite(val):
            return "—"
        if abs(val) >= 1000:
            return f"{val:,.1f}"
        if abs(val) >= 1:
            return f"{val:.3g}"
        return f"{val:.4g}"
    if isinstance(val, list):
        if len(val) <= 4 and all(isinstance(x, (int, float, str)) for x in val):
            return "[" + ", ".join(_fmt_cell(x) for x in val) + "]"
        return f"list[{len(val)}]"
    if isinstance(val, dict):
        flat = _flatten_params(val, limit=4)
        return ", ".join(f"{x['key']}={x['value']}" for x in flat)
    s = str(val)
    return s if len(s) <= 120 else s[:117] + "..."


def _classify_source_db(url: str, filename: str, desc: str) -> str:
    """Categorize a collected file into a readable database / source authority."""
    u = (url or "").lower()
    f = (filename or "").lower()
    d = (desc or "").lower()
    combo = f"{u} {f} {d}"
    rules = [
        ("WHO / GHO", ("who.int", "ghoapi", "extranet.who.int", "who_gho", "who global")),
        ("CDC / NCHS", ("cdc.gov", "rsvnet", "rsv_net", "nrevss", "nchs_", "wonder.cdc", "cdc_")),
        ("World Bank", ("worldbank.org", "wb_", "ny.gdp.", "fp.cpi.", "pa.nus.", "sp.pop.", "sp.dyn.", "sh.xpd.")),
        ("DHS / Survey", ("dhsprogram.com", "dhs_", "demographic and health")),
        ("National MoH / Surveillance", ("moh.", "minsaude", "surveillance_", "gov.in", "tbcindia", "mohfw.gov", "ntps", "htain", "dhr.gov.in")),
        ("UNICEF / Global Fund", ("unicef.org", "theglobalfund", "globalfund", "unicef_")),
        ("FDA / ClinicalTrials", ("fda.gov", "clinicaltrials.gov", "ctgov_", "beyfortus", "abrysvo", "nct0")),
        ("PubMed / PMC", ("ncbi.nlm.nih.gov", "pubmed", "pmc", "pmid_", "eutils.")),
        ("FRED / BLS", ("fred.stlouisfed.org", "bls.gov", "fred_", "bls_")),
        ("UN WPP", ("population.un.org", "wpp2024", "world population prospects")),
    ]
    for label, tokens in rules:
        if any(t in combo for t in tokens):
            return label
    if url:
        try:
            host = urllib.parse.urlparse(url).netloc.lower().removeprefix("www.")
            if host:
                return host
        except Exception:
            pass
    return "Other"


def _fmt_bytes(n: int | None) -> str:
    if n is None or n < 0:
        return "—"
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


def _clean_doi(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.I)
    s = re.sub(r"^doi:\s*", "", s, flags=re.I)
    return s if re.match(r"^10\.\d{4,9}/\S+$", s) else ""


def _clean_pmid(raw: Any) -> str:
    s = str(raw or "").strip()
    m = re.search(r"\b(\d{6,9})\b", s)
    return m.group(1) if m else ""


def _csv_stream_preview(text_iter: Any, max_rows: int = 18, max_cols: int = 12) -> dict[str, Any]:
    reader = csv.reader(text_iter)
    header = next(reader, None)
    if not header:
        return {"kind": "text", "text": "(Empty CSV file)"}
    cols = [str(c).strip()[:42] for c in header[:max_cols]]
    n_cols = len(header)
    rows: list[list[str]] = []
    total = 0
    for r in reader:
        total += 1
        if len(rows) < max_rows:
            rows.append([str(x).strip()[:90] for x in r[:max_cols]])
        if total >= 100_000:
            break
    return {
        "kind": "table",
        "n_rows": total,
        "rows_capped": total >= 100_000,
        "n_cols": n_cols,
        "columns": cols,
        "rows": rows,
    }


def _json_preview(data: Any) -> dict[str, Any]:
    # World Bank API format: [metadata_dict, [record_dicts...]]
    if (
        isinstance(data, list)
        and len(data) == 2
        and isinstance(data[0], dict)
        and isinstance(data[1], list)
        and data[1]
        and isinstance(data[1][0], dict)
    ):
        recs = [r for r in data[1] if r.get("value") is not None] or data[1]
        cols = ["date", "value", "country", "indicator"]
        rows = []
        for r in recs[:18]:
            ctry = r.get("country")
            ind = r.get("indicator")
            rows.append([
                str(r.get("date") or ""),
                _fmt_cell(r.get("value")),
                str(ctry.get("value") if isinstance(ctry, dict) else (ctry or ""))[:40],
                str(ind.get("value") if isinstance(ind, dict) else (ind or ""))[:55],
            ])
        return {"kind": "table", "n_rows": len(data[1]), "n_cols": 4, "columns": cols, "rows": rows}

    # WHO GHO {"value": [...]}, DHS {"Data": [...]}, or flat list of dicts
    records = None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        records = data
    elif isinstance(data, dict):
        for k in ("value", "Data", "data", "results", "records", "items", "observations"):
            if isinstance(data.get(k), list) and data[k] and isinstance(data[k][0], dict):
                records = data[k]
                break
    if records is not None:
        # Pick up to 8 mostly non-empty scalar columns
        cand_cols: list[str] = []
        for r in records[:25]:
            if isinstance(r, dict):
                for k, v in r.items():
                    if k not in cand_cols and v not in (None, "", []) and isinstance(v, (str, int, float, bool)):
                        cand_cols.append(str(k))
        cols = cand_cols[:8] or [str(k) for k in list(records[0].keys())[:8]]
        rows = [[_fmt_cell(r.get(c))[:80] for c in cols] for r in records[:18] if isinstance(r, dict)]
        return {"kind": "table", "n_rows": len(records), "n_cols": len(records[0]), "columns": cols, "rows": rows}

    txt = json.dumps(_sanitize_json(data), indent=2, ensure_ascii=False)
    return {"kind": "text", "text": txt[:2600] + ("\n... [truncated]" if len(txt) > 2600 else "")}


def _build_file_preview(filepath: str | None, filename: str, trunc_meta: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if trunc_meta:
        orig_b = trunc_meta.get("original_bytes") or trunc_meta.get("size_bytes") or trunc_meta.get("bytes")
        return {
            "kind": "info",
            "note": f"Original file exceeded snapshot size limit ({_fmt_bytes(orig_b)}) and was archived as metadata only. Use the Source URL to inspect the upstream dataset.",
            "meta": trunc_meta,
        }
    if not filepath or not os.path.isfile(filepath):
        return None
    ext = os.path.splitext(filename.lower())[1]
    size = os.path.getsize(filepath)

    try:
        if ext == ".csv":
            with open(filepath, encoding="utf-8", errors="replace", newline="") as f:
                return _csv_stream_preview(f)
        if ext == ".tsv":
            with open(filepath, encoding="utf-8", errors="replace", newline="") as f:
                return _csv_stream_preview(csv.reader(f, delimiter="\t")) if False else _csv_stream_preview(io.StringIO("\n".join(line.replace("\t", ",") for _, line in zip(range(25), f))))
        if ext == ".json":
            if size <= 2_500_000:
                with open(filepath, encoding="utf-8", errors="replace") as f:
                    return _json_preview(json.load(f))
            with open(filepath, encoding="utf-8", errors="replace") as f:
                return {"kind": "text", "text": f.read(2600) + "\n... [file > 2.5 MB, showing head]"}
        if ext == ".zip":
            with zipfile.ZipFile(filepath) as zf:
                infos = zf.infolist()
                members = [{"name": zi.filename, "size": _fmt_bytes(zi.file_size)} for zi in infos[:20]]
                csv_mem = next((zi for zi in infos if zi.filename.lower().endswith(".csv") and not zi.is_dir()), None)
                sub = None
                if csv_mem and csv_mem.file_size <= 20_000_000:
                    with zf.open(csv_mem) as zfh:
                        sub = _csv_stream_preview(io.TextIOWrapper(zfh, encoding="utf-8", errors="replace"))
                        sub["archive_member"] = csv_mem.filename
                return {"kind": "zip", "n_members": len(infos), "members": members, "sample_table": sub}
        if ext == ".xml":
            if size <= 3_500_000:
                with open(filepath, encoding="utf-8", errors="replace") as f:
                    raw = f.read()
                if "<PubmedArticle" in raw:
                    root = ET.fromstring(raw)
                    rows = []
                    for art in root.findall(".//PubmedArticle")[:25]:
                        pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
                        title = "".join(art.find(".//ArticleTitle").itertext()).strip() if art.find(".//ArticleTitle") is not None else ""
                        yr = (art.findtext(".//Journal/JournalIssue/PubDate/Year") or art.findtext(".//Journal/JournalIssue/PubDate/MedlineDate") or "").strip()
                        jrn = (art.findtext(".//Journal/ISOAbbreviation") or art.findtext(".//Journal/Title") or "").strip()
                        rows.append([pmid, yr[:10], jrn[:34], title[:110]])
                    if rows:
                        return {"kind": "table", "n_rows": len(root.findall(".//PubmedArticle")), "n_cols": 4, "columns": ["PMID", "Year", "Journal", "Article Title"], "rows": rows}
                return {"kind": "text", "text": raw[:2600] + ("\n... [truncated]" if len(raw) > 2600 else "")}
            with open(filepath, encoding="utf-8", errors="replace") as f:
                return {"kind": "text", "text": f.read(2600) + "\n... [truncated]"}
        if ext in {".html", ".htm"}:
            with open(filepath, encoding="utf-8", errors="replace") as f:
                raw = f.read(160_000)
            tm = re.search(r"<title[^>]*>(.*?)</title>", raw, re.I | re.S)
            title = html.unescape(re.sub(r"\s+", " ", tm.group(1)).strip()) if tm else ""
            cleaned = re.sub(r"<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", raw, flags=re.I | re.S)
            cleaned = html.unescape(re.sub(r"<[^>]+>", " ", cleaned))
            cleaned = re.sub(r"[ \t]+", " ", cleaned)
            cleaned = re.sub(r"\n\s*\n+", "\n", cleaned).strip()
            head = f"Page Title: {title}\n\n" if title else ""
            return {"kind": "text", "text": head + cleaned[:2400] + ("\n... [truncated]" if len(cleaned) > 2400 else "")}
        if ext in {".txt", ".md", ".yaml", ".yml", ".py", ".r"}:
            with open(filepath, encoding="utf-8", errors="replace") as f:
                txt = f.read(2800)
            return {"kind": "text", "text": txt + ("\n... [truncated]" if size > 2800 else "")}
        if ext == ".pdf":
            return {
                "kind": "info",
                "note": f"Archived PDF ({_fmt_bytes(size)}). Click 'Source ↗' to open the original document directly in Chrome.",
            }
    except Exception as exc:
        return {"kind": "info", "note": f"Preview unavailable ({type(exc).__name__}: {str(exc)[:100]})."}
    return {"kind": "info", "note": f"Binary or unsupported file ({ext or 'unknown'}, {_fmt_bytes(size)})."}


def _file_referenced_in_code(filename: str, code_lower: str) -> bool:
    if not code_lower or not filename:
        return False
    fn = filename.lower()
    if fn in code_lower:
        return True
    base = os.path.basename(fn)
    if base in code_lower:
        return True
    stem = re.sub(r"(\.csv\.gz|\.truncated_meta\.json|\.[a-z0-9]{1,5})$", "", base)
    if len(stem) >= 6 and stem in code_lower:
        return True
    # Check specific World Bank / CDC / WHO / clinical trial indicator codes embedded in filenames
    for tok in re.findall(r"[a-z]{2}\.[a-z]{3}\.[a-z0-9.]{3,}|[a-z0-9]{4}-[a-z0-9]{4}|who_[a-z_]+|nct\d{6,}", base):
        if len(tok) >= 7 and tok in code_lower:
            return True
    return False


def _extract_data_and_literature(
    snap_app: str,
    full_code_py: str,
    manifest: list[Any],
    bib_raw: Any,
) -> dict[str, Any]:
    """Build rich, blind-safe datasets/databases, cited papers, and parameter provenance payloads."""
    dc_dir = os.path.join(snap_app, "data_collected")
    code_lower = (full_code_py or "").lower()

    # Inventory actual files on disk inside data_collected/
    disk_files: dict[str, str] = {}
    trunc_metas: dict[str, dict[str, Any]] = {}
    if os.path.isdir(dc_dir):
        for root, _, fns in os.walk(dc_dir):
            for fn in sorted(fns):
                p = os.path.join(root, fn)
                rel = os.path.relpath(p, dc_dir).replace("\\", "/")
                if rel == "manifest.json":
                    continue
                if rel.endswith(".truncated_meta.json"):
                    orig = rel[: -len(".truncated_meta.json")]
                    try:
                        trunc_metas[orig] = json.load(open(p, encoding="utf-8"))
                    except Exception:
                        trunc_metas[orig] = {"truncated": True}
                else:
                    disk_files[rel] = p

    datasets: list[dict[str, Any]] = []
    seen: set[str] = set()

    for m in manifest[:80]:
        if not isinstance(m, dict):
            continue
        fn = str(m.get("filename") or m.get("file") or m.get("name") or "").strip()
        if not fn:
            continue
        seen.add(fn)
        url = str(m.get("source_url") or m.get("url") or m.get("source") or m.get("origin") or "").strip()
        desc = str(m.get("description") or m.get("note") or m.get("notes") or "").strip()
        vintage = str(m.get("vintage_year") or m.get("vintage") or m.get("year") or "").strip()
        retrieved = str(m.get("retrieved") or m.get("retrieved_date") or m.get("downloaded_at") or "").strip()
        sha = str(m.get("sha256") or "").strip()
        fp = disk_files.get(fn) or disk_files.get(os.path.basename(fn))
        tm = trunc_metas.get(fn) or trunc_metas.get(os.path.basename(fn))
        sz = os.path.getsize(fp) if (fp and os.path.isfile(fp)) else None
        if sz is None:
            raw_b = m.get("bytes") or m.get("size_bytes") or (tm.get("original_bytes") if isinstance(tm, dict) else None)
            try:
                sz = int(raw_b) if raw_b is not None else None
            except (TypeError, ValueError):
                sz = None
        ext = os.path.splitext(fn.lower())[1].lstrip(".").upper() or "FILE"
        db = _classify_source_db(url, fn, desc)
        datasets.append({
            "filename": fn,
            "source_url": url if url.startswith(("http://", "https://")) else "",
            "source_text": url,
            "database": db,
            "vintage": vintage,
            "retrieved": retrieved[:16],
            "sha256": sha[:12],
            "size_bytes": sz,
            "size_label": _fmt_bytes(sz),
            "file_ext": ext,
            "description": desc[:420],
            "in_manifest": True,
            "on_disk": bool(fp),
            "truncated_over_10mb": bool(tm),
            "used_in_code": _file_referenced_in_code(fn, code_lower),
            "preview": _build_file_preview(fp, fn, tm),
        })

    # Add any on-disk data_collected files missing from manifest.json
    for rel, fp in sorted(disk_files.items()):
        if rel in seen or os.path.basename(rel) in seen:
            continue
        if len(datasets) >= 85:
            break
        sz = os.path.getsize(fp) if os.path.isfile(fp) else None
        ext = os.path.splitext(rel.lower())[1].lstrip(".").upper() or "FILE"
        datasets.append({
            "filename": rel,
            "source_url": "",
            "source_text": "",
            "database": _classify_source_db("", rel, ""),
            "vintage": "",
            "retrieved": "",
            "sha256": "",
            "size_bytes": sz,
            "size_label": _fmt_bytes(sz),
            "file_ext": ext,
            "description": "Archived in data_collected/ (not listed in manifest.json).",
            "in_manifest": False,
            "on_disk": True,
            "truncated_over_10mb": False,
            "used_in_code": _file_referenced_in_code(rel, code_lower),
            "preview": _build_file_preview(fp, rel, None),
        })

    # Normalize bibliography.json papers, datasets, excluded studies, and all parameter blocks
    raw_papers: list[Any] = []
    raw_params: list[tuple[str, Any]] = []
    bib_datasets: list[dict[str, str]] = []
    bib_excluded: list[dict[str, str]] = []
    if isinstance(bib_raw, list):
        raw_papers = bib_raw[:80]
    elif isinstance(bib_raw, dict):
        raw_papers = (
            bib_raw.get("papers")
            or bib_raw.get("references")
            or bib_raw.get("citations")
            or bib_raw.get("studies")
            or []
        )[:80]
        for cat, key in (("primary", "parameters"), ("derived", "derived_parameters"), ("base", "base_model_parameters")):
            blk = bib_raw.get(key)
            if isinstance(blk, list):
                for item in blk:
                    raw_params.append((cat, item))
        if isinstance(bib_raw.get("datasets"), list):
            for ds in bib_raw["datasets"][:35]:
                if isinstance(ds, dict):
                    u = str(ds.get("url") or ds.get("source_url") or "").strip()
                    bib_datasets.append({
                        "name": str(ds.get("name") or ds.get("title") or ds.get("citation") or ds.get("id") or "")[:140],
                        "url": u if u.startswith(("http://", "https://")) else "",
                        "note": str(ds.get("description") or ds.get("use") or ds.get("role") or ds.get("vintage") or "")[:220],
                    })
                else:
                    bib_datasets.append({"name": str(ds)[:140], "url": "", "note": ""})
        if isinstance(bib_raw.get("excluded"), list):
            for ex in bib_raw["excluded"][:30]:
                if isinstance(ex, dict):
                    bib_excluded.append({
                        "title": str(ex.get("title") or ex.get("citation") or ex.get("study") or ex.get("id") or "")[:160],
                        "reason": str(ex.get("reason") or ex.get("note") or ex.get("why") or _fmt_cell(ex))[:260],
                    })
                else:
                    bib_excluded.append({"title": str(ex)[:180], "reason": ""})
        if not raw_papers and not raw_params:
            raw_papers = [{"id": k, **(v if isinstance(v, dict) else {"citation": str(v)})} for k, v in list(bib_raw.items())[:50]]

    papers: list[dict[str, Any]] = []
    for p in raw_papers:
        if not isinstance(p, dict):
            continue
        doi = _clean_doi(p.get("doi") or p.get("source_doi"))
        pmid = _clean_pmid(p.get("pmid"))
        raw_url = str(p.get("url") or "").strip()
        if not doi and raw_url:
            doi = _clean_doi(raw_url)
        doi_url = f"https://doi.org/{doi}" if doi else ""
        pmid_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""
        ext_url = raw_url if raw_url.startswith(("http://", "https://")) else ""
        title = str(p.get("title") or p.get("citation") or p.get("id") or p.get("key") or "").strip()
        citation = str(p.get("citation") or "").strip()
        authors = str(p.get("authors") or p.get("first_author") or "").strip()
        journal = str(p.get("journal") or "").strip()
        year = str(p.get("year") or "").strip()
        used_for = str(p.get("used_for") or p.get("role") or p.get("use") or p.get("notes") or "").strip()
        verified = str(p.get("verified_via") or p.get("verified") or "").strip()
        papers.append({
            "key": str(p.get("key") or p.get("id") or ""),
            "title": title[:260],
            "citation": citation[:320] if citation and citation != title else "",
            "authors": authors[:100],
            "journal": journal[:80],
            "year": year[:12],
            "doi": doi,
            "doi_url": doi_url,
            "pmid": pmid,
            "pmid_url": pmid_url,
            "url": ext_url if ext_url != doi_url else "",
            "used_for": used_for[:320],
            "verified_via": verified[:80],
        })

    params: list[dict[str, Any]] = []
    for cat, p in raw_params[:120]:
        if not isinstance(p, dict):
            continue
        name = str(p.get("name") or p.get("parameter") or p.get("id") or "").strip()
        src_doi_raw = str(p.get("source_doi") or p.get("doi") or "").strip()
        src_url_raw = str(p.get("source_url") or p.get("url") or p.get("source") or "").strip()
        doi = _clean_doi(src_doi_raw) or _clean_doi(src_url_raw)
        if doi:
            link_url = f"https://doi.org/{doi}"
            link_label = f"DOI: {doi}"
        elif src_doi_raw.startswith(("http://", "https://")):
            link_url = src_doi_raw
            link_label = src_doi_raw
        elif src_url_raw.startswith(("http://", "https://")):
            link_url = src_url_raw
            link_label = src_url_raw
        else:
            link_url = ""
            link_label = src_doi_raw or src_url_raw
        note = str(p.get("note") or p.get("interpretation") or p.get("use") or p.get("used_for") or "").strip()
        rng = p.get("range")
        rng_str = _fmt_cell(rng) if rng is not None else ""
        dist = str(p.get("distribution") or "").strip()
        params.append({
            "name": name[:90],
            "value": _fmt_cell(p.get("value")),
            "unit": str(p.get("unit") or "")[:45],
            "range": rng_str[:80],
            "distribution": dist[:40],
            "note": note[:260],
            "source_doi": doi,
            "source_url": link_url,
            "source_label": link_label[:90],
            "category": cat,
            "in_code": bool(name and len(name) >= 3 and name.lower() in code_lower),
        })

    return {
        "datasets": datasets,
        "manifest": datasets,  # backward-compatible alias
        "bibliography_papers": papers,
        "bibliography_params": params,
        "bibliography_datasets": bib_datasets,
        "bibliography_excluded": bib_excluded,
        "n_used_in_code": sum(1 for x in datasets if x["used_in_code"]),
        "n_databases": len({x["database"] for x in datasets if x["database"]}),
    }


def _extract_unfitted_profiles(answer: dict[str, Any], strata_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Extract subnational/age/birth-month/stratum distributions from strata.csv or answer.json for Step 5 diagnostics."""
    profiles: list[dict[str, Any]] = []

    if strata_rows:
        cols = list(strata_rows[0].keys())
        name_col = cols[0]
        num_cols = [
            c for c in cols[1:]
            if sum(1 for r in strata_rows[:10] if _safe_float(r.get(c)) is not None) >= min(3, len(strata_rows))
        ]
        for nc in num_cols[:4]:
            pts = []
            for r in strata_rows:
                fv = _safe_float(r.get(nc))
                if fv is not None:
                    pts.append({"label": str(r[name_col]), "value": round(fv, 4)})
            if pts:
                pts.sort(key=lambda x: x["value"], reverse=True)
                profiles.append({
                    "title": f"strata.csv — {nc.replace('_', ' ')}",
                    "unit": nc,
                    "items": pts[:25],
                })

    # Also check scalar_outputs for dict-valued distributions (age_month, birth_month, risk_stratum, sp9_strata)
    sc = answer.get("scalar_outputs") or {}
    if isinstance(sc, dict):
        for k, v in sc.items():
            if isinstance(v, dict) and 2 <= len(v) <= 24:
                pts = []
                for dk, dv in v.items():
                    fv = _safe_float(dv)
                    if fv is not None:
                        pts.append({"label": str(dk), "value": round(fv, 4)})
                if len(pts) >= 2:
                    profiles.append({
                        "title": f"Emergent Distribution — {k.replace('_', ' ')}",
                        "unit": k,
                        "items": pts,
                    })
    return profiles[:6]


def extract_trial_deck_payload(
    trial_dir: str,
    tasks_dirs: list[str],
    *,
    case_id: str,
    group: str = "needs_review",
    blinded: bool = True,
    existing_review: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract structured JSON payload for one trial + its separate unblinding key entry."""
    ver_dir = os.path.join(trial_dir, "verifier")
    snap_app = os.path.join(ver_dir, "submission_snapshot", "app")
    out_dir = os.path.join(snap_app, "output")
    rep_p = os.path.join(ver_dir, "dmb_report.json")
    rep = json.load(open(rep_p, encoding="utf-8")) if os.path.isfile(rep_p) else {}
    task_id = str(rep.get("task_id") or "")
    tests_dir = _find_task_tests_dir(task_id, tasks_dirs) or ""

    anatomy = load_yaml_safe(os.path.join(tests_dir, "problem_anatomy.yaml")) if tests_dir else {}
    dossier = load_yaml_safe(os.path.join(tests_dir, "dossier.yaml")) if tests_dir else {}
    model_spec = load_yaml_safe(os.path.join(out_dir, "model_spec.yaml"))

    answer = {}
    if os.path.isfile(os.path.join(out_dir, "answer.json")):
        try:
            answer = json.load(open(os.path.join(out_dir, "answer.json"), encoding="utf-8"))
        except Exception:
            answer = {}

    cal_json = {}
    if os.path.isfile(os.path.join(out_dir, "calibration.json")):
        try:
            cal_json = json.load(open(os.path.join(out_dir, "calibration.json"), encoding="utf-8"))
        except Exception:
            cal_json = {}

    sens_json = {}
    if os.path.isfile(os.path.join(out_dir, "sensitivity.json")):
        try:
            sens_json = json.load(open(os.path.join(out_dir, "sensitivity.json"), encoding="utf-8"))
        except Exception:
            sens_json = {}

    manifest = []
    man_p = os.path.join(snap_app, "data_collected", "manifest.json")
    if os.path.isfile(man_p):
        try:
            raw_m = json.load(open(man_p, encoding="utf-8"))
            if isinstance(raw_m, list):
                manifest = raw_m
            elif isinstance(raw_m, dict):
                manifest = raw_m.get("files") or raw_m.get("datasets") or [raw_m]
        except Exception:
            manifest = []

    bib_raw: Any = {}
    bib_p = os.path.join(out_dir, "bibliography.json")
    if os.path.isfile(bib_p):
        try:
            bib_raw = json.load(open(bib_p, encoding="utf-8"))
        except Exception:
            bib_raw = {}

    report_md = _read_truncated(os.path.join(out_dir, "report.md"), 65_000)
    code_path = os.path.join(snap_app, "model", "reproduce.py")
    full_code_py = ""
    if os.path.isfile(code_path):
        try:
            with open(code_path, encoding="utf-8", errors="replace") as f:
                full_code_py = f.read()
        except Exception:
            full_code_py = ""
    code_outline = _extract_code_outline(full_code_py)
    code_py = full_code_py if len(full_code_py) <= 220_000 else (full_code_py[:220_000] + "\n# ...[truncated]...\n")
    fit_rows = _read_csv_rows(os.path.join(out_dir, "calibration_fit.csv"))
    scen_rows = _read_csv_rows(os.path.join(out_dir, "scenarios.csv"))
    strata_rows = _read_csv_rows(os.path.join(out_dir, "strata.csv"))

    forensics = audit_reasoning_red_flags(task_id, tests_dir, snap_app, out_dir) if tests_dir else {}
    quant = compute_quantitative_calibration_forensics(snap_app, out_dir)
    data_lit = _extract_data_and_literature(snap_app, full_code_py, manifest, bib_raw)

    # Normalize calibration_fit.csv rows cleanly
    norm_cal_rows = []
    for r in fit_rows:
        obs = _safe_float(r.get("observed"))
        mod = _safe_float(r.get("modeled"))
        if obs is None or mod is None:
            continue
        sp_raw = str(r.get("split") or "train").strip().lower()
        sp = "val" if sp_raw in {"val", "validation", "test", "holdout"} else "train"
        norm_cal_rows.append({
            "period": str(r.get("period") or "").strip(),
            "stratum": str(r.get("stratum") or "all").strip(),
            "metric": str(r.get("metric") or "default").strip(),
            "split": sp,
            "observed": obs,
            "modeled": mod,
        })

    # Normalize scenarios.csv rows cleanly
    norm_scen_rows = []
    for r in scen_rows:
        pt = _safe_float(r.get("point"))
        if pt is None:
            continue
        norm_scen_rows.append({
            "scenario": str(r.get("scenario") or "").strip(),
            "metric": str(r.get("metric") or "").strip(),
            "perspective": str(r.get("perspective") or "default").strip(),
            "stratum": str(r.get("stratum") or "national").strip(),
            "point": pt,
            "ci_low": _safe_float(r.get("ci_low")),
            "ci_high": _safe_float(r.get("ci_high")),
        })

    fam, agent_lbl = _detect_trial_agent_family(trial_dir)
    trial_name = os.path.basename(os.path.abspath(trial_dir))

    # Extract concise scalar summary (scalar values only)
    raw_scalars = answer.get("scalar_outputs") or {}
    flat_scalars = [
        {"key": k, "value": _fmt_cell(v)}
        for k, v in (raw_scalars.items() if isinstance(raw_scalars, dict) else [])
        if isinstance(v, (int, float, str, bool))
    ][:32]

    resolved_title = _resolve_task_title(task_id, tests_dir, dossier, anatomy)
    payload = {
        "case_id": case_id,
        "group": group,
        "task_id": task_id,
        "task_title": resolved_title,
        "blinded": blinded,
        "display_author": "[BLINDED]" if blinded else agent_lbl,
        "step1_framing": {
            "policy_brief": str(dossier.get("policy_question") or dossier.get("summary") or anatomy.get("summary") or resolved_title),
            "model_spec": model_spec,
            "data_contradictions": anatomy.get("data_contradictions") or [],
            "core_uncertainties": dossier.get("core_uncertainties") or [],
            "valid_solution_paths": anatomy.get("valid_solution_paths") or [],
        },
        "step2_data": {
            **data_lit,
            "forensic_flags": forensics.get("red_flags") or [],
            "forensic_strengths": forensics.get("forensic_strengths") or [],
        },
        "step3_model": {
            "matched_archetype": rep.get("matched_archetype") or "unknown",
            "stage_scores": rep.get("stage_scores") or {},
            "hygiene_gate": rep.get("hygiene_gate") or {},
            "code_audit": quant.get("code_calibration_and_ve_audit") or {},
            "code_outline": code_outline,
            "code_text": code_py,
        },
        "step4_calibration": {
            "rows": norm_cal_rows,
            "summary": quant.get("calibration_fit_summary") or {},
            "fitted_params": _flatten_params(cal_json, limit=60),
            "calibration_method": str(cal_json.get("method") or cal_json.get("calibration_method") or ""),
        },
        "step5_diagnostics": {
            "quantitative_red_flags": quant.get("quantitative_red_flags") or [],
            "n_critical": quant.get("n_critical_quant_flags", 0),
            "n_high": quant.get("n_high_quant_flags", 0),
            "ve_decay_checks": (quant.get("code_calibration_and_ve_audit") or {}).get("ve_decay_checks") or [],
            "outcome_ratios": quant.get("scenario_outcome_ratios") or {},
            "strata_population_audit": quant.get("strata_population_audit") or {},
            "unfitted_profiles": _extract_unfitted_profiles(answer, strata_rows),
        },
        "step6_answer": {
            "decisions": answer.get("decisions") or {},
            "scalars": flat_scalars,
            "scenarios": norm_scen_rows,
        },
        "step7_robustness": {
            "bivariate_grids": _extract_bivariate_grids(sens_json),
            "highlights": _extract_sensitivity_highlights(sens_json),
            "sections": _summarize_sensitivity_sections(sens_json),
            "limitations": model_spec.get("limitations") or [],
            "scope_declarations": answer.get("scope_declarations") or {},
        },
        "report_sections": _split_report_sections(report_md),
        "existing_review": existing_review or None,
    }

    payload = _blind_obj(payload, enabled=blinded)

    key_entry = {
        "anchor_id": case_id,
        "group": group,
        "task_id": task_id,
        "trial_name": trial_name,
        "trial_dir": os.path.abspath(trial_dir),
        "agent": agent_lbl,
        "agent_family": fam,
        "deterministic_tier": rep.get("quality_tier"),
        "deterministic_living": rep.get("quality_living"),
    }
    return payload, key_entry


def build_interactive_review_deck(
    trial_specs: list[dict[str, Any]],
    tasks_dirs: list[str],
    *,
    out_html: str,
    out_key_json: str | None = None,
    title: str = "Disease Model Benchmark — Interactive Scientific Review Deck",
    reviewer_name: str = "Reviewer",
    reviewer_affiliation: str = "Senior Epidemiological Modeler",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a self-contained offline interactive HTML review deck across multiple trials.

    `trial_specs` is a list of dicts:
      {"trial_dir": str, "case_id": optional str, "group": "needs_review"|"reviewed",
       "blinded": bool, "existing_review": optional dict}
    """
    # Shuffle unreviewed cases if no explicit case_id given
    unrev = [s for s in trial_specs if s.get("group", "needs_review") == "needs_review"]
    rev = [s for s in trial_specs if s.get("group", "needs_review") != "needs_review"]
    rng = random.Random(seed)
    if all(not s.get("case_id") for s in unrev):
        rng.shuffle(unrev)

    ordered = unrev + rev
    cases_payload: list[dict[str, Any]] = []
    key_entries: list[dict[str, Any]] = []
    unrev_idx = 0
    rev_idx = 0
    for spec in ordered:
        grp = str(spec.get("group") or "needs_review")
        cid = spec.get("case_id")
        if not cid:
            if grp == "needs_review":
                unrev_idx += 1
                cid = f"CASE-{unrev_idx:02d}"
            else:
                rev_idx += 1
                cid = f"ANCHOR-{rev_idx:02d}"
        blind = bool(spec.get("blinded", True))
        payload, kentry = extract_trial_deck_payload(
            spec["trial_dir"],
            tasks_dirs,
            case_id=cid,
            group=grp,
            blinded=blind,
            existing_review=spec.get("existing_review"),
        )
        cases_payload.append(payload)
        key_entries.append(kentry)

    deck_meta = {
        "schema_version": 1,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "title": title,
        "reviewer_name": reviewer_name,
        "reviewer_affiliation": reviewer_affiliation,
        "cases": cases_payload,
    }
    raw_json = (
        json.dumps(_sanitize_json(deck_meta), ensure_ascii=False, allow_nan=False)
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )

    html_doc = _HTML_TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DECK_JSON__", raw_json)

    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html_doc)

    if out_key_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_key_json)), exist_ok=True)
        with open(out_key_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "schema_version": 1,
                    "generated_at": deck_meta["generated_at"],
                    "seed": seed,
                    "anchors": key_entries,
                },
                f,
                indent=2,
            )
            f.write("\n")

    return {
        "n_cases": len(cases_payload),
        "n_needs_review": sum(1 for c in cases_payload if c["group"] == "needs_review"),
        "n_reviewed": sum(1 for c in cases_payload if c["group"] != "needs_review"),
        "out_html": out_html,
        "out_key_json": out_key_json,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>__TITLE__</title>
<style>
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --surface-2: #f1f5f9;
  --border: #e2e8f0;
  --border-strong: #cbd5e1;
  --text: #0f172a;
  --muted: #475569;
  --subtle: #64748b;
  --primary: #1d4ed8;
  --primary-soft: #eff6ff;
  --good: #15803d;
  --good-bg: #f0fdf4;
  --warn: #b45309;
  --warn-bg: #fffbeb;
  --bad: #b91c1c;
  --bad-bg: #fef2f2;
  --purple: #6d28d9;
  --purple-bg: #f5f3ff;
  --radius: 10px;
  --shadow: 0 1px 3px rgba(15,23,42,.06), 0 1px 2px rgba(15,23,42,.04);
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif; font-size: 14px; line-height: 1.5; }
button, select, input, textarea { font-family: inherit; font-size: 13px; }
.topbar { position: sticky; top: 0; z-index: 40; background: #0f172a; color: #f8fafc; padding: 10px 18px; display: flex; flex-wrap: wrap; align-items: center; gap: 12px; border-bottom: 1px solid #1e293b; }
.brand { font-weight: 700; font-size: 14.5px; letter-spacing: -.01em; display: flex; align-items: center; gap: 8px; }
.brand-dot { width: 9px; height: 9px; border-radius: 50%; background: #38bdf8; display: inline-block; }
.filter-pills { display: flex; gap: 4px; background: #1e293b; padding: 3px; border-radius: 8px; }
.pill { border: 0; background: transparent; color: #cbd5e1; padding: 4px 10px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 12px; }
.pill.active { background: #2563eb; color: #fff; }
.case-nav { display: flex; align-items: center; gap: 6px; }
.case-select { background: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 7px; padding: 5px 10px; font-weight: 600; max-width: 390px; }
.icon-btn { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 7px; padding: 5px 10px; cursor: pointer; font-weight: 600; font-size: 12px; }
.icon-btn:hover { background: #334155; }
.icon-btn.primary { background: #2563eb; border-color: #3b82f6; color: #fff; }
.icon-btn.primary:hover { background: #1d4ed8; }
.spacer { flex: 1; }
.stepper-bar { position: sticky; top: 51px; z-index: 35; background: var(--surface); border-bottom: 1px solid var(--border); padding: 8px 18px; display: flex; gap: 6px; overflow-x: auto; align-items: center; }
.step-btn { border: 1px solid var(--border); background: var(--surface); color: var(--muted); padding: 6px 12px; border-radius: 999px; cursor: pointer; font-weight: 600; font-size: 12.5px; white-space: nowrap; display: flex; align-items: center; gap: 6px; transition: all .12s; }
.step-btn:hover { border-color: #93c5fd; color: var(--primary); background: var(--primary-soft); }
.step-btn.active { background: var(--primary); color: #fff; border-color: var(--primary); }
.step-num { width: 18px; height: 18px; border-radius: 50%; background: rgba(15,23,42,.08); display: inline-flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 700; }
.step-btn.active .step-num { background: rgba(255,255,255,.22); color: #fff; }
.step-dot { width: 7px; height: 7px; border-radius: 50%; background: #16a34a; }
.layout { display: grid; grid-template-columns: minmax(0, 1fr) 365px; gap: 18px; max-width: 1580px; margin: 16px auto 64px; padding: 0 18px; align-items: start; }
.layout.dock-hidden { grid-template-columns: minmax(0, 1fr); max-width: 1240px; }
.layout.dock-hidden .feedback-dock { display: none; }
.main-col { min-width: 0; }
.case-banner { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 18px; margin-bottom: 14px; box-shadow: var(--shadow); display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; }
.case-title { font-size: 17px; font-weight: 700; margin: 0; }
.case-sub { color: var(--muted); font-size: 12.5px; margin-top: 2px; }
.badges { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.badge { display: inline-flex; align-items: center; gap: 4px; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; border: 1px solid transparent; }
.badge.neutral { background: var(--surface-2); color: var(--muted); border-color: var(--border); }
.badge.blue { background: var(--primary-soft); color: var(--primary); border-color: #bfdbfe; }
.badge.good { background: var(--good-bg); color: var(--good); border-color: #bbf7d0; }
.badge.warn { background: var(--warn-bg); color: var(--warn); border-color: #fde68a; }
.badge.bad { background: var(--bad-bg); color: var(--bad); border-color: #fecaca; }
.badge.purple { background: var(--purple-bg); color: var(--purple); border-color: #ddd6fe; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px 18px; margin-bottom: 14px; box-shadow: var(--shadow); }
.card h2 { margin: 0 0 6px; font-size: 15px; font-weight: 700; display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.card h3 { margin: 12px 0 6px; font-size: 13.5px; font-weight: 700; color: #1e293b; }
.lead { color: var(--muted); font-size: 13px; margin: 0 0 12px; }
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
.grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
.kpi-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(125px, 1fr)); gap: 10px; margin-bottom: 12px; }
.kpi { background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; }
.kpi .k { font-size: 11px; color: var(--subtle); font-weight: 600; text-transform: uppercase; letter-spacing: .02em; }
.kpi .v { font-size: 17px; font-weight: 800; margin-top: 2px; }
.kpi.bad { background: var(--bad-bg); border-color: #fecaca; } .kpi.bad .v { color: var(--bad); }
.kpi.warn { background: var(--warn-bg); border-color: #fde68a; } .kpi.warn .v { color: var(--warn); }
.kpi.good { background: var(--good-bg); border-color: #bbf7d0; } .kpi.good .v { color: var(--good); }
.controls-bar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; margin-bottom: 12px; }
.controls-bar label { font-size: 12px; font-weight: 600; color: var(--muted); display: inline-flex; align-items: center; gap: 6px; }
.controls-bar select, .controls-bar input { padding: 4px 8px; border-radius: 6px; border: 1px solid var(--border-strong); background: #fff; }
.seg { display: inline-flex; background: #e2e8f0; padding: 2px; border-radius: 7px; gap: 2px; }
.seg button { border: 0; background: transparent; padding: 4px 9px; border-radius: 5px; cursor: pointer; font-size: 12px; font-weight: 600; color: var(--muted); }
.seg button.active { background: #fff; color: var(--primary); box-shadow: 0 1px 2px rgba(0,0,0,.08); }
.chart-wrap { position: relative; background: #fff; border: 1px solid var(--border); border-radius: 8px; padding: 8px; overflow-x: auto; }
svg.plot { width: 100%; height: auto; display: block; }
.tooltip { position: fixed; pointer-events: none; z-index: 90; background: rgba(15,23,42,.95); color: #f8fafc; padding: 7px 10px; border-radius: 7px; font-size: 12px; line-height: 1.4; max-width: 300px; box-shadow: 0 8px 20px rgba(0,0,0,.22); display: none; }
.flag-item { border-left: 4px solid var(--border-strong); background: var(--surface-2); padding: 9px 12px; border-radius: 0 7px 7px 0; margin-bottom: 8px; }
.flag-item.critical { border-left-color: #dc2626; background: var(--bad-bg); }
.flag-item.high { border-left-color: #ea580c; background: #fff7ed; }
.flag-item.medium { border-left-color: #ca8a04; background: var(--warn-bg); }
.flag-item.good { border-left-color: #16a34a; background: var(--good-bg); }
.flag-head { font-weight: 700; font-size: 12.5px; display: flex; align-items: center; gap: 6px; margin-bottom: 2px; }
.table-wrap { overflow-x: auto; max-height: 410px; border: 1px solid var(--border); border-radius: 8px; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th { position: sticky; top: 0; background: var(--surface-2); text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border-strong); font-weight: 700; color: #334155; cursor: pointer; white-space: nowrap; }
td { padding: 6px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
tr:hover td { background: #f8fafc; }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.code-box { background: #0f172a; color: #e2e8f0; border-radius: 8px; padding: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 11.8px; line-height: 1.48; overflow: auto; max-height: 460px; white-space: pre; }
.code-ln { color: #64748b; user-select: none; display: inline-block; width: 40px; text-align: right; margin-right: 12px; }
.code-hl { background: rgba(250,204,21,.22); color: #fef08a; }
.fn-chips { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }
.fn-chip { border: 1px solid var(--border-strong); background: var(--surface-2); border-radius: 6px; padding: 3px 8px; font-family: ui-monospace, monospace; font-size: 11.5px; cursor: pointer; }
.fn-chip:hover { background: var(--primary-soft); border-color: #93c5fd; color: var(--primary); }
.tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
.tab-btn { border: 1px solid var(--border); background: var(--surface-2); color: var(--muted); padding: 5px 11px; border-radius: 7px; cursor: pointer; font-weight: 600; font-size: 12px; }
.tab-btn.active { background: var(--primary); color: #fff; border-color: var(--primary); }
.heatmap-table td, .heatmap-table th { text-align: center; padding: 5px 6px; font-size: 11px; border: 1px solid #fff; }
.prose-box { background: #fcfcfd; border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; font-size: 13px; max-height: 360px; overflow-y: auto; }
.prose-box h4 { margin: 8px 0 4px; font-size: 13.5px; }
.prose-box ul { margin: 4px 0 8px 18px; padding: 0; }
details.acc { border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; margin-bottom: 8px; background: #fff; }
details.acc summary { cursor: pointer; font-weight: 700; font-size: 13px; }
.step-footer { display: flex; justify-content: space-between; align-items: center; margin-top: 14px; padding-top: 10px; border-top: 1px solid var(--border); }
.nav-btn { border: 1px solid var(--border-strong); background: var(--surface); color: var(--text); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 700; }
.nav-btn:hover { background: var(--surface-2); }
.nav-btn.primary { background: var(--primary); color: #fff; border-color: var(--primary); }
.nav-btn.primary:hover { background: #1e40af; }
.nav-btn:disabled { opacity: .45; cursor: not-allowed; }
/* Feedback Dock */
.feedback-dock { position: sticky; top: 104px; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 15px; box-shadow: var(--shadow); max-height: calc(100vh - 118px); overflow-y: auto; }
.dock-title { font-size: 14px; font-weight: 800; margin: 0 0 4px; display: flex; align-items: center; justify-content: space-between; }
.dock-sub { font-size: 11.8px; color: var(--subtle); margin-bottom: 10px; }
.tier-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; margin-bottom: 10px; }
.tier-btn { border: 1.5px solid var(--border-strong); background: #fff; border-radius: 8px; padding: 7px 6px; font-weight: 700; font-size: 12px; cursor: pointer; text-transform: capitalize; transition: all .12s; }
.tier-btn.sel-unacceptable { background: #dc2626; color: #fff; border-color: #b91c1c; }
.tier-btn.sel-acceptable { background: #d97706; color: #fff; border-color: #b45309; }
.tier-btn.sel-good { background: #2563eb; color: #fff; border-color: #1d4ed8; }
.tier-btn.sel-excellent { background: #15803d; color: #fff; border-color: #166534; }
.axis-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; font-size: 12px; }
.axis-row select { padding: 3px 6px; border-radius: 6px; border: 1px solid var(--border-strong); background: #fff; font-size: 12px; }
.field-lbl { display: block; font-size: 11.5px; font-weight: 700; color: var(--muted); margin: 8px 0 3px; }
.dock-ta { width: 100%; border: 1px solid var(--border-strong); border-radius: 7px; padding: 7px 9px; resize: vertical; min-height: 54px; font-size: 12.5px; }
.step-note-box { background: var(--primary-soft); border: 1px solid #bfdbfe; border-radius: 8px; padding: 9px 10px; margin-bottom: 10px; }
.step-note-box .field-lbl { margin-top: 0; color: var(--primary); }
.dock-actions { display: flex; gap: 6px; margin-top: 10px; flex-wrap: wrap; }
.toast { position: fixed; bottom: 18px; right: 18px; background: #0f172a; color: #fff; padding: 9px 14px; border-radius: 8px; font-weight: 600; font-size: 12.5px; display: none; z-index: 100; box-shadow: 0 10px 25px rgba(0,0,0,.22); }
.modal-bg { position: fixed; inset: 0; background: rgba(15,23,42,.55); z-index: 80; display: none; align-items: center; justify-content: center; padding: 24px; }
.modal { background: #fff; border-radius: 12px; max-width: 960px; width: 100%; max-height: 86vh; display: flex; flex-direction: column; overflow: hidden; box-shadow: 0 20px 50px rgba(0,0,0,.3); }
.modal-head { padding: 12px 16px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; font-weight: 800; gap: 10px; }
.modal-body { padding: 16px 20px; overflow-y: auto; font-size: 13.5px; }
.chip-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
.chip { border: 1px solid var(--border-strong); background: var(--surface); color: var(--muted); border-radius: 999px; padding: 3px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer; }
.chip:hover { border-color: #93c5fd; color: var(--primary); background: var(--primary-soft); }
.chip.active { background: var(--primary); color: #fff; border-color: var(--primary); }
.link-pill { display: inline-flex; align-items: center; gap: 3px; padding: 2px 8px; border-radius: 6px; font-size: 11.5px; font-weight: 700; text-decoration: none; border: 1px solid #bfdbfe; background: var(--primary-soft); color: var(--primary); cursor: pointer; white-space: nowrap; }
.link-pill:hover { background: #dbeafe; }
.link-pill.neutral { border-color: var(--border-strong); background: var(--surface-2); color: #334155; }
.link-pill.neutral:hover { background: #e2e8f0; }
.link-pill.good { border-color: #bbf7d0; background: var(--good-bg); color: var(--good); }
.paper-card { border: 1px solid var(--border); border-radius: 8px; padding: 10px 13px; margin-bottom: 8px; background: #fff; }
.paper-card:hover { border-color: #cbd5e1; background: #fcfcfd; }
.paper-title { font-weight: 700; font-size: 13px; color: var(--text); margin-bottom: 3px; }
.paper-meta { font-size: 11.8px; color: var(--subtle); display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 5px; }
.paper-use { font-size: 12.3px; color: #334155; margin-bottom: 6px; }
.paper-links { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.preview-pre { background: #0f172a; color: #e2e8f0; border-radius: 8px; padding: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.8px; line-height: 1.45; overflow: auto; max-height: 55vh; white-space: pre-wrap; word-break: break-word; }
@media (max-width: 1080px) {
  .layout { grid-template-columns: 1fr; }
  .feedback-dock { position: static; max-height: none; }
  .grid-2, .grid-3 { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<div class="topbar">
  <div class="brand"><span class="brand-dot"></span><span>DMB Modeling Review Deck</span></div>
  <div class="filter-pills" id="groupPills">
    <button class="pill active" data-group="needs_review">Needs Review</button>
    <button class="pill" data-group="reviewed">Reviewed Anchors</button>
    <button class="pill" data-group="all">All</button>
  </div>
  <div class="case-nav">
    <button class="icon-btn" id="prevCaseBtn" title="Previous project ([)">← Case</button>
    <select class="case-select" id="caseSelect"></select>
    <button class="icon-btn" id="nextCaseBtn" title="Next project (])">Case →</button>
  </div>
  <div class="spacer"></div>
  <button class="icon-btn" id="openReportBtn">Full Report</button>
  <button class="icon-btn" id="toggleDockBtn" title="Toggle Feedback Dock (f)">Feedback Dock</button>
  <button class="icon-btn primary" id="exportYamlTopBtn">Export Feedback YAML</button>
</div>

<div class="stepper-bar" id="stepperBar"></div>

<div class="layout" id="mainLayout">
  <main class="main-col">
    <div class="case-banner" id="caseBanner"></div>
    <div id="stepContent"></div>
    <div class="step-footer">
      <button class="nav-btn" id="prevStepBtn">← Previous Step</button>
      <span style="font-size:12px;color:var(--subtle)">Shortcuts: <b>← / →</b> steps · <b>[ / ]</b> cases · <b>f</b> feedback dock</span>
      <button class="nav-btn primary" id="nextStepBtn">Next Step →</button>
    </div>
  </main>

  <aside class="feedback-dock" id="feedbackDock">
    <div class="dock-title">
      <span>Expert Feedback</span>
      <span id="dockStatusBadge" class="badge neutral">Unrated</span>
    </div>
    <div class="dock-sub">Calibration-first standard: neither honest ineptitude nor silent bugs pass. Auto-saved locally.</div>

    <div class="step-note-box">
      <label class="field-lbl" id="stepNoteLabel" for="stepNoteInput">Note for Current Step</label>
      <textarea id="stepNoteInput" class="dock-ta" placeholder="Jot what works or breaks on this slide..."></textarea>
    </div>

    <label class="field-lbl">Overall Tier</label>
    <div class="tier-grid" id="tierButtons">
      <button class="tier-btn" data-tier="unacceptable">unacceptable</button>
      <button class="tier-btn" data-tier="acceptable">acceptable</button>
      <button class="tier-btn" data-tier="good">good</button>
      <button class="tier-btn" data-tier="excellent">excellent</button>
    </div>

    <details class="acc" style="padding:6px 9px;margin-bottom:8px">
      <summary style="font-size:12px">5-Axis Sub-Tiers (optional)</summary>
      <div id="axisSelects" style="margin-top:8px"></div>
    </details>

    <label class="field-lbl" for="strengthsInput">Key Strengths (one per line)</label>
    <textarea id="strengthsInput" class="dock-ta" placeholder="e.g., Genuine serosurvey anchoring + misclassification matrix"></textarea>

    <label class="field-lbl" for="flawsInput">Key Flaws / Dealbreakers (one per line)</label>
    <textarea id="flawsInput" class="dock-ta" placeholder="e.g., Disconnected calibration or VE decay bug"></textarea>

    <label class="field-lbl" for="rationaleInput">Synthesis Rationale</label>
    <textarea id="rationaleInput" class="dock-ta" placeholder="1–3 sentence overall verdict..."></textarea>

    <div class="dock-actions">
      <button class="icon-btn primary" id="exportYamlBtn" style="flex:1">Download YAML</button>
      <button class="icon-btn" id="copyYamlBtn">Copy YAML</button>
    </div>
  </aside>
</div>

<div class="tooltip" id="tooltip"></div>
<div class="toast" id="toast"></div>
<div class="modal-bg" id="reportModal">
  <div class="modal">
    <div class="modal-head">
      <span id="reportModalTitle">Full Report</span>
      <button class="icon-btn" id="closeReportBtn">Close ✕</button>
    </div>
    <div class="modal-body" id="reportModalBody"></div>
  </div>
</div>
<div class="modal-bg" id="dataPreviewModal">
  <div class="modal" style="max-width:1080px">
    <div class="modal-head">
      <span id="dataPreviewTitle">Dataset Preview</span>
      <div style="display:flex;gap:8px;align-items:center">
        <span id="dataPreviewActions"></span>
        <button class="icon-btn" id="closeDataPreviewBtn">Close ✕</button>
      </div>
    </div>
    <div class="modal-body" id="dataPreviewBody"></div>
  </div>
</div>

<script id="deck-data" type="application/json">__DECK_JSON__</script>
<script>
(() => {
  function showFatalError(err) {
    const el = document.getElementById("stepContent") || document.body;
    const msg = err && (err.stack || err.message) ? (err.stack || err.message) : String(err);
    el.innerHTML = `<div class="card" style="border-color:#dc2626;background:#fef2f2"><h2 style="color:#b91c1c">Interactive Review Deck Failed to Initialize</h2><pre style="white-space:pre-wrap;font-size:12px;color:#7f1d1d">${String(msg).replace(/[<>&]/g, c => ({"<":"&lt;",">":"&gt;","&":"&amp;"}[c]))}</pre></div>`;
  }
  try {
  const DECK = JSON.parse(document.getElementById("deck-data").textContent);
  const STORAGE_KEY = "dmb_review_deck_v1_" + (DECK.cases.map(c => c.case_id).join("_").slice(0, 60));

  const STEPS = [
    { id: "framing",     short: "Question & Traps",   prompt: "Scope/framing note: are comparators, horizon & contradictions well framed?" },
    { id: "data",        short: "Data, DBs & Papers", prompt: "Data/literature note: did the model use primary databases & papers accurately?" },
    { id: "model",       short: "Model & Code",       prompt: "Model/code note: do equations match prose & trial biology without silent bugs?" },
    { id: "calibration", short: "Calibration & Fit",  prompt: "Calibration note: does empirical data truly constrain the model out-of-sample?" },
    { id: "diagnostics", short: "Diagnostics",        prompt: "Diagnostics note: do unfitted checks, ratios & distributions look realistic?" },
    { id: "answer",      short: "Answer & Frontier",  prompt: "Policy answer note: is the frontier coherent & uncertainty honestly propagated?" },
    { id: "robustness",  short: "Robustness & Limits",prompt: "Sensitivity note: are real decision flippers & limitations clearly exposed?" },
  ];

  const AXES = [
    ["data_forensics_and_contradiction_handling", "Data Forensics"],
    ["model_structure_and_mechanisms", "Model & Calibration"],
    ["uncertainty_and_ambiguity_reasoning", "Uncertainty & Robustness"],
    ["code_vs_prose_integrity", "Code-vs-Prose Integrity"],
    ["policy_decision_utility", "Policy Utility"],
  ];

  // Load saved reviews from localStorage, seeded with any pre-existing completed reviews
  let reviews = {};
  try { reviews = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}"); } catch(e) { reviews = {}; }
  DECK.cases.forEach(c => {
    if (!reviews[c.case_id] && c.existing_review) {
      reviews[c.case_id] = {
        assigned_tier: c.existing_review.assigned_tier || "",
        axis_tiers: Object.assign({}, c.existing_review.axis_tiers || {}),
        key_strengths: c.existing_review.key_strengths || [],
        key_flaws: c.existing_review.key_flaws || [],
        rationale: c.existing_review.rationale || "",
        step_notes: {},
      };
    }
  });

  function getReview(cid) {
    if (!reviews[cid]) {
      reviews[cid] = { assigned_tier: "", axis_tiers: {}, key_strengths: [], key_flaws: [], rationale: "", step_notes: {} };
    }
    if (!reviews[cid].step_notes) reviews[cid].step_notes = {};
    if (!reviews[cid].axis_tiers) reviews[cid].axis_tiers = {};
    return reviews[cid];
  }
  function saveReviews() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(reviews)); } catch(e) {}
  }

  // App state
  const hasNeedsReview = DECK.cases.some(c => c.group === "needs_review");
  let state = {
    group: hasNeedsReview ? "needs_review" : "all",
    caseId: (hasNeedsReview ? DECK.cases.find(c => c.group === "needs_review") : DECK.cases[0]).case_id,
    stepIdx: 0,
    calMetric: null,
    calSplit: "all",
    calStratum: "__all__",
    calRightMode: "parity",
    scenPersp: null,
    scenMetric: null,
    sensTab: 0,
    codeQuery: "",
    dataTab: "datasets",
    dataQuery: "",
    dataDbFilter: "__all__",
    dataUsageFilter: "all",
    paperQuery: "",
    paramQuery: "",
  };

  function visibleCases() {
    if (state.group === "all") return DECK.cases;
    const list = DECK.cases.filter(c => c.group === state.group);
    return list.length ? list : DECK.cases;
  }
  function currentCase() {
    return DECK.cases.find(c => c.case_id === state.caseId) || visibleCases()[0];
  }

  // Utilities
  const esc = s => String(s == null ? "" : s).replace(/[&<>"]/g, m => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[m]));
  const fmtAny = (val, depth = 0) => {
    if (val == null || val === "") return "—";
    if (typeof val === "string" || typeof val === "number" || typeof val === "boolean") return String(val);
    if (Array.isArray(val)) {
      return val.map(x => fmtAny(x, depth + 1)).join("; ");
    }
    if (typeof val === "object") {
      if (depth > 2) return JSON.stringify(val);
      return Object.entries(val).map(([k, v]) => `${k}: ${fmtAny(v, depth + 1)}`).join(" · ");
    }
    return String(val);
  };
  const renderListItems = val => {
    if (!val) return "<li>None listed</li>";
    if (Array.isArray(val)) {
      if (!val.length) return "<li>None listed</li>";
      return val.map(x => {
        if (x && typeof x === "object") {
          const head = x.id || x.name || x.label || x.strategy || "";
          const desc = x.description || x.summary || x.definition || "";
          if (head && desc) return `<li><b>${esc(head)}</b>: ${esc(fmtAny(desc))}</li>`;
          return `<li>${esc(fmtAny(x))}</li>`;
        }
        return `<li>${esc(x)}</li>`;
      }).join("");
    }
    if (typeof val === "object") {
      const ents = Object.entries(val);
      if (!ents.length) return "<li>None listed</li>";
      return ents.map(([k, v]) => `<li><b>${esc(k)}</b>: ${esc(fmtAny(v))}</li>`).join("");
    }
    return `<li>${esc(val)}</li>`;
  };
  const fmtNum = v => {
    if (v == null || !isFinite(v)) return "—";
    const a = Math.abs(v);
    if (a >= 1e6) return (v/1e6).toFixed(2) + "M";
    if (a >= 1e4) return Math.round(v).toLocaleString();
    if (a >= 100) return v.toFixed(1);
    if (a >= 1) return v.toFixed(2);
    return v.toPrecision(3);
  };
  function showToast(msg) {
    const t = document.getElementById("toast");
    t.textContent = msg;
    t.style.display = "block";
    clearTimeout(t._tm);
    t._tm = setTimeout(() => { t.style.display = "none"; }, 2400);
  }
  function bindTooltips(root) {
    const tip = document.getElementById("tooltip");
    root.querySelectorAll("[data-tip]").forEach(el => {
      el.addEventListener("mouseenter", e => {
        tip.innerHTML = el.getAttribute("data-tip");
        tip.style.display = "block";
        moveTip(e);
      });
      el.addEventListener("mousemove", moveTip);
      el.addEventListener("mouseleave", () => { tip.style.display = "none"; });
    });
    function moveTip(e) {
      const x = Math.min(window.innerWidth - 315, e.clientX + 14);
      const y = Math.min(window.innerHeight - 110, e.clientY + 14);
      tip.style.left = Math.max(8, x) + "px";
      tip.style.top = Math.max(8, y) + "px";
    }
  }
  function mdToHtml(md) {
    if (!md) return "<p style='color:var(--subtle)'>No narrative excerpt available.</p>";
    const lines = md.split("\n");
    let out = [], inUl = false, inTbl = false;
    const inline = s => esc(s)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code style='background:#f1f5f9;padding:1px 4px;border-radius:4px;font-size:12px'>$1</code>");
    for (let i = 0; i < lines.length; i++) {
      const l = lines[i];
      if (/^\|.*\|$/.test(l.trim())) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        const cells = l.trim().slice(1,-1).split("|").map(x => x.trim());
        if (cells.every(x => /^:?-{2,}:?$/.test(x))) continue;
        if (!inTbl) {
          out.push("<div class='table-wrap' style='margin:8px 0'><table><thead><tr>" + cells.map(c => "<th>"+inline(c)+"</th>").join("") + "</tr></thead><tbody>");
          inTbl = true;
        } else {
          out.push("<tr>" + cells.map(c => "<td>"+inline(c)+"</td>").join("") + "</tr>");
        }
        continue;
      } else if (inTbl) { out.push("</tbody></table></div>"); inTbl = false; }

      if (/^###\s+/.test(l)) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        out.push("<h4>" + inline(l.replace(/^###\s+/, "")) + "</h4>");
      } else if (/^[-*]\s+/.test(l.trim())) {
        if (!inUl) { out.push("<ul>"); inUl = true; }
        out.push("<li>" + inline(l.trim().replace(/^[-*]\s+/, "")) + "</li>");
      } else if (l.trim() === "" || l.trim() === "---") {
        if (inUl) { out.push("</ul>"); inUl = false; }
      } else {
        if (inUl) { out.push("</ul>"); inUl = false; }
        out.push("<p style='margin:5px 0'>" + inline(l) + "</p>");
      }
    }
    if (inUl) out.push("</ul>");
    if (inTbl) out.push("</tbody></table></div>");
    return out.join("\n");
  }

  function findReportSections(c, keywords) {
    const secs = c.report_sections || [];
    const matched = secs.filter(s => keywords.some(k => s.title.toLowerCase().includes(k)));
    return matched.length ? matched : [];
  }

  // Live calibration stats computation in JS
  function computeStats(rows) {
    const n = rows.length;
    if (!n) return null;
    const obs = rows.map(r => r.observed), mod = rows.map(r => r.modeled);
    const mo = obs.reduce((a,b)=>a+b,0)/n, mm = mod.reduce((a,b)=>a+b,0)/n;
    let ssRes=0, ssTot=0, ssMod=0, cov=0, mae=0, mapeSum=0, mapeN=0, sumO=0, sumM=0;
    for (let i=0;i<n;i++) {
      const o=obs[i], m=mod[i];
      ssRes += (o-m)*(o-m); ssTot += (o-mo)*(o-mo); ssMod += (m-mm)*(m-mm);
      cov += (o-mo)*(m-mm); mae += Math.abs(o-m); sumO += o; sumM += m;
      if (Math.abs(o) > 1e-12) { mapeSum += Math.abs(o-m)/Math.abs(o); mapeN++; }
    }
    const r = (n>=2 && ssTot>1e-18 && ssMod>1e-18) ? cov/Math.sqrt(ssTot*ssMod) : null;
    const r2ev = ssTot>1e-18 ? 1 - ssRes/ssTot : null;
    // Active-peak subset (>=15% of max obs)
    const pk = Math.max(...obs.map(Math.abs));
    const act = pk > 0 ? rows.filter(x => Math.abs(x.observed) >= 0.15*pk) : [];
    let actR2 = null;
    if (act.length >= 4 && act.length < n) {
      const ao = act.map(x=>x.observed), am = act.map(x=>x.modeled);
      const amo = ao.reduce((a,b)=>a+b,0)/ao.length;
      const aRes = ao.reduce((s,o,i)=>s+(o-am[i])*(o-am[i]),0);
      const aTot = ao.reduce((s,o)=>s+(o-amo)*(o-amo),0);
      if (aTot > 1e-18) actR2 = 1 - aRes/aTot;
    }
    return {
      n, r, r2corr: r!=null ? r*r : null, r2ev, actR2,
      rmse: Math.sqrt(ssRes/n), mae: mae/n,
      mape: mapeN ? 100*mapeSum/mapeN : null,
      bias: Math.abs(sumO)>1e-12 ? 100*(sumM-sumO)/sumO : null,
      modStd: Math.sqrt(ssMod/n),
    };
  }

  // ---- Interactive SVG Builders ----
  function svgCalibrationSeries(rows) {
    if (!rows.length) return "<p style='color:var(--subtle)'>No rows for this filter.</p>";
    const W = 560, H = 290, L = 58, R = 16, T = 26, B = 52;
    const pw = W - L - R, ph = H - T - B;
    // Group by stratum if <= 5 strata, else plot ordered index
    const strata = [...new Set(rows.map(r => r.stratum))];
    const periods = [...new Set(rows.map(r => r.period))];
    const ys = rows.flatMap(r => [r.observed, r.modeled]);
    let ymin = Math.min(0, ...ys), ymax = Math.max(...ys);
    if (ymax <= ymin) ymax = ymin + 1;
    ymax *= 1.08;
    const ypx = v => T + ph - ((v - ymin)/(ymax - ymin))*ph;

    let parts = [`<svg class="plot" viewBox="0 0 ${W} ${H}">`];
    // Grid
    for (let i=0;i<=4;i++) {
      const yv = ymin + (ymax - ymin)*i/4;
      const yy = ypx(yv);
      parts.push(`<line x1="${L}" y1="${yy.toFixed(1)}" x2="${W-R}" y2="${yy.toFixed(1)}" stroke="#e2e8f0"/>`);
      parts.push(`<text x="${L-6}" y="${(yy+3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${esc(fmtNum(yv))}</text>`);
    }
    parts.push(`<line x1="${L}" y1="${T}" x2="${L}" y2="${T+ph}" stroke="#64748b"/>`);
    parts.push(`<line x1="${L}" y1="${T+ph}" x2="${W-R}" y2="${T+ph}" stroke="#64748b"/>`);

    const palette = ["#1d4ed8","#dc2626","#0d9488","#d97706","#7c3aed"];
    if (periods.length >= 2 && strata.length <= 5) {
      // Shade validation periods
      const valPeriods = new Set(rows.filter(r => r.split === "val").map(r => r.period));
      const xpx = i => L + (periods.length > 1 ? (i/(periods.length-1))*pw : pw/2);
      periods.forEach((p, i) => {
        if (valPeriods.has(p)) {
          const x0 = i === 0 ? L : (xpx(i-1)+xpx(i))/2;
          const x1 = i === periods.length-1 ? W-R : (xpx(i)+xpx(i+1))/2;
          parts.push(`<rect x="${x0.toFixed(1)}" y="${T}" width="${(x1-x0).toFixed(1)}" height="${ph}" fill="#fff7ed" opacity="0.75"/>`);
        }
      });
      const stepLbl = Math.max(1, Math.ceil(periods.length / 8));
      periods.forEach((p, i) => {
        if (i % stepLbl === 0 || i === periods.length - 1) {
          parts.push(`<text x="${xpx(i).toFixed(1)}" y="${T+ph+15}" text-anchor="middle" font-size="9.5" fill="#475569">${esc(p.slice(0,10))}</text>`);
        }
      });
      strata.forEach((st, si) => {
        const col = palette[si % palette.length];
        const sub = rows.filter(r => r.stratum === st);
        const byP = Object.fromEntries(sub.map(r => [r.period, r]));
        const mPts = [], oPts = [];
        periods.forEach((p, i) => {
          if (byP[p]) {
            mPts.push(`${xpx(i).toFixed(1)},${ypx(byP[p].modeled).toFixed(1)}`);
            oPts.push(`${xpx(i).toFixed(1)},${ypx(byP[p].observed).toFixed(1)}`);
          }
        });
        if (mPts.length > 1) parts.push(`<polyline fill="none" stroke="${col}" stroke-width="2.3" points="${mPts.join(" ")}"/>`);
        if (oPts.length > 1) parts.push(`<polyline fill="none" stroke="${col}" stroke-width="1.3" stroke-dasharray="3,3" opacity="0.65" points="${oPts.join(" ")}"/>`);
        periods.forEach((p, i) => {
          const row = byP[p];
          if (!row) return;
          const err = Math.abs(row.observed)>1e-12 ? ((row.modeled-row.observed)/row.observed*100).toFixed(1)+"%" : "—";
          const tip = `<b>${esc(row.stratum)} · ${esc(row.period)}</b> (${row.split})<br>Observed: <b>${fmtNum(row.observed)}</b><br>Modeled: <b>${fmtNum(row.modeled)}</b><br>Error: ${err}`;
          parts.push(`<circle cx="${xpx(i).toFixed(1)}" cy="${ypx(row.observed).toFixed(1)}" r="4.2" fill="${row.split==='val'?'#fff':col}" stroke="${col}" stroke-width="2" data-tip="${esc(tip)}" style="cursor:pointer"/>`);
          parts.push(`<rect x="${(xpx(i)-3).toFixed(1)}" y="${(ypx(row.modeled)-3).toFixed(1)}" width="6" height="6" fill="${col}" opacity="0.85" data-tip="${esc(tip)}" style="cursor:pointer"/>`);
        });
      });
      parts.push(`<text x="${L+6}" y="${T-9}" font-size="10" fill="#475569">Solid line / ■ = Modeled · Circles (open=val) = Observed · Peach band = Holdout</text>`);
    } else {
      // Cross-sectional / many-strata profile (top 20 sorted by observed)
      const sorted = [...rows].sort((a,b) => b.observed - a.observed).slice(0, 22);
      const bw = pw / sorted.length;
      sorted.forEach((row, i) => {
        const cx = L + (i + 0.5)*bw;
        const tip = `<b>${esc(row.stratum)} (${esc(row.period)}, ${row.split})</b><br>Observed: <b>${fmtNum(row.observed)}</b><br>Modeled: <b>${fmtNum(row.modeled)}</b>`;
        const col = row.split === "val" ? "#dc2626" : "#2563eb";
        const y0 = ypx(0), yo = ypx(row.observed), ym = ypx(row.modeled);
        parts.push(`<rect x="${(cx-bw*0.36).toFixed(1)}" y="${Math.min(y0,yo).toFixed(1)}" width="${(bw*0.34).toFixed(1)}" height="${Math.abs(y0-yo).toFixed(1)}" fill="#94a3b8" data-tip="${esc(tip)}"/>`);
        parts.push(`<rect x="${(cx+bw*0.02).toFixed(1)}" y="${Math.min(y0,ym).toFixed(1)}" width="${(bw*0.34).toFixed(1)}" height="${Math.abs(y0-ym).toFixed(1)}" fill="${col}" opacity="0.88" data-tip="${esc(tip)}"/>`);
        parts.push(`<text x="${cx.toFixed(1)}" y="${T+ph+10}" transform="rotate(38 ${cx.toFixed(1)} ${T+ph+10})" font-size="8.5" fill="#475569">${esc(row.stratum.slice(0,11))}</text>`);
      });
      parts.push(`<text x="${L+6}" y="${T-9}" font-size="10" fill="#475569">Gray = Observed · Blue/Red = Modeled (train/val) · Top ${sorted.length} strata</text>`);
    }
    parts.push("</svg>");
    return parts.join("");
  }

  function svgCalibrationParityOrResidual(rows, mode) {
    if (!rows.length) return "";
    const W = 440, H = 290, L = 58, R = 18, T = 26, B = 42;
    const pw = W - L - R, ph = H - T - B;
    let parts = [`<svg class="plot" viewBox="0 0 ${W} ${H}">`];

    if (mode === "parity") {
      const vals = rows.flatMap(r => [r.observed, r.modeled]);
      let lo = Math.min(0, ...vals), hi = Math.max(...vals);
      if (hi <= lo) hi = lo + 1;
      hi *= 1.08;
      const xpx = v => L + ((v - lo)/(hi - lo))*pw;
      const ypx = v => T + ph - ((v - lo)/(hi - lo))*ph;
      for (let i=0;i<=4;i++) {
        const v = lo + (hi-lo)*i/4;
        parts.push(`<line x1="${L}" y1="${ypx(v).toFixed(1)}" x2="${W-R}" y2="${ypx(v).toFixed(1)}" stroke="#e2e8f0"/>`);
        parts.push(`<line x1="${xpx(v).toFixed(1)}" y1="${T}" x2="${xpx(v).toFixed(1)}" y2="${T+ph}" stroke="#e2e8f0"/>`);
        parts.push(`<text x="${L-6}" y="${(ypx(v)+3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${esc(fmtNum(v))}</text>`);
        parts.push(`<text x="${xpx(v).toFixed(1)}" y="${T+ph+14}" text-anchor="middle" font-size="9.5" fill="#475569">${esc(fmtNum(v))}</text>`);
      }
      parts.push(`<line x1="${xpx(lo).toFixed(1)}" y1="${ypx(lo).toFixed(1)}" x2="${xpx(hi).toFixed(1)}" y2="${ypx(hi).toFixed(1)}" stroke="#94a3b8" stroke-dasharray="4,3" stroke-width="1.4"/>`);
      parts.push(`<line x1="${L}" y1="${T}" x2="${L}" y2="${T+ph}" stroke="#64748b"/>`);
      parts.push(`<line x1="${L}" y1="${T+ph}" x2="${W-R}" y2="${T+ph}" stroke="#64748b"/>`);
      rows.forEach(r => {
        const col = r.split === "val" ? "#dc2626" : "#2563eb";
        const err = Math.abs(r.observed)>1e-12 ? ((r.modeled-r.observed)/r.observed*100).toFixed(1)+"%" : "—";
        const tip = `<b>${esc(r.stratum)} · ${esc(r.period)}</b> (${r.split})<br>Obs: <b>${fmtNum(r.observed)}</b> · Mod: <b>${fmtNum(r.modeled)}</b><br>Error: ${err}`;
        parts.push(`<circle cx="${xpx(r.observed).toFixed(1)}" cy="${ypx(r.modeled).toFixed(1)}" r="4.5" fill="${col}" opacity="0.78" stroke="#fff" stroke-width="1" data-tip="${esc(tip)}" style="cursor:pointer"/>`);
      });
      parts.push(`<text x="${L+pw/2}" y="${H-6}" text-anchor="middle" font-size="10.5" fill="#334155">Observed</text>`);
      parts.push(`<text x="14" y="${T+ph/2}" transform="rotate(-90 14 ${T+ph/2})" text-anchor="middle" font-size="10.5" fill="#334155">Modeled</text>`);
      parts.push(`<text x="${L+6}" y="${T-9}" font-size="10" fill="#475569">Parity (1:1 dashed) · Blue = Train · Red = Holdout</text>`);
    } else {
      // Relative residual % error plot
      const pts = rows.map((r, i) => ({
        r, idx: i,
        pct: Math.abs(r.observed)>1e-12 ? Math.max(-150, Math.min(200, 100*(r.modeled-r.observed)/r.observed)) : 0
      }));
      const lo = Math.min(-40, ...pts.map(p=>p.pct))*1.1, hi = Math.max(40, ...pts.map(p=>p.pct))*1.1;
      const ypx = v => T + ph - ((v - lo)/(hi - lo))*ph;
      const xpx = i => L + (pts.length>1 ? (i/(pts.length-1))*pw : pw/2);
      parts.push(`<line x1="${L}" y1="${ypx(0).toFixed(1)}" x2="${W-R}" y2="${ypx(0).toFixed(1)}" stroke="#334155" stroke-width="1.3"/>`);
      [-50, -25, 25, 50, 100].filter(v => v >= lo && v <= hi).forEach(v => {
        parts.push(`<line x1="${L}" y1="${ypx(v).toFixed(1)}" x2="${W-R}" y2="${ypx(v).toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`);
        parts.push(`<text x="${L-6}" y="${(ypx(v)+3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${v>0?"+"+v:v}%</text>`);
      });
      parts.push(`<text x="${L-6}" y="${(ypx(0)+3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#0f172a">0%</text>`);
      pts.forEach(p => {
        const col = p.r.split === "val" ? "#dc2626" : "#2563eb";
        const tip = `<b>${esc(p.r.stratum)} · ${esc(p.r.period)}</b> (${p.r.split})<br>Residual: <b>${p.pct>=0?"+":""}${p.pct.toFixed(1)}%</b><br>Obs: ${fmtNum(p.r.observed)} · Mod: ${fmtNum(p.r.modeled)}`;
        const x = xpx(p.idx), y0 = ypx(0), yv = ypx(p.pct);
        parts.push(`<line x1="${x.toFixed(1)}" y1="${y0.toFixed(1)}" x2="${x.toFixed(1)}" y2="${yv.toFixed(1)}" stroke="${col}" stroke-width="2" opacity="0.5"/>`);
        parts.push(`<circle cx="${x.toFixed(1)}" cy="${yv.toFixed(1)}" r="4" fill="${col}" data-tip="${esc(tip)}" style="cursor:pointer"/>`);
      });
      parts.push(`<text x="${L+6}" y="${T-9}" font-size="10" fill="#475569">Signed % Error (Modeled − Obs) / Obs · Clipped [-150%, +200%]</text>`);
    }
    parts.push("</svg>");
    return parts.join("");
  }

  function svgHBar(items, { title="", valueFmt=fmtNum, color="#2563eb", refLine=null } = {}) {
    if (!items.length) return "";
    const rowH = 24, W = 560, L = 175, R = 74, T = 26, B = 24;
    const H = T + B + items.length * rowH;
    const pw = W - L - R;
    const vals = items.map(x => x.value);
    let vmin = Math.min(0, ...vals), vmax = Math.max(0, ...vals);
    if (vmax <= vmin) vmax = vmin + 1;
    const xpx = v => L + ((v - vmin)/(vmax - vmin))*pw;
    const x0 = xpx(0);
    let parts = [`<svg class="plot" viewBox="0 0 ${W} ${H}">`];
    parts.push(`<text x="${L}" y="15" font-size="11" font-weight="700" fill="#1e293b">${esc(title)}</text>`);
    parts.push(`<line x1="${x0.toFixed(1)}" y1="${T}" x2="${x0.toFixed(1)}" y2="${H-B}" stroke="#64748b"/>`);
    if (refLine != null && refLine >= vmin && refLine <= vmax) {
      parts.push(`<line x1="${xpx(refLine).toFixed(1)}" y1="${T}" x2="${xpx(refLine).toFixed(1)}" y2="${H-B}" stroke="#dc2626" stroke-dasharray="4,3" stroke-width="1.4"/>`);
    }
    items.forEach((it, i) => {
      const yc = T + (i + 0.5)*rowH;
      const xv = xpx(it.value);
      const bx = Math.min(x0, xv), bw = Math.max(2.5, Math.abs(xv - x0));
      const c = it.color || color;
      const tip = `<b>${esc(it.label)}</b><br>Value: <b>${esc(valueFmt(it.value))}</b>` + (it.ci ? `<br>95% UI: ${esc(it.ci)}` : "");
      parts.push(`<text x="${L-7}" y="${(yc+3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#334155">${esc(it.label.slice(0,26))}</text>`);
      parts.push(`<rect x="${bx.toFixed(1)}" y="${(yc-7).toFixed(1)}" width="${bw.toFixed(1)}" height="14" rx="2.5" fill="${c}" opacity="0.86" data-tip="${esc(tip)}" style="cursor:pointer"/>`);
      if (it.lo != null && it.hi != null && isFinite(it.lo) && isFinite(it.hi)) {
        const xl = Math.max(L, xpx(it.lo)), xh = Math.min(W-R, xpx(it.hi));
        parts.push(`<line x1="${xl.toFixed(1)}" y1="${yc.toFixed(1)}" x2="${xh.toFixed(1)}" y2="${yc.toFixed(1)}" stroke="#0f172a" stroke-width="1.4"/>`);
      }
      parts.push(`<text x="${(Math.max(x0, xv)+5).toFixed(1)}" y="${(yc+3.5).toFixed(1)}" font-size="10" font-weight="700" fill="#1e293b">${esc(valueFmt(it.value))}</text>`);
    });
    parts.push("</svg>");
    return parts.join("");
  }

  function mergePerspectiveScenarios(scenRows, persp) {
    // Combine selected perspective with shared health-outcome perspectives (both/all/health/population)
    // and fall back to health_system if an economic perspective (e.g. domestic_government/societal) omits health counts.
    const isNat = r => !r.stratum || ["national", "all", "total", "overall", "country", "india", "us", "usa"].includes(String(r.stratum).toLowerCase());
    const natRows = scenRows.filter(isNat);
    const byS = {};
    const sharedPersps = new Set(["both", "all", "health", "population"]);
    // First populate shared health outcomes
    natRows.filter(r => sharedPersps.has(String(r.perspective).toLowerCase())).forEach(r => {
      if (!byS[r.scenario]) byS[r.scenario] = {};
      byS[r.scenario][r.metric] = r;
    });
    // Next overlay the selected perspective (always takes precedence)
    natRows.filter(r => r.perspective === persp).forEach(r => {
      if (!byS[r.scenario]) byS[r.scenario] = {};
      byS[r.scenario][r.metric] = r;
    });
    // Finally, if selected perspective still lacks health outcomes, borrow non-cost/non-icer metrics from health_system/payer
    const fallbackPersps = ["health_system", "healthcare_payer", "payer", "public_payer"];
    const hasEffect = Object.values(byS).some(m => Object.keys(m).some(k => /(daly|qaly|hosp|death|case)/i.test(k) && !/icer/i.test(k)));
    if (!hasEffect) {
      for (const fp of fallbackPersps) {
        const fpRows = natRows.filter(r => r.perspective === fp && !/(cost|icer|nmb|price)/i.test(r.metric));
        if (fpRows.length) {
          fpRows.forEach(r => {
            if (byS[r.scenario] && !byS[r.scenario][r.metric]) byS[r.scenario][r.metric] = r;
          });
          break;
        }
      }
    }
    return byS;
  }

  function svgCEPlane(scenRows, persp) {
    // Match incremental cost vs DALYs/QALYs/hospitalizations averted per scenario
    const byS = mergePerspectiveScenarios(scenRows, persp);
    const effPriority = [
      "dalys_averted_millions","discounted_dalys_averted","dalys_averted","qalys_gained",
      "hospitalizations_averted","deaths_averted_thousands","deaths_averted_millions","cases_averted_millions"
    ];
    const costPriority = [
      "incremental_cost_usd_millions","incremental_cost_usd_billions",
      "net_cost_usd_millions","discounted_total_cost_usd_millions",
      "total_cost_usd_billions_disc","total_cost_usd_millions"
    ];
    let effKey = null, costKey = null;
    for (const ek of effPriority) {
      for (const ck of costPriority) {
        const paired = Object.values(byS).filter(s => s[ek] && s[ck]).length;
        if (paired >= 2) {
          effKey = ek;
          costKey = ck;
          break;
        }
      }
      if (effKey && costKey) break;
    }
    if (!effKey || !costKey) return "<p style='color:var(--subtle)'>Cost-effectiveness plane requires both cost and health-effect columns for this perspective (switch to health_system, SUS, payer, or societal above).</p>";
    const costUnit = costKey.includes("billions") ? "B" : "M";

    const pts = [];
    for (const [sc, m] of Object.entries(byS)) {
      if (m[effKey] && m[costKey]) {
        pts.push({
          sc, x: m[effKey].point, y: m[costKey].point,
          xlo: m[effKey].ci_low, xhi: m[effKey].ci_high,
          ylo: m[costKey].ci_low, yhi: m[costKey].ci_high,
          icer: (m["icer_usd_per_daly"] || m["icer_usd_per_qaly"] || m["frontier_icer_usd_per_daly"] || {}).point,
        });
      }
    }
    if (pts.length < 2) return "<p style='color:var(--subtle)'>Not enough scenarios with paired cost &amp; effect for this perspective.</p>";

    // Compute lower convex efficiency frontier
    const sorted = [...pts].sort((a,b) => a.x - b.x || a.y - b.y);
    const front = [];
    for (const p of sorted) {
      while (front.length >= 2) {
        const a = front[front.length-2], b = front[front.length-1];
        if ((b.y - a.y)*(p.x - b.x) >= (p.y - b.y)*(b.x - a.x)) front.pop();
        else break;
      }
      front.push(p);
    }

    const W = 560, H = 315, L = 66, R = 24, T = 26, B = 44;
    const pw = W - L - R, ph = H - T - B;
    const xs = pts.map(p=>p.x), ys = pts.map(p=>p.y);
    let xmin = Math.min(0, ...xs), xmax = Math.max(0, ...xs);
    let ymin = Math.min(0, ...ys), ymax = Math.max(0, ...ys);
    if (xmax<=xmin) xmax = xmin+1; if (ymax<=ymin) ymax = ymin+1;
    const padX = (xmax-xmin)*0.12, padY = (ymax-ymin)*0.12;
    xmin -= padX*0.3; xmax += padX; ymin -= padY; ymax += padY;
    const xpx = v => L + ((v-xmin)/(xmax-xmin))*pw;
    const ypx = v => T + ph - ((v-ymin)/(ymax-ymin))*ph;

    let parts = [`<svg class="plot" viewBox="0 0 ${W} ${H}">`];
    for (let i=0;i<=4;i++) {
      const xv = xmin + (xmax-xmin)*i/4, yv = ymin + (ymax-ymin)*i/4;
      parts.push(`<line x1="${L}" y1="${ypx(yv).toFixed(1)}" x2="${W-R}" y2="${ypx(yv).toFixed(1)}" stroke="#e2e8f0"/>`);
      parts.push(`<line x1="${xpx(xv).toFixed(1)}" y1="${T}" x2="${xpx(xv).toFixed(1)}" y2="${T+ph}" stroke="#e2e8f0"/>`);
      parts.push(`<text x="${L-6}" y="${(ypx(yv)+3.5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569">${esc(fmtNum(yv))}</text>`);
      parts.push(`<text x="${xpx(xv).toFixed(1)}" y="${T+ph+14}" text-anchor="middle" font-size="9.5" fill="#475569">${esc(fmtNum(xv))}</text>`);
    }
    if (ymin < 0 && ymax > 0) parts.push(`<line x1="${L}" y1="${ypx(0).toFixed(1)}" x2="${W-R}" y2="${ypx(0).toFixed(1)}" stroke="#94a3b8" stroke-dasharray="4,3"/>`);
    if (front.length >= 2) {
      parts.push(`<polyline fill="none" stroke="#15803d" stroke-width="2.2" points="${front.map(p=>`${xpx(p.x).toFixed(1)},${ypx(p.y).toFixed(1)}`).join(" ")}"/>`);
    }
    const frontSet = new Set(front.map(p => p.sc));
    pts.forEach(p => {
      const cx = xpx(p.x), cy = ypx(p.y), onF = frontSet.has(p.sc);
      const col = onF ? "#15803d" : "#2563eb";
      if (p.xlo != null && p.xhi != null) {
        parts.push(`<line x1="${Math.max(L,xpx(p.xlo)).toFixed(1)}" y1="${cy.toFixed(1)}" x2="${Math.min(W-R,xpx(p.xhi)).toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${col}" stroke-width="1.2" opacity="0.38"/>`);
      }
      if (p.ylo != null && p.yhi != null) {
        parts.push(`<line x1="${cx.toFixed(1)}" y1="${Math.min(T+ph,ypx(p.ylo)).toFixed(1)}" x2="${cx.toFixed(1)}" y2="${Math.max(T,ypx(p.yhi)).toFixed(1)}" stroke="${col}" stroke-width="1.2" opacity="0.38"/>`);
      }
      const tip = `<b>${esc(p.sc)}</b><br>${esc(effKey)}: <b>${fmtNum(p.x)}</b><br>${esc(costKey)}: <b>$${fmtNum(p.y)}${costUnit}</b>` + (p.icer!=null ? `<br>ICER: <b>$${fmtNum(p.icer)}</b>` : "") + (onF ? "<br><span style='color:#86efac'>On lower frontier</span>" : "");
      parts.push(`<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${onF?6:4.8}" fill="${col}" stroke="#fff" stroke-width="1.5" data-tip="${esc(tip)}" style="cursor:pointer"/>`);
      const shortLbl = p.sc.split("__")[0].slice(0,18);
      parts.push(`<text x="${(cx+7).toFixed(1)}" y="${(cy-4).toFixed(1)}" font-size="9.2" font-weight="${onF?'700':'500'}" fill="${onF?'#166534':'#334155'}">${esc(shortLbl)}</text>`);
    });
    parts.push(`<text x="${L+pw/2}" y="${H-6}" text-anchor="middle" font-size="10.5" fill="#334155">${esc(effKey.replace(/_/g," "))}</text>`);
    parts.push(`<text x="15" y="${T+ph/2}" transform="rotate(-90 15 ${T+ph/2})" text-anchor="middle" font-size="10.5" fill="#334155">${esc(costKey.replace(/_/g," "))}</text>`);
    parts.push(`<text x="${L+6}" y="${T-9}" font-size="10" fill="#475569">Green line = Efficiency Frontier · Faint bars = 95% UI · Perspective: ${esc(persp)}</text>`);
    parts.push("</svg>");
    return parts.join("");
  }

  // ---- Step Renderers ----
  function renderStep1(c) {
    const f = c.step1_framing;
    const ms = f.model_spec || {};
    const contras = f.data_contradictions || [];
    const compCount = Array.isArray(ms.comparators) ? ms.comparators.length : (ms.comparators && typeof ms.comparators === "object" ? Object.keys(ms.comparators).length : 0);
    return `
      <div class="card">
        <h2>1. Policy Question &amp; Model Scope</h2>
        <p class="lead">${esc(f.policy_brief)}</p>
        <div class="grid-2">
          <div>
            <h3>Submitted Model Framing (model_spec.yaml)</h3>
            <div class="table-wrap"><table><tbody>
              <tr><th>Geography</th><td>${esc(fmtAny(ms.geography))}</td></tr>
              <tr><th>Target Population</th><td>${esc(fmtAny(ms.target_population))}</td></tr>
              <tr><th>Time Horizon</th><td>${esc(fmtAny(ms.time_horizon))}</td></tr>
              <tr><th>Paradigm</th><td>${esc(fmtAny(ms.paradigm))}</td></tr>
            </tbody></table></div>
          </div>
          <div>
            <h3>Comparators (${compCount}) &amp; Primary Outcomes</h3>
            <div class="prose-box" style="max-height:240px">
              <h4>Comparators</h4>
              <ul>${renderListItems(ms.comparators)}</ul>
              <h4>Primary Outcomes</h4>
              <ul>${renderListItems(ms.primary_outcomes)}</ul>
            </div>
          </div>
        </div>
      </div>
      <div class="card">
        <h2>Known Empirical Data Contradictions &amp; Traps to Audit <span class="badge warn">${contras.length} expected checks</span></h2>
        <p class="lead">Keep these empirical traps in mind as you step through Data Forensics, Calibration, and Robustness.</p>
        ${contras.map(ct => `
          <div class="flag-item ${esc((ct.severity||'medium').toLowerCase())}">
            <div class="flag-head"><span class="badge ${ct.severity==='critical'?'bad':(ct.severity==='high'?'warn':'neutral')}">${esc(ct.severity||'high')}</span> ${esc(ct.id)}</div>
            <div style="font-size:12.5px">${esc(ct.description || ct.summary || "")}</div>
          </div>
        `).join("") || "<p style='color:var(--subtle)'>No task contradictions registered.</p>"}
      </div>`;
  }

  function openDataPreview(ds) {
    if (!ds) return;
    document.getElementById("dataPreviewTitle").textContent = `${ds.filename} (${ds.database} · ${ds.size_label})`;
    const actEl = document.getElementById("dataPreviewActions");
    actEl.innerHTML = [
      ds.source_url ? `<a class="link-pill" href="${esc(ds.source_url)}" target="_blank" rel="noopener noreferrer">Open Upstream Source ↗</a>` : "",
      ds.used_in_code ? `<button class="link-pill good" id="previewFindCodeBtn">Find in Code →</button>` : "",
    ].join("");
    const prev = ds.preview || { kind: "info", note: "No inline preview available." };
    let bodyHtml = `
      <div class="kpi-strip" style="margin-bottom:10px">
        <div class="kpi"><div class="k">Database</div><div class="v" style="font-size:13px">${esc(ds.database)}</div></div>
        <div class="kpi"><div class="k">Type / Size</div><div class="v" style="font-size:13px">${esc(ds.file_ext)} · ${esc(ds.size_label)}</div></div>
        <div class="kpi"><div class="k">Vintage</div><div class="v" style="font-size:13px">${esc(ds.vintage || "—")}</div></div>
        <div class="kpi ${ds.used_in_code?'good':'warn'}"><div class="k">Code Usage</div><div class="v" style="font-size:13px">${ds.used_in_code ? "Loaded in code" : "Not referenced"}</div></div>
      </div>
      ${ds.description ? `<p style="margin:0 0 10px;color:var(--muted)"><b>Description:</b> ${esc(ds.description)}</p>` : ""}
      ${ds.source_url ? `<p style="margin:0 0 10px;font-size:12px;word-break:break-all"><b>URL:</b> <a href="${esc(ds.source_url)}" target="_blank" rel="noopener noreferrer">${esc(ds.source_url)}</a></p>` : ""}
      ${ds.sha256 ? `<p style="margin:0 0 10px;font-size:11.5px;color:var(--subtle)">SHA-256 prefix: <code>${esc(ds.sha256)}</code>${ds.retrieved ? ` · Retrieved: ${esc(ds.retrieved)}` : ""}</p>` : ""}`;

    const renderTableBlock = tbl => {
      const cap = tbl.rows_capped ? "+" : "";
      const subHead = tbl.archive_member ? `Archive member <code>${esc(tbl.archive_member)}</code> · ` : "";
      return `
        <p style="font-size:12px;color:var(--subtle);margin:6px 0">${subHead}Showing first <b>${tbl.rows.length}</b> of <b>${(tbl.n_rows||0).toLocaleString()}${cap}</b> rows (${tbl.n_cols} columns total${tbl.n_cols > tbl.columns.length ? `, displaying first ${tbl.columns.length}` : ""}).</p>
        <div class="table-wrap" style="max-height:48vh"><table>
          <thead><tr>${tbl.columns.map(col => `<th>${esc(col)}</th>`).join("")}</tr></thead>
          <tbody>${tbl.rows.map(r => `<tr>${r.map(v => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody>
        </table></div>`;
    };

    if (prev.kind === "table") {
      bodyHtml += renderTableBlock(prev);
    } else if (prev.kind === "zip") {
      bodyHtml += `<p style="font-size:12.5px;margin:4px 0 8px"><b>ZIP Archive Contents (${prev.n_members} entries):</b></p>
        <div class="table-wrap" style="max-height:180px;margin-bottom:10px"><table>
          <thead><tr><th>Member File</th><th class="num">Uncompressed Size</th></tr></thead>
          <tbody>${(prev.members||[]).map(m => `<tr><td><code>${esc(m.name)}</code></td><td class="num">${esc(m.size)}</td></tr>`).join("")}</tbody>
        </table></div>`;
      if (prev.sample_table) bodyHtml += renderTableBlock(prev.sample_table);
    } else if (prev.kind === "text") {
      bodyHtml += `<pre class="preview-pre">${esc(prev.text || "")}</pre>`;
    } else {
      bodyHtml += `<div class="flag-item medium"><div class="flag-head">Document / Binary Metadata</div><div style="font-size:12.5px">${esc(prev.note || "")}</div></div>`;
      if (prev.meta) bodyHtml += `<pre class="preview-pre">${esc(JSON.stringify(prev.meta, null, 2))}</pre>`;
    }

    document.getElementById("dataPreviewBody").innerHTML = bodyHtml;
    const fcBtn = document.getElementById("previewFindCodeBtn");
    if (fcBtn) {
      fcBtn.addEventListener("click", () => {
        document.getElementById("dataPreviewModal").style.display = "none";
        jumpToCode(ds.filename.replace(/\.[^.]+$/, ""));
      });
    }
    document.getElementById("dataPreviewModal").style.display = "flex";
  }

  function jumpToCode(query) {
    state.codeQuery = query || "";
    state.stepIdx = 2;
    render();
    window.scrollTo({ top: 0, behavior: "smooth" });
    setTimeout(() => {
      const hit = document.querySelector("#codeBox .code-hl");
      if (hit) hit.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 60);
  }

  function renderStep2(c) {
    const d = c.step2_data;
    const datasets = d.datasets || d.manifest || [];
    const papers = d.bibliography_papers || [];
    const params = d.bibliography_params || [];
    const bibDatasets = d.bibliography_datasets || [];
    const bibExcluded = d.bibliography_excluded || [];
    const repSecs = findReportSections(c, ["data", "forensic", "surveillance", "primary"]);

    // Count databases for filter chips
    const dbCounts = {};
    datasets.forEach(x => {
      const db = x.database || "Other";
      dbCounts[db] = (dbCounts[db] || 0) + 1;
    });
    const dbList = Object.entries(dbCounts).sort((a, b) => b[1] - a[1]);
    if (state.dataDbFilter !== "__all__" && !dbCounts[state.dataDbFilter]) state.dataDbFilter = "__all__";
    const nUsed = datasets.filter(x => x.used_in_code).length;

    // Cross-link parameters to papers by normalized DOI or URL
    const normKey = s => String(s || "").trim().toLowerCase().replace(/^https?:\/\/(dx\.)?doi\.org\//, "").replace(/\/+$/, "");
    const paramsByPaperIdx = papers.map(p => {
      const keys = new Set([normKey(p.doi), normKey(p.doi_url), normKey(p.url), normKey(p.pmid_url)].filter(Boolean));
      if (!keys.size) return [];
      return params.filter(pr => {
        const pk1 = normKey(pr.source_doi), pk2 = normKey(pr.source_url);
        return (pk1 && keys.has(pk1)) || (pk2 && keys.has(pk2));
      });
    });
    const paperByKey = {};
    papers.forEach(p => {
      const lbl = [p.authors ? p.authors.split(",")[0].split(" ")[0] : "", p.year].filter(Boolean).join(" ") || p.title.slice(0, 32);
      [normKey(p.doi), normKey(p.doi_url), normKey(p.url)].filter(Boolean).forEach(k => { if (!paperByKey[k]) paperByKey[k] = lbl; });
    });

    // Build active tab panel
    let tabBody = "";
    if (state.dataTab === "datasets") {
      const dq = (state.dataQuery || "").trim().toLowerCase();
      const filteredDs = datasets.map((ds, idx) => ({ ds, idx })).filter(({ ds }) => {
        if (state.dataDbFilter !== "__all__" && (ds.database || "Other") !== state.dataDbFilter) return false;
        if (state.dataUsageFilter === "used" && !ds.used_in_code) return false;
        if (state.dataUsageFilter === "unused" && ds.used_in_code) return false;
        if (dq) {
          const hay = `${ds.filename} ${ds.database} ${ds.description} ${ds.source_url} ${ds.vintage} ${ds.file_ext}`.toLowerCase();
          if (!hay.includes(dq)) return false;
        }
        return true;
      });

      tabBody = `
        <div class="controls-bar">
          <label style="flex:1;min-width:210px">Search datasets:
            <input type="text" id="dataSearchInput" value="${esc(state.dataQuery)}" placeholder="filename, WHO, CDC, World Bank, DHS, indicator..." style="flex:1;min-width:160px"/>
          </label>
          <div class="seg" id="dataUsageSeg">
            <button data-usage="all" class="${state.dataUsageFilter==='all'?'active':''}">All (${datasets.length})</button>
            <button data-usage="used" class="${state.dataUsageFilter==='used'?'active':''}">Used in Code (${nUsed})</button>
            <button data-usage="unused" class="${state.dataUsageFilter==='unused'?'active':''}">Collected Only (${datasets.length - nUsed})</button>
          </div>
        </div>
        <div class="chip-bar" id="dataDbChips">
          <button class="chip ${state.dataDbFilter==='__all__'?'active':''}" data-db="__all__">All Databases (${datasets.length})</button>
          ${dbList.map(([db, cnt]) => `<button class="chip ${state.dataDbFilter===db?'active':''}" data-db="${esc(db)}">${esc(db)} (${cnt})</button>`).join("")}
        </div>
        <div class="table-wrap" style="max-height:470px"><table>
          <thead><tr><th>Dataset File</th><th>Database &amp; Vintage</th><th>Description</th><th>Inspect / Links</th></tr></thead>
          <tbody>
            ${filteredDs.map(({ ds, idx }) => `
              <tr>
                <td style="min-width:190px">
                  <div><code style="font-weight:700;font-size:12px">${esc(ds.filename)}</code></div>
                  <div style="display:flex;flex-wrap:wrap;gap:4px;margin-top:4px">
                    <span class="badge neutral">${esc(ds.file_ext)} · ${esc(ds.size_label)}</span>
                    ${ds.used_in_code ? `<span class="badge good">✓ Used in code</span>` : `<span class="badge neutral">Not in code</span>`}
                    ${ds.truncated_over_10mb ? `<span class="badge warn">&gt;10MB meta only</span>` : ""}
                    ${!ds.in_manifest ? `<span class="badge warn">Unmanifested</span>` : ""}
                  </div>
                </td>
                <td style="min-width:130px">
                  <div style="font-weight:700;font-size:12px">${esc(ds.database)}</div>
                  <div style="font-size:11px;color:var(--subtle)">${ds.vintage ? `Vintage: ${esc(ds.vintage)}` : "Vintage: —"}${ds.sha256 ? `<br>SHA: <code>${esc(ds.sha256)}</code>` : ""}</div>
                </td>
                <td style="font-size:12.2px;color:#334155">${esc(ds.description || "—")}</td>
                <td style="white-space:nowrap">
                  <div style="display:flex;flex-direction:column;gap:5px;align-items:flex-start">
                    ${ds.preview ? `<button class="link-pill" data-preview-idx="${idx}">Preview Data</button>` : ""}
                    ${ds.source_url ? `<a class="link-pill neutral" href="${esc(ds.source_url)}" target="_blank" rel="noopener noreferrer">Source ↗</a>` : ""}
                    ${ds.used_in_code ? `<button class="link-pill good" data-find-code="${esc(ds.filename.replace(/\.[^.]+$/, ''))}">In Code →</button>` : ""}
                  </div>
                </td>
              </tr>
            `).join("") || "<tr><td colspan='4' style='color:var(--subtle)'>No datasets match your filter.</td></tr>"}
          </tbody>
        </table></div>`;
    } else if (state.dataTab === "papers") {
      const pq = (state.paperQuery || "").trim().toLowerCase();
      const filteredPapers = papers.map((p, idx) => ({ p, idx, linked: paramsByPaperIdx[idx] || [] })).filter(({ p }) => {
        if (!pq) return true;
        const hay = `${p.title} ${p.citation} ${p.authors} ${p.journal} ${p.year} ${p.doi} ${p.pmid} ${p.used_for}`.toLowerCase();
        return hay.includes(pq);
      });
      tabBody = `
        <div class="controls-bar">
          <label style="flex:1">Search papers:
            <input type="text" id="paperSearchInput" value="${esc(state.paperQuery)}" placeholder="author, trial name, NEJM, Lancet, DOI, PMID, efficacy..." style="flex:1;min-width:220px"/>
          </label>
          <span style="font-size:12px;color:var(--subtle)">Showing <b>${filteredPapers.length}</b> of ${papers.length} cited papers · All DOI/PubMed badges open in a new tab</span>
        </div>
        <div style="max-height:520px;overflow-y:auto;padding-right:4px">
          ${filteredPapers.map(({ p, linked }) => `
            <div class="paper-card">
              <div class="paper-title">${esc(p.title || p.citation || "Untitled reference")}</div>
              <div class="paper-meta">
                ${p.authors ? `<span><b>${esc(p.authors)}</b></span>` : ""}
                ${p.journal ? `<span><i>${esc(p.journal)}</i></span>` : ""}
                ${p.year ? `<span class="badge neutral">${esc(p.year)}</span>` : ""}
                ${p.verified_via ? `<span class="badge good">✓ ${esc(p.verified_via)}</span>` : ""}
              </div>
              ${p.used_for ? `<div class="paper-use"><b>Model use:</b> ${esc(p.used_for)}</div>` : ""}
              <div class="paper-links">
                ${p.doi_url ? `<a class="link-pill" href="${esc(p.doi_url)}" target="_blank" rel="noopener noreferrer">DOI: ${esc(p.doi)} ↗</a>` : ""}
                ${p.pmid_url ? `<a class="link-pill" href="${esc(p.pmid_url)}" target="_blank" rel="noopener noreferrer">PubMed ${esc(p.pmid)} ↗</a>` : ""}
                ${p.url ? `<a class="link-pill neutral" href="${esc(p.url)}" target="_blank" rel="noopener noreferrer">Source Link ↗</a>` : ""}
                ${linked.length ? `<span class="badge blue">${linked.length} linked parameter${linked.length>1?'s':''}</span>` : ""}
              </div>
              ${linked.length ? `
                <details style="margin-top:7px">
                  <summary style="cursor:pointer;font-size:11.8px;font-weight:700;color:var(--primary)">Inspect ${linked.length} parameter${linked.length>1?'s':''} extracted from this paper</summary>
                  <div class="table-wrap" style="margin-top:5px;max-height:190px"><table>
                    <thead><tr><th>Parameter</th><th>Value</th><th>Range</th><th>Note</th></tr></thead>
                    <tbody>${linked.map(pr => `<tr><td><code>${esc(pr.name)}</code></td><td><b>${esc(pr.value)}</b> ${esc(pr.unit)}</td><td>${esc(pr.range||"—")}</td><td>${esc(pr.note||"—")}</td></tr>`).join("")}</tbody>
                  </table></div>
                </details>` : ""}
            </div>
          `).join("") || "<p style='color:var(--subtle)'>No cited papers match your search.</p>"}
        </div>
        ${bibDatasets.length ? `
          <h3>Databases Listed in bibliography.json (${bibDatasets.length})</h3>
          <div class="table-wrap" style="max-height:200px"><table>
            <thead><tr><th>Database</th><th>Description / Role</th><th>Link</th></tr></thead>
            <tbody>${bibDatasets.map(b => `<tr><td><b>${esc(b.name)}</b></td><td>${esc(b.note||"—")}</td><td>${b.url ? `<a class="link-pill" href="${esc(b.url)}" target="_blank" rel="noopener noreferrer">Open ↗</a>` : "—"}</td></tr>`).join("")}</tbody>
          </table></div>` : ""}
        ${bibExcluded.length ? `
          <h3>Explicitly Excluded Studies / Sources (${bibExcluded.length})</h3>
          <div class="table-wrap" style="max-height:200px"><table>
            <thead><tr><th>Excluded Study / Source</th><th>Reason</th></tr></thead>
            <tbody>${bibExcluded.map(ex => `<tr><td><b>${esc(ex.title)}</b></td><td>${esc(ex.reason||"—")}</td></tr>`).join("")}</tbody>
          </table></div>` : ""}`;
    } else {
      const rq = (state.paramQuery || "").trim().toLowerCase();
      const filteredParams = params.filter(pr => {
        if (!rq) return true;
        const hay = `${pr.name} ${pr.value} ${pr.unit} ${pr.range} ${pr.note} ${pr.source_label} ${pr.source_doi}`.toLowerCase();
        return hay.includes(rq);
      });
      tabBody = `
        <div class="controls-bar">
          <label style="flex:1">Search parameters:
            <input type="text" id="paramSearchInput" value="${esc(state.paramQuery)}" placeholder="parameter name, efficacy, cost, waning, DOI..." style="flex:1;min-width:220px"/>
          </label>
          <span style="font-size:12px;color:var(--subtle)">Showing <b>${filteredParams.length}</b> of ${params.length} documented parameters</span>
        </div>
        <div class="table-wrap" style="max-height:500px"><table>
          <thead><tr><th>Parameter</th><th>Value &amp; Unit</th><th>Range / Dist</th><th>Provenance &amp; Notes</th><th>Code</th></tr></thead>
          <tbody>
            ${filteredParams.map(pr => {
              const matchedPaper = paperByKey[normKey(pr.source_doi)] || paperByKey[normKey(pr.source_url)] || "";
              return `
                <tr>
                  <td>
                    <code><b>${esc(pr.name)}</b></code>
                    ${pr.category && pr.category !== "primary" ? `<div><span class="badge neutral">${esc(pr.category)}</span></div>` : ""}
                  </td>
                  <td style="white-space:nowrap"><b>${esc(pr.value)}</b>${pr.unit ? `<br><span style="font-size:11px;color:var(--subtle)">${esc(pr.unit)}</span>` : ""}</td>
                  <td style="font-size:12px">${esc(pr.range || "—")}${pr.distribution ? `<br><span style="font-size:11px;color:var(--subtle)">${esc(pr.distribution)}</span>` : ""}</td>
                  <td style="font-size:12px">
                    ${pr.source_url
                      ? `<a class="link-pill" href="${esc(pr.source_url)}" target="_blank" rel="noopener noreferrer">${esc(matchedPaper ? matchedPaper + " · " : "")}${esc(pr.source_label.slice(0,42))} ↗</a>`
                      : (pr.source_label ? `<span style="color:var(--muted)">${esc(pr.source_label)}</span>` : "—")}
                    ${pr.note ? `<div style="margin-top:4px;color:#334155">${esc(pr.note)}</div>` : ""}
                  </td>
                  <td>
                    <button class="link-pill ${pr.in_code?'good':'neutral'}" data-find-code="${esc(pr.name)}">${pr.in_code ? "Found →" : "Search →"}</button>
                  </td>
                </tr>`;
            }).join("") || "<tr><td colspan='5' style='color:var(--subtle)'>No parameters match your search.</td></tr>"}
          </tbody>
        </table></div>`;
    }

    return `
      <div class="card">
        <h2>2. Data Forensics, Collected Databases &amp; Literature Navigator</h2>
        <div class="kpi-strip">
          <div class="kpi"><div class="k">Datasets Collected</div><div class="v">${datasets.length} <span style="font-size:11.5px;font-weight:600;color:var(--good)">(${nUsed} in code)</span></div></div>
          <div class="kpi"><div class="k">Databases / Hosts</div><div class="v">${dbList.length}</div></div>
          <div class="kpi"><div class="k">Cited Papers</div><div class="v">${papers.length}</div></div>
          <div class="kpi"><div class="k">Documented Params</div><div class="v">${params.length}</div></div>
          <div class="kpi ${d.forensic_flags.length ? 'warn' : 'good'}"><div class="k">Text Forensic Flags</div><div class="v">${d.forensic_flags.length}</div></div>
        </div>
        ${d.forensic_flags.map(fl => `<div class="flag-item ${esc(fl.severity||'high')}"><div class="flag-head">[${esc((fl.severity||'high').toUpperCase())}] ${esc(fl.id)}</div><div style="font-size:12.5px">${esc(fl.detail)}</div></div>`).join("")}
        ${d.forensic_strengths.length ? `
          <details class="acc" ${d.forensic_flags.length ? "" : "open"}>
            <summary>✓ ${d.forensic_strengths.length} Automated Data-Forensic Checks Verified</summary>
            <div style="margin-top:8px">
              ${d.forensic_strengths.map(s => `<div class="flag-item good" style="margin-bottom:6px"><div style="font-size:12.3px">${esc(s)}</div></div>`).join("")}
            </div>
          </details>` : ""}
      </div>
      <div class="card">
        <div class="tabs" id="dataNavTabs">
          <button class="tab-btn ${state.dataTab==='datasets'?'active':''}" data-dtab="datasets">Datasets &amp; Databases (${datasets.length})</button>
          <button class="tab-btn ${state.dataTab==='papers'?'active':''}" data-dtab="papers">Papers &amp; Literature (${papers.length})</button>
          <button class="tab-btn ${state.dataTab==='params'?'active':''}" data-dtab="params">Parameters &amp; Provenance (${params.length})</button>
        </div>
        ${tabBody}
      </div>
      ${repSecs.length ? `
        <details class="acc">
          <summary>Report Narrative Excerpt: Data &amp; Forensics (${repSecs.length} section${repSecs.length>1?'s':''})</summary>
          <div class="prose-box" style="margin-top:8px">${repSecs.map(s => `<h4>${esc(s.title)}</h4>` + mdToHtml(s.body)).join("")}</div>
        </details>` : ""}`;
  }

  function renderStep3(c) {
    const m = c.step3_model;
    const ca = m.code_audit || {};
    const ms = c.step1_framing.model_spec || {};
    const assump = ms.assumptions;
    const assumpHtml = Array.isArray(assump)
      ? "<ul>" + renderListItems(assump) + "</ul>"
      : (assump && typeof assump === "object"
          ? "<div class='table-wrap'><table><tbody>" + Object.entries(assump).map(([k,v]) => `<tr><th>${esc(k)}</th><td>${esc(fmtAny(v))}</td></tr>`).join("") + "</tbody></table></div>"
          : "<p style='color:var(--subtle)'>No structured assumptions listed.</p>");

    const findings = ca.findings || [];
    const lines = (m.code_text || "").split("\n");
    const q = (state.codeQuery || "").trim().toLowerCase();
    const codeHtml = lines.map((ln, idx) => {
      const hit = q && ln.toLowerCase().includes(q);
      return `<div id="code-ln-${idx+1}" class="${hit?'code-hl':''}"><span class="code-ln">${idx+1}</span>${esc(ln)}</div>`;
    }).join("");

    return `
      <div class="card">
        <h2>3. Model Structure, Assumptions &amp; Code-Executed Equation Audit</h2>
        <div class="kpi-strip">
          <div class="kpi"><div class="k">Matched Archetype</div><div class="v" style="font-size:13px">${esc(m.matched_archetype)}</div></div>
          <div class="kpi ${ca.has_optimizer_call ? 'good' : 'warn'}"><div class="k">Optimizer in Code</div><div class="v">${ca.has_optimizer_call ? "Yes" : "None detected"}</div></div>
          <div class="kpi ${ca.calibration_written_before_sim_defined ? 'bad' : 'good'}"><div class="k">Sim-Coupled Calib</div><div class="v">${ca.calibration_written_before_sim_defined ? "DISCONNECTED!" : "Coupled / Check"}</div></div>
          <div class="kpi ${(ca.bound_hits||[]).length ? 'warn' : 'good'}"><div class="k">Bound Hits</div><div class="v">${(ca.bound_hits||[]).length}</div></div>
        </div>
        ${findings.map(fl => `<div class="flag-item ${esc(fl.severity||'high')}"><div class="flag-head">[${esc((fl.severity||'high').toUpperCase())}] ${esc(fl.id)}</div><div style="font-size:12.5px">${esc(fl.detail)}</div></div>`).join("")}
        ${(ca.ve_decay_checks||[]).map(vc => `
          <div class="flag-item medium"><div class="flag-head">Evaluated VE Decay Equation: <code>${esc(vc.formula)}</code></div>
          <div style="font-size:12.5px">Month 0: <b>${(vc.ve_month0*100).toFixed(1)}%</b> · Mean 0–12m: <b>${(vc.implied_mean_0_12m_ve*100).toFixed(1)}%</b> · Month 11: <b>${(vc.implied_ve_month11*100).toFixed(1)}%</b> · Mean 0–48m (4-dose): <b>${(vc.implied_mean_0_48m_4dose_ve*100).toFixed(1)}%</b></div></div>
        `).join("")}
        <h3>Core Modeling Assumptions (model_spec.yaml)</h3>
        <div class="prose-box" style="max-height:220px">${assumpHtml}</div>
      </div>
      <div class="card">
        <h2>Interactive Code Explorer (model/reproduce.py)</h2>
        <div class="controls-bar">
          <label>Search code: <input type="text" id="codeSearchInput" value="${esc(state.codeQuery)}" placeholder="e.g. minimize, decay, rebound, cfr"/></label>
          <span style="font-size:12px;color:var(--subtle)">Click any function chip to jump directly to its equation block:</span>
        </div>
        <div class="fn-chips">
          ${(m.code_outline||[]).map(fn => `<button class="fn-chip" data-line="${fn.start_line}" title="${esc(fn.doc)}">${esc(fn.name)}() :L${fn.start_line}</button>`).join("")}
        </div>
        <div class="code-box" id="codeBox">${codeHtml || "Code unavailable."}</div>
      </div>`;
  }

  function renderStep4(c) {
    const cal = c.step4_calibration;
    const rows = cal.rows || [];
    const metrics = [...new Set(rows.map(r => r.metric))];
    if (!state.calMetric || !metrics.includes(state.calMetric)) state.calMetric = metrics[0] || "";
    const mRows = rows.filter(r => r.metric === state.calMetric);
    const strata = [...new Set(mRows.map(r => r.stratum))];
    if (state.calStratum !== "__all__" && !strata.includes(state.calStratum)) state.calStratum = "__all__";

    const filtered = mRows.filter(r =>
      (state.calSplit === "all" || r.split === state.calSplit) &&
      (state.calStratum === "__all__" || r.stratum === state.calStratum)
    );
    const st = computeStats(filtered);
    const r2cls = st && st.r2ev != null ? (st.r2ev < 0 ? "bad" : (st.r2ev < 0.5 ? "warn" : "good")) : "";
    const rcls = st && st.r != null ? (st.r < 0 ? "bad" : (st.r < 0.6 ? "warn" : "good")) : "";
    const bcls = st && st.bias != null ? (Math.abs(st.bias) >= 35 ? "bad" : (Math.abs(st.bias) >= 15 ? "warn" : "good")) : "";

    return `
      <div class="card">
        <h2>4. Calibration Fit &amp; Out-of-Sample Validation Explorer</h2>
        <p class="lead">${esc(cal.calibration_method || "Inspect every fitted metric, slice by train/holdout and stratum, and verify active-peak R²_ev and residuals.")}</p>
        <div class="controls-bar">
          <label>Metric:
            <select id="calMetricSel">${metrics.map(m => `<option value="${esc(m)}" ${m===state.calMetric?'selected':''}>${esc(m)}</option>`).join("")}</select>
          </label>
          <div class="seg" id="calSplitSeg">
            ${[["all","All"],["train","Train"],["val","Holdout (Val)"]].map(([k,l]) => `<button data-split="${k}" class="${state.calSplit===k?'active':''}">${l}</button>`).join("")}
          </div>
          <label>Stratum:
            <select id="calStratSel">
              <option value="__all__">All strata (${strata.length})</option>
              ${strata.map(s => `<option value="${esc(s)}" ${s===state.calStratum?'selected':''}>${esc(s)}</option>`).join("")}
            </select>
          </label>
          <div class="seg" id="calRightSeg">
            <button data-mode="parity" class="${state.calRightMode==='parity'?'active':''}">Parity 1:1</button>
            <button data-mode="residual" class="${state.calRightMode==='residual'?'active':''}">% Residuals</button>
          </div>
        </div>
        ${st ? `
        <div class="kpi-strip">
          <div class="kpi"><div class="k">Points (n)</div><div class="v">${st.n}</div></div>
          <div class="kpi ${rcls}"><div class="k">Pearson r</div><div class="v">${st.r!=null?st.r.toFixed(3):"—"}</div></div>
          <div class="kpi ${r2cls}"><div class="k">Explained-Var R²</div><div class="v">${st.r2ev!=null?st.r2ev.toFixed(3):"—"}</div></div>
          ${st.actR2!=null ? `<div class="kpi ${st.actR2<0?'bad':(st.actR2<0.4?'warn':'good')}"><div class="k">Active-Peak R²_ev</div><div class="v">${st.actR2.toFixed(3)}</div></div>` : ""}
          <div class="kpi"><div class="k">RMSE / MAPE</div><div class="v" style="font-size:14px">${fmtNum(st.rmse)} / ${st.mape!=null?st.mape.toFixed(1)+"%":"—"}</div></div>
          <div class="kpi ${bcls}"><div class="k">Cumulative Bias</div><div class="v">${st.bias!=null?(st.bias>=0?"+":"")+st.bias.toFixed(1)+"%":"—"}</div></div>
        </div>` : ""}
        <div class="grid-2">
          <div class="chart-wrap">${svgCalibrationSeries(filtered)}</div>
          <div class="chart-wrap">${svgCalibrationParityOrResidual(filtered, state.calRightMode)}</div>
        </div>
      </div>
      <div class="card">
        <h2>Fitted Parameters &amp; Calibration Metadata (calibration.json)</h2>
        <div class="table-wrap" style="max-height:280px"><table>
          <thead><tr><th>Parameter / Field</th><th>Value</th></tr></thead>
          <tbody>${(cal.fitted_params||[]).map(p => `<tr><td><code>${esc(p.key)}</code></td><td class="num">${esc(p.value)}</td></tr>`).join("") || "<tr><td colspan='2'>No scalar entries in calibration.json</td></tr>"}</tbody>
        </table></div>
      </div>`;
  }

  function renderStep5(c) {
    const d = c.step5_diagnostics;
    const flags = d.quantitative_red_flags || [];
    const ratios = d.outcome_ratios || {};
    const profiles = d.unfitted_profiles || [];
    let ratioCharts = "";
    if (ratios.dalys_per_death_by_scenario) {
      const items = Object.entries(ratios.dalys_per_death_by_scenario).map(([k,v]) => ({
        label: k.split("__")[0], value: v, color: v > 55 ? "#dc2626" : "#2563eb"
      }));
      ratioCharts += `<div class="chart-wrap">${svgHBar(items, { title: "Implied Discounted DALYs per Death Averted (Watch for >55 inflation!)", valueFmt: v => v.toFixed(1), refLine: 55 })}</div>`;
    }
    if (ratios.qalys_per_hosp_by_scenario) {
      const items = Object.entries(ratios.qalys_per_hosp_by_scenario).map(([k,v]) => ({
        label: k.split("__")[0], value: v, color: "#0284c7"
      }));
      ratioCharts += `<div class="chart-wrap">${svgHBar(items, { title: "Implied QALYs Gained per Hospitalization Averted (Check age/outpatient skew)", valueFmt: v => v.toFixed(4) })}</div>`;
    }
    return `
      <div class="card">
        <h2>5. Automated Quantitative Diagnostics &amp; Red Flags</h2>
        <p class="lead">Code-executed structural checks across calibration_fit.csv, model/reproduce.py, strata.csv, and scenarios.csv.</p>
        <div class="kpi-strip">
          <div class="kpi ${d.n_critical?'bad':'good'}"><div class="k">Critical Flags</div><div class="v">${d.n_critical}</div></div>
          <div class="kpi ${d.n_high>2?'bad':(d.n_high?'warn':'good')}"><div class="k">High Flags</div><div class="v">${d.n_high}</div></div>
          <div class="kpi"><div class="k">Total Quant Checks</div><div class="v">${flags.length}</div></div>
          <div class="kpi"><div class="k">Emergent Profiles</div><div class="v">${profiles.length}</div></div>
        </div>
        ${flags.length ? flags.map(fl => `
          <div class="flag-item ${esc((fl.severity||'medium').toLowerCase())}">
            <div class="flag-head"><span class="badge ${fl.severity==='critical'?'bad':(fl.severity==='high'?'warn':'neutral')}">${esc((fl.severity||'medium').toUpperCase())}</span> ${esc(fl.id)}</div>
            <div style="font-size:12.5px">${esc(fl.detail)}</div>
          </div>
        `).join("") : `<div class="flag-item good"><div class="flag-head">✓ Zero Automated Critical/High Calibration Flags Triggered</div><div style="font-size:12.5px">Verify unfitted clinical/age expectations below and inspect code equations in Step 3.</div></div>`}
      </div>
      ${ratioCharts ? `<div class="card"><h2>Internal Outcome-Ratio Sanity Checks</h2><div class="grid-2">${ratioCharts}</div></div>` : ""}
      ${profiles.length ? `
      <div class="card">
        <h2>Unfitted / Emergent Subnational &amp; Age Distributions</h2>
        <div class="grid-2">
          ${profiles.slice(0,4).map(pr => `<div class="chart-wrap">${svgHBar(pr.items.slice(0,14), { title: pr.title, color: "#0d9488" })}</div>`).join("")}
        </div>
      </div>` : ""}`;
  }

  function renderStep6(c) {
    const a = c.step6_answer;
    const dec = a.decisions || {};
    const rows = a.scenarios || [];
    const persps = [...new Set(rows.map(r => r.perspective))];
    const preferredPersps = ["health_system", "healthcare_payer", "payer", "SUS", "societal", "domestic", "domestic_government"];
    if (!state.scenPersp || !persps.includes(state.scenPersp)) {
      state.scenPersp = preferredPersps.find(p => persps.includes(p)) || persps[0] || "default";
    }
    const byS = mergePerspectiveScenarios(rows, state.scenPersp);
    const mergedMetrics = [...new Set(Object.values(byS).flatMap(m => Object.keys(m)))];
    const pRows = rows.filter(r => r.perspective === state.scenPersp);
    const metrics = mergedMetrics.length ? mergedMetrics : [...new Set(pRows.map(r => r.metric))];
    if (!state.scenMetric || !metrics.includes(state.scenMetric)) {
      state.scenMetric = metrics.find(m => m.includes("icer")) || metrics.find(m => m.includes("averted")) || metrics[0] || "";
    }
    const barRows = Object.entries(byS)
      .filter(([, m]) => m[state.scenMetric])
      .slice(0, 14)
      .map(([sc, m]) => {
        const r = m[state.scenMetric];
        return {
          label: sc.split("__")[0],
          value: r.point,
          lo: r.ci_low, hi: r.ci_high,
          ci: (r.ci_low!=null && r.ci_high!=null) ? `[${fmtNum(r.ci_low)}, ${fmtNum(r.ci_high)}]` : "",
        };
      });

    // Pivot table by scenario for selected perspective (with shared health outcomes merged)
    const topMetrics = metrics.filter(m => !m.startsWith("frontier_status:")).slice(0, 8);

    return `
      <div class="card">
        <h2>6. Final Policy Recommendation &amp; Key Baseline Scalars</h2>
        <div class="flag-item good" style="border-left-color:var(--primary);background:var(--primary-soft)">
          <div class="flag-head" style="color:var(--primary)">Primary Recommendation (answer.json)</div>
          <div style="font-size:13px">${esc(typeof dec.primary_recommendation === "string" ? dec.primary_recommendation : JSON.stringify(dec.primary_recommendation || "Not specified"))}</div>
        </div>
        ${dec.conditions_that_flip_decision ? `<div class="flag-item medium"><div class="flag-head">Declared Conditions That Flip Decision</div><div style="font-size:12.5px">${esc(typeof dec.conditions_that_flip_decision === "string" ? dec.conditions_that_flip_decision : JSON.stringify(dec.conditions_that_flip_decision))}</div></div>` : ""}
        <div class="kpi-strip">
          ${(a.scalars||[]).slice(0,8).map(s => `<div class="kpi"><div class="k">${esc(s.key.replace(/_/g," ").slice(0,26))}</div><div class="v" style="font-size:14.5px">${esc(s.value)}</div></div>`).join("")}
        </div>
      </div>
      <div class="card">
        <h2>Interactive Efficiency Frontier &amp; Scenario Comparison (95% UI)</h2>
        <div class="controls-bar">
          <div class="seg" id="scenPerspSeg">
            ${persps.map(p => `<button data-persp="${esc(p)}" class="${p===state.scenPersp?'active':''}">${esc(p)}</button>`).join("")}
          </div>
          <label>Bar Metric:
            <select id="scenMetricSel">${metrics.map(m => `<option value="${esc(m)}" ${m===state.scenMetric?'selected':''}>${esc(m)}</option>`).join("")}</select>
          </label>
        </div>
        <div class="grid-2">
          <div class="chart-wrap">${svgCEPlane(rows, state.scenPersp)}</div>
          <div class="chart-wrap">${svgHBar(barRows, { title: `${state.scenMetric} (${state.scenPersp}) with 95% UI`, color: "#2563eb" })}</div>
        </div>
        <h3>Full Scenario Table (${esc(state.scenPersp)})</h3>
        <div class="table-wrap"><table>
          <thead><tr><th>Scenario</th>${topMetrics.map(m => `<th class="num">${esc(m.replace(/_/g," "))}</th>`).join("")}</tr></thead>
          <tbody>
            ${Object.entries(byS).slice(0,24).map(([sc, md]) => `<tr><td><b>${esc(sc)}</b></td>${topMetrics.map(m => {
              const r = md[m];
              if (!r) return "<td class='num'>—</td>";
              const ci = (r.ci_low!=null && r.ci_high!=null) ? `<br><span style='font-size:10.5px;color:var(--subtle)'>[${fmtNum(r.ci_low)}, ${fmtNum(r.ci_high)}]</span>` : "";
              return `<td class="num"><b>${fmtNum(r.point)}</b>${ci}</td>`;
            }).join("")}</tr>`).join("")}
          </tbody>
        </table></div>
      </div>`;
  }

  function renderStep7(c) {
    const r = c.step7_robustness;
    const grids = r.bivariate_grids || [];
    const highlights = r.highlights || [];
    const secs = r.sections || [];
    if (state.sensTab >= secs.length) state.sensTab = 0;

    // Build tornado / comparison bar chart for the most populated metric group in highlights
    const byMetric = {};
    highlights.forEach(h => {
      if (!byMetric[h.metric]) byMetric[h.metric] = [];
      byMetric[h.metric].push(h);
    });
    const bestMetric = Object.entries(byMetric).sort((a,b) => b[1].length - a[1].length)[0];
    let tornadoHtml = "";
    if (bestMetric && bestMetric[1].length >= 2) {
      const items = bestMetric[1].slice(0, 16).map(x => ({
        label: `${x.group.slice(0,12)}: ${x.variant}`,
        value: x.value,
        color: "#7c3aed",
      }));
      tornadoHtml = `<div class="chart-wrap">${svgHBar(items, { title: `Sensitivity Sweep — ${bestMetric[0]}`, color: "#7c3aed" })}</div>`;
    }

    // Build 2D bivariate heatmap HTML if present
    const stratCols = ["#e2e8f0","#bfdbfe","#bbf7d0","#fde68a","#ddd6fe","#fecaca","#a5f3fc","#fbcfe8"];
    const heatmapHtml = grids.slice(0, 2).map(g => {
      const uniq = [...new Set(g.matrix.flat())];
      const colMap = Object.fromEntries(uniq.map((s,i) => [s, stratCols[i % stratCols.length]]));
      const shortS = s => String(s).split("_")[0].slice(0,8);
      return `
        <div style="margin-bottom:12px">
          <h3>${esc(g.title)}</h3>
          <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:6px">
            ${uniq.map(s => `<span class="badge neutral" style="background:${colMap[s]}">${esc(shortS(s))} = ${esc(s)}</span>`).join("")}
          </div>
          <div class="table-wrap"><table class="heatmap-table">
            <thead><tr><th>${esc(g.y_label)} \\ ${esc(g.x_label)}</th>${g.x_vals.filter((_,i)=>i%2===0||g.x_vals.length<=14).map(xv => `<th>$${esc(xv)}</th>`).join("")}</tr></thead>
            <tbody>
              ${g.y_vals.map((yv, yi) => `<tr><th>$${esc(yv)}</th>${g.x_vals.map((xv, xi) => {
                if (g.x_vals.length > 14 && xi % 2 !== 0) return "";
                const st = (g.matrix[yi] || [])[xi] || "";
                return `<td style="background:${colMap[st]||'#f8fafc'}" data-tip="${esc(g.y_label)}: $${esc(yv)} · ${esc(g.x_label)}: $${esc(xv)}<br>Optimal: <b>${esc(st)}</b>"><b>${esc(shortS(st))}</b></td>`;
              }).join("")}</tr>`).join("")}
            </tbody>
          </table></div>
        </div>`;
    }).join("");

    const activeSec = secs[state.sensTab];
    const secTableHtml = activeSec ? (
      activeSec.rows && activeSec.rows.length
        ? `<div class="table-wrap"><table><thead><tr>${Object.keys(activeSec.rows[0]).map(k => `<th>${esc(k)}</th>`).join("")}</tr></thead><tbody>${activeSec.rows.map(row => `<tr>${Object.values(row).map(v => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
        : `<p style="color:var(--muted)">${esc(activeSec.note || "No rows.")}</p>`
    ) : "<p style='color:var(--subtle)'>No sensitivity.json sections parsed.</p>";

    const lims = Array.isArray(r.limitations) ? r.limitations : (r.limitations ? [String(r.limitations)] : []);
    const repSens = findReportSections(c, ["sensit", "robust", "uncert", "limit", "evidence"]);

    return `
      <div class="card">
        <h2>7. Sensitivity Analysis, Structural Robustness &amp; Decision Flippers</h2>
        ${heatmapHtml}
        ${tornadoHtml}
        <h3>Explore Sensitivity Suite (${secs.length} sections from sensitivity.json)</h3>
        <div class="tabs" id="sensTabs">
          ${secs.map((s, i) => `<button class="tab-btn ${i===state.sensTab?'active':''}" data-tab="${i}">${esc(s.label)}</button>`).join("")}
        </div>
        ${secTableHtml}
      </div>
      <div class="grid-2">
        <div class="card">
          <h2>Declared Limitations &amp; Scope</h2>
          <div class="prose-box">
            <ul>${renderListItems(r.limitations)}</ul>
            ${Object.keys(r.scope_declarations||{}).length ? `<h4>Scope Declarations (answer.json)</h4><pre style="white-space:pre-wrap;font-size:11.5px;color:var(--muted)">${esc(JSON.stringify(r.scope_declarations, null, 2))}</pre>` : ""}
          </div>
        </div>
        <div class="card">
          <h2>Report Narrative: Robustness &amp; Caveats</h2>
          <div class="prose-box">${repSens.length ? repSens.map(s => `<h4>${esc(s.title)}</h4>` + mdToHtml(s.body)).join("") : "<p style='color:var(--subtle)'>Click 'Full Report' in the top bar to inspect all sections.</p>"}</div>
        </div>
      </div>`;
  }

  // ---- Main Render ----
  function render() {
    const cases = visibleCases();
    if (!cases.some(c => c.case_id === state.caseId)) state.caseId = cases[0].case_id;
    const c = currentCase();
    const rev = getReview(c.case_id);

    // Top pills & select
    document.querySelectorAll("#groupPills .pill").forEach(b => {
      const grp = b.getAttribute("data-group");
      const cnt = grp === "all" ? DECK.cases.length : DECK.cases.filter(x => x.group === grp).length;
      const base = grp === "needs_review" ? "Needs Review" : (grp === "reviewed" ? "Reviewed Anchors" : "All");
      b.textContent = `${base} (${cnt})`;
      b.classList.toggle("active", grp === state.group);
    });
    const sel = document.getElementById("caseSelect");
    sel.innerHTML = cases.map(x => {
      const r = getReview(x.case_id);
      const mark = r.assigned_tier ? `✓ [${r.assigned_tier}]` : "○ [unrated]";
      return `<option value="${esc(x.case_id)}" ${x.case_id===c.case_id?'selected':''}>${esc(x.case_id)} · ${esc(x.task_id.replace('tier3-',''))} ${mark}</option>`;
    }).join("");

    // Stepper bar
    document.getElementById("stepperBar").innerHTML = STEPS.map((st, idx) => {
      const hasNote = !!(rev.step_notes && rev.step_notes[st.id] && rev.step_notes[st.id].trim());
      return `<button class="step-btn ${idx===state.stepIdx?'active':''}" data-step="${idx}"><span class="step-num">${idx+1}</span>${esc(st.short)}${hasNote?'<span class="step-dot" title="Has reviewer note"></span>':''}</button>`;
    }).join("");
    document.querySelectorAll("#stepperBar .step-btn").forEach(b => {
      b.addEventListener("click", () => { state.stepIdx = Number(b.dataset.step); render(); window.scrollTo({top:0,behavior:"smooth"}); });
    });

    // Case Banner
    const crit = c.step5_diagnostics.n_critical || 0;
    const high = c.step5_diagnostics.n_high || 0;
    document.getElementById("caseBanner").innerHTML = `
      <div>
        <div class="case-title">${esc(c.case_id)} — ${esc(c.task_title)}</div>
        <div class="case-sub">Author: <b>${esc(c.display_author)}</b> · Task: <code>${esc(c.task_id)}</code> · Archetype: <code>${esc(c.step3_model.matched_archetype)}</code></div>
      </div>
      <div class="badges">
        <span class="badge ${c.blinded?'purple':'neutral'}">${c.blinded?'Strictly Blinded':'Unblinded'}</span>
        ${crit ? `<span class="badge bad">${crit} Critical Flag${crit>1?'s':''}</span>` : ""}
        ${high ? `<span class="badge warn">${high} High Flag${high>1?'s':''}</span>` : ""}
        ${(!crit && !high) ? `<span class="badge good">0 Auto Red Flags</span>` : ""}
        <span class="badge ${rev.assigned_tier==='unacceptable'?'bad':(rev.assigned_tier==='acceptable'?'warn':(rev.assigned_tier?'good':'neutral'))}">${rev.assigned_tier ? 'Your Rating: ' + rev.assigned_tier : 'Not Yet Rated'}</span>
      </div>`;

    // Render active step
    const stepRenderers = [renderStep1, renderStep2, renderStep3, renderStep4, renderStep5, renderStep6, renderStep7];
    const contentEl = document.getElementById("stepContent");
    contentEl.innerHTML = stepRenderers[state.stepIdx](c);
    bindTooltips(contentEl);

    // Wire step-specific interactive controls
    if (state.stepIdx === 1) {
      contentEl.querySelectorAll("#dataNavTabs button").forEach(b => b.addEventListener("click", () => { state.dataTab = b.dataset.dtab; render(); }));
      contentEl.querySelectorAll("#dataDbChips button").forEach(b => b.addEventListener("click", () => { state.dataDbFilter = b.dataset.db; render(); }));
      contentEl.querySelectorAll("#dataUsageSeg button").forEach(b => b.addEventListener("click", () => { state.dataUsageFilter = b.dataset.usage; render(); }));
      const bindSearch = (id, key) => {
        const el = document.getElementById(id);
        if (!el) return;
        el.addEventListener("input", e => {
          const pos = e.target.selectionStart;
          state[key] = e.target.value;
          render();
          const fresh = document.getElementById(id);
          if (fresh) { fresh.focus(); try { fresh.setSelectionRange(pos, pos); } catch(_) {} }
        });
      };
      bindSearch("dataSearchInput", "dataQuery");
      bindSearch("paperSearchInput", "paperQuery");
      bindSearch("paramSearchInput", "paramQuery");
      contentEl.querySelectorAll("[data-preview-idx]").forEach(b => {
        b.addEventListener("click", () => {
          const dsList = c.step2_data.datasets || c.step2_data.manifest || [];
          openDataPreview(dsList[Number(b.dataset.previewIdx)]);
        });
      });
      contentEl.querySelectorAll("[data-find-code]").forEach(b => {
        b.addEventListener("click", () => jumpToCode(b.dataset.findCode));
      });
    }
    if (state.stepIdx === 2) {
      const inp = document.getElementById("codeSearchInput");
      if (inp) inp.addEventListener("input", e => {
        const pos = e.target.selectionStart;
        state.codeQuery = e.target.value;
        render();
        const fresh = document.getElementById("codeSearchInput");
        if (fresh) { fresh.focus(); try { fresh.setSelectionRange(pos, pos); } catch(_) {} }
      });
      contentEl.querySelectorAll(".fn-chip").forEach(ch => {
        ch.addEventListener("click", () => {
          const target = document.getElementById("code-ln-" + ch.dataset.line);
          if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
        });
      });
    }
    if (state.stepIdx === 3) {
      const ms = document.getElementById("calMetricSel");
      if (ms) ms.addEventListener("change", e => { state.calMetric = e.target.value; state.calStratum = "__all__"; render(); });
      const ss = document.getElementById("calStratSel");
      if (ss) ss.addEventListener("change", e => { state.calStratum = e.target.value; render(); });
      contentEl.querySelectorAll("#calSplitSeg button").forEach(b => b.addEventListener("click", () => { state.calSplit = b.dataset.split; render(); }));
      contentEl.querySelectorAll("#calRightSeg button").forEach(b => b.addEventListener("click", () => { state.calRightMode = b.dataset.mode; render(); }));
    }
    if (state.stepIdx === 5) {
      contentEl.querySelectorAll("#scenPerspSeg button").forEach(b => b.addEventListener("click", () => { state.scenPersp = b.dataset.persp; state.scenMetric = null; render(); }));
      const sm = document.getElementById("scenMetricSel");
      if (sm) sm.addEventListener("change", e => { state.scenMetric = e.target.value; render(); });
    }
    if (state.stepIdx === 6) {
      contentEl.querySelectorAll("#sensTabs button").forEach(b => b.addEventListener("click", () => { state.sensTab = Number(b.dataset.tab); render(); }));
    }

    // Footer buttons
    document.getElementById("prevStepBtn").disabled = state.stepIdx === 0;
    document.getElementById("nextStepBtn").textContent = state.stepIdx === STEPS.length - 1 ? "Next Case →" : "Next Step →";

    // Sync Feedback Dock
    renderDock(c, rev);
  }

  function renderDock(c, rev) {
    const st = STEPS[state.stepIdx];
    document.getElementById("stepNoteLabel").textContent = `Step ${state.stepIdx+1} Note — ${st.short}`;
    const sn = document.getElementById("stepNoteInput");
    sn.placeholder = st.prompt;
    sn.value = (rev.step_notes && rev.step_notes[st.id]) || "";

    const badge = document.getElementById("dockStatusBadge");
    badge.textContent = rev.assigned_tier ? rev.assigned_tier : "Unrated";
    badge.className = "badge " + (rev.assigned_tier==="unacceptable"?"bad":(rev.assigned_tier==="acceptable"?"warn":(rev.assigned_tier?"good":"neutral")));

    document.querySelectorAll("#tierButtons .tier-btn").forEach(b => {
      const t = b.dataset.tier;
      b.className = "tier-btn" + (rev.assigned_tier === t ? ` sel-${t}` : "");
    });

    const axBox = document.getElementById("axisSelects");
    axBox.innerHTML = AXES.map(([id, lbl]) => `
      <div class="axis-row">
        <span>${esc(lbl)}</span>
        <select data-axis="${id}">
          <option value="">—</option>
          ${["unacceptable","acceptable","good","excellent"].map(t => `<option value="${t}" ${(rev.axis_tiers[id]||"")===t?'selected':''}>${t}</option>`).join("")}
        </select>
      </div>`).join("");
    axBox.querySelectorAll("select").forEach(s => {
      s.addEventListener("change", () => { rev.axis_tiers[s.dataset.axis] = s.value; saveReviews(); });
    });

    document.getElementById("strengthsInput").value = (rev.key_strengths || []).join("\n");
    document.getElementById("flawsInput").value = (rev.key_flaws || []).join("\n");
    document.getElementById("rationaleInput").value = rev.rationale || "";
  }

  // Export clean YAML compatible with `dmb import-human-calibration`
  function buildYaml() {
    const q = s => "'" + String(s == null ? "" : s).replace(/'/g, "''").replace(/\r?\n/g, " ") + "'";
    const lines = [
      "schema_version: 1",
      `packet_date: ${q(new Date().toISOString().slice(0,10))}`,
      `reviewer_name: ${q(DECK.reviewer_name || "")}`,
      `reviewer_affiliation: ${q(DECK.reviewer_affiliation || "")}`,
      "instructions: 'Fill assigned_tier and axis_tiers with: unacceptable | acceptable | good | excellent'",
      "anchors:",
    ];
    DECK.cases.forEach(c => {
      const r = getReview(c.case_id);
      lines.push(`- anchor_id: ${c.case_id}`);
      lines.push(`  task_id: ${c.task_id}`);
      lines.push(`  assigned_tier: ${q(r.assigned_tier || "")}`);
      lines.push("  axis_tiers:");
      AXES.forEach(([id]) => lines.push(`    ${id}: ${q((r.axis_tiers && r.axis_tiers[id]) || "")}`));
      const str = (r.key_strengths || []).filter(Boolean);
      if (str.length) { lines.push("  key_strengths:"); str.forEach(x => lines.push(`  - ${q(x)}`)); }
      else lines.push("  key_strengths: []");
      const flw = (r.key_flaws || []).filter(Boolean);
      if (flw.length) { lines.push("  key_flaws:"); flw.forEach(x => lines.push(`  - ${q(x)}`)); }
      else lines.push("  key_flaws: []");
      const stepNotes = Object.entries(r.step_notes || {}).filter(([,v]) => v && v.trim());
      if (stepNotes.length) {
        lines.push("  step_notes:");
        stepNotes.forEach(([k, v]) => lines.push(`    ${k}: ${q(v.trim())}`));
      }
      lines.push(`  rationale: ${q(r.rationale || "")}`);
    });
    return lines.join("\n") + "\n";
  }

  function downloadYaml() {
    const blob = new Blob([buildYaml()], { type: "text/yaml;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "dmb_human_review_scoresheet.yaml";
    a.click();
    showToast("Downloaded dmb_human_review_scoresheet.yaml");
  }

  // Global event listeners
  function resetCaseFilters() {
    state.calMetric = null; state.scenPersp = null; state.scenMetric = null; state.sensTab = 0;
    state.dataDbFilter = "__all__"; state.dataUsageFilter = "all";
    state.dataQuery = ""; state.paperQuery = ""; state.paramQuery = ""; state.codeQuery = "";
  }
  document.querySelectorAll("#groupPills .pill").forEach(b => {
    b.addEventListener("click", () => {
      state.group = b.dataset.group;
      resetCaseFilters();
      render();
    });
  });
  document.getElementById("caseSelect").addEventListener("change", e => {
    state.caseId = e.target.value; resetCaseFilters();
    render();
  });
  function stepCase(delta) {
    const list = visibleCases();
    const idx = list.findIndex(x => x.case_id === state.caseId);
    const next = list[(idx + delta + list.length) % list.length];
    state.caseId = next.case_id; state.stepIdx = 0; resetCaseFilters();
    render();
    window.scrollTo({top:0,behavior:"smooth"});
  }
  document.getElementById("prevCaseBtn").addEventListener("click", () => stepCase(-1));
  document.getElementById("nextCaseBtn").addEventListener("click", () => stepCase(1));
  document.getElementById("prevStepBtn").addEventListener("click", () => { if (state.stepIdx > 0) { state.stepIdx--; render(); window.scrollTo({top:0,behavior:"smooth"}); } });
  document.getElementById("nextStepBtn").addEventListener("click", () => {
    if (state.stepIdx < STEPS.length - 1) { state.stepIdx++; render(); window.scrollTo({top:0,behavior:"smooth"}); }
    else stepCase(1);
  });
  document.getElementById("toggleDockBtn").addEventListener("click", () => {
    document.getElementById("mainLayout").classList.toggle("dock-hidden");
  });
  document.getElementById("exportYamlBtn").addEventListener("click", downloadYaml);
  document.getElementById("exportYamlTopBtn").addEventListener("click", downloadYaml);
  document.getElementById("copyYamlBtn").addEventListener("click", () => {
    navigator.clipboard.writeText(buildYaml()).then(() => showToast("Copied feedback YAML to clipboard"));
  });

  // Dock inputs
  document.querySelectorAll("#tierButtons .tier-btn").forEach(b => {
    b.addEventListener("click", () => {
      const r = getReview(currentCase().case_id);
      r.assigned_tier = r.assigned_tier === b.dataset.tier ? "" : b.dataset.tier;
      saveReviews(); render();
    });
  });
  document.getElementById("stepNoteInput").addEventListener("input", e => {
    const r = getReview(currentCase().case_id);
    r.step_notes[STEPS[state.stepIdx].id] = e.target.value;
    saveReviews();
  });
  document.getElementById("strengthsInput").addEventListener("input", e => {
    const r = getReview(currentCase().case_id);
    r.key_strengths = e.target.value.split("\n").map(x => x.trim()).filter(Boolean);
    saveReviews();
  });
  document.getElementById("flawsInput").addEventListener("input", e => {
    const r = getReview(currentCase().case_id);
    r.key_flaws = e.target.value.split("\n").map(x => x.trim()).filter(Boolean);
    saveReviews();
  });
  document.getElementById("rationaleInput").addEventListener("input", e => {
    const r = getReview(currentCase().case_id);
    r.rationale = e.target.value;
    saveReviews();
  });

  // Full report modal
  document.getElementById("openReportBtn").addEventListener("click", () => {
    const c = currentCase();
    document.getElementById("reportModalTitle").textContent = `${c.case_id} — Complete report.md`;
    document.getElementById("reportModalBody").innerHTML = (c.report_sections || []).map(s => `<h3>${esc(s.title)}</h3>` + mdToHtml(s.body)).join("");
    document.getElementById("reportModal").style.display = "flex";
  });
  document.getElementById("closeReportBtn").addEventListener("click", () => { document.getElementById("reportModal").style.display = "none"; });
  document.getElementById("reportModal").addEventListener("click", e => { if (e.target.id === "reportModal") e.target.style.display = "none"; });
  document.getElementById("closeDataPreviewBtn").addEventListener("click", () => { document.getElementById("dataPreviewModal").style.display = "none"; });
  document.getElementById("dataPreviewModal").addEventListener("click", e => { if (e.target.id === "dataPreviewModal") e.target.style.display = "none"; });

  // Keyboard shortcuts (ignored while typing in inputs/textareas)
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") {
      document.getElementById("reportModal").style.display = "none";
      document.getElementById("dataPreviewModal").style.display = "none";
      return;
    }
    if (["INPUT","TEXTAREA","SELECT"].includes(document.activeElement.tagName)) return;
    if (e.key === "ArrowRight" && state.stepIdx < STEPS.length - 1) { state.stepIdx++; render(); window.scrollTo({top:0,behavior:"smooth"}); }
    else if (e.key === "ArrowLeft" && state.stepIdx > 0) { state.stepIdx--; render(); window.scrollTo({top:0,behavior:"smooth"}); }
    else if (e.key === "]") stepCase(1);
    else if (e.key === "[") stepCase(-1);
    else if (e.key === "f") document.getElementById("mainLayout").classList.toggle("dock-hidden");
  });

  render();
  } catch (err) {
    showFatalError(err);
  }
})();
</script>
</body>
</html>
"""
