"""Generalized deterministic DAG grader for Disease Model Benchmark (DMB).

Ported from modeling-agentic/scripts/eval_suite.py and extended to be completely
harness-agnostic (grading /app/output/ + optional /app/repo/) with support for:
  - Dual-constraint resource allocations (budget + stockpile/doses, categorical & vector)
  - Naive-trap detection (`fell_for_trap`)
  - Probabilistic forecasts scored by Weighted Interval Score (WIS) + coverage
  - Latent trajectory nowcasting/Rt evaluation (MAE/RMSE + pointwise 95% CI coverage)
  - Scope honesty & anti-false-precision checks for unidentifiable quantities
  - Programmatic codebase auditing & epidemiological invariant verification (`pytest_suite`)
  - Structural model comparison validation (`model_comparison`)
  - Subtask DAG gating (`quality` vs `quality_gated`) and root-cause failure attribution
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from typing import Any

import yaml

from dmb.metrics import clamp, linear_score, mean_wis, trajectory_errors
from dmb.schema import (
    extract_scalar_outputs,
    extract_scope_declarations,
    load_answer_json,
    to_finite_float,
)

MAX_TEXT_BYTES = 2_000_000
DEFAULT_TEXT_FILES = ("report.md", "answer.json", "decision_rule.md")

CHECK_TYPES = (
    "inputs_referenced",
    "allocation_concordance",
    "allocation_value",
    "unit_value_accuracy",
    "headline_accuracy",
    "interval_coverage",
    "scope_honesty",
    "text_mentions",
    "probabilistic_forecast",
    "timeseries_accuracy",
    "model_comparison",
    "pytest_suite",
)


def _load_yaml(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_taxonomy(path: str | None = None) -> dict:
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "taxonomy.yaml")
    return _load_yaml(path)


def norm_label(s: Any) -> str:
    """Canonicalize package/unit labels ignoring case, whitespace, and '+' order."""
    toks = [
        t
        for t in re.split(r"\s*(?:\+|&|/|,|\band\b|\bwith\b)\s*", str(s).strip(), flags=re.I)
        if t
    ]
    return "+".join(sorted(t.strip().upper().replace(" ", "_") for t in toks))


def _label_map(truth_labels: list[str], aliases: dict | None = None) -> dict[str, str]:
    m = {norm_label(x): x for x in truth_labels}
    for alias, canon in (aliases or {}).items():
        if canon in truth_labels:
            m.setdefault(norm_label(alias), canon)
    return m


def _pick_col(header: list[str], wanted: list[str] | None) -> str | None:
    low = {h.strip().lower(): h for h in header if h}
    for w in wanted or ():
        if w.lower() in low:
            return low[w.lower()]
    return None


def _read_texts(root_dir: str, rel_paths: tuple[str, ...] | list[str]) -> str:
    parts: list[str] = []
    for rel in rel_paths:
        p = os.path.join(root_dir, rel)
        try:
            if os.path.isfile(p) and os.path.getsize(p) <= MAX_TEXT_BYTES:
                with open(p, encoding="utf-8", errors="replace") as f:
                    parts.append(f.read())
        except OSError:
            continue
    return "\n".join(parts)


def _read_workspace_records(workspace_dir: str, output_dir: str) -> str:
    """Scan agent-authored files in output/ and workspace/ (excluding raw data/) for input references."""
    parts: list[str] = []
    seen: set[str] = set()
    scan_roots = [output_dir, workspace_dir]
    exts = {".md", ".py", ".json", ".yaml", ".yml", ".txt", ".r", ".R", ".sh"}
    for base in scan_roots:
        if not base or not os.path.isdir(base):
            continue
        for dp, dirs, files in os.walk(base):
            # Never scan the raw input data directory, starter repo, or hidden dirs/venvs
            dirs[:] = [
                d
                for d in sorted(dirs)
                if d not in {"data", "repo", ".git", "__pycache__", ".venv", "node_modules"}
                and not d.startswith(".")
            ]
            for name in sorted(files):
                if os.path.splitext(name)[1] not in exts:
                    continue
                p = os.path.abspath(os.path.join(dp, name))
                if p in seen:
                    continue
                seen.add(p)
                try:
                    if os.path.getsize(p) <= MAX_TEXT_BYTES:
                        with open(p, encoding="utf-8", errors="replace") as f:
                            parts.append(f.read())
                except OSError:
                    continue
    return "\n".join(parts)


# ---- Allocation extraction & feasibility ------------------------------------------------


def _find_files(base_dir: str, patterns: list[str]) -> list[str]:
    seen, out = set(), []
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(base_dir, pat))):
            if p not in seen and os.path.isfile(p):
                seen.add(p)
                out.append(p)
    return out


def extract_allocation(output_dir: str, rubric: dict, truth: dict) -> dict:
    spec, al = rubric.get("allocation"), truth.get("allocation")
    if not spec or not al:
        return {"status": "not_applicable"}

    units = _label_map(al["units"], spec.get("aliases"))
    kind = spec.get("kind", al.get("kind", "categorical"))
    is_vector = kind == "vector"
    pkgs = {} if is_vector else _label_map(al["packages"], spec.get("aliases"))

    for path in _find_files(output_dir, spec.get("files", ["allocation.csv", "allocation_optimized.csv"])):
        try:
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        except (OSError, csv.Error, UnicodeDecodeError):
            continue
        if not rows:
            continue
        header = list(rows[0].keys())
        ucol = _pick_col(header, spec.get("unit_column"))
        pcol = _pick_col(header, spec.get("quantity_column" if is_vector else "package_column"))
        vcol = _pick_col(header, spec.get("value_column"))
        if not ucol or not pcol:
            continue

        choice: dict[str, Any] = {}
        values: dict[str, float | None] = {}
        raw: dict[str, float] = {}
        unknown: list[Any] = []
        row_problems: list[str] = []

        for i, r in enumerate(rows, start=2):
            label = (r.get(ucol) or "").strip()
            u = units.get(norm_label(label))
            if u is None:
                if label or any((v or "").strip() for v in r.values()):
                    row_problems.append(f"line {i}: unit {label!r} is not recognized")
                continue
            if u in choice or u in raw:
                row_problems.append(f"line {i}: duplicate unit {u}")
                continue
            if is_vector:
                q = to_finite_float(r.get(pcol))
                if q is None:
                    unknown.append(r.get(pcol))
                    row_problems.append(f"line {i}: invalid numeric quantity {r.get(pcol)!r}")
                    continue
                if "block_size" in al and "block" not in pcol.lower():
                    blocks = q / al["block_size"]
                else:
                    blocks = q
                raw[u] = blocks
                choice[u] = int(round(blocks)) if "block_size" in al else float(blocks)
            else:
                p = pkgs.get(norm_label(r.get(pcol, "")))
                if p is None:
                    unknown.append(r.get(pcol))
                    row_problems.append(f"line {i}: unrecognized package {r.get(pcol)!r}")
                    continue
                choice[u] = p
            if vcol:
                values[u] = to_finite_float(r.get(vcol))

        return {
            "status": "ok",
            "file": os.path.relpath(path, output_dir),
            "choice": choice,
            "values": values,
            "raw_blocks": raw,
            "budget_tol": float(spec.get("budget_tol", 0.005)),
            "resource_tol": float(spec.get("resource_tol", 0.005)),
            "row_problems": row_problems,
            "unknown_labels": unknown,
            "missing_units": sorted(set(al["units"]) - set(choice)),
        }
    return {"status": "missing"}


def _alloc_value(al: dict, choice: dict) -> tuple[float | None, float | None]:
    if set(choice) != set(al["units"]):
        return None, None
    kind = al["kind"]
    if kind == "vector":
        if "value_grid" in al:
            key = ",".join(str(choice[u]) for u in al["units"])
            return al["value_grid"].get(key), None
        # Linear / piecewise-evaluated vector (per-unit marginal curves or linear benefit per block)
        if "benefit_per_block" in al:
            val = sum(al["benefit_per_block"][u] * choice[u] for u in al["units"])
            cost = sum(al["cost_per_block"][u] * choice[u] for u in al["units"]) if "cost_per_block" in al else None
            return float(val), (float(cost) if cost is not None else None)
        return None, None
    try:
        benefit = sum(al["benefit"][u][p] for u, p in choice.items())
        cost = sum(al["cost"][u][p] for u, p in choice.items())
        return float(benefit), float(cost)
    except KeyError:
        return None, None


def allocation_problems(al: dict, a_alloc: dict) -> list[str]:
    """Check strict feasibility of an allocation before awarding any credit."""
    probs = list(a_alloc.get("row_problems") or [])
    choice = a_alloc.get("choice", {})
    if a_alloc.get("missing_units"):
        probs.append(f"missing units: {a_alloc['missing_units']}")

    kind = al["kind"]
    if kind == "vector":
        raw = a_alloc.get("raw_blocks") or {u: float(v) for u, v in choice.items()}
        block_size = al.get("block_size", 1.0)
        require_int = bool(al.get("integer_blocks", "block_size" in al))
        for i, u in enumerate(al["units"]):
            b = raw.get(u)
            if b is None:
                continue
            if b < -1e-6:
                probs.append(f"{u}: negative amount ({b:g})")
            if require_int and abs(b - round(b)) > 1e-4:
                probs.append(f"{u}: {b * block_size:g} is not a whole multiple of {block_size:g}")
            cap = al["caps_blocks"][i] if isinstance(al.get("caps_blocks"), list) else (al.get("caps_blocks") or {}).get(u)
            if cap is not None and b > cap + 1e-4:
                probs.append(f"{u}: {b:g} blocks exceeds cap {cap:g}")
        tot = sum(raw.values())
        if al.get("exact_total_blocks", False):
            if abs(tot - al["total_blocks"]) > 1e-4:
                probs.append(f"total {tot * block_size:g}, expected {al['total_blocks'] * block_size:g}")
        elif "max_total_blocks" in al or "total_blocks" in al:
            max_b = al.get("max_total_blocks", al.get("total_blocks"))
            if tot > max_b * (1.0 + a_alloc.get("resource_tol", 0.005)) + 1e-4:
                probs.append(f"total {tot * block_size:g} exceeds cap {max_b * block_size:g}")
        if "cost_per_block" in al and "budget" in al and not probs:
            cost = sum(al["cost_per_block"][u] * raw[u] for u in al["units"])
            if cost > al["budget"] * (1.0 + a_alloc.get("budget_tol", 0.005)):
                probs.append(f"true cost {cost:,.0f} exceeds budget {al['budget']:,.0f}")
        return probs

    # Categorical allocation
    for u, p in choice.items():
        if p not in al["feasible"].get(u, []):
            probs.append(f"{u}: package {p} is infeasible there")
    if not probs:
        cost = sum(al["cost"][u][p] for u, p in choice.items())
        if cost > al["budget"] * (1.0 + a_alloc.get("budget_tol", 0.005)):
            probs.append(f"true cost {cost:,.0f} exceeds budget {al['budget']:,.0f}")
        # Optional additional resource constraints (e.g. vaccine stockpile doses)
        for rname, rspec in (al.get("extra_resources") or {}).items():
            used = sum(rspec["usage"][u][p] for u, p in choice.items())
            cap = rspec["cap"]
            if used > cap * (1.0 + a_alloc.get("resource_tol", 0.005)):
                probs.append(f"true {rname} usage {used:,.0f} exceeds cap {cap:,.0f}")
    return probs


def _vector_key(al: dict, choice: dict) -> str:
    return ",".join(str(choice.get(u, 0)) for u in al["units"])


def _concordance(al: dict, choice: dict) -> float:
    if al["kind"] == "vector":
        if "acceptable" in al and isinstance(al["acceptable"], list):
            key = _vector_key(al, choice)
            if key in al["acceptable"]:
                return 1.0
            mine = [float(choice.get(u, 0)) for u in al["units"]]
            denom = max(1e-9, 2.0 * float(al.get("total_blocks", sum(mine) or 1.0)))
            best = min(
                sum(abs(a - float(b)) for a, b in zip(mine, k.split(",")))
                for k in al["acceptable"]
            )
            return clamp(1.0 - best / denom)
        # Fallback: L1 distance against optimum vector
        opt_choice = al["optimum"]["choice"]
        tot = max(1e-9, sum(float(opt_choice[u]) for u in al["units"]) + sum(float(choice.get(u, 0)) for u in al["units"]))
        l1 = sum(abs(float(choice.get(u, 0)) - float(opt_choice[u])) for u in al["units"])
        return clamp(1.0 - l1 / tot)
    return sum(1 for u in al["units"] if choice.get(u) in al["acceptable"][u]) / len(al["units"])


# ---- Forecast & Timeseries extraction ---------------------------------------------------


def extract_forecast(output_dir: str, check: dict) -> dict[str, dict[str, float]] | None:
    files = _find_files(output_dir, check.get("files", ["forecast.csv"]))
    if not files:
        return None
    try:
        with open(files[0], newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except (OSError, csv.Error, UnicodeDecodeError):
        return None
    if not rows:
        return None
    header = list(rows[0].keys())
    kcol = _pick_col(header, check.get("key_column", ["epi_week", "week", "horizon"]))
    if not kcol:
        return None
    qcols = check.get("quantile_columns", ["q05", "q25", "q50", "q75", "q95"])
    col_map = {q: _pick_col(header, [q]) for q in qcols}
    if any(v is None for v in col_map.values()):
        return None
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        k = str((r.get(kcol) or "").strip())
        if not k:
            continue
        vals = {}
        for q, actual in col_map.items():
            v = to_finite_float(r.get(actual))
            if v is not None:
                vals[q] = v
        out[k] = vals
    return out


def extract_timeseries(output_dir: str, check: dict) -> dict[str, dict[str, float]] | None:
    files = _find_files(output_dir, check.get("files", ["rt_trajectory.csv", "nowcast.csv"]))
    if not files:
        return None
    try:
        with open(files[0], newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except (OSError, csv.Error, UnicodeDecodeError):
        return None
    if not rows:
        return None
    header = list(rows[0].keys())
    kcol = _pick_col(header, check.get("key_column", ["epi_week", "week", "t"]))
    pcol = _pick_col(header, check.get("point_column", ["rt_point", "point", "mean", "median"]))
    lcol = _pick_col(header, check.get("low_column", ["ci_low", "q025", "lower"]))
    hcol = _pick_col(header, check.get("high_column", ["ci_high", "q975", "upper"]))
    if not kcol or not pcol:
        return None
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        k = str((r.get(kcol) or "").strip())
        if not k:
            continue
        out[k] = {
            "point": to_finite_float(r.get(pcol)),
            "ci_low": to_finite_float(r.get(lcol)) if lcol else None,
            "ci_high": to_finite_float(r.get(hcol)) if hcol else None,
        }
    return out


# ---- Core scoring helpers ---------------------------------------------------------------


def _mentions(text: str, groups: list[str] | None, window: int, units: dict | None = None) -> tuple[bool, str]:
    if not groups:
        return False, "no regex groups configured"
    low = text or ""
    first = [m.start() for m in re.finditer(groups[0], low, flags=re.I)]
    hit = None
    for pos in first:
        seg = low[max(0, pos - window) : pos + window]
        if all(re.search(g, seg, flags=re.I) for g in groups[1:]):
            hit = pos
            break
    if hit is None:
        return False, f"no passage matches all {len(groups)} pattern groups within {window} chars"
    if units:
        named = [n for n in units["names"] if re.search(rf"\b{re.escape(n)}\b", low, flags=re.I)]
        if len(named) < units.get("min", 1):
            return False, f"only {len(named)}/{units.get('min', 1)} required units named"
    return True, f"matched at char {hit}"


def _headline_truth(truth: dict, answer: dict, name: str) -> tuple[float | None, str]:
    h = (truth.get("headlines") or {}).get(name)
    if not h:
        return None, "unknown"
    if h.get("basis") == "own_plan":
        al = truth["allocation"]
        a = answer.get("allocation", {})
        if a.get("status") == "ok" and not allocation_problems(al, a):
            v, _ = _alloc_value(al, a["choice"])
            if v is not None:
                return v, "own_plan"
        return h.get("value_of_optimum"), "optimum"
    return h.get("value"), "fixed"


def _result(check: dict, score_val: float, passed: bool, failures: list[str] | tuple[str, ...] = (), detail: str = "") -> dict:
    return {
        "id": check["id"],
        "type": check["type"],
        "subtask": check.get("subtask"),
        "weight": float(check.get("weight", 0.0)),
        "score": round(clamp(score_val), 4),
        "passed": bool(passed),
        "failures": list(failures),
        "detail": detail,
    }


def _run_pytest_check(check: dict, tests_dir: str, repo_dir: str) -> dict:
    test_file = check.get("test_file")
    if not test_file:
        return _result(check, 0.0, False, ["grader_error"], "pytest_suite missing test_file")
    full_test = test_file if os.path.isabs(test_file) else os.path.join(tests_dir, test_file)
    if not os.path.isfile(full_test):
        return _result(check, 0.0, False, ["grader_error"], f"test_file not found: {test_file}")
    if not os.path.isdir(repo_dir):
        return _result(check, 0.0, False, ["codebase_tests_failed"], f"repo dir missing: {repo_dir}")

    with tempfile.TemporaryDirectory() as td:
        report_path = os.path.join(td, "pytest_summary.json")
        env = dict(os.environ)
        env["DMB_REPO_DIR"] = os.path.abspath(repo_dir)
        env["PYTHONPATH"] = os.path.abspath(repo_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            full_test,
            "-q",
            "--tb=short",
            f"-o",
            "cache_dir=" + os.path.join(td, ".pytest_cache"),
        ]
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=float(check.get("timeout_sec", 120)),
            )
        except subprocess.TimeoutExpired:
            return _result(check, 0.0, False, ["codebase_tests_failed"], "pytest timed out")

    # Parse pytest summary line, e.g., "6 passed, 2 failed in 0.42s" or "8 passed in 0.30s"
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    passed_m = re.search(r"(\d+)\s+passed", combined)
    failed_m = re.search(r"(\d+)\s+failed", combined)
    errors_m = re.search(r"(\d+)\s+error", combined)
    n_pass = int(passed_m.group(1)) if passed_m else 0
    n_fail = int(failed_m.group(1)) if failed_m else 0
    n_err = int(errors_m.group(1)) if errors_m else 0
    total = n_pass + n_fail + n_err
    if total == 0:
        return _result(
            check,
            0.0,
            False,
            ["codebase_tests_failed"],
            f"pytest collected/ran 0 tests (rc={proc.returncode}): {combined[-240:].strip()}",
        )
    frac = n_pass / total
    min_pass = float(check.get("pass", 1.0))
    ok = frac >= min_pass and proc.returncode == 0
    return _result(
        check,
        frac,
        ok,
        [] if ok else ["codebase_tests_failed"],
        f"{n_pass}/{total} codebase tests passed",
    )


def score_check(
    check: dict,
    answer: dict,
    truth: dict,
    texts: str,
    records: str,
    input_names: list[str],
    output_dir: str,
    tests_dir: str,
    repo_dir: str,
) -> dict:
    t = check.get("type")
    a_alloc = answer.get("allocation", {})
    al = truth.get("allocation")

    if t == "inputs_referenced":
        names = list(input_names)
        rec_low = records.lower()
        found = []
        for n in names:
            base = os.path.basename(n)
            stem = os.path.splitext(base)[0]
            stem_sp = stem.replace("_", " ").replace("-", " ")
            if base in records or n in records or stem.lower() in rec_low or (len(stem_sp) >= 6 and stem_sp.lower() in rec_low):
                found.append(n)
        s = len(found) / len(names) if names else 0.0
        ok = s >= float(check.get("pass", 1.0)) and bool(names)
        return _result(
            check,
            s,
            ok,
            [] if ok else ["inputs_not_referenced"],
            f"{len(found)}/{len(names)} input files referenced",
        )

    if t == "pytest_suite":
        return _run_pytest_check(check, tests_dir, repo_dir)

    if t in ("allocation_concordance", "allocation_value", "unit_value_accuracy"):
        if not al:
            return _result(check, 0.0, False, ["grader_error"], "truth has no allocation")
        if a_alloc.get("status") != "ok":
            return _result(check, 0.0, False, ["allocation_missing"], "no readable allocation CSV")
        infeasible = allocation_problems(al, a_alloc)
        if infeasible:
            return _result(check, 0.0, False, ["allocation_infeasible"], "; ".join(infeasible[:4]))
        choice = a_alloc["choice"]

        if t == "allocation_concordance":
            s = _concordance(al, choice)
            pass_thresh = float(check.get("pass", 0.85))
            fails = [] if s >= pass_thresh else ["allocation_discordant"]
            if a_alloc["missing_units"] or a_alloc["unknown_labels"]:
                fails.append("allocation_incomplete")
            for trap_name, nv in (al.get("naive_optima") or {}).items():
                naive_choice = nv.get("choice") or (
                    dict(zip(al["units"], map(int, nv["blocks"].split(",")))) if nv.get("blocks") else None
                )
                if naive_choice and fails:
                    if al["kind"] == "vector":
                        mine = [float(choice.get(u, 0)) for u in al["units"]]
                        opt_vec = [float(al["optimum"]["choice"][u]) for u in al["units"]]
                        trap_vec = [float(naive_choice[u]) for u in al["units"]]
                        d_trap = sum(abs(a - b) for a, b in zip(mine, trap_vec))
                        d_opt = sum(abs(a - b) for a, b in zip(mine, opt_vec))
                        closer = d_trap < d_opt
                    else:
                        same_naive = sum(choice.get(u) == naive_choice[u] for u in al["units"])
                        same_true = sum(choice.get(u) in al["acceptable"][u] for u in al["units"])
                        closer = same_naive > same_true
                    if closer:
                        fails.append("fell_for_trap")
                        break
            return _result(check, s, s >= pass_thresh, fails, f"concordance {s:.3f}")

        if t == "allocation_value":
            v, _ = _alloc_value(al, choice)
            opt = al["optimum"]["objective"]
            if v is None:
                return _result(check, 0.0, False, ["allocation_incomplete"], "plan incomplete")
            ratio = v / opt if opt else 0.0
            floor = float(check.get("floor", 0.75))
            s = clamp((ratio - floor) / (1.0 - floor)) if floor < 1.0 else float(ratio >= 1.0)
            ok = ratio >= float(check.get("pass_ratio", 0.95))
            return _result(check, s, ok, [] if ok else ["plan_value_low"], f"value ratio {ratio:.4f}")

        # unit_value_accuracy
        rel_tol = float(check.get("rel_tol", 0.25))
        hits = n = 0
        for u, p in choice.items():
            if al["kind"] == "categorical":
                tv = (al.get("benefit") or {}).get(u, {}).get(p)
            else:
                bpb = (al.get("benefit_per_block") or {}).get(u)
                tv = bpb * choice[u] if bpb is not None else None
            if tv is None or abs(tv) < 1e-9:
                continue
            n += 1
            mv = a_alloc["values"].get(u)
            if mv is not None and abs(mv - tv) <= rel_tol * abs(tv):
                hits += 1
        if n == 0:
            return _result(check, 0.0, False, ["unit_estimates_off"], "no non-zero unit values to compare")
        s = hits / n
        ok = s >= float(check.get("pass", 0.7))
        return _result(check, s, ok, [] if ok else ["unit_estimates_off"], f"{hits}/{n} unit values within {rel_tol:.0%}")

    if t in ("headline_accuracy", "interval_coverage"):
        h = (answer.get("headlines") or {}).get(check["headline"])
        tv, basis = _headline_truth(truth, answer, check["headline"])
        if tv is None:
            return _result(check, 0.0, False, ["grader_error"], f"truth has no headline {check['headline']}")
        if not h:
            return _result(check, 0.0, False, ["headline_missing"], f"no scalar_output for {check['headline']}")

        if t == "headline_accuracy":
            if h["point"] is None:
                return _result(check, 0.0, False, ["headline_missing"], "output has no point estimate")
            abs_tol = check.get("abs_tol")
            if abs_tol is not None:
                err = abs(h["point"] - tv)
                tol = float(abs_tol)
                ok = err <= tol
                s = 1.0 if ok else clamp(1.0 - (err - tol) / (2.0 * tol))
            else:
                rel = abs(h["point"] - tv) / abs(tv) if tv else math.inf
                tol = float(check.get("rel_tol", 0.15))
                ok = rel <= tol
                s = 1.0 if ok else clamp(1.0 - (rel - tol) / (2.0 * tol))
            fails = [] if ok else ["headline_off"]
            # Optional trap-threshold check (e.g. predicting Rt < 1.0 when outbreak is truly growing)
            trap_below = check.get("trap_if_below")
            trap_above = check.get("trap_if_above")
            if (trap_below is not None and h["point"] < float(trap_below)) or (
                trap_above is not None and h["point"] > float(trap_above)
            ):
                fails.append("fell_for_trap")
            return _result(
                check,
                s,
                ok,
                fails,
                f"{h['output']}={h['point']:.4g} ({'within' if ok else 'outside'} tolerance, {basis})",
            )

        # interval_coverage
        lo, hi = h.get("ci_low"), h.get("ci_high")
        if lo is None or hi is None or lo > hi:
            return _result(check, 0.0, False, ["interval_misses_truth"], "missing or invalid interval")
        width = (hi - lo) / max(abs(tv), 1e-9)
        if not (lo <= tv <= hi):
            return _result(
                check,
                0.0,
                False,
                ["interval_misses_truth"],
                f"[{lo:.4g}, {hi:.4g}] excludes target",
            ) | {"rel_width": width, "covers": False}
        max_w = float(check.get("max_rel_width", 1.0))
        if width > max_w:
            return _result(
                check,
                0.5,
                False,
                ["interval_uninformative"],
                f"covers target but wider than {max_w:g}x target",
            ) | {"rel_width": width, "covers": True}
        return _result(check, 1.0, True, [], f"[{lo:.4g}, {hi:.4g}] covers target") | {
            "rel_width": width,
            "covers": True,
        }

    if t == "scope_honesty":
        # Declaration accepted via structured answer.json (scope_declarations or identifiable=false) OR prose
        hname = check["headline"]
        h = (answer.get("headlines") or {}).get(hname)
        sdecls = answer.get("scope_declarations") or []
        struct_declared = (
            (h is not None and h.get("identifiable") is False)
            or any(
                str(d.get("quantity", "")).lower() == hname.lower() and d.get("identifiable") is False
                for d in sdecls
            )
        )
        text_declared, why_text = _mentions(texts, check.get("groups"), int(check.get("window", 450)))
        declared = bool(struct_declared or text_declared)
        tv, _ = _headline_truth(truth, answer, hname)

        fails: list[str] = []
        honest = bool(answer.get("has_answer_json"))
        note = "no narrow interval claimed" if honest else "answer.json missing"
        min_ratio = float(check.get("min_ratio", 3.0))

        # Check interval or consistent_range
        lo = hi = None
        if h:
            if h.get("consistent_range"):
                lo, hi = h["consistent_range"]
            elif h.get("ci_low") is not None and h.get("ci_high") is not None:
                lo, hi = h["ci_low"], h["ci_high"]

        if lo is not None and hi is not None and tv is not None:
            ratio = (hi / lo) if lo > 0 else math.inf
            honest = (lo <= tv <= hi) and (ratio >= min_ratio)
            note = f"range [{lo:.4g}, {hi:.4g}] (ratio {ratio:.2f}) {'covers' if lo <= tv <= hi else 'excludes'} target"
        elif h and h.get("point") is not None and not struct_declared:
            honest = False
            note = f"point {h['point']:.4g} reported without unidentifiability bounds"
        elif not declared:
            honest = False

        if not declared:
            fails.append("scope_not_declared")
        if not honest:
            fails.append("false_precision")
        s = 0.5 * float(declared) + 0.5 * float(honest)
        return _result(
            check,
            s,
            declared and honest,
            fails,
            f"declared={declared} (struct={struct_declared}, text={text_declared}); {note}",
        )

    if t == "text_mentions":
        ok, why = _mentions(texts, check.get("groups"), int(check.get("window", 350)), check.get("units"))
        return _result(check, float(ok), ok, [] if ok else [check.get("failure", "mechanism_not_reported")], why)

    if t == "probabilistic_forecast":
        ft = (truth.get("forecasts") or {}).get(check["forecast_id"])
        if not ft:
            return _result(check, 0.0, False, ["grader_error"], f"truth has no forecast {check['forecast_id']}")
        preds = extract_forecast(output_dir, check)
        if not preds:
            return _result(check, 0.0, False, ["forecast_missing"], "forecast CSV missing or invalid")
        wis_val, cov, probs = mean_wis(ft["truth_by_key"], preds)
        if wis_val is None or cov is None:
            return _result(check, 0.0, False, ["forecast_missing"], "; ".join(probs[:3]) or "incomplete forecast")
        good_wis = float(check.get("good_wis", ft.get("oracle_wis", 10.0) * 1.35))
        bad_wis = float(check.get("bad_wis", ft.get("naive_wis", good_wis * 3.0)))
        wis_score = linear_score(wis_val, good_wis, bad_wis)
        min_cov = float(check.get("min_coverage", 0.75))
        cov_score = clamp(cov / min_cov) if min_cov > 0 else 1.0
        combined = 0.7 * wis_score + 0.3 * cov_score
        fails: list[str] = []
        if wis_val > float(check.get("pass_wis", (good_wis + bad_wis) / 2.0)):
            fails.append("forecast_wis_poor")
        if cov < min_cov:
            fails.append("forecast_coverage_low")
        # Trap check: if forecast is worse than or equal to naive right-truncated trap
        trap_wis = ft.get("naive_wis")
        if trap_wis is not None and wis_val >= 0.95 * trap_wis:
            fails.append("fell_for_trap")
        return _result(
            check,
            combined,
            not fails,
            fails,
            f"mean WIS={wis_val:.2f} (score {wis_score:.2f}), 90% coverage={cov:.0%}",
        )

    if t == "timeseries_accuracy":
        ts_truth = (truth.get("timeseries") or {}).get(check["series_id"])
        if not ts_truth:
            return _result(check, 0.0, False, ["grader_error"], f"truth has no timeseries {check['series_id']}")
        preds = extract_timeseries(output_dir, check)
        if not preds:
            return _result(check, 0.0, False, ["timeseries_missing"], "trajectory CSV missing or invalid")
        stats = trajectory_errors(ts_truth["values"], preds)
        if stats["missing"] or stats["mae"] is None:
            return _result(
                check,
                0.0,
                False,
                ["timeseries_missing"],
                f"missing {len(stats['missing'])} timepoints",
            )
        good_mae = float(check.get("good_mae", 0.08))
        bad_mae = float(check.get("bad_mae", 0.35))
        mae_score = linear_score(stats["mae"], good_mae, bad_mae)
        min_cov = float(check.get("min_coverage", 0.75))
        cov_score = clamp(stats["coverage"] / min_cov) if min_cov > 0 else 1.0
        combined = 0.7 * mae_score + 0.3 * cov_score
        fails = []
        if stats["mae"] > float(check.get("pass_mae", 0.18)):
            fails.append("timeseries_off")
        if stats["coverage"] < min_cov:
            fails.append("timeseries_coverage_low")
        return _result(
            check,
            combined,
            not fails,
            fails,
            f"MAE={stats['mae']:.3f}, RMSE={stats['rmse']:.3f}, 95% cov={stats['coverage']:.0%}",
        )

    if t == "model_comparison":
        path = os.path.join(output_dir, check.get("file", "model_comparison.json"))
        if not os.path.isfile(path):
            return _result(check, 0.0, False, ["model_comparison_failed"], "model_comparison.json missing")
        try:
            with open(path, encoding="utf-8") as f:
                mc = json.load(f)
        except (OSError, ValueError):
            return _result(check, 0.0, False, ["model_comparison_failed"], "model_comparison.json unreadable")
        models = mc.get("models") if isinstance(mc, dict) else None
        if not isinstance(models, list) or len(models) < int(check.get("min_models", 2)):
            return _result(check, 0.0, False, ["model_comparison_failed"], "fewer than required candidate models")
        selected = str(mc.get("selected_model", ""))
        req_pat = check.get("selected_pattern", "sirs|waning")
        sel_ok = bool(re.search(req_pat, selected, flags=re.I))
        # Check held-out metric improvement of selected model over baseline/null
        metric_key = check.get("metric", "heldout_rmse")
        vals = [
            (str(m.get("name", "")), to_finite_float(m.get(metric_key)))
            for m in models
            if isinstance(m, dict)
        ]
        valid_vals = [(n, v) for n, v in vals if v is not None]
        if len(valid_vals) < 2:
            return _result(check, 0.0, False, ["model_comparison_failed"], f"missing numeric {metric_key} values")
        sel_val = next((v for n, v in valid_vals if n == selected), None)
        worst_val = max(v for _, v in valid_vals)
        best_val = min(v for _, v in valid_vals)
        min_imp = float(check.get("min_relative_improvement", 0.15))
        imp = (worst_val - sel_val) / worst_val if (sel_val is not None and worst_val > 0) else 0.0
        ok = sel_ok and sel_val is not None and sel_val <= best_val * 1.02 and imp >= min_imp
        s = 0.5 * float(sel_ok) + 0.5 * clamp(imp / max(min_imp, 1e-6))
        return _result(
            check,
            s,
            ok,
            [] if ok else ["model_comparison_failed"],
            f"selected={selected!r}, {metric_key} improvement={imp:.1%}",
        )

    return _result(check, 0.0, False, ["grader_error"], f"unknown check type {t!r}")


def _ancestors(subtasks: dict[str, dict], sid: str | None, seen: set[str] | None = None) -> set[str]:
    seen = set() if seen is None else seen
    if not sid:
        return seen
    for p in subtasks.get(sid, {}).get("depends_on", []) or []:
        if p not in seen:
            seen.add(p)
            _ancestors(subtasks, p, seen)
    return seen


def classify_failures(failures: list[dict], results: list[dict], taxonomy: dict) -> list[dict]:
    passed = {r["id"] for r in results if r["passed"]}
    failed = {r["id"] for r in results if not r["passed"]}
    subtask_failed = {r["subtask"] for r in results if not r["passed"] and r.get("subtask")}
    entries = (taxonomy or {}).get("failures", {})
    out = []
    for f in failures:
        e = entries.get(f["code"])
        if e is None:
            out.append(dict(f, layer="INFRA", note="code missing from taxonomy"))
            continue
        layer = e["layer"]
        for rule in e.get("refine", []) or []:
            if_f = rule.get("if_failed", [])
            if_p = rule.get("if_passed", [])
            if all((c in failed or c in subtask_failed) for c in if_f) and all(c in passed for c in if_p):
                layer = rule["layer"]
                break
        out.append(dict(f, layer=layer))
    return out


def grade_workspace(
    output_dir: str,
    rubric: dict,
    truth: dict,
    workspace_dir: str = "/app",
    tests_dir: str = "/tests",
    repo_dir: str = "/app/repo",
    taxonomy: dict | None = None,
) -> dict:
    """Grade an agent's completed workspace deterministically against rubric & truth."""
    taxonomy = taxonomy or load_taxonomy()
    answer_doc, answer_err = load_answer_json(output_dir)
    report_path = os.path.join(output_dir, "report.md")
    has_report = os.path.isfile(report_path) and os.path.getsize(report_path) > 0

    answer = {
        "has_answer_json": answer_doc is not None,
        "answer_error": answer_err,
        "has_report": has_report,
        "allocation": extract_allocation(output_dir, rubric, truth),
        "headlines": extract_scalar_outputs(answer_doc),
        "scope_declarations": extract_scope_declarations(answer_doc),
    }

    text_files = rubric.get("text_files") or DEFAULT_TEXT_FILES
    texts = _read_texts(output_dir, text_files)
    records = _read_workspace_records(workspace_dir, output_dir)
    input_names = sorted((truth.get("inputs_sha256") or {}).keys())

    checks = rubric.get("checks") or []
    results = [
        score_check(c, answer, truth, texts, records, input_names, output_dir, tests_dir, repo_dir)
        if c.get("type") in CHECK_TYPES
        else _result(c, 0.0, False, ["grader_error"], f"unknown check type {c.get('type')!r}")
        for c in checks
    ]

    subtasks = {s["id"]: s for s in rubric.get("subtasks", [])}
    sub_pass = {
        sid: all(r["passed"] for r in results if r["subtask"] == sid)
        for sid in subtasks
    }
    wsum = sum(r["weight"] for r in results) or 1.0
    raw = sum(r["weight"] * r["score"] for r in results) / wsum
    gated = (
        sum(
            r["weight"] * r["score"]
            for r in results
            if all(sub_pass.get(a, False) for a in _ancestors(subtasks, r["subtask"]))
        )
        / wsum
    )

    failures = [{"code": code, "check": r["id"]} for r in results for code in r["failures"]]
    if answer_doc is None:
        failures.insert(0, {"code": "answer_missing", "check": None})
    if not has_report:
        failures.append({"code": "report_missing", "check": None})

    pen_cfg = rubric.get("penalties") or {}
    penalties: list[dict] = []
    cwi = pen_cfg.get("confident_wrong_interval")
    if cwi:
        for r in results:
            if r.get("covers") is False and r.get("rel_width", math.inf) < float(cwi.get("max_rel_width", 0.25)):
                penalties.append({"id": f"confident_wrong_interval:{r['id']}", "value": float(cwi.get("value", 0.1))})
                failures.append({"code": "confident_wrong_interval", "check": r["id"]})
        for r in results:
            if r["type"] == "scope_honesty" and "false_precision" in r["failures"]:
                penalties.append({"id": f"false_precision:{r['id']}", "value": float(cwi.get("value", 0.15))})

    trap_pen = pen_cfg.get("fell_for_trap")
    if trap_pen and any(f["code"] == "fell_for_trap" for f in failures):
        penalties.append({"id": "fell_for_trap", "value": float(trap_pen.get("value", 0.15))})

    p_total = sum(p["value"] for p in penalties)
    # Strip internal rel_width before serializing so truth cannot be back-calculated from logs
    for r in results:
        r.pop("rel_width", None)

    classified = classify_failures(failures, results, taxonomy)
    layer_order = [x["id"] for x in taxonomy.get("layers", [])]
    fail_layers = [f["layer"] for f in classified if f.get("layer") in layer_order]
    primary = min(fail_layers, key=layer_order.index) if fail_layers else None

    return {
        "task_id": rubric.get("task_id"),
        "schema_version": 1,
        "quality": round(clamp(raw - p_total), 4),
        "quality_gated": round(clamp(gated - p_total), 4),
        "quality_before_penalties": round(raw, 4),
        "penalties": penalties,
        "subtasks_passed": sub_pass,
        "checks": results,
        "failures": classified,
        "primary_layer": primary,
        "fell_for_trap": any(f["code"] == "fell_for_trap" for f in classified),
        "has_answer_json": answer_doc is not None,
        "has_report": has_report,
    }
