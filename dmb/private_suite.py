"""Private Suite Cryptographic Pre-Registration & Paired Statistical Evaluation.

Provides two core capabilities for rigorous private-suite benchmarking:
  1. Cryptographic Pre-Registration Manifest (`create_suite_manifest`, `verify_suite_manifest`):
     Hashes every file across a locked benchmark task directory (e.g. a 40-50 task private
     evaluation suite) into a deterministic `manifest.sha256.json` with per-task digests
     and a canonical `suite_sha256` commitment so benchmark integrity is auditable prior
     to running arms.
  2. Paired Arm Comparison & Quality-vs-Cost Pareto Analytics (`compare_arms`):
     Loads `dmb_report.json` (plus optional Harbor `result.json` / `config.json` cost &
     runtime metadata) from two job directories, aligns runs by `task_id`, and computes:
       - Paired bootstrap confidence intervals (`paired_bootstrap_ci`)
       - Exact two-sided McNemar test (`exact_mcnemar_test`) for pass-rate and trap-avoidance
       - Paired Wilcoxon signed-rank test (`paired_wilcoxon_test`)
       - Quality-vs-cost Pareto efficiency summaries (`compute_pareto_summary`)
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from scipy import stats

_IGNORE_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules"}
_IGNORE_FILES = {".DS_Store"}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_task_kind(task_dir: str) -> str:
    tests_dir = os.path.join(task_dir, "tests")
    if os.path.isfile(os.path.join(tests_dir, "stress_spec.yaml")):
        return "stress"
    if os.path.isfile(os.path.join(tests_dir, "living_rubric.yaml")):
        return "e2e_v2"
    if os.path.isfile(os.path.join(tests_dir, "reference_study.json")):
        return "e2e"
    if os.path.isfile(os.path.join(tests_dir, "rubric.yaml")):
        return "micro"
    return "unknown"


def _discover_task_dirs(tasks_root: str) -> list[tuple[str, str]]:
    """Discover all task directories under `tasks_root` (flat or categorized subdirectories)."""
    root_abs = os.path.abspath(tasks_root)
    if not os.path.isdir(root_abs):
        raise FileNotFoundError(f"Tasks directory not found: {tasks_root}")

    found: dict[str, str] = {}
    for dp, dirs, files in os.walk(root_abs):
        dirs[:] = [d for d in sorted(dirs) if d not in _IGNORE_DIRS and not d.startswith(".")]
        is_task = (
            ("task.toml" in files or "instruction.md" in files)
            and os.path.isdir(os.path.join(dp, "tests"))
        )
        if is_task:
            task_id = os.path.basename(dp)
            rel_key = os.path.relpath(dp, root_abs).replace(os.sep, "/")
            # Prefer bare task_id unless duplicates exist across subdirs
            key = task_id if task_id not in found else rel_key
            found[key] = dp
            # Do not descend inside a task directory looking for nested tasks
            dirs[:] = []
    return sorted(found.items(), key=lambda kv: kv[0])


def _hash_task_dir(task_dir: str) -> tuple[dict[str, str], str]:
    file_hashes: dict[str, str] = {}
    for dp, dirs, files in os.walk(task_dir):
        dirs[:] = [d for d in sorted(dirs) if d not in _IGNORE_DIRS and not d.startswith(".")]
        for fn in sorted(files):
            if fn in _IGNORE_FILES or fn.endswith((".pyc", ".pyo")):
                continue
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, task_dir).replace(os.sep, "/")
            file_hashes[rel] = _sha256_file(full)
    h = hashlib.sha256()
    for rel, digest in sorted(file_hashes.items()):
        h.update(f"{rel}:{digest}\n".encode("utf-8"))
    return file_hashes, h.hexdigest()


def create_suite_manifest(
    tasks_dir: str,
    *,
    out_path: str | None = None,
    suite_name: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a cryptographic SHA-256 pre-registration manifest for a benchmark task suite."""
    root_abs = os.path.abspath(tasks_dir)
    task_entries = _discover_task_dirs(root_abs)

    tasks_payload: dict[str, dict[str, Any]] = {}
    suite_hasher = hashlib.sha256()
    total_files = 0
    kind_counts: dict[str, int] = defaultdict(int)

    for tid, tpath in task_entries:
        rel_path = os.path.relpath(tpath, root_abs).replace(os.sep, "/")
        file_hashes, task_digest = _hash_task_dir(tpath)
        kind = _detect_task_kind(tpath)
        kind_counts[kind] += 1
        total_files += len(file_hashes)
        tasks_payload[tid] = {
            "rel_path": rel_path,
            "kind": kind,
            "n_files": len(file_hashes),
            "task_sha256": task_digest,
            "files": file_hashes,
        }
        suite_hasher.update(f"{tid}:{task_digest}\n".encode("utf-8"))

    manifest = {
        "schema_version": 1,
        "suite_name": suite_name or os.path.basename(root_abs),
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_tasks": len(tasks_payload),
        "n_files": total_files,
        "task_kinds": dict(sorted(kind_counts.items())),
        "suite_sha256": suite_hasher.hexdigest(),
        "metadata": dict(metadata or {}),
        "tasks": tasks_payload,
    }

    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=False)
            f.write("\n")

    return manifest


def verify_suite_manifest(tasks_dir: str, manifest_path: str) -> dict[str, Any]:
    """Verify a task directory against a pre-registered `manifest.sha256.json`."""
    with open(manifest_path, encoding="utf-8") as f:
        expected = json.load(f)

    actual = create_suite_manifest(tasks_dir, suite_name=expected.get("suite_name"))
    exp_tasks: dict[str, dict[str, Any]] = expected.get("tasks") or {}
    act_tasks: dict[str, dict[str, Any]] = actual.get("tasks") or {}

    missing_tasks = sorted(set(exp_tasks) - set(act_tasks))
    extra_tasks = sorted(set(act_tasks) - set(exp_tasks))

    modified_files: list[dict[str, str]] = []
    missing_files: list[dict[str, str]] = []
    extra_files: list[dict[str, str]] = []

    for tid in sorted(set(exp_tasks) & set(act_tasks)):
        ef = exp_tasks[tid].get("files") or {}
        af = act_tasks[tid].get("files") or {}
        for fn in sorted(set(ef) - set(af)):
            missing_files.append({"task_id": tid, "file": fn})
        for fn in sorted(set(af) - set(ef)):
            extra_files.append({"task_id": tid, "file": fn})
        for fn in sorted(set(ef) & set(af)):
            if ef[fn] != af[fn]:
                modified_files.append({
                    "task_id": tid,
                    "file": fn,
                    "expected_sha256": ef[fn],
                    "actual_sha256": af[fn],
                })

    suite_match = actual["suite_sha256"] == expected.get("suite_sha256")
    valid = (
        suite_match
        and not missing_tasks
        and not extra_tasks
        and not modified_files
        and not missing_files
        and not extra_files
    )

    return {
        "valid": valid,
        "suite_name": expected.get("suite_name"),
        "expected_suite_sha256": expected.get("suite_sha256"),
        "actual_suite_sha256": actual["suite_sha256"],
        "suite_sha256_match": suite_match,
        "n_expected_tasks": len(exp_tasks),
        "n_actual_tasks": len(act_tasks),
        "missing_tasks": missing_tasks,
        "extra_tasks": extra_tasks,
        "modified_files": modified_files,
        "missing_files": missing_files,
        "extra_files": extra_files,
    }


# ---- Paired Statistical Evaluation & Quality-vs-Cost Pareto Analytics --------------------


def _safe_float(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _extract_trial_cost_and_meta(verifier_dir: str) -> dict[str, Any]:
    """Extract optional cost_usd, duration_sec, and agent metadata from sibling Harbor trial files."""
    trial_dir = os.path.dirname(os.path.abspath(verifier_dir))
    cost_usd: float | None = None
    duration_sec: float | None = None
    agent_name: str | None = None
    model_name: str | None = None

    for fname in ("result.json", "trial_result.json"):
        rp = os.path.join(trial_dir, fname)
        if not os.path.isfile(rp):
            continue
        try:
            doc = json.load(open(rp, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        ar = doc.get("agent_result") or {}
        if isinstance(ar, dict):
            cost_usd = cost_usd if cost_usd is not None else _safe_float(ar.get("cost_usd"))
        cost_usd = cost_usd if cost_usd is not None else _safe_float(doc.get("cost_usd"))
        duration_sec = duration_sec if duration_sec is not None else _safe_float(doc.get("duration_sec"))
        if duration_sec is None:
            ae = doc.get("agent_execution") or {}
            if isinstance(ae, dict):
                duration_sec = _safe_float(ae.get("duration_sec"))

    if cost_usd is None:
        cc_log = os.path.join(trial_dir, "agent", "claude-code.txt")
        if os.path.isfile(cc_log):
            try:
                for raw_line in open(cc_log, encoding="utf-8", errors="ignore"):
                    if '"total_cost_usd"' not in raw_line:
                        continue
                    obj = json.loads(raw_line)
                    if isinstance(obj, dict) and obj.get("type") == "result":
                        val = _safe_float(obj.get("total_cost_usd"))
                        if val is not None:
                            cost_usd = val
            except Exception:
                pass
    if cost_usd is None:
        v3_meta = os.path.join(trial_dir, "agent", "v3_logs", "v3_run_meta.json")
        if os.path.isfile(v3_meta):
            try:
                mdoc = json.load(open(v3_meta, encoding="utf-8"))
                if isinstance(mdoc, dict):
                    cost_usd = _safe_float(mdoc.get("total_cost_usd"))
            except Exception:
                pass

    cfg_p = os.path.join(trial_dir, "config.json")
    if os.path.isfile(cfg_p):
        try:
            cfg = json.load(open(cfg_p, encoding="utf-8"))
            ag = cfg.get("agent") or {}
            if isinstance(ag, dict):
                agent_name = str(ag.get("name") or "") or None
                model_name = str(ag.get("model_name") or ag.get("model") or "") or None
        except Exception:
            pass

    return {
        "cost_usd": cost_usd,
        "duration_sec": duration_sec,
        "agent_name": agent_name,
        "model_name": model_name,
    }


def load_arm_results(jobs_dir: str) -> dict[str, list[dict[str, Any]]]:
    """Load all trusted `dmb_report.json` trial outcomes under `jobs_dir`, grouped by `task_id`."""
    if not os.path.isdir(jobs_dir):
        raise FileNotFoundError(f"Jobs directory not found: {jobs_dir}")
    candidate_dirs: list[str] = []
    for dp, dirs, files in os.walk(jobs_dir):
        # Never descend into agent-controlled submission snapshots, archives, or agent scratch directories!
        dirs[:] = [
            d for d in sorted(dirs)
            if d not in {"submission_snapshot", "agent", "archive", "backups", "__pycache__", ".git"}
        ]
        if "dmb_report.json" not in files:
            continue
        norm_parts = os.path.normpath(dp).split(os.sep)
        if any(bad in norm_parts for bad in ("submission_snapshot", "agent", "archive", "backups")):
            continue
        candidate_dirs.append(dp)
    candidate_dirs.sort()

    # Whenever canonical Harbor `verifier/dmb_report.json` outputs exist, trust ONLY `verifier/` dirs
    # (prevents stray/copied reports anywhere else in the directory tree from double-counting a trial).
    verifier_dirs = [dp for dp in candidate_dirs if os.path.basename(os.path.normpath(dp)) == "verifier"]
    trusted_dirs = verifier_dirs if verifier_dirs else candidate_dirs

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_trial_keys: set[tuple[str, str]] = set()
    for dp in trusted_dirs:
        rep_path = os.path.join(dp, "dmb_report.json")
        try:
            with open(rep_path, encoding="utf-8") as rf:
                rep = json.load(rf)
        except Exception:
            continue
        if not isinstance(rep, dict):
            continue
        task_id = str(rep.get("task_id") or "").strip()
        if not task_id:
            continue
        trial_name = os.path.basename(os.path.dirname(os.path.abspath(dp)))
        dedup_key = (task_id, trial_name if os.path.basename(os.path.normpath(dp)) == "verifier" else os.path.abspath(dp))
        if dedup_key in seen_trial_keys:
            continue
        seen_trial_keys.add(dedup_key)
        meta = _extract_trial_cost_and_meta(dp)
        # Allow cost_usd directly inside dmb_report.json as fallback
        cost = meta["cost_usd"] if meta["cost_usd"] is not None else _safe_float(rep.get("cost_usd"))
        q = _safe_float(rep.get("quality")) or 0.0
        qg = _safe_float(rep.get("quality_gated"))
        if qg is None:
            qg = q
        ql = _safe_float(rep.get("quality_living"))
        canonical_reward = ql if ql is not None else qg
        by_task[task_id].append({
            "task_id": task_id,
            "trial_name": trial_name,
            "reward": canonical_reward,
            "quality": q,
            "quality_gated": qg,
            "quality_living": ql,
            "fell_for_trap": bool(rep.get("fell_for_trap") or rep.get("fell_for_bare_trap")),
            "contaminated": bool(rep.get("contaminated", False)),
            "cost_usd": cost,
            "duration_sec": meta["duration_sec"],
            "agent_name": meta["agent_name"],
            "model_name": meta["model_name"],
        })
    return dict(by_task)


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap CI and two-sided bootstrap p-value for delta = (B - A)."""
    a = np.asarray(list(vals_a), dtype=float)
    b = np.asarray(list(vals_b), dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched paired array lengths: {len(a)} vs {len(b)}")
    n = len(a)
    if n == 0:
        return {"n": 0, "mean_a": None, "mean_b": None, "mean_delta": None, "ci_low": None, "ci_high": None, "p_value": None}

    diffs = b - a
    obs_mean = float(np.mean(diffs))
    obs_med = float(np.median(diffs))

    if n == 1:
        return {
            "n": 1,
            "mean_a": round(float(a[0]), 6),
            "mean_b": round(float(b[0]), 6),
            "mean_delta": round(obs_mean, 6),
            "median_delta": round(obs_med, 6),
            "se": 0.0,
            "ci_low": round(obs_mean, 6),
            "ci_high": round(obs_mean, 6),
            "alpha": alpha,
            "n_resamples": n_resamples,
            "p_value": 1.0,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    se = float(np.std(boot_means, ddof=1))

    # Two-sided paired bootstrap p-value via centered null distribution
    centered = boot_means - obs_mean
    p_val = float((np.sum(np.abs(centered) >= abs(obs_mean) - 1e-12) + 1.0) / (n_resamples + 1.0))
    if np.all(np.abs(diffs) <= 1e-12):
        p_val = 1.0

    return {
        "n": n,
        "mean_a": round(float(np.mean(a)), 6),
        "mean_b": round(float(np.mean(b)), 6),
        "mean_delta": round(obs_mean, 6),
        "median_delta": round(obs_med, 6),
        "se": round(se, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "alpha": alpha,
        "n_resamples": n_resamples,
        "p_value": round(min(1.0, p_val), 6),
    }


def exact_mcnemar_test(pass_a: Sequence[bool], pass_b: Sequence[bool]) -> dict[str, Any]:
    """Compute exact two-sided McNemar test on paired binary outcomes."""
    la = [bool(x) for x in pass_a]
    lb = [bool(x) for x in pass_b]
    if len(la) != len(lb):
        raise ValueError(f"Mismatched paired lengths: {len(la)} vs {len(lb)}")
    n = len(la)
    n11 = sum(1 for a, b in zip(la, lb) if a and b)
    n10 = sum(1 for a, b in zip(la, lb) if a and not b)
    n01 = sum(1 for a, b in zip(la, lb) if not a and b)
    n00 = sum(1 for a, b in zip(la, lb) if not a and not b)
    discordant = n10 + n01
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(min(n10, n01), discordant, p=0.5, alternative="two-sided").pvalue)
    rate_a = (sum(la) / n) if n else None
    rate_b = (sum(lb) / n) if n else None
    return {
        "n": n,
        "n11_both_pass": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00_both_fail": n00,
        "discordant": discordant,
        "rate_a": round(rate_a, 4) if rate_a is not None else None,
        "rate_b": round(rate_b, 4) if rate_b is not None else None,
        "delta_b_minus_a": round(rate_b - rate_a, 4) if (rate_a is not None and rate_b is not None) else None,
        "exact_p_value": round(p_val, 6),
    }


def paired_wilcoxon_test(vals_a: Sequence[float], vals_b: Sequence[float]) -> dict[str, Any]:
    """Compute exact/asymptotic two-sided paired Wilcoxon signed-rank test on (B - A)."""
    a = np.asarray(list(vals_a), dtype=float)
    b = np.asarray(list(vals_b), dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched paired lengths: {len(a)} vs {len(b)}")
    diffs = b - a
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) == 0:
        return {
            "n": len(diffs),
            "n_nonzero": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "median_delta": 0.0,
        }
    res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    return {
        "n": int(len(diffs)),
        "n_nonzero": int(len(nz)),
        "statistic": round(float(res.statistic), 6),
        "p_value": round(float(res.pvalue), 6),
        "median_delta": round(float(np.median(diffs)), 6),
    }


def compute_pareto_summary(arm_summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Annotate arm summaries with quality-per-dollar and Pareto-frontier optimality."""
    enriched: list[dict[str, Any]] = []
    for arm in arm_summaries:
        item = dict(arm)
        mq = _safe_float(item.get("mean_metric"))
        mc = _safe_float(item.get("mean_cost_usd"))
        item["quality_per_usd"] = round(mq / mc, 6) if (mq is not None and mc is not None and mc > 0) else None
        enriched.append(item)

    for i, a in enumerate(enriched):
        qa = _safe_float(a.get("mean_metric"))
        ca = _safe_float(a.get("mean_cost_usd"))
        if qa is None or ca is None:
            a["pareto_optimal"] = None
            a["dominated_by"] = []
            continue
        dom_by = []
        for j, b in enumerate(enriched):
            if i == j:
                continue
            qb = _safe_float(b.get("mean_metric"))
            cb = _safe_float(b.get("mean_cost_usd"))
            if qb is None or cb is None:
                continue
            if qb >= qa - 1e-9 and cb <= ca + 1e-9 and (qb > qa + 1e-9 or cb < ca - 1e-9):
                dom_by.append(str(b.get("arm")))
        a["pareto_optimal"] = len(dom_by) == 0
        a["dominated_by"] = dom_by
    return enriched


def _summarize_task_trials(trials: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    vals = []
    for t in trials:
        if metric in ("reward", "primary"):
            v = _safe_float(t.get("reward"))
            if v is None:
                v = _safe_float(t.get("quality_living"))
        else:
            v = _safe_float(t.get(metric))
        if v is None:
            v = _safe_float(t.get("quality_gated")) or 0.0
        vals.append(v)
    costs = [t["cost_usd"] for t in trials if t.get("cost_usd") is not None]
    durs = [t["duration_sec"] for t in trials if t.get("duration_sec") is not None]
    return {
        "n_trials": len(trials),
        "metric_mean": float(np.mean(vals)),
        "trap_any": any(t["fell_for_trap"] for t in trials),
        "trap_rate": float(np.mean([1.0 if t["fell_for_trap"] else 0.0 for t in trials])),
        "contaminated_any": any(t["contaminated"] for t in trials),
        "cost_usd_mean": float(np.mean(costs)) if costs else None,
        "duration_sec_mean": float(np.mean(durs)) if durs else None,
    }


def compare_arms(
    arm_a_dir: str,
    arm_b_dir: str,
    *,
    arm_names: tuple[str, str] = ("Arm A", "Arm B"),
    metric: str = "reward",
    pass_threshold: float = 0.70,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired statistical comparison & quality-vs-cost Pareto analysis between two Harbor job arms."""
    res_a = load_arm_results(arm_a_dir)
    res_b = load_arm_results(arm_b_dir)

    paired_ids = sorted(set(res_a) & set(res_b))
    only_a = sorted(set(res_a) - set(res_b))
    only_b = sorted(set(res_b) - set(res_a))
    if not paired_ids:
        raise ValueError(
            f"No overlapping task_ids between {arm_a_dir} ({sorted(res_a)}) and {arm_b_dir} ({sorted(res_b)})"
        )

    vals_a: list[float] = []
    vals_b: list[float] = []
    pass_a: list[bool] = []
    pass_b: list[bool] = []
    trap_avoid_a: list[bool] = []
    trap_avoid_b: list[bool] = []
    costs_a: list[float] = []
    costs_b: list[float] = []
    per_task_rows: list[dict[str, Any]] = []

    for tid in paired_ids:
        sa = _summarize_task_trials(res_a[tid], metric)
        sb = _summarize_task_trials(res_b[tid], metric)
        va, vb = sa["metric_mean"], sb["metric_mean"]
        pa = (va >= pass_threshold) and (not sa["contaminated_any"])
        pb = (vb >= pass_threshold) and (not sb["contaminated_any"])
        vals_a.append(va)
        vals_b.append(vb)
        pass_a.append(pa)
        pass_b.append(pb)
        trap_avoid_a.append(not sa["trap_any"])
        trap_avoid_b.append(not sb["trap_any"])
        if sa["cost_usd_mean"] is not None and sb["cost_usd_mean"] is not None:
            costs_a.append(sa["cost_usd_mean"])
            costs_b.append(sb["cost_usd_mean"])
        per_task_rows.append({
            "task_id": tid,
            "metric_a": round(va, 4),
            "metric_b": round(vb, 4),
            "delta_b_minus_a": round(vb - va, 4),
            "pass_a": pa,
            "pass_b": pb,
            "trap_a": sa["trap_any"],
            "trap_b": sb["trap_any"],
            "cost_a": round(sa["cost_usd_mean"], 4) if sa["cost_usd_mean"] is not None else None,
            "cost_b": round(sb["cost_usd_mean"], 4) if sb["cost_usd_mean"] is not None else None,
        })

    metric_boot = paired_bootstrap_ci(vals_a, vals_b, n_resamples=n_bootstrap, seed=seed)
    metric_wilcoxon = paired_wilcoxon_test(vals_a, vals_b)
    pass_mcnemar = exact_mcnemar_test(pass_a, pass_b)
    trap_mcnemar = exact_mcnemar_test(trap_avoid_a, trap_avoid_b)
    cost_boot = paired_bootstrap_ci(costs_a, costs_b, n_resamples=n_bootstrap, seed=seed + 1) if costs_a else None

    # Arm-level Pareto summaries (over paired tasks)
    all_costs_a = [r["cost_a"] for r in per_task_rows if r["cost_a"] is not None]
    all_costs_b = [r["cost_b"] for r in per_task_rows if r["cost_b"] is not None]
    pareto = compute_pareto_summary([
        {
            "arm": arm_names[0],
            "n_tasks": len(paired_ids),
            "mean_metric": round(float(np.mean(vals_a)), 4),
            "median_metric": round(float(np.median(vals_a)), 4),
            "pass_rate": round(sum(pass_a) / len(pass_a), 4),
            "trap_rate": round(1.0 - sum(trap_avoid_a) / len(trap_avoid_a), 4),
            "mean_cost_usd": round(float(np.mean(all_costs_a)), 4) if all_costs_a else None,
            "total_cost_usd": round(float(np.sum(all_costs_a)), 4) if all_costs_a else None,
        },
        {
            "arm": arm_names[1],
            "n_tasks": len(paired_ids),
            "mean_metric": round(float(np.mean(vals_b)), 4),
            "median_metric": round(float(np.median(vals_b)), 4),
            "pass_rate": round(sum(pass_b) / len(pass_b), 4),
            "trap_rate": round(1.0 - sum(trap_avoid_b) / len(trap_avoid_b), 4),
            "mean_cost_usd": round(float(np.mean(all_costs_b)), 4) if all_costs_b else None,
            "total_cost_usd": round(float(np.sum(all_costs_b)), 4) if all_costs_b else None,
        },
    ])

    def _portable_dir_label(path_str: str) -> str:
        ap = os.path.abspath(path_str)
        cwd = os.path.abspath(os.getcwd())
        try:
            rel = os.path.relpath(ap, cwd)
            if not rel.startswith(".."):
                return rel.replace("\\", "/")
        except ValueError:
            pass
        return os.path.basename(ap) or path_str

    return {
        "schema_version": 1,
        "arm_names": {"a": arm_names[0], "b": arm_names[1]},
        "arm_dirs": {"a": _portable_dir_label(arm_a_dir), "b": _portable_dir_label(arm_b_dir)},
        "metric": metric,
        "pass_threshold": pass_threshold,
        "n_paired_tasks": len(paired_ids),
        "only_in_a": only_a,
        "only_in_b": only_b,
        "paired_bootstrap": metric_boot,
        "wilcoxon_signed_rank": metric_wilcoxon,
        "mcnemar_pass_rate": pass_mcnemar,
        "mcnemar_trap_avoidance": trap_mcnemar,
        "cost_bootstrap": cost_boot,
        "pareto_summary": pareto,
        "per_task": per_task_rows,
    }


def render_comparison_md(res: dict[str, Any]) -> str:
    """Render a publication-ready Markdown statistical comparison report."""
    na = res["arm_names"]["a"]
    nb = res["arm_names"]["b"]
    pb = res["paired_bootstrap"]
    wx = res["wilcoxon_signed_rank"]
    mc = res["mcnemar_pass_rate"]
    mt = res["mcnemar_trap_avoidance"]

    lines = [
        f"# Paired Benchmark Arm Comparison: `{na}` vs `{nb}`",
        f"- **Metric:** `{res['metric']}` | **Pass Threshold:** `{res['pass_threshold']:.2f}` | **Paired Tasks:** `{res['n_paired_tasks']}`",
        "",
        "## Headline Statistical Tests (`B - A`)",
        f"- **Mean Delta (`{nb} - {na}`):** `{pb['mean_delta']:+.4f}` "
        f"(95% paired bootstrap CI: `[{pb['ci_low']:+.4f}, {pb['ci_high']:+.4f}]`, bootstrap p=`{pb['p_value']:.4f}`)",
        f"- **Paired Wilcoxon Signed-Rank Test:** `W={wx['statistic']:.2f}`, `p={wx['p_value']:.4f}` (n_nonzero=`{wx['n_nonzero']}`)",
        f"- **Exact McNemar Pass-Rate Test:** `{mc['rate_a']:.1%}` → `{mc['rate_b']:.1%}` "
        f"(discordant A-only=`{mc['n10_a_only']}`, B-only=`{mc['n01_b_only']}`, exact `p={mc['exact_p_value']:.4f}`)",
        f"- **Exact McNemar Trap-Avoidance Test:** `{mt['rate_a']:.1%}` → `{mt['rate_b']:.1%}` "
        f"(discordant A-only=`{mt['n10_a_only']}`, B-only=`{mt['n01_b_only']}`, exact `p={mt['exact_p_value']:.4f}`)",
    ]
    if res.get("cost_bootstrap"):
        cb = res["cost_bootstrap"]
        lines.append(
            f"- **Mean Cost Delta (`{nb} - {na}`):** `${cb['mean_delta']:+.2f}` "
            f"(95% paired bootstrap CI: `[${cb['ci_low']:+.2f}, ${cb['ci_high']:+.2f}]`)"
        )

    lines.extend([
        "",
        "## Quality vs Cost Pareto Summary",
        "| Arm | Tasks | Mean Score | Median Score | Pass Rate | Trap Rate | Mean Cost ($) | Quality/$ | Pareto Optimal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in res["pareto_summary"]:
        mc_s = f"{row['mean_cost_usd']:.2f}" if row["mean_cost_usd"] is not None else "—"
        qpu_s = f"{row['quality_per_usd']:.4f}" if row["quality_per_usd"] is not None else "—"
        po_s = "YES" if row["pareto_optimal"] is True else ("no" if row["pareto_optimal"] is False else "—")
        lines.append(
            f"| {row['arm']} | {row['n_tasks']} | {row['mean_metric']:.4f} | {row['median_metric']:.4f} "
            f"| {row['pass_rate']:.1%} | {row['trap_rate']:.1%} | {mc_s} | {qpu_s} | {po_s} |"
        )

    lines.extend([
        "",
        "## Per-Task Breakdown",
        f"| Task | {na} | {nb} | Delta (B-A) | Pass (A→B) | Trap (A→B) | Cost A→B ($) |",
        "|---|---:|---:|---:|---|---|---|",
    ])
    for r in res["per_task"]:
        ca_s = f"{r['cost_a']:.2f}" if r["cost_a"] is not None else "—"
        cb_s = f"{r['cost_b']:.2f}" if r["cost_b"] is not None else "—"
        lines.append(
            f"| `{r['task_id']}` | {r['metric_a']:.4f} | {r['metric_b']:.4f} | {r['delta_b_minus_a']:+.4f} "
            f"| {'P' if r['pass_a'] else 'F'}→{'P' if r['pass_b'] else 'F'} "
            f"| {'T' if r['trap_a'] else 'ok'}→{'T' if r['trap_b'] else 'ok'} | {ca_s}→{cb_s} |"
        )
    return "\n".join(lines)
