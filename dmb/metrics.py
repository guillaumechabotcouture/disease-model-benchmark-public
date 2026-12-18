"""Proper scoring rules and quantitative scientific metrics for DMB grading."""
from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence


def weighted_interval_score(
    y_true: float,
    median: float,
    intervals: Sequence[tuple[float, float, float]],
) -> float:
    """Compute the Weighted Interval Score (Bracher et al., 2021 — CDC Forecast Hub standard).

    Args:
        y_true: Realized ground-truth observation.
        median: Predictive 50th percentile (q50).
        intervals: Sequence of (alpha, lower, upper) tuples for central (1 - alpha) intervals.
            For example, 50% PI has alpha=0.50 (q25, q75); 90% PI has alpha=0.10 (q05, q95).

    Returns:
        WIS >= 0 (lower is better; reduces to MAE when K=0).
    """
    k = len(intervals)
    total = 0.5 * abs(y_true - median)
    for alpha, lo, hi in intervals:
        width = max(0.0, hi - lo)
        under = max(0.0, lo - y_true)
        over = max(0.0, y_true - hi)
        interval_score = width + (2.0 / alpha) * (under + over)
        total += (alpha / 2.0) * interval_score
    return total / (k + 0.5)


def mean_wis(
    truth_by_key: Mapping[str, float],
    preds_by_key: Mapping[str, Mapping[str, float]],
    interval_specs: Sequence[tuple[float, str, str]] = (
        (0.50, "q25", "q75"),
        (0.10, "q05", "q95"),
    ),
    median_col: str = "q50",
) -> tuple[float | None, float | None, list[str]]:
    """Compute mean WIS and outer-interval coverage across matched forecast horizons.

    Returns:
        (mean_wis, outer_coverage, problems)
    """
    problems: list[str] = []
    wis_vals: list[float] = []
    covered = 0
    outer_lo_col = interval_specs[-1][1] if interval_specs else None
    outer_hi_col = interval_specs[-1][2] if interval_specs else None

    for key, y in truth_by_key.items():
        row = preds_by_key.get(key)
        if row is None:
            problems.append(f"missing forecast row for {key}")
            continue
        med = row.get(median_col)
        if med is None or not math.isfinite(med):
            problems.append(f"{key}: invalid median")
            continue
        intervals = []
        valid_row = True
        for alpha, lo_c, hi_c in interval_specs:
            lo, hi = row.get(lo_c), row.get(hi_c)
            if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)):
                problems.append(f"{key}: invalid bounds {lo_c}/{hi_c}")
                valid_row = False
                break
            if lo > hi + 1e-9:
                problems.append(f"{key}: non-monotonic quantiles ({lo_c}={lo:g} > {hi_c}={hi:g})")
                valid_row = False
                break
            intervals.append((alpha, lo, hi))
        if not valid_row:
            continue
        # Check median sits inside every nested interval and outer intervals enclose inner intervals
        for _, lo, hi in intervals:
            if not (lo - 1e-9 <= med <= hi + 1e-9):
                problems.append(f"{key}: median {med:g} outside [{lo:g}, {hi:g}]")
                valid_row = False
                break
        if valid_row and len(intervals) > 1:
            ordered = sorted(intervals, key=lambda t: t[0])  # ascending alpha = outermost to innermost
            for idx in range(len(ordered) - 1):
                _, o_lo, o_hi = ordered[idx]
                _, i_lo, i_hi = ordered[idx + 1]
                if o_lo > i_lo + 1e-9 or i_hi > o_hi + 1e-9:
                    problems.append(
                        f"{key}: crossed nested quantiles [{o_lo:g}, {o_hi:g}] vs [{i_lo:g}, {i_hi:g}]"
                    )
                    valid_row = False
                    break
        if not valid_row:
            continue
        wis_vals.append(weighted_interval_score(y, med, intervals))
        if outer_lo_col and outer_hi_col:
            if row[outer_lo_col] - 1e-9 <= y <= row[outer_hi_col] + 1e-9:
                covered += 1

    if not wis_vals or len(wis_vals) < len(truth_by_key):
        return None, None, problems
    return sum(wis_vals) / len(wis_vals), covered / len(wis_vals), problems


def trajectory_errors(
    truth_points: Mapping[str, float],
    pred_points: Mapping[str, Mapping[str, float]],
    *,
    max_abs_width: float | None = None,
    max_rel_width: float | None = None,
) -> dict:
    """Compute MAE, RMSE, bias, interval widths, and informative 95% CI coverage for a latent trajectory."""
    abs_errs: list[float] = []
    sq_errs: list[float] = []
    signed_errs: list[float] = []
    widths: list[float] = []
    rel_widths: list[float] = []
    cov_hits = 0
    valid_cov_hits = 0
    uninformative_count = 0
    cov_total = 0
    missing: list[str] = []

    truth_scale = (
        sum(abs(v) for v in truth_points.values()) / max(1, len(truth_points))
        if truth_points
        else 1.0
    )

    for k, y in truth_points.items():
        p = pred_points.get(k)
        if p is None or p.get("point") is None:
            missing.append(k)
            continue
        err = p["point"] - y
        abs_errs.append(abs(err))
        sq_errs.append(err * err)
        signed_errs.append(err)
        lo, hi = p.get("ci_low"), p.get("ci_high")
        if lo is not None and hi is not None and lo <= hi:
            cov_total += 1
            w = hi - lo
            denom = max(abs(y), truth_scale * 0.25, 1e-9)
            rw = w / denom
            widths.append(w)
            rel_widths.append(rw)
            informative = True
            if max_abs_width is not None and max_abs_width > 0 and w > max_abs_width:
                informative = False
            if max_rel_width is not None and max_rel_width > 0 and rw > max_rel_width:
                informative = False
            if not informative:
                uninformative_count += 1
            if lo <= y <= hi:
                cov_hits += 1
                if informative:
                    valid_cov_hits += 1

    n = len(abs_errs)
    raw_cov = (cov_hits / cov_total) if cov_total == len(truth_points) and cov_total > 0 else 0.0
    has_cap = (max_abs_width is not None and max_abs_width > 0) or (max_rel_width is not None and max_rel_width > 0)
    eff_cov = (
        (valid_cov_hits / cov_total) if cov_total == len(truth_points) and cov_total > 0 else 0.0
    ) if has_cap else raw_cov
    return {
        "n_matched": n,
        "n_expected": len(truth_points),
        "missing": missing,
        "mae": sum(abs_errs) / n if n else None,
        "rmse": math.sqrt(sum(sq_errs) / n) if n else None,
        "bias": sum(signed_errs) / n if n else None,
        "coverage": eff_cov,
        "raw_coverage": raw_cov,
        "uninformative_count": uninformative_count,
        "mean_width": sum(widths) / len(widths) if widths else None,
        "mean_rel_width": sum(rel_widths) / len(rel_widths) if rel_widths else None,
    }


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def linear_score(val: float, good: float, bad: float) -> float:
    """Score 1.0 at/better than `good`, 0.0 at/worse than `bad`, linear in between.

    Works whether lower is better (good < bad, e.g., MAE or WIS) or higher is better (good > bad).
    """
    if good == bad:
        return 1.0 if val == good else 0.0
    if good < bad:  # lower is better
        if val <= good:
            return 1.0
        if val >= bad:
            return 0.0
        return clamp((bad - val) / (bad - good))
    else:  # higher is better
        if val >= good:
            return 1.0
        if val <= bad:
            return 0.0
        return clamp((val - bad) / (good - bad))
