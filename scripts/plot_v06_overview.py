#!/usr/bin/env python3
"""Render publication-grade v0.6.1 Decoupled Scoreboard & 8-Arm Matched-Denominator Pareto Frontier PNG."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = REPO_ROOT / "results" / "v0.6" / "summary.json"
OUT_PNG = REPO_ROOT / "results" / "v0.6" / "v06_decoupled_pareto.png"

FAMILY_COLORS = {
    "Claude Opus 5.5": "#7c3aed",
    "Claude Sonnet 5.5": "#2563eb",
    "GPT-6.2 Sol-HC": "#059669",
    "GPT-6.2 Sol": "#d97706",
}


def main() -> None:
    s6 = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    dec = s6["decoupled_scoreboard"]
    hm = s6["headline_metrics"]
    n_judged = hm["total_judged_e2e_trials"]
    n_good = hm["total_good_or_excellent_consensus"]
    n_complete = hm.get("complete_5task_e2e_arms", sum(1 for r in dec if r["track_b_e2e_n"] == 5))
    total_trials = 161 + 12 + len(s6.get("v06_live_trials") or [])

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.2), dpi=200, gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("#ffffff")

    # ---- Panel A: Decoupled Track A (Synthetic) vs Track B (Pre-2023 & Post-2026 Verified) across all 8 full arms ----
    featured_order = [
        "bare-opus-5-5",
        "mini-swe-agent-gpt-6.2-sol-healthcare",
        "openhands-gpt-6.2-sol-healthcare",
        "bare-sonnet-5-5",
        "prompted-sonnet-5-5",
        "terminus2-gpt-6.2-sol-healthcare",
        "bare-gpt-6.2-sol-healthcare",
        "prompted-gpt-6.2-sol-healthcare",
    ]
    short_labels = {
        "bare-opus-5-5": "Bare\nOpus 5.5",
        "mini-swe-agent-gpt-6.2-sol-healthcare": "Mini-SWE\nSol-HC",
        "openhands-gpt-6.2-sol-healthcare": "OpenHands\nSol-HC",
        "bare-sonnet-5-5": "Bare\nSonnet 5.5",
        "prompted-sonnet-5-5": "Prompted\nSonnet 5.5",
        "terminus2-gpt-6.2-sol-healthcare": "Terminus-2\nSol-HC",
        "bare-gpt-6.2-sol-healthcare": "Bare\nSol-HC",
        "prompted-gpt-6.2-sol-healthcare": "Prompted\nSol-HC",
    }
    by_arm = {r["arm"]: r for r in dec}
    frows = [by_arm[a] for a in featured_order if a in by_arm]

    x = np.arange(len(frows))
    w = 0.26
    v_ta = [r["track_a_synth_mean"] or 0.0 for r in frows]
    v_pre = [r["track_b_pre2023_verified_mean"] or 0.0 for r in frows]
    v_post = [r["track_b_post2026_verified_mean"] or 0.0 for r in frows]

    b1 = ax1.bar(x - w, v_ta, width=w, color="#10b981", alpha=0.88, label="Track A: Synthetic Hygiene (5–6 offline)")
    b2 = ax1.bar(x, v_pre, width=w, color="#f59e0b", alpha=0.92, label="Track B: Pre-2023 E2E Verified (2)")
    b3 = ax1.bar(x + w, v_post, width=w, color="#dc2626", alpha=0.90, label="Track B: Post-2026 E2E Verified (3)")

    ax1.axhline(0.70, color="#991b1b", linestyle="--", linewidth=1.4, zorder=4)
    ax1.text(
        len(frows) - 0.52,
        0.722,
        f"0.70 Good Consensus Threshold ({n_good}/{n_judged} above)",
        color="#991b1b",
        fontsize=8.2,
        fontweight="bold",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.82),
        zorder=5,
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0.01:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.012,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    fontweight="bold",
                    color="#1e293b",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([short_labels[r["arm"]] for r in frows], fontsize=8.0)
    ax1.set_ylim(0.0, 1.13)
    ax1.set_ylabel("Score (0.00–1.00)", fontweight="bold")
    ax1.set_title(f"A. Decoupled Benchmark Reality Across All {n_complete} Full 5-E2E Arms", fontweight="bold", fontsize=11, pad=10)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    # ---- Panel B: Matched-Denominator Cost-Quality Pareto Frontiers (8 Full Arms) ----
    ax2.set_xscale("log")
    ax2.axhline(0.70, color="#991b1b", linestyle="--", linewidth=1.4, zorder=2)
    ax2.text(
        13.2,
        0.712,
        f"0.70 Good Threshold ({n_good}/{n_judged} above)",
        color="#991b1b",
        fontsize=8.1,
        fontweight="bold",
        ha="right",
        zorder=3,
    )

    # Faint hollow circles for partial Pre-2023-only context arms (n<5)
    for r in dec:
        if r["track_b_e2e_n"] < 5 and r["track_b_all_mean_cost_usd"] is not None:
            col = FAMILY_COLORS.get(r["family"], "#64748b")
            ax2.scatter(
                r["track_b_all_mean_cost_usd"],
                r["track_b_all_verified_mean"],
                s=36,
                facecolors="#ffffff",
                edgecolors=col,
                linewidths=1.3,
                alpha=0.45,
                zorder=2,
            )

    # All 8 complete 5-task E2E arms (connect STRICTLY pareto_e2e_5task == True)
    c5_all = [r for r in dec if r["track_b_e2e_n"] == 5 and r["track_b_all_mean_cost_usd"] is not None]
    c5_front = sorted([r for r in c5_all if r["pareto_e2e_5task"]], key=lambda r: r["track_b_all_mean_cost_usd"])
    ax2.plot(
        [r["track_b_all_mean_cost_usd"] for r in c5_front],
        [r["track_b_all_verified_mean"] for r in c5_front],
        color="#2563eb",
        linestyle="-",
        linewidth=2.3,
        label=f"All 5 Live E2E Pareto Frontier (n=5, {len(c5_front)}/{len(c5_all)} non-dom.)",
        zorder=4,
    )
    for r in c5_all:
        col = FAMILY_COLORS.get(r["family"], "#64748b")
        is_p = bool(r["pareto_e2e_5task"])
        ax2.scatter(
            r["track_b_all_mean_cost_usd"],
            r["track_b_all_verified_mean"],
            s=125 if is_p else 78,
            c=col,
            edgecolors="#0f172a" if is_p else "#64748b",
            linewidths=1.9 if is_p else 1.2,
            alpha=1.0 if is_p else 0.78,
            zorder=5 if is_p else 4,
        )

    # All 8 complete 3-task Post-Cutoff 2026 arms (connect STRICTLY pareto_post2026 == True)
    p3_all = [r for r in dec if r["track_b_post2026_n"] == 3 and r["track_b_post2026_mean_cost_usd"] is not None]
    p3_front = sorted([r for r in p3_all if r["pareto_post2026"]], key=lambda r: r["track_b_post2026_mean_cost_usd"])
    ax2.plot(
        [r["track_b_post2026_mean_cost_usd"] for r in p3_front],
        [r["track_b_post2026_verified_mean"] for r in p3_front],
        color="#dc2626",
        linestyle="--",
        linewidth=2.2,
        label=f"Post-Cutoff 2026 Pareto Frontier (n=3, {len(p3_front)}/{len(p3_all)} non-dom.)",
        zorder=4,
    )
    for r in p3_all:
        col = FAMILY_COLORS.get(r["family"], "#64748b")
        is_p = bool(r["pareto_post2026"])
        ax2.scatter(
            r["track_b_post2026_mean_cost_usd"],
            r["track_b_post2026_verified_mean"],
            s=96 if is_p else 62,
            marker="D",
            c=col,
            edgecolors="#7f1d1d" if is_p else "#94a3b8",
            linewidths=1.5 if is_p else 1.0,
            alpha=1.0 if is_p else 0.70,
            zorder=6 if is_p else 4,
        )

    # Non-overlapping callout annotations for all key frontier & dominated points
    def row_xy(arm_name: str, post: bool = False) -> tuple[float, float]:
        r = by_arm[arm_name]
        if post:
            return r["track_b_post2026_mean_cost_usd"], r["track_b_post2026_verified_mean"]
        return r["track_b_all_mean_cost_usd"], r["track_b_all_verified_mean"]

    annot = [
        (
            *row_xy("bare-opus-5-5", False),
            f"Bare Opus 5.5 ★\n5 E2E: {by_arm['bare-opus-5-5']['track_b_all_verified_mean']:.3f} @ ${by_arm['bare-opus-5-5']['track_b_all_mean_cost_usd']:.2f}\nPost-26: {by_arm['bare-opus-5-5']['track_b_post2026_verified_mean']:.3f} @ ${by_arm['bare-opus-5-5']['track_b_post2026_mean_cost_usd']:.2f}",
            (-16, 48),
            "center",
        ),
        (
            *row_xy("mini-swe-agent-gpt-6.2-sol-healthcare", False),
            f"Mini-SWE Sol-HC ★ (Pareto Knee)\n5 E2E: {by_arm['mini-swe-agent-gpt-6.2-sol-healthcare']['track_b_all_verified_mean']:.3f} @ ${by_arm['mini-swe-agent-gpt-6.2-sol-healthcare']['track_b_all_mean_cost_usd']:.2f}\nPost-26: {by_arm['mini-swe-agent-gpt-6.2-sol-healthcare']['track_b_post2026_verified_mean']:.3f} @ ${by_arm['mini-swe-agent-gpt-6.2-sol-healthcare']['track_b_post2026_mean_cost_usd']:.2f} (4.9× cheaper)",
            (-26, 44),
            "right",
        ),
        (
            *row_xy("openhands-gpt-6.2-sol-healthcare", False),
            "Dominated ($1.68–1.83/task) cluster:\nOpenHands (0.590) · Bare Sonnet (0.586)\nPrompted Sonnet (0.577, Post-26: 0.510)",
            (38, -28),
            "left",
        ),
        (
            *row_xy("terminus2-gpt-6.2-sol-healthcare", False),
            f"Terminus-2 Sol-HC ★\n5 E2E: {by_arm['terminus2-gpt-6.2-sol-healthcare']['track_b_all_verified_mean']:.3f} @ ${by_arm['terminus2-gpt-6.2-sol-healthcare']['track_b_all_mean_cost_usd']:.2f}\nPost-26: {by_arm['terminus2-gpt-6.2-sol-healthcare']['track_b_post2026_verified_mean']:.3f} @ ${by_arm['terminus2-gpt-6.2-sol-healthcare']['track_b_post2026_mean_cost_usd']:.2f}",
            (24, -46),
            "left",
        ),
        (
            *row_xy("bare-gpt-6.2-sol-healthcare", False),
            f"Bare Sol-HC (codex) ★\n5 E2E: {by_arm['bare-gpt-6.2-sol-healthcare']['track_b_all_verified_mean']:.3f} @ ${by_arm['bare-gpt-6.2-sol-healthcare']['track_b_all_mean_cost_usd']:.2f}\nPost-26: {by_arm['bare-gpt-6.2-sol-healthcare']['track_b_post2026_verified_mean']:.3f} @ ${by_arm['bare-gpt-6.2-sol-healthcare']['track_b_post2026_mean_cost_usd']:.2f}",
            (-10, 42),
            "left",
        ),
        (
            *row_xy("prompted-gpt-6.2-sol-healthcare", True),
            f"Prompted Sol-HC (codex) ★\n5 E2E: {by_arm['prompted-gpt-6.2-sol-healthcare']['track_b_all_verified_mean']:.3f} | Post-26: {by_arm['prompted-gpt-6.2-sol-healthcare']['track_b_post2026_verified_mean']:.3f}\n(both codex arms over-refused Task 10)",
            (18, -6),
            "left",
        ),
    ]
    for cx, cy, txt, offset, ha in annot:
        ax2.annotate(
            txt,
            xy=(cx, cy),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.4,
            fontweight="bold",
            color="#0f172a",
            ha=ha,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.93),
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.85),
            zorder=8,
        )

    ax2.set_xlim(0.085, 14.0)
    ax2.set_ylim(0.11, 0.85)
    ax2.set_xticks([0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0])
    ax2.set_xticklabels(["$0.10", "$0.25", "$0.50", "$1.00", "$2.50", "$5.00", "$10.00"])
    ax2.set_xlabel("Mean Cost per Live E2E Task (USD, log scale)", fontweight="bold")
    ax2.set_ylabel("Verified Scientific Score (v0.6 Judge-Anchored)", fontweight="bold")
    ax2.set_title(f"B. Matched-Denominator Cost–Quality Pareto Frontier ({n_complete} Full Arms)", fontweight="bold", fontsize=11, pad=10)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    fig.suptitle(
        f"Disease Model Benchmark v0.6.1 — Complete 8-Arm Matched Pareto Frontier ({total_trials} Trials · {n_judged} Blinded Judge Audits · {n_good}/{n_judged} Good+)",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
