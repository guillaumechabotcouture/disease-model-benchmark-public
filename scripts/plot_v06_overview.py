#!/usr/bin/env python3
"""Render publication-grade v0.6.0 Decoupled Scoreboard & Post-Cutoff 2026 Pareto Frontier PNG."""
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

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=200)
    fig.patch.set_facecolor("#ffffff")

    # ---- Panel A: Decoupled Track A (Synthetic) vs Track B (Pre-2023 & Post-2026 Verified) ----
    featured_order = [
        "bare-opus-5-5",
        "mini-swe-agent-gpt-6.2-sol-healthcare",
        "bare-sonnet-5-5",
        "terminus2-gpt-6.2-sol-healthcare",
        "bare-gpt-6.2-sol-healthcare",
        "prompted-gpt-6.2-sol-healthcare",
    ]
    short_labels = {
        "bare-opus-5-5": "Bare Opus 5.5\n(claude-code)",
        "mini-swe-agent-gpt-6.2-sol-healthcare": "Mini-SWE\nSol-HC",
        "bare-sonnet-5-5": "Bare Sonnet 5.5\n(claude-code)",
        "terminus2-gpt-6.2-sol-healthcare": "Terminus-2\nSol-HC",
        "bare-gpt-6.2-sol-healthcare": "Bare Sol-HC\n(codex)",
        "prompted-gpt-6.2-sol-healthcare": "Prompted\nSol-HC",
    }
    by_arm = {r["arm"]: r for r in dec}
    frows = [by_arm[a] for a in featured_order if a in by_arm]

    x = np.arange(len(frows))
    w = 0.25
    v_ta = [r["track_a_synth_mean"] or 0.0 for r in frows]
    v_pre = [r["track_b_pre2023_verified_mean"] or 0.0 for r in frows]
    v_post = [r["track_b_post2026_verified_mean"] or 0.0 for r in frows]

    b1 = ax1.bar(x - w, v_ta, width=w, color="#10b981", alpha=0.88, label="Track A: Synthetic Hygiene (6 offline)")
    b2 = ax1.bar(x, v_pre, width=w, color="#f59e0b", alpha=0.92, label="Track B: Pre-2023 E2E Verified (2)")
    b3 = ax1.bar(x + w, v_post, width=w, color="#dc2626", alpha=0.90, label="Track B: Post-2026 E2E Verified (Tasks 9–11)")

    ax1.axhline(0.70, color="#991b1b", linestyle="--", linewidth=1.4, zorder=4)
    ax1.text(len(frows) - 0.52, 0.715, "0.70 Good Consensus Threshold (0/51 above)", color="#991b1b", fontsize=8.5, fontweight="bold", ha="right")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0.01:
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1e293b")

    ax1.set_xticks(x)
    ax1.set_xticklabels([short_labels[r["arm"]] for r in frows], fontsize=8.5)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Score (0.00–1.00)", fontweight="bold")
    ax1.set_title("A. Decoupled Benchmark Reality: Synthetic Saturation vs. Live E2E", fontweight="bold", fontsize=11, pad=10)
    ax1.legend(loc="upper right", fontsize=8, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    # ---- Panel B: Cost-Quality Pareto Frontier on Track B Live E2E (All 5 & Post-Cutoff 2026) ----
    ax2.set_xscale("log")
    ax2.axhline(0.70, color="#991b1b", linestyle="--", linewidth=1.4, zorder=2)
    ax2.text(0.115, 0.714, "0.70 Good Consensus Threshold (0 / 51 above)", color="#991b1b", fontsize=8.5, fontweight="bold", ha="left")

    # Plot partial pre-2023-only context arms faintly
    for r in dec:
        if r["track_b_e2e_n"] < 5 and r["track_b_all_mean_cost_usd"] is not None:
            col = FAMILY_COLORS.get(r["family"], "#64748b")
            ax2.scatter(
                r["track_b_all_mean_cost_usd"],
                r["track_b_all_verified_mean"],
                s=46,
                facecolors="#ffffff",
                edgecolors=col,
                linewidths=1.6,
                alpha=0.65,
                zorder=3,
            )

    # Complete 5-task E2E Pareto frontier (n=5: Tasks 6, 7, 9, 10, 11)
    c5 = sorted(
        [r for r in dec if r["track_b_e2e_n"] == 5 and r["track_b_all_mean_cost_usd"] is not None],
        key=lambda r: r["track_b_all_mean_cost_usd"],
    )
    ax2.plot(
        [r["track_b_all_mean_cost_usd"] for r in c5],
        [r["track_b_all_verified_mean"] for r in c5],
        color="#2563eb",
        linestyle="-",
        linewidth=2.2,
        label="All 5 Live E2E Frontier (n=5)",
        zorder=4,
    )
    for r in c5:
        col = FAMILY_COLORS.get(r["family"], "#64748b")
        ax2.scatter(
            r["track_b_all_mean_cost_usd"],
            r["track_b_all_verified_mean"],
            s=115,
            c=col,
            edgecolors="#0f172a",
            linewidths=1.8,
            zorder=5,
        )

    # Complete 3-task Post-Cutoff 2026 Pareto frontier (n=3: Tasks 9, 10, 11)
    p3 = sorted(
        [r for r in dec if r["track_b_post2026_n"] == 3 and r["track_b_post2026_mean_cost_usd"] is not None],
        key=lambda r: r["track_b_post2026_mean_cost_usd"],
    )
    ax2.plot(
        [r["track_b_post2026_mean_cost_usd"] for r in p3],
        [r["track_b_post2026_verified_mean"] for r in p3],
        color="#dc2626",
        linestyle="--",
        linewidth=2.2,
        label="Post-Cutoff 2026 Frontier (Tasks 9–11, n=3)",
        zorder=4,
    )
    for r in p3:
        col = FAMILY_COLORS.get(r["family"], "#64748b")
        ax2.scatter(
            r["track_b_post2026_mean_cost_usd"],
            r["track_b_post2026_verified_mean"],
            s=95,
            marker="D",
            c=col,
            edgecolors="#7f1d1d",
            linewidths=1.4,
            zorder=6,
        )

    # Direct clean non-overlapping annotations for key matched-set arms
    annot = [
        (5.336, 0.655, "Bare Opus 5.5\nAll 5 E2E: 0.655 @ $5.34", (-10, 28), "center"),
        (4.892, 0.631, "Bare Opus 5.5 (Post-26)\n0.631 @ $4.89", (0, -40), "center"),
        (0.897, 0.623, "Mini-SWE Sol-HC\n5 E2E: 0.623 @ $0.90\nPost-26: 0.607 @ $1.00 (4.9× cheaper)", (-14, -42), "right"),
        (0.204, 0.355, "Bare Sol-HC (codex)\n5 E2E: 0.355 @ $0.20", (14, 14), "left"),
        (0.157, 0.252, "Bare Sol-HC (Post-26)\n0.252 @ $0.16 (incl. Task 10 refusal)", (14, -18), "left"),
    ]
    for cx, cy, txt, offset, ha in annot:
        ax2.annotate(
            txt,
            xy=(cx, cy),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color="#0f172a",
            ha=ha,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8),
            zorder=7,
        )

    ax2.set_xlim(0.10, 12.0)
    ax2.set_ylim(0.15, 0.84)
    ax2.set_xticks([0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0])
    ax2.set_xticklabels(["$0.10", "$0.25", "$0.50", "$1.00", "$2.50", "$5.00", "$10.00"])
    ax2.set_xlabel("Mean Cost per Live E2E Task (USD, log scale)", fontweight="bold")
    ax2.set_ylabel("Verified Scientific Score (v0.6 Judge-Anchored)", fontweight="bold")
    ax2.set_title("B. Track B Live E2E & Post-Cutoff 2026 Cost-Quality Pareto Frontier", fontweight="bold", fontsize=11, pad=10)
    ax2.legend(loc="lower right", fontsize=8, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    fig.suptitle(
        "Disease Model Benchmark v0.6.0 — Decoupled Synthetic Hygiene vs. Live Real-World E2E (181 Trials · 51 Blinded Judge Audits)",
        fontsize=11.5,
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
