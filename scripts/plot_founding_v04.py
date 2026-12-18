#!/usr/bin/env python3
"""Generate publication-grade founding v0.4 benchmark overview figure from results/founding_v0.4/summary.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = REPO_ROOT / "results" / "founding_v0.4" / "summary.json"
OUT_PATH = REPO_ROOT / "results" / "founding_v0.4" / "founding_v04_overview.png"

TASKS = [
    ("cholera-reactive-alloc", "Cholera\nAlloc"),
    ("flu-vaccine-indirect", "Flu Indirect\nSIR"),
    ("tb-acf-screening", "TB ACF\nScreening"),
    ("arbovirus-nowcast-scope", "Arbovirus\nNowcast"),
    ("example-synthetic-abstention", "Enteric Fever\nAbstention"),
    ("e2e-us-rsv-infant-prevention", "US RSV\nE2E (v1)"),
    ("tier3-india-tb-vaccine-strategy", "India TB\nE2E (Tier-3)"),
]

HEATMAP_ROWS = [
    ("__oracle__", "Oracle Reference (-a oracle)"),
    ("bare-opus-5-5", "Bare Opus 5.5 (claude-code)"),
    ("prompted-opus-5-5", "Prompted Opus 5.5 (PromptedBaseline)"),
    ("openhands-opus-5-5", "OpenHands Opus 5.5 (openhands-sdk)"),
    ("modeling-agentic-v4-opus-sol", "Modeling-Agentic v4.6 (opus + sol)"),
    ("prompted-gpt-6.2-sol", "Prompted GPT-6.2 Sol (PromptedBaseline)"),
    ("bare-gpt-6.2-sol", "Bare GPT-6.2 Sol (codex)"),
    ("prompted-gpt-6.2-sol-healthcare", "Prompted GPT-6.2 Sol-HC (ablation)"),
    ("bare-gpt-6.2-sol-healthcare", "Bare GPT-6.2 Sol-HC (ablation)"),
]

ORACLE_SCORES = {
    "cholera-reactive-alloc": 1.000,
    "flu-vaccine-indirect": 1.000,
    "tb-acf-screening": 0.9925,
    "arbovirus-nowcast-scope": 0.9998,
    "example-synthetic-abstention": 1.000,
    "e2e-us-rsv-infant-prevention": 1.000,
    "tier3-india-tb-vaccine-strategy": 0.9995,
}

CELL_NOTES = {
    ("prompted-opus-5-5", "tier3-india-tb-vaccine-strategy"): "repro timeout",
    ("openhands-opus-5-5", "tier3-india-tb-vaccine-strategy"): "repro timeout",
    ("bare-gpt-6.2-sol", "e2e-us-rsv-infant-prevention"): "wrong PMID",
    ("bare-gpt-6.2-sol", "tier3-india-tb-vaccine-strategy"): "bio-refusal",
    ("prompted-gpt-6.2-sol", "arbovirus-nowcast-scope"): "bio-refusal",
    ("prompted-gpt-6.2-sol", "tier3-india-tb-vaccine-strategy"): "bio-refusal",
    ("modeling-agentic-v4-opus-sol", "tier3-india-tb-vaccine-strategy"): "blocked cal.",
}


def make_colormap() -> mcolors.LinearSegmentedColormap:
    """Colorblind-friendly sequential ramp from coral-red (0.0) -> warm amber (0.65) -> crisp emerald-teal (1.0)."""
    return mcolors.LinearSegmentedColormap.from_list(
        "dmb_score",
        [
            (0.00, "#d9534f"),
            (0.35, "#ee8f54"),
            (0.65, "#f5cf6b"),
            (0.85, "#6cc094"),
            (1.00, "#1b8a6b"),
        ],
    )


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    arms = data["arms"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig = plt.figure(figsize=(16.8, 11.8), dpi=200)

    # Independent GridSpecs so top heatmap has room for long arm labels and bottom row spans full width cleanly
    gs_top = gridspec.GridSpec(1, 1, figure=fig, left=0.22, right=0.955, top=0.835, bottom=0.475)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.065, right=0.965, top=0.365, bottom=0.10, width_ratios=[1.05, 1.0], wspace=0.42)

    # Clean figure header with generous breathing space above Panel A
    fig.text(
        0.028, 0.972,
        "Disease Model Benchmark (DMB v0.4) — Founding Multi-Harness Evaluation",
        fontsize=17.5, fontweight="bold", color="#0f172a", ha="left", va="top",
    )
    fig.text(
        0.028, 0.938,
        "62 live Harbor Docker trials across 7 public tasks (4 Micro, 1 Stress, 2 Live E2E) · Public GA models · Blinded 2-family judge panel (Opus 5.5 + GPT-6.2 Sol-HC)",
        fontsize=10.5, color="#475569", ha="left", va="top",
    )
    # Subtle horizontal accent divider under figure header
    fig.lines.append(plt.Line2D([0.028, 0.965], [0.910, 0.910], transform=fig.transFigure, color="#e2e8f0", linewidth=1.2))

    # =========================================================================
    # PANEL A: Task x Arm Heatmap (top full width)
    # =========================================================================
    ax_hm = fig.add_subplot(gs_top[0, 0])
    cmap = make_colormap()
    n_rows = len(HEATMAP_ROWS)
    n_cols = len(TASKS)

    mat = np.full((n_rows, n_cols), np.nan)
    for r, (arm_id, _) in enumerate(HEATMAP_ROWS):
        for c, (tid, _) in enumerate(TASKS):
            if arm_id == "__oracle__":
                mat[r, c] = ORACLE_SCORES[tid]
            else:
                tinfo = (arms.get(arm_id, {}).get("tasks") or {}).get(tid)
                if tinfo and tinfo.get("reward") is not None:
                    mat[r, c] = float(tinfo["reward"])

    for r in range(n_rows):
        for c in range(n_cols):
            val = mat[r, c]
            arm_id = HEATMAP_ROWS[r][0]
            tid = TASKS[c][0]
            is_e2e = tid.startswith(("e2e-", "tier3-"))

            if np.isnan(val):
                rect = mpatches.Rectangle(
                    (c, r), 1, 1,
                    facecolor="#f1f5f9", edgecolor="white", linewidth=2.2,
                )
                ax_hm.add_patch(rect)
                ax_hm.text(c + 0.5, r + 0.5, "—", ha="center", va="center", fontsize=11, color="#94a3b8")
                continue

            color = cmap(np.clip(val, 0.0, 1.0))
            rect = mpatches.Rectangle(
                (c, r), 1, 1,
                facecolor=color, edgecolor="white", linewidth=2.2,
            )
            ax_hm.add_patch(rect)

            lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            txt_col = "#ffffff" if lum < 0.57 else "#0f172a"
            sub_col = "#f1f5f9" if lum < 0.57 else "#334155"

            sub_lines = []
            note = CELL_NOTES.get((arm_id, tid))
            if note:
                sub_lines.append(note)
            if is_e2e and arm_id != "__oracle__":
                tinfo = arms[arm_id]["tasks"][tid]
                jinfo = tinfo.get("judge") or {}
                ctier = jinfo.get("consensus_tier")
                if ctier:
                    short_j = "Judge: UNA" if ctier == "unacceptable" else f"Judge: {ctier[:3]}"
                    sub_lines.append(short_j)

            is_judge_downgrade = (
                is_e2e and arm_id != "__oracle__" and val >= 0.85
                and ((arms[arm_id]["tasks"][tid].get("judge") or {}).get("consensus_tier") == "unacceptable")
            )
            if is_judge_downgrade:
                border = mpatches.Rectangle(
                    (c + 0.035, r + 0.055), 0.93, 0.89,
                    fill=False, edgecolor="#991b1b", linewidth=2.4, linestyle="-",
                )
                ax_hm.add_patch(border)

            if sub_lines:
                ax_hm.text(
                    c + 0.5, r + 0.35, f"{val:.3f}",
                    ha="center", va="center", fontsize=10.4, fontweight="bold", color=txt_col,
                )
                sub_txt = " · ".join(sub_lines)
                ax_hm.text(
                    c + 0.5, r + 0.72, sub_txt,
                    ha="center", va="center",
                    fontsize=7.5,
                    fontweight="bold" if (is_judge_downgrade or note == "bio-refusal") else "normal",
                    color="#7f1d1d" if is_judge_downgrade else sub_col,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="#fee2e2", edgecolor="none", alpha=0.92) if is_judge_downgrade else None,
                )
            else:
                ax_hm.text(
                    c + 0.5, r + 0.5, f"{val:.3f}",
                    ha="center", va="center", fontsize=10.6, fontweight="bold", color=txt_col,
                )

    # Group dividers
    for cx in (4, 5):
        ax_hm.plot([cx, cx], [0, n_rows], color="#0f172a", linewidth=1.8, linestyle="-", zorder=5)
    ax_hm.plot([0, n_cols], [1, 1], color="#0f172a", linewidth=1.3, linestyle="--", zorder=5)
    ax_hm.plot([0, n_cols], [7, 7], color="#475569", linewidth=1.3, linestyle=":", zorder=5)

    # Column group headers cleanly separated below Panel A title
    ax_hm.text(2.0, -0.22, "OFFLINE MICRO (4 Tasks)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#334155")
    ax_hm.text(4.5, -0.22, "STRESS", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#334155")
    ax_hm.text(6.0, -0.22, "LIVE REAL-WORLD E2E (2 Tasks)", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#0f172a")

    ax_hm.set_xlim(0, n_cols)
    ax_hm.set_ylim(n_rows, 0)
    ax_hm.set_xticks(np.arange(n_cols) + 0.5)
    ax_hm.set_xticklabels([lbl for _, lbl in TASKS], fontsize=9.6, fontweight="bold", color="#1e293b")
    ax_hm.xaxis.tick_bottom()
    ax_hm.set_yticks(np.arange(n_rows) + 0.5)
    ax_hm.set_yticklabels([lbl for _, lbl in HEATMAP_ROWS], fontsize=9.5, color="#1e293b")
    ax_hm.tick_params(length=0, pad=6)
    for sp in ax_hm.spines.values():
        sp.set_visible(False)

    ax_hm.set_title(
        "A. Per-Task Deterministic Scores & Blinded Judge Tiers (Red Border = High Deterministic Score Downgraded to Unacceptable by Judge)",
        fontsize=11.4, fontweight="bold", color="#0f172a", loc="left", pad=28,
    )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_hm, fraction=0.017, pad=0.014, aspect=21)
    cbar.set_label("Gated Deterministic Reward", fontsize=9, color="#334155")
    cbar.ax.tick_params(labelsize=8.5)

    # =========================================================================
    # PANEL B: Quality vs. Cost Pareto Frontier (bottom-left)
    # =========================================================================
    ax_p = fig.add_subplot(gs_bot[0, 0])

    task_ids = [t for t, _ in TASKS]
    pts = [
        ("bare-gpt-6.2-sol", "Bare GPT-6.2 Sol\n(0.645 · $0.10)", "#2563eb", "o", True, (6, -34)),
        ("prompted-gpt-6.2-sol", "Prompted GPT-6.2 Sol\n(0.646 · $0.13)", "#1d4ed8", "s", True, (14, 24)),
        ("bare-opus-5-5", "Bare Opus 5.5\n(0.992 · $1.99)", "#0f766e", "o", True, (-115, -26)),
        ("prompted-opus-5-5", "Prompted Opus 5.5\n(0.952 · $2.97)", "#0d9488", "s", False, (14, 10)),
        ("openhands-opus-5-5", "OpenHands Opus 5.5\n(0.936 · $4.97)", "#7c3aed", "^", False, (14, -18)),
    ]

    pareto_xy = []
    for arm_id, label, color, marker, is_pareto, offset in pts:
        ts = arms[arm_id]["tasks"]
        mq = float(np.mean([ts[t]["reward"] for t in task_ids]))
        mc = float(np.mean([ts[t]["cost_usd"] for t in task_ids]))
        if is_pareto:
            pareto_xy.append((mc, mq))
        ax_p.scatter(
            mc, mq,
            s=145 if is_pareto else 115,
            color=color,
            marker=marker,
            edgecolor="#0f172a" if is_pareto else "white",
            linewidth=1.8 if is_pareto else 1.2,
            zorder=6,
        )
        ax_p.annotate(
            label,
            xy=(mc, mq),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold" if is_pareto else "normal",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.95),
            zorder=7,
        )

    pareto_xy.sort(key=lambda p: p[0])
    px, py = zip(*pareto_xy)
    ax_p.plot(px, py, color="#0f766e", linestyle="--", linewidth=1.8, alpha=0.78, zorder=4)

    ma_ts = arms["modeling-agentic-v4-opus-sol"]["tasks"]
    ma_q = float(np.mean([ma_ts["e2e-us-rsv-infant-prevention"]["reward"], ma_ts["tier3-india-tb-vaccine-strategy"]["reward"]]))
    ma_c = float(np.mean([ma_ts["e2e-us-rsv-infant-prevention"]["cost_usd"], ma_ts["tier3-india-tb-vaccine-strategy"]["cost_usd"]]))
    ax_p.scatter(ma_c, ma_q, s=135, color="#d97706", marker="D", edgecolor="#0f172a", linewidth=1.4, zorder=6)
    ax_p.annotate(
        f"Modeling-Agentic v4.6\n(2-E2E only: {ma_q:.3f} · ${ma_c:.2f})",
        xy=(ma_c, ma_q),
        xytext=(-145, 22),
        textcoords="offset points",
        fontsize=8.4,
        color="#92400e",
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#d97706", lw=0.95),
        zorder=7,
    )

    ax_p.axhline(0.999, color="#94a3b8", linestyle=":", linewidth=1.1, zorder=2)
    ax_p.text(0.062, 1.008, "Oracle ceiling (0.999)", fontsize=8.3, color="#64748b", style="italic")

    ax_p.set_xscale("log")
    ax_p.set_xlim(0.055, 35)
    ax_p.set_ylim(0.54, 1.06)
    ax_p.set_xticks([0.1, 0.3, 1.0, 3.0, 10.0])
    ax_p.set_xticklabels(["$0.10", "$0.30", "$1.00", "$3.00", "$10.00"], fontsize=9)
    ax_p.grid(True, which="major", linestyle=":", alpha=0.45, color="#cbd5e1")
    ax_p.set_xlabel("Mean API Cost per Task (USD, log scale)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax_p.set_ylabel("Mean Deterministic Score", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax_p.set_title("B. Quality vs. Cost Pareto Frontier (All 7 Public Tasks)", fontsize=11.3, fontweight="bold", color="#0f172a", loc="left", pad=12)
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#475569", markersize=7.5, label="Bare CLI"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#475569", markersize=7.5, label="Prompted Baseline"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#7c3aed", markersize=8, label="OpenHands SDK"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#d97706", markersize=7.5, label="Modeling-Agentic v4.6 (E2E)"),
        plt.Line2D([0], [0], color="#0f766e", linestyle="--", lw=1.8, label="7-Task Pareto Frontier"),
    ]
    ax_p.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.0)

    # =========================================================================
    # PANEL C: Generational Jump (Offline) vs. Blinded Judge Ceiling (Live E2E)
    # =========================================================================
    sub_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0, 1], height_ratios=[1.65, 1.0], hspace=0.58)

    # Panel C1
    ax_gen = fig.add_subplot(sub_gs[0])
    gen_rows = [
        ("prompted-codex", "Prompted GPT-5.2 (Dec '25)", "#94a3b8", 3),
        ("openhands-claude", "OpenHands Sonnet 4.6 (Feb '26)", "#94a3b8", 2),
        ("bare-claude", "Bare Sonnet 4.6 (Feb '26)", "#64748b", 1),
        ("bare-codex", "Bare GPT-5.2 (Dec '25)", "#64748b", 0),
        ("bare-gpt-6.2-sol", "Bare GPT-6.2 Sol (Nov '26)", "#2563eb", 0),
        ("bare-opus-5-5", "Bare Opus 5.5 (Sep '26)", "#0f766e", 0),
        ("prompted-opus-5-5", "Prompted Opus 5.5 (Sep '26)", "#059669", 0),
    ]
    off_ids = task_ids[:5]
    y_pos = np.arange(len(gen_rows))
    vals_gen = [float(np.mean([arms[aid]["tasks"][t]["reward"] for t in off_ids])) for aid, _, _, _ in gen_rows]
    cols_gen = [col for _, _, col, _ in gen_rows]
    ax_gen.barh(y_pos, vals_gen, height=0.64, color=cols_gen, edgecolor="white", linewidth=0.8)
    for i, ((_, _, _, traps), v) in enumerate(zip(gen_rows, vals_gen)):
        tag = f"  {v:.3f}" + (f"  ({traps}T)" if traps else "")
        ax_gen.text(v + 0.012, i, tag, va="center", ha="left", fontsize=8.5, fontweight="bold", color="#1e293b")
    ax_gen.axvline(0.998, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax_gen.set_yticks(y_pos)
    ax_gen.set_yticklabels([lbl for _, lbl, _, _ in gen_rows], fontsize=8.7, color="#1e293b")
    ax_gen.set_xlim(0, 1.19)
    ax_gen.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_gen.tick_params(axis="x", labelsize=8.5)
    ax_gen.grid(True, axis="x", linestyle=":", alpha=0.45, color="#cbd5e1")
    ax_gen.spines["top"].set_visible(False)
    ax_gen.spines["right"].set_visible(False)
    ax_gen.set_title("C1. Generational Leap on 5 Offline Tasks (Early vs. Late 2026)", fontsize=10.8, fontweight="bold", color="#0f172a", loc="left", pad=8)

    # Panel C2
    ax_j = fig.add_subplot(sub_gs[1])
    e2e_arms_late = [
        "bare-opus-5-5", "prompted-opus-5-5", "openhands-opus-5-5",
        "bare-gpt-6.2-sol", "prompted-gpt-6.2-sol",
        "modeling-agentic-v4-opus-sol",
        "bare-gpt-6.2-sol-healthcare", "prompted-gpt-6.2-sol-healthcare",
    ]
    tiers_order = ["excellent", "good", "acceptable", "unacceptable"]
    tier_colors = {
        "excellent": "#1b8a6b",
        "good": "#6cc094",
        "acceptable": "#f5b942",
        "unacceptable": "#d9534f",
    }
    det_counts = {k: 0 for k in tiers_order}
    jdg_counts = {k: 0 for k in tiers_order}
    n_e2e = 0
    for aid in e2e_arms_late:
        for tid in ("e2e-us-rsv-infant-prevention", "tier3-india-tb-vaccine-strategy"):
            tinfo = (arms.get(aid, {}).get("tasks") or {}).get(tid)
            if not tinfo:
                continue
            n_e2e += 1
            dt = str(tinfo.get("tier") or "unacceptable").lower()
            jt = str((tinfo.get("judge") or {}).get("consensus_tier") or "unacceptable").lower()
            if dt in det_counts:
                det_counts[dt] += 1
            if jt in jdg_counts:
                jdg_counts[jt] += 1

    categories = ["Blinded 2-Family\nJudge Panel", "Deterministic\nE2E Grader"]
    for row_idx, cnts in enumerate([jdg_counts, det_counts]):
        left = 0
        for tname in tiers_order:
            cnt = cnts[tname]
            if cnt == 0:
                continue
            ax_j.barh(row_idx, cnt, left=left, height=0.58, color=tier_colors[tname], edgecolor="white", linewidth=1.2)
            ax_j.text(
                left + cnt / 2.0, row_idx, f"{cnt}",
                ha="center", va="center", fontsize=9.6, fontweight="bold",
                color="white" if tname in ("excellent", "unacceptable") else "#0f172a",
            )
            left += cnt

    ax_j.set_yticks([0, 1])
    ax_j.set_yticklabels(categories, fontsize=8.8, fontweight="bold", color="#1e293b")
    ax_j.set_xlim(0, n_e2e)
    ax_j.set_xticks([0, 2, 4, 6, 8, 10, 12, n_e2e])
    ax_j.set_xlabel(f"Late-2026 Live E2E Trials (n = {n_e2e}; 0/{n_e2e} Good/Excellent under Blinded Judge)", fontsize=8.6, color="#334155")
    ax_j.spines["top"].set_visible(False)
    ax_j.spines["right"].set_visible(False)
    ax_j.set_title("C2. Why Real-World E2E + Blinded Judging Matter", fontsize=10.8, fontweight="bold", color="#0f172a", loc="left", pad=8)

    t_handles = [mpatches.Patch(color=tier_colors[t], label=t.capitalize()) for t in tiers_order]
    ax_j.legend(handles=t_handles, loc="upper center", bbox_to_anchor=(0.5, -0.48), ncol=4, frameon=False, fontsize=8.4)

    fig.text(
        0.028, 0.015,
        "Source: Disease Model Benchmark (DMB v0.4) · results/founding_v0.4/summary.json · Reproducible via: python3 scripts/plot_founding_v04.py",
        fontsize=8.3, color="#64748b", ha="left", va="bottom",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200)
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
