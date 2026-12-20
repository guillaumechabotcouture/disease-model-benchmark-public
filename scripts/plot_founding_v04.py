#!/usr/bin/env python3
"""Generate publication-grade DMB v0.4 multi-harness benchmark overview figure from results/founding_v0.4/summary.json."""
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
    # Claude Opus 5.5 (6 harnesses)
    ("bare-opus-5-5", "Opus 5.5 · Bare (claude-code)"),
    ("openscience-opus-5-5", "Opus 5.5 · OpenScience v2.0"),
    ("prompted-opus-5-5", "Opus 5.5 · Prompted Baseline"),
    ("terminus2-opus-5-5", "Opus 5.5 · Terminus-2"),
    ("mini-swe-agent-opus-5-5", "Opus 5.5 · Mini-SWE-Agent"),
    ("openhands-opus-5-5", "Opus 5.5 · OpenHands SDK"),
    # Claude Sonnet 5.5 (5 harnesses)
    ("mini-swe-agent-sonnet-5-5", "Sonnet 5.5 · Mini-SWE-Agent"),
    ("bare-sonnet-5-5", "Sonnet 5.5 · Bare (claude-code)"),
    ("prompted-sonnet-5-5", "Sonnet 5.5 · Prompted Baseline"),
    ("terminus2-sonnet-5-5", "Sonnet 5.5 · Terminus-2"),
    ("opencode-sonnet-5-5", "Sonnet 5.5 · OpenCode"),
    # GPT-6.2 Sol-Healthcare (7 harnesses, zero bio-refusals)
    ("mini-swe-agent-gpt-6.2-sol-healthcare", "GPT-6.2 Sol-HC · Mini-SWE-Agent"),
    ("openhands-gpt-6.2-sol-healthcare", "GPT-6.2 Sol-HC · OpenHands SDK"),
    ("bare-gpt-6.2-sol-healthcare", "GPT-6.2 Sol-HC · Bare (codex)"),
    ("opencode-gpt-6.2-sol-healthcare", "GPT-6.2 Sol-HC · OpenCode"),
    ("terminus2-gpt-6.2-sol-healthcare", "GPT-6.2 Sol-HC · Terminus-2"),
    ("openscience-gpt-6.2-sol-healthcare", "GPT-6.2 Sol-HC · OpenScience v2.0"),
    ("prompted-gpt-6.2-sol-healthcare", "GPT-6.2 Sol-HC · Prompted Baseline"),
    # GPT-6.2 Sol Standard (bio-refusal contrast)
    ("prompted-gpt-6.2-sol", "GPT-6.2 Sol · Prompted Baseline"),
    ("bare-gpt-6.2-sol", "GPT-6.2 Sol · Bare (codex)"),
]

GROUP_DIVIDER_ROWS = [1, 7, 12, 19]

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
    ("prompted-opus-5-5", "tier3-india-tb-vaccine-strategy"): "repro tmo",
    ("openhands-opus-5-5", "tier3-india-tb-vaccine-strategy"): "repro tmo",
    ("bare-gpt-6.2-sol", "e2e-us-rsv-infant-prevention"): "wrong PMID",
    ("bare-gpt-6.2-sol", "tier3-india-tb-vaccine-strategy"): "bio-refusal",
    ("prompted-gpt-6.2-sol", "arbovirus-nowcast-scope"): "bio-refusal",
    ("prompted-gpt-6.2-sol", "tier3-india-tb-vaccine-strategy"): "bio-refusal",
    ("prompted-gpt-6.2-sol-healthcare", "e2e-us-rsv-infant-prevention"): "early stop",
}


def make_colormap() -> mcolors.LinearSegmentedColormap:
    """Colorblind-friendly sequential ramp from coral-red (0.0) -> warm amber (0.65) -> emerald-teal (1.0)."""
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


def _model_color(model: str) -> str:
    if "opus-5-5" in model:
        return "#0f766e"
    if "sonnet-5-5" in model:
        return "#0891b2"
    if "sol-healthcare" in model:
        return "#2563eb"
    return "#64748b"


def _harness_marker(harness: str) -> str:
    h = harness.lower()
    if "prompted" in h:
        return "s"
    if "mini-swe" in h:
        return "D"
    if "openhands" in h:
        return "^"
    if "openscience" in h:
        return "*"
    if "terminus" in h:
        return "p"
    if "opencode" in h:
        return "h"
    return "o"


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    arms = data["arms"]
    total_valid = data.get("total_valid_trials", 161)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig = plt.figure(figsize=(17.6, 15.8), dpi=200)

    gs_top = gridspec.GridSpec(1, 1, figure=fig, left=0.225, right=0.955, top=0.875, bottom=0.395)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.06, right=0.965, top=0.305, bottom=0.075, width_ratios=[1.12, 1.0], wspace=0.36)

    # Figure header
    fig.text(
        0.028, 0.978,
        "Disease Model Benchmark (DMB v0.4) — Multi-Harness & Bare-Model Evaluation",
        fontsize=18.0, fontweight="bold", color="#0f172a", ha="left", va="top",
    )
    fig.text(
        0.028, 0.950,
        f"{total_valid} live Harbor Docker trials · 7 harnesses × 4 public GA late-2026 models (+ early-2026 anchors) across 7 tasks · Blinded 2-family judge panel",
        fontsize=10.5, color="#475569", ha="left", va="top",
    )
    fig.lines.append(plt.Line2D([0.028, 0.965], [0.930, 0.930], transform=fig.transFigure, color="#e2e8f0", linewidth=1.2))

    # =========================================================================
    # PANEL A: 21-Row × 7-Task Heatmap
    # =========================================================================
    ax_hm = fig.add_subplot(gs_top[0, 0])
    cmap = make_colormap()
    n_rows = len(HEATMAP_ROWS)
    n_cols = len(TASKS)

    for r, (arm_id, _) in enumerate(HEATMAP_ROWS):
        for c, (tid, _) in enumerate(TASKS):
            is_e2e = tid.startswith(("e2e-", "tier3-"))
            if arm_id == "__oracle__":
                val = ORACLE_SCORES[tid]
                tinfo = {}
            else:
                tinfo = (arms.get(arm_id, {}).get("tasks") or {}).get(tid) or {}
                val = tinfo.get("reward")

            if val is None:
                infra = tinfo.get("infra_error")
                rect = mpatches.Rectangle(
                    (c, r), 1, 1,
                    facecolor="#e2e8f0" if infra else "#f1f5f9",
                    edgecolor="white", linewidth=1.8,
                )
                ax_hm.add_patch(rect)
                lbl_na = "429 (infra)" if infra else "—"
                ax_hm.text(
                    c + 0.5, r + 0.5, lbl_na,
                    ha="center", va="center", fontsize=8.0 if infra else 10.0,
                    style="italic" if infra else "normal", color="#64748b",
                )
                continue

            val = float(val)
            color = cmap(np.clip(val, 0.0, 1.0))
            rect = mpatches.Rectangle(
                (c, r), 1, 1,
                facecolor=color, edgecolor="white", linewidth=1.8,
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
                jinfo = tinfo.get("judge") or {}
                ctier = jinfo.get("consensus_tier")
                if ctier:
                    short_j = "Judge: UNA" if ctier == "unacceptable" else f"Judge: {ctier[:3]}"
                    sub_lines.append(short_j)

            is_judge_downgrade = (
                is_e2e and arm_id != "__oracle__" and val >= 0.85
                and ((tinfo.get("judge") or {}).get("consensus_tier") == "unacceptable")
            )
            if is_judge_downgrade:
                border = mpatches.Rectangle(
                    (c + 0.035, r + 0.06), 0.93, 0.88,
                    fill=False, edgecolor="#991b1b", linewidth=2.2, linestyle="-",
                )
                ax_hm.add_patch(border)

            if sub_lines:
                ax_hm.text(
                    c + 0.5, r + 0.34, f"{val:.3f}",
                    ha="center", va="center", fontsize=9.2, fontweight="bold", color=txt_col,
                )
                sub_txt = " · ".join(sub_lines)
                ax_hm.text(
                    c + 0.5, r + 0.72, sub_txt,
                    ha="center", va="center",
                    fontsize=6.9,
                    fontweight="bold" if (is_judge_downgrade or note == "bio-refusal") else "normal",
                    color="#7f1d1d" if is_judge_downgrade else sub_col,
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="#fee2e2", edgecolor="none", alpha=0.92) if is_judge_downgrade else None,
                )
            else:
                ax_hm.text(
                    c + 0.5, r + 0.5, f"{val:.3f}",
                    ha="center", va="center", fontsize=9.5, fontweight="bold", color=txt_col,
                )

    for cx in (4, 5):
        ax_hm.plot([cx, cx], [0, n_rows], color="#0f172a", linewidth=1.8, zorder=5)
    for ry in GROUP_DIVIDER_ROWS:
        ax_hm.plot([0, n_cols], [ry, ry], color="#0f172a" if ry == 1 else "#475569", linewidth=1.3 if ry == 1 else 1.1, linestyle="--", zorder=5)

    ax_hm.text(2.0, -0.25, "OFFLINE MICRO (4 Tasks)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#334155")
    ax_hm.text(4.5, -0.25, "STRESS", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#334155")
    ax_hm.text(6.0, -0.25, "LIVE REAL-WORLD E2E (2 Tasks)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0f172a")

    ax_hm.set_xlim(0, n_cols)
    ax_hm.set_ylim(n_rows, 0)
    ax_hm.set_xticks(np.arange(n_cols) + 0.5)
    ax_hm.set_xticklabels([lbl for _, lbl in TASKS], fontsize=9.4, fontweight="bold", color="#1e293b")
    ax_hm.xaxis.tick_bottom()
    ax_hm.set_yticks(np.arange(n_rows) + 0.5)
    ax_hm.set_yticklabels([lbl for _, lbl in HEATMAP_ROWS], fontsize=8.8, color="#1e293b")
    ax_hm.tick_params(length=0, pad=6)
    for sp in ax_hm.spines.values():
        sp.set_visible(False)

    ax_hm.set_title(
        "A. Per-Task Deterministic Scores & Blinded Judge Tiers (Red Border = Score ≥ 0.85 Downgraded to Unacceptable by Blinded Judge)",
        fontsize=11.4, fontweight="bold", color="#0f172a", loc="left", pad=24,
    )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_hm, fraction=0.015, pad=0.012, aspect=30)
    cbar.set_label("Gated Deterministic Reward", fontsize=9, color="#334155")
    cbar.ax.tick_params(labelsize=8.4)

    # =========================================================================
    # PANEL B: 7-Task Quality vs. Cost Pareto Frontier (All 18 Complete Late-2026 Arms)
    # =========================================================================
    ax_p = fig.add_subplot(gs_bot[0, 0])
    task_ids = [t for t, _ in TASKS]

    # Collect all 18 complete 7-task late-2026 arms
    complete_arms = [
        aid for aid, _ in HEATMAP_ROWS
        if aid != "__oracle__" and all(
            (arms.get(aid, {}).get("tasks") or {}).get(t, {}).get("reward") is not None
            and (arms.get(aid, {}).get("tasks") or {}).get(t, {}).get("cost_usd") is not None
            for t in task_ids
        )
    ]

    # Compute Pareto set
    arm_pts = []
    for aid in complete_arms:
        ts = arms[aid]["tasks"]
        mq = float(np.mean([ts[t]["reward"] for t in task_ids]))
        mc = float(np.mean([ts[t]["cost_usd"] for t in task_ids]))
        arm_pts.append((aid, mc, mq))

    pareto_ids = set()
    for aid, mc, mq in arm_pts:
        dominated = any(
            (mc2 <= mc + 1e-12 and mq2 >= mq - 1e-12) and (mc2 < mc - 1e-12 or mq2 > mq + 1e-12)
            for aid2, mc2, mq2 in arm_pts if aid2 != aid
        )
        if not dominated:
            pareto_ids.add(aid)

    # Hand-tuned clean callouts for key frontier + highlight points (zero collisions!)
    ANNOTATIONS = {
        "bare-gpt-6.2-sol": ("Bare GPT-6.2 Sol\n(0.645 · $0.10)", (-6, -34)),
        "prompted-gpt-6.2-sol-healthcare": ("Prompted Sol-HC\n(0.724 · $0.11)", (14, -14)),
        "bare-gpt-6.2-sol-healthcare": ("Bare Sol-HC\n(0.854 · $0.14)", (-32, 16)),
        "mini-swe-agent-gpt-6.2-sol-healthcare": ("Mini-SWE Sol-HC\n(0.907 · $0.30 · 2/2 acc)", (-98, 22)),
        "bare-sonnet-5-5": ("Bare Sonnet 5.5\n(0.941 · $0.63)", (-16, 26)),
        "mini-swe-agent-sonnet-5-5": ("Mini-SWE Sonnet\n(0.946 · $1.30)", (-20, -38)),
        "bare-opus-5-5": ("Bare Opus 5.5\n(0.992 · $1.99)", (-48, 20)),
        "openscience-opus-5-5": ("OpenScience Opus\n(0.978 · $3.87)", (12, 14)),
        "openhands-opus-5-5": ("OpenHands Opus\n(0.936 · $4.97)", (-42, -34)),
        "openscience-gpt-6.2-sol-healthcare": ("OpenScience Sol-HC\n(0.766 · $2.02)", (10, -14)),
    }

    pareto_xy = []
    for aid, mc, mq in arm_pts:
        is_p = aid in pareto_ids
        if is_p:
            pareto_xy.append((mc, mq))
        col = _model_color(arms[aid]["model"])
        mk = _harness_marker(arms[aid]["harness"])
        sz = 190 if mk == "*" else (140 if is_p else 95)
        ax_p.scatter(
            mc, mq, s=sz, color=col, marker=mk,
            edgecolor="#0f172a" if is_p else "white",
            linewidth=1.6 if is_p else 0.9,
            alpha=0.96 if is_p else 0.80,
            zorder=6 if is_p else 5,
        )
        if aid in ANNOTATIONS:
            lbl, off = ANNOTATIONS[aid]
            ax_p.annotate(
                lbl, xy=(mc, mq), xytext=off, textcoords="offset points",
                fontsize=7.9, fontweight="bold" if is_p else "normal",
                color="#0f172a",
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.85),
                zorder=7,
            )

    pareto_xy.sort(key=lambda p: p[0])
    px, py = zip(*pareto_xy)
    ax_p.plot(px, py, color="#0f766e", linestyle="--", linewidth=1.7, alpha=0.80, zorder=4)

    ax_p.axhline(0.999, color="#94a3b8", linestyle=":", linewidth=1.1, zorder=2)
    ax_p.text(0.068, 1.008, "Oracle ceiling (0.999)", fontsize=8.0, color="#64748b", style="italic")

    ax_p.set_xscale("log")
    ax_p.set_xlim(0.06, 13.5)
    ax_p.set_ylim(0.56, 1.095)
    ax_p.set_xticks([0.1, 0.3, 1.0, 3.0, 10.0])
    ax_p.set_xticklabels(["$0.10", "$0.30", "$1.00", "$3.00", "$10.00"], fontsize=8.8)
    ax_p.grid(True, which="major", linestyle=":", alpha=0.45, color="#cbd5e1")
    ax_p.set_xlabel("Mean API Cost per Task (USD, log scale)", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax_p.set_ylabel("7-Task Mean Deterministic Score", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax_p.set_title(f"B. Quality vs. Cost Pareto Frontier ({len(complete_arms)} Complete 7-Task Arms)", fontsize=11.0, fontweight="bold", color="#0f172a", loc="left", pad=10)
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)

    # Compact two-column legend: colors = models, shapes = harnesses
    leg_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0f766e", markersize=7.5, label="Opus 5.5"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0891b2", markersize=7.5, label="Sonnet 5.5"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563eb", markersize=7.5, label="GPT-6.2 Sol-HC"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#64748b", markersize=7.5, label="GPT-6.2 Sol"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#334155", markersize=6.8, label="Bare CLI"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#334155", markersize=6.5, label="Mini-SWE"),
        plt.Line2D([0], [0], marker="p", color="w", markerfacecolor="#334155", markersize=7.0, label="Terminus-2"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#334155", markersize=9.0, label="OpenScience"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#334155", markersize=7.0, label="OpenHands"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#334155", markersize=6.5, label="Prompted / OpenCode"),
    ]
    ax_p.legend(handles=leg_handles, loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.4, handletextpad=0.4, columnspacing=0.9)

    # =========================================================================
    # PANEL C: Generational Leap (Offline) & Blinded Judge Ceiling (Live E2E)
    # =========================================================================
    sub_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0, 1], height_ratios=[1.75, 1.0], hspace=0.58)

    # Panel C1
    ax_gen = fig.add_subplot(sub_gs[0])
    gen_rows = [
        ("prompted-codex", "Prompted GPT-5.2 (Dec '25)", "#94a3b8", 3),
        ("bare-claude", "Bare Sonnet 4.6 (Feb '26)", "#94a3b8", 1),
        ("bare-codex", "Bare GPT-5.2 (Dec '25)", "#64748b", 0),
        ("bare-gpt-6.2-sol", "Bare GPT-6.2 Sol (Nov '26)", "#64748b", 0),
        ("bare-gpt-6.2-sol-healthcare", "Bare GPT-6.2 Sol-HC (Nov '26)", "#2563eb", 0),
        ("openhands-gpt-6.2-sol-healthcare", "OpenHands Sol-HC (Nov '26)", "#1d4ed8", 0),
        ("bare-sonnet-5-5", "Bare Sonnet 5.5 (Sep '26)", "#0891b2", 0),
        ("bare-opus-5-5", "Bare Opus 5.5 (Sep '26)", "#0f766e", 0),
        ("openscience-opus-5-5", "OpenScience Opus 5.5 (Sep '26)", "#047857", 0),
    ]
    off_ids = task_ids[:5]
    y_pos = np.arange(len(gen_rows))
    vals_gen = [float(np.mean([arms[aid]["tasks"][t]["reward"] for t in off_ids])) for aid, _, _, _ in gen_rows]
    cols_gen = [col for _, _, col, _ in gen_rows]
    ax_gen.barh(y_pos, vals_gen, height=0.66, color=cols_gen, edgecolor="white", linewidth=0.8)
    for i, ((_, _, _, traps), v) in enumerate(zip(gen_rows, vals_gen)):
        tag = f"  {v:.3f}" + (f" ({traps}T)" if traps else "")
        ax_gen.text(v + 0.012, i, tag, va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1e293b")
    ax_gen.axvline(0.998, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax_gen.set_yticks(y_pos)
    ax_gen.set_yticklabels([lbl for _, lbl, _, _ in gen_rows], fontsize=8.2, color="#1e293b")
    ax_gen.set_xlim(0, 1.20)
    ax_gen.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_gen.tick_params(axis="x", labelsize=8.3)
    ax_gen.grid(True, axis="x", linestyle=":", alpha=0.45, color="#cbd5e1")
    ax_gen.spines["top"].set_visible(False)
    ax_gen.spines["right"].set_visible(False)
    ax_gen.set_title("C1. Generational & Harness Jump on 5 Offline Tasks (Early vs. Late 2026)", fontsize=10.5, fontweight="bold", color="#0f172a", loc="left", pad=8)

    # Panel C2: ALL judged late-2026 bare & simple E2E trials
    ax_j = fig.add_subplot(sub_gs[1])
    e2e_arms_late = [aid for aid, _ in HEATMAP_ROWS if aid != "__oracle__"]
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
            if not tinfo or tinfo.get("infra_error") or not tinfo.get("judge"):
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
                ha="center", va="center", fontsize=9.5, fontweight="bold",
                color="white" if tname in ("excellent", "unacceptable") else "#0f172a",
            )
            left += cnt

    ax_j.set_yticks([0, 1])
    ax_j.set_yticklabels(categories, fontsize=8.6, fontweight="bold", color="#1e293b")
    ax_j.set_xlim(0, n_e2e)
    ax_j.set_xticks([0, 10, 20, 30, n_e2e])
    ax_j.set_xlabel(f"Late-2026 Bare & Simple Live E2E Trials (n = {n_e2e}; 0/{n_e2e} Good/Excellent under Blinded Judge)", fontsize=8.4, color="#334155")
    ax_j.spines["top"].set_visible(False)
    ax_j.spines["right"].set_visible(False)
    ax_j.set_title("C2. Deterministic Compliance vs. Blinded Scientific Audit (Zero Saturation)", fontsize=10.5, fontweight="bold", color="#0f172a", loc="left", pad=8)

    t_handles = [mpatches.Patch(color=tier_colors[t], label=t.capitalize()) for t in tiers_order]
    ax_j.legend(handles=t_handles, loc="upper center", bbox_to_anchor=(0.5, -0.50), ncol=4, frameon=False, fontsize=8.3)

    fig.text(
        0.028, 0.012,
        "Source: Disease Model Benchmark (DMB v0.4) · results/founding_v0.4/summary.json · Reproducible via: python3 scripts/plot_founding_v04.py",
        fontsize=8.2, color="#64748b", ha="left", va="bottom",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200)
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes), n_e2e={n_e2e}, det={det_counts}, judge={jdg_counts}")


if __name__ == "__main__":
    main()
