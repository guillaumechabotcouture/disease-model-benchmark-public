# Living Multi-Solution Grading Rubric & Adjudication Architecture

Real-world epidemiological modeling rarely admits a single unique "correct" model. Across a published literature, **multiple modeling paradigms can produce good or excellent answers**, simplified paradigms can be **acceptable** when they state their structural caveats transparently, and polished prose can conceal fatal calibration or equation bugs.

DMB-E2E v2 replaces brittle single-paper matching with a **Multi-Paper Dossier + Versioned 4-Tier Living Rubric + Declarative & Code-Executed Forensics + Blinded Cross-Family Adjudication + $0 Historical Snapshot Re-Grading** architecture.

---

## 1. Per-Task Knowledge & Evaluation Bundle (`<task_dir>/tests/`)

| File | Purpose |
| :--- | :--- |
| `dossier.yaml` | Multi-paper scientific context: decision-makers, operational constraints, full literature corpus, core epistemic uncertainties, and anticipated Big/Small modeling decisions. |
| `problem_anatomy.yaml` | Layered problem complexity, multiple valid solution paths, empirical data contradictions, reasoning failure modes (`F1`–`F6`), and optional declarative `forensic_red_flags` rules. |
| `living_rubric.yaml` | Versioned (`1.0.0 -> 1.1.0 -> ...`) 4-tier rubric defining valid `solution_archetypes` (with `tier_ceiling` and `required_caveats`), weighted `big_decisions` and `small_decisions`, and a `novel_solution_policy`. |
| `adjudication_log.yaml` | Persistent case-law registry (`ADJ-001`, `HUMAN-CAL-001`, ...) recording blinded panel and human-expert rulings, epidemiological rationales, and rubric version bumps. |
| `blinding.yaml` | Stage-0 anti-leakage blocklist blocking target modeling papers/repos while allowing primary public surveillance data and primary clinical trials. |
| `reference_study.json` | 6-stage deterministic checks (framing, live DOI/data provenance, offline `reproduce.py`, empirical calibration, multi-model counterfactual envelopes, numeric consistency). |

---

## 2. Four Quality Tiers & Calibration-First Standard

Submissions are assigned to four transparent tiers (`dmb/rubric_evolution.py`, `dmb/reasoning_audit.py`):

- **`unacceptable`** (`< 0.45`, or contaminated, or broken/disconnected calibration, or silent major equation bugs distorting efficacy/mortality/weights by >25–30%, or un-caveated simplified paradigm)
- **`acceptable`** (`0.45 – 0.69`, or a valid simplified archetype whose domain `tier_ceiling` is `acceptable`, or a functioning engine with partially flawed/under-constrained calibration)
- **`good`** (`0.70 – 0.87`, genuine multi-source empirical calibration with out-of-sample holdout validation, honest UQ, and actionable decision-flip sensitivity with only localized simplifications)
- **`excellent`** (`>= 0.88`, publication/advisory-grade rigor across data forensics, calibrated mechanistic/stratified dynamics, leak-free validation, zero material code-vs-prose drift, and policy utility)

---

## 3. Declarative & Code-Executed Forensics (`dmb/reasoning_audit.py`)

To keep the public `dmb` package completely free of private task secrets while supporting domain-specific automated checks on private tasks, `audit_reasoning_red_flags()` evaluates **declarative `forensic_red_flags` rules** loaded directly from each task's `tests/problem_anatomy.yaml`:

```yaml
forensic_red_flags:
  - id: reporting_gap_reconciliation
    category: F1_data_contradiction_blindness
    severity: high
    kind: require_pattern        # require_pattern | forbid_pattern | prose_requires_code | forbid_fit_periods
    sources: [report, code]
    pattern: "(under[- ]?report|capture\\s+ratio|reporting\\s+expansion)"
    detail: "Report does not reconcile raw notifications against reporting-completeness shifts."
    strength: "Reconciled raw notifications against time-varying reporting capture."
```

In parallel, `compute_quantitative_calibration_forensics()` runs completely task-agnostic code-level diagnostics:
- Active-season (`>= 15%` peak) vs full-series explained-variance $R^2$ (catching off-season zero-inflated $R^2$)
- Per-stratum and contiguous-season-block negative explained-variance $R^2$, opposing trends, flat predictions, and tautological tiny-$N$ fits
- AST-level checks for disconnected calibration scripts, holdouts bypassing the simulation engine, optimizer bound-hits, and instantaneous-vs-cumulative VE decay miscalibration

---

## 4. Blinded Cross-Family Judge Panel, Human Calibration & Review Deck

1. **5-Axis Blinded LLM Reasoning Judge (`dmb/reasoning_judge.py`):**
   - Evaluates saved snapshots across 5 axes (`data_forensics_and_contradiction_handling`, `model_structure_and_mechanisms`, `uncertainty_and_ambiguity_reasoning`, `code_vs_prose_integrity`, `policy_decision_utility`).
   - Strips agent/model identities (`_blind_prompt_text`), warns on single same-family judges, supports multi-provider panels (`--judge-model gemini:gemini-2.5-pro --judge-model openai:gpt-5`), position-swap-debiased pairwise head-to-head comparison (`dmb compare-trials`), and inter-judge severity calibration (`dmb judge-calibration` computing paired severity offsets and weighted Cohen's $\kappa$).
2. **Blinded Human-Expert Calibration (`dmb/human_calibration.py` & `dmb/review_deck.py`):**
   - `dmb export-human-calibration` emits a shuffled, strictly blinded Markdown packet + YAML scoresheet + separate private unblinding key.
   - `dmb build-review-deck` compiles a self-contained, zero-CDN offline interactive HTML 7-step modeling review deck with interactive calibration charts, CE planes, code outlines, and an embedded YAML scoresheet exporter.
   - `dmb import-human-calibration` computes Human-vs-LLM agreement, severity bias, and weighted Cohen's $\kappa$, and optionally appends leave-one-out `HUMAN-CAL-*` ground-truth anchors into `adjudication_log.yaml`.
3. **$0-Cost Historical Snapshot Re-Grading (`dmb regrade`):**
   - Every Harbor run archives a lightweight snapshot under `/logs/verifier/submission_snapshot/app/`. Whenever a rubric evolves (`v1.0.0 -> v1.1.0`), `dmb regrade <jobs_dir>` re-scores all historical trials deterministically at zero model API cost.
