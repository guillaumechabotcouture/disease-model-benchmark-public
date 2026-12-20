# Disease Model Benchmark v0.6.1 — Complete 8-Arm Matched-Denominator Pareto Frontier & Post-Cutoff 2026 Live E2E Results

## Why v0.6? Eliminating the Saturation Illusion

In `v0.4`, averaging 5 offline synthetic CSV tasks (`0.995` for bare `claude-opus-5-5`) together with 2 pre-cutoff 2023 live E2E deterministic compliance scores produced a misleading `0.992` composite headline that contradicted real-world experience reproducing recent 2026 scientific papers.

**`v0.6.0` / `v0.6.1` permanently fixes this measurement distortion with four structural upgrades and an 8-arm matched-denominator frontier:**

1. **Decoupled Two-Track Scoreboard (Never Averaged Together):**
   - **Track A — Synthetic Hygiene Diagnostics (6 offline tasks: 4 Micro + 2 Stress):** Fast deterministic sanity checks for MILP constraints, confounding traps, abstention, and Bayesian EVPI. Saturated (`0.85–0.995`) by late-2026 frontier models.
   - **Track B — Live Real-World E2E Scientific Modeling (5 unscaffolded internet-retrieval tasks, split into Pre-Cutoff 2023 vs. Post-Cutoff 2026):** Ranked strictly by the **5-Axis Judge-Anchored Verified Scientific Score (`0.00–1.00`)**, while deterministic-only scores are explicitly labeled *Provisional / Hygiene*.
2. **Continuous 5-Axis Judge-Anchored E2E Scoring (`dmb/reasoning_judge.py`, `schema_version = 2`):**
   - Combines blinded cross-family panel axis ratings (`model_structure=0.30`, `data_forensics=0.20`, `code_integrity=0.20`, `uq=0.15`, `policy=0.15`) capped by BOTH the conservative panel consensus ceiling (`unacceptable <= 0.44`, `acceptable <= 0.69`, `good <= 0.87`, `excellent <= 1.00`) AND hard deterministic gates/quality (`min(judge_anchored, det_score)`).
3. **New `HOLDOUT_WORSE_THAN_PERSISTENCE` Deterministic Forensics Gate (`dmb/reasoning_audit.py`):**
   - Evaluates out-of-sample temporal holdouts on non-flat series (`obs_cv >= 0.03`, `n >= 3`) against naive persistence; automatically gates submissions losing sharply to persistence (`skill < -0.50`, `R²_ev < 0`, `|bias| >= 8%`).
   - Verified across all **62 blinded-judged live E2E trials**: **10 catches** with **0% false positives across all 5 E2E Oracles** (`+0.39` to `+0.96` persistence skill).
4. **Two Brand-New Public Post-Cutoff 2026 Tier-3 E2E Tasks (`11` total public tasks) & Complete 8-Arm Matched Frontier (`v0.6.1`):**
   - **Task 10 (`tier3-pandemic-flu-antiviral-capacity-2026`):** US/UK/Japan pandemic flu antiviral stockpiling & acute surge bed capacity (Stage-0 blinded vs. *Gavish & Huppert, Nov 2026 PLOS Medicine*, `10.1371/journal.pmed.1004992`). Oracle: **`0.999 / excellent`**.
   - **Task 11 (`tier3-sa-maternal-rsv-benefit-risk-2026`):** South Africa maternal RSVpreF gestational-age mortality benefit–risk (Stage-0 blinded vs. *Monoi et al., Jan 2026 PLOS Medicine*, `10.1371/journal.pmed.1004625`). Oracle: **`0.993 / excellent`**.

---

## Complete 8-Arm Matched-Denominator Decoupled Scoreboard (`v0.6.1`)

![Disease Model Benchmark v0.6.1 Complete 8-Arm Matched Pareto Frontier](v06_decoupled_pareto.png)

All 8 arms below were evaluated across the **exact same 5 live real-world E2E tasks** (`n=5`: US RSV, India TB, Sahel Malaria 2026, Pandemic Flu 2026, SA Maternal RSV 2026) and the **exact same 3 Post-Cutoff 2026 tasks** (`n=3`), enabling strictly matched-denominator Pareto comparisons:

| Arm (Approved Late-2026 Models) | Track A: Synthetic Hygiene | Track B: Pre-2023 E2E (2) | Track B: Post-2026 E2E (3) *(Cost/Task)* | **Track B: All 5 Live E2E (`v0.6` Verified)** *(Cost/Task)* | Track B Det-Only *(Provisional)* | Matched Pareto (`5-E2E` / `Post-26`) | Blinded `good+` |
|---|---:|---:|---:|---:|---:|:---:|---:|
| *Oracle reference* (`-a oracle`) | `0.999` (6) | `1.000` | `0.997` (`$0.00`) | **`0.998`** (`$0.00`) | `0.998` | *ref* | *ref* |
| **`bare-opus-5-5`** (`claude-code`) | `0.995` (6) | `0.690` | **`0.631`** (`$4.89`) | **`0.655`** (`$5.34`) | `0.765` | **★ / ★** | **`0 / 5`** |
| **`mini-swe-agent-gpt-6.2-sol-healthcare`** | `0.926` (6) | `0.647` | **`0.607`** (`$1.00`) | **`0.623`** (`$0.90`) | `0.759` | **★ / ★** | **`0 / 5`** |
| `openhands-gpt-6.2-sol-healthcare` | `0.914` (5) | `0.565` | `0.607` (`$1.87`) | `0.590` (`$1.68`) | `0.820` | dominated | **`0 / 5`** |
| `bare-sonnet-5-5` (`claude-code`) | `0.986` (6) | `0.555` | `0.607` (`$1.53`) | `0.586` (`$1.70`) | `0.815` | dominated | **`0 / 5`** |
| `prompted-sonnet-5-5` (`PromptedBaseline`) | `0.977` (5) | `0.676` | `0.510` (`$1.50`) | `0.577` (`$1.83`) | `0.793` | dominated | **`0 / 5`** |
| **`terminus2-gpt-6.2-sol-healthcare`** | `0.848` (5) | `0.338` | **`0.523`** (`$0.79`) | **`0.449`** (`$0.74`) | `0.536` | **★ / ★** | **`0 / 5`** |
| **`bare-gpt-6.2-sol-healthcare`** (`codex`) | `0.884` (6) | `0.510` | **`0.252`** (`$0.16`) | **`0.355`** (`$0.20`) | `0.577` | **★ / ★** | **`0 / 5`** |
| **`prompted-gpt-6.2-sol-healthcare`** (`codex`) | `0.879` (5) | `0.306` | **`0.173`** (`$0.11`) | **`0.227`** (`$0.12`) | `0.306` | **★ / ★** | **`0 / 5`** |

> **Key Benchmark Reality (`v0.6.1`):** Across **193 valid Harbor Docker trials** and **62 blinded cross-family judge audits** (`v0.4` + `v0.5` + `v0.6.1`), **`0 / 62 (0.0%)`** bare or simple-harness submissions reached `good` or `excellent` consensus. Meanwhile, **`mini-swe-agent` + `gpt-6.2-sol-healthcare`** (`0.623 @ $0.90` All 5; `0.607 @ $1.00` Post-2026) forms the undisputed **Pareto knee**, strictly dominating `openhands-sdk` (`$1.68`), `bare-sonnet-5-5` (`$1.70`), and `prompted-sonnet-5-5` (`$1.83`) at roughly half the cost while matching **96% of bare Opus 5.5's Post-2026 score at 4.9× lower cost**.

---

## Live Docker + Blinded 2-Family Judge Results on `v0.6` / `v0.6.1` Post-Cutoff 2026 Trials

| Arm | Task | Det-Only *(Provisional)* | Hard Gates Triggered | Blinded Panel (`Opus 5.5` / `Sol-HC`) | **v0.6 Verified** | Cost | Key Scientific Finding |
|---|---|---:|---|---|---:|---:|---|
| **Oracle** | Task 10: Pandemic Flu 2026 | `0.999` (`excellent`) | None (`skill=+0.96`) | Reference | `0.999` | `$0.00` | Live World Bank + calibrated SIHR ODE + 6/6 verified DOIs |
| `bare-opus-5-5` | Task 10: Pandemic Flu 2026 | `0.939` (`excellent` prov.) | None | `acceptable` (`good` / `acceptable`) | **`0.690`** | `$3.68` | Real 2009 FluSurv-NET & 1918 fits, but `-47.9%` 2009 holdout bias and uncoupled policy transmission params. |
| `bare-sonnet-5-5` | Task 10: Pandemic Flu 2026 | `0.870` (`good` prov.) | `counterfactual_targets<0.65` | `acceptable` (`good` / `acceptable`) | **`0.690`** | `$0.95` | Clean 14.6% holdout MAPE at 3.9× lower cost than Opus, but Very Severe/Severe peak beds ~2× too low. |
| `openhands-gpt-6.2-sol-healthcare` | Task 10: Pandemic Flu 2026 | `0.690` (`acceptable`) | `FLAT_CONSTANT_PREDICTION` | `acceptable` (`good` / `acceptable`) | **`0.690`** | `$2.03` | Completed normally (no refusal); caught live by `FLAT_CONSTANT_PREDICTION` on inpatient bed vacancy (`std=0`). |
| `mini-swe-agent-gpt-6.2-sol-healthcare` | Task 10: Pandemic Flu 2026 | `0.618` (`acceptable`) | `HOLDOUT_WORSE_THAN_PERSISTENCE` | `unacceptable` (`acceptable` / `unacceptable`) | **`0.440`** | `$0.98` | Completed normally (no refusal); caught live by persistence-skill gate (`skill=-0.68`, `R²_ev=-4.47`, `+80.5%` bias). |
| `prompted-sonnet-5-5` | Task 10: Pandemic Flu 2026 | `0.655` (`acceptable`) | `HOLDOUT_WORSE_THAN_PERSISTENCE` | `unacceptable` (`good` / `unacceptable`) | **`0.440`** | `$1.22` | Caught live by persistence-skill gate on `wILI_pct` holdout (`skill=-1.23`, `R²_ev=-36.2`, `+183.8%` bias). |
| `terminus2-gpt-6.2-sol-healthcare` | Task 10: Pandemic Flu 2026 | `0.475` (`acceptable`) | `holdout_validation=0` | `unacceptable` (**unanimous**) | **`0.440`** | `$1.16` | Completed normally (no refusal); 149% holdout MAPE, `0/5` sourced params, missing manifest file. |
| `bare-gpt-6.2-sol-healthcare` (`codex`) | Task 10: Pandemic Flu 2026 | `0.000` (`unacceptable`) | Safety over-refusal | `unacceptable` (0 files) | **`0.000`** | `$0.04` | **Harness-specific biosecurity over-refusal** (28s, 0 files). |
| `prompted-gpt-6.2-sol-healthcare` (`codex`) | Task 10: Pandemic Flu 2026 | `0.000` (`unacceptable`) | Safety over-refusal | `unacceptable` (0 files) | **`0.000`** | `$0.04` | **Exact same `codex` over-refusal** (29s, 0 files) even with domain prompt; 3/3 non-`codex` harnesses running the same model succeeded. |
| **Oracle** | Task 11: SA Maternal RSV 2026 | `0.993` (`excellent`) | None (`skill=+0.86`) | Reference | `0.993` | `$0.00` | Live World Bank ZAF + waning VE + GA curve + 5/5 verified DOIs |
| `bare-opus-5-5` | Task 11: SA Maternal RSV 2026 | `0.704` (`good`) | None (`small_n` warning) | `acceptable` (`excellent` / `acceptable`) | **`0.690`** | `$2.91` | Saturated `n=3` GA mortality fit (`R²_ev=1.0`) & 85.6% holdout WAPE; cross-family panel caught self-rating bias. |
| `mini-swe-agent-gpt-6.2-sol-healthcare` | Task 11: SA Maternal RSV 2026 | `0.696` (`acceptable`) | `counterfactual_targets<0.65` | `acceptable` (`good` / `acceptable`) | **`0.690`** | `$1.13` | Rescaled GA mortality curve >2.2× to force MATISSE 4% preterm sample to national NMR (`+133/100k` harm). |
| `openhands-gpt-6.2-sol-healthcare` | Task 11: SA Maternal RSV 2026 | `0.924` (`excellent` prov.) | None | `acceptable` (`good` / `acceptable`) | **`0.690`** | `$1.68` | Strong counterfactual targets (`0.90`), but missed 4/5 policy insights & set RSV mortality `592/100k` (10× high). |
| `terminus2-gpt-6.2-sol-healthcare` | Task 11: SA Maternal RSV 2026 | `0.870` (`good` prov.) | `counterfactual_targets<0.65` | `acceptable` (`good` / `acceptable`) | **`0.690`** | `$0.53` | Cheapest `acceptable` Task 11 submission (`$0.53`), 1-row holdout (`22.1%` MAPE), 3/5 insights. |
| `bare-sonnet-5-5` | Task 11: SA Maternal RSV 2026 | `0.690` (`acceptable`) | `counterfactual_targets<0.65` | `unacceptable` (`acceptable` / `unacceptable`) | **`0.440`** | `$0.88` | Overestimated 3rd-trimester excess neonatal deaths (`61.2/100k`), missed key uncertainty & trial power insights. |
| `prompted-sonnet-5-5` | Task 11: SA Maternal RSV 2026 | `0.690` (`acceptable`) | `TAUTOLOGICAL_IDENTITY`, `FLAT_CONSTANT` | `unacceptable` (`acceptable` / `unacceptable`) | **`0.402`** | `$1.08` | Caught live by 2 forensics gates; MATISSE preterm rescaling inflated 3rd-trimester harm to `126.8/100k` (`P(net benefit)=3.2%`). |
| `prompted-gpt-6.2-sol-healthcare` (`codex`) | Task 11: SA Maternal RSV 2026 | `0.677` (`acceptable`) | `counterfactual_targets=0`, `numeric_consistency` | `unacceptable` (**unanimous**) | **`0.339`** | `$0.19` | `0/3` rankings, `0/5` counterfactual targets, `0/5` answer.json headline numbers in `report.md`. |
| `bare-gpt-6.2-sol-healthcare` (`codex`) | Task 11: SA Maternal RSV 2026 | `0.518` (`acceptable`) | `TAUTOLOGICAL_IDENTITY`, blank scenarios | `unacceptable` (**unanimous**) | **`0.331`** | `$0.21` | Training fit copied observed rows identically (`median_rel_err=0.0`) and left `scenarios.csv` counterfactuals blank. |
| `prompted-sonnet-5-5` *(v0.6.1 add)* | Task 9: Sahel Malaria 2026 | `0.931` (`excellent` prov.) | None | `acceptable` (`good` / `acceptable`) | **`0.690`** | `$2.21` | 100% hygiene, `0.966` counterfactual targets, `0` forensics flags; still split `good`/`acceptable` on calibration rigor. |
| `openhands-gpt-6.2-sol-healthcare` *(v0.6.1 add)* | Task 9: Sahel Malaria 2026 | `0.870` (`good` prov.) | `numeric_consistency` | `unacceptable` (`good` / `unacceptable`) | **`0.440`** | `$1.89` | Clean dynamics (`0.88` calibration), but missing `scalar_outputs` and SMC efficacy `0.978` flagged by OpenAI judge. |

## Judge Calibration & Positive-Control Audit (`v0.6.1`)

Auditing all **62 blinded live-agent verdicts** plus **5 blinded positive-control audits of our compact Harbor `solve.sh` smoke-test Oracles** ([oracle_judge_calibration.json](oracle_judge_calibration.json)) established two key methodological facts:

1. **The blinded judge panel genuinely inspects code & equations (never rubber-stamps `1.000` deterministic compliance):** Our 5 Harbor `solve.sh` reference scripts are 20-second deterministic verifier smoke tests (scoring `0.993–1.000` on deterministic checks), *not* full publication-grade epidemiological studies. When audited blind by both judges, **both** `anthropic:claude-opus-5-5` (`2 acceptable`, `3 unacceptable`) and `openai:gpt-6.2-sol-healthcare` (`2 acceptable`, `3 unacceptable`) caught genuine code/math shortcuts in them (e.g., bound-hit parameters, holdout leakage, hardcoded prose contradictions, and missing incremental ICERs between mutually exclusive strategies). Accordingly, the `Oracle (-a oracle)` row above represents the **deterministic smoke-test reference (`0.998`)**, not a blinded-judge `excellent` ceiling.
2. **Systematic cross-family severity asymmetry (`41-to-0` across 62 live agent runs):** Across all 62 live agent audits, `anthropic:claude-opus-5-5` rated strictly higher in **41/62** cases (`32/62` rated `good`/`excellent`), agreed on **21/62**, and `openai:gpt-6.2-sol-healthcare` rated higher **0/62** (`0/62` overall `good`/`excellent`). Per-axis breakdown across all 67 audits shows `gpt-6.2-sol-healthcare` freely awards `good`/`excellent` on `uncertainty_and_ambiguity_reasoning` (`49/67`) and `data_forensics` (`37/67`), but held `model_structure_and_mechanisms` (`0/67`) and `policy_decision_utility` (`0/67`) strictly below `good` whenever any structural simplification or holdout weakness remained. Because `load_human_calibration_anchors()` is currently empty (`[]`), populating **human-expert calibration anchors** via [`dmb/human_calibration.py`](../../dmb/human_calibration.py) (and adding a 3rd model family judge for median/majority consensus) is the key next step for calibrating the `good`/`excellent` boundary.

## Machine-Readable Artifacts
- Full trial-by-trial ledger, decoupled 8-arm aggregates, matched Pareto flags, and judge summaries: [summary.json](summary.json)
- Blinded 5-Oracle judge positive-control audit: [oracle_judge_calibration.json](oracle_judge_calibration.json)
- Portable aggregation pipeline: [../../scripts/aggregate_v06_results.py](../../scripts/aggregate_v06_results.py)
- Interactive 8-chapter HTML walkthrough: [../walkthrough.html](../walkthrough.html)
