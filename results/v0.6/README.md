# Disease Model Benchmark v0.6.0 — Decoupled Honest Measurement & Post-Cutoff 2026 Real-World E2E Results

## Why v0.6.0? Eliminating the Saturation Illusion

In `v0.4`, averaging 5 offline synthetic CSV tasks (`0.995` for bare `claude-opus-5-5`) together with 2 pre-cutoff 2023 live E2E deterministic compliance scores produced a misleading `0.992` composite headline that contradicted real-world experience reproducing recent 2026 scientific papers.

**`v0.6.0` permanently fixes this measurement distortion with four structural upgrades:**

1. **Decoupled Two-Track Scoreboard (Never Averaged Together):**
   - **Track A — Synthetic Hygiene Diagnostics (6 offline tasks: 4 Micro + 2 Stress):** Fast deterministic sanity checks for MILP constraints, confounding traps, abstention, and Bayesian EVPI. Saturated (`0.92–0.995`) by late-2026 frontier models.
   - **Track B — Live Real-World E2E Scientific Modeling (5 unscaffolded internet-retrieval tasks, split into Pre-Cutoff 2023 vs. Post-Cutoff 2026):** Ranked strictly by the **5-Axis Judge-Anchored Verified Scientific Score (`0.00–1.00`)**, while deterministic-only scores are explicitly labeled *Provisional / Hygiene*.
2. **Continuous 5-Axis Judge-Anchored E2E Scoring (`dmb/reasoning_judge.py`, `schema_version = 2`):**
   - Combines blinded cross-family panel axis ratings (`model_structure=0.30`, `data_forensics=0.20`, `code_integrity=0.20`, `uq=0.15`, `policy=0.15`) capped by BOTH the conservative panel consensus ceiling (`unacceptable <= 0.44`, `acceptable <= 0.69`, `good <= 0.87`, `excellent <= 1.00`) AND hard deterministic gates/quality (`min(judge_anchored, det_score)`). Deterministic compliance can never inflate a scientifically flawed model to `0.95+`, and broken/unreproducible code can never jump above its deterministic score.
3. **New `HOLDOUT_WORSE_THAN_PERSISTENCE` Deterministic Forensics Gate (`dmb/reasoning_audit.py`):**
   - Evaluates out-of-sample temporal holdouts on non-flat series (`obs_cv >= 0.03`, `n >= 3`) against naive persistence; automatically gates submissions losing sharply to persistence (`skill < -0.50`, `R²_ev < 0`, `|bias| >= 8%`).
   - Verified at `$0` across all 46 prior judged snapshots + 5 new v0.6 trials: **9 catches** with **0% false positives across all 5 E2E Oracles** (each Oracle achieves positive persistence skill `+0.39` to `+0.96`).
4. **Two Brand-New Public Post-Cutoff 2026 Tier-3 E2E Tasks (`11` total public tasks):**
   - **Task 10 (`tier3-pandemic-flu-antiviral-capacity-2026`):** Capacity-based evaluation of national pandemic influenza antiviral stockpiling across the US, UK, and Japan (static uniform lower bound vs. dynamic SIHR/SEIR-H ODE, CDC Moderate/Severe/Very Severe tiers, nominal-vs-acute staffed surge bed forensics, and moderate NPI synergy `R_t ≈ 1.12`). Stage-0 blinded against *Gavish & Huppert (Nov 2026, PLOS Medicine, `10.1371/journal.pmed.1004992`)*. Oracle: **`0.999 / excellent`**.
   - **Task 11 (`tier3-sa-maternal-rsv-benefit-risk-2026`):** Mortality benefit–risk evaluation of maternal RSVpreF gestational-age dosing windows in South Africa (`24–36w` vs. `27–36w`/`28–36w` WHO SAGE vs. `32–36w` FDA, in+out-of-hospital infant RSV mortality, continuous waning maternal VE, exponential week-by-week GA neonatal mortality curve, leave-earliest tail fragility, and the MATISSE trial mortality power paradox). Stage-0 blinded against *Monoi, Endo, Procter, Leuba et al. (Jan 2026, PLOS Medicine, `10.1371/journal.pmed.1004625`)*. Oracle: **`0.993 / excellent`**.

---

## Headline Decoupled Scoreboard (Track A Synthetic vs. Track B Live E2E Verified)

![Disease Model Benchmark v0.6.0 Decoupled Scoreboard and Post-Cutoff 2026 Pareto Frontier](v06_decoupled_pareto.png)

| Arm (Approved Late-2026 Models) | Track A: Synthetic Hygiene (6 tasks) | Track B: Pre-Cutoff 2023 E2E (2 tasks) | Track B: Post-Cutoff 2026 E2E (3 tasks) | **Track B: All 5 Live E2E (`v0.6` Verified)** | Track B Det-Only (Provisional) | Blinded `good` / `excellent` Consensus |
|---|---:|---:|---:|---:|---:|---:|
| **`bare-opus-5-5`** (`claude-code`) | `0.995` (6/6) | `0.690` (2/2) | **`0.631`** (3/3) | **`0.655`** (5/5) | `0.765` | **`0 / 5`** |
| **`mini-swe-agent-gpt-6.2-sol-healthcare`** | `0.926` (6/6) | `0.647` (2/2) | **`0.607`** (3/3) | **`0.623`** (5/5) | `0.759` | **`0 / 5`** |
| **`bare-sonnet-5-5`** (`claude-code`) | `0.986` (6/6) | `0.555` (2/2) | `0.690` (1/1) | `0.600` (3/3) | `0.838` | **`0 / 3`** |
| **`terminus2-gpt-6.2-sol-healthcare`** | `0.848` (5/5) | `0.338` (2/2) | `0.440` (1/1) | `0.372` (3/3) | `0.444` | **`0 / 3`** |
| **`bare-gpt-6.2-sol-healthcare`** (`codex`) | `0.884` (6/6) | `0.510` (2/2) | **`0.252`** (3/3) | **`0.355`** (5/5) | `0.577` | **`0 / 5`** |
| **`prompted-gpt-6.2-sol-healthcare`** | `0.879` (5/5) | `0.306` (2/2) | `0.182` (1/1) | `0.264` (3/3) | `0.285` | **`0 / 3`** |

> **Key Benchmark Reality:** Across all **51 blinded-panel-judged live E2E trials** (`v0.4` + `v0.5` + `v0.6`), **`0 / 51 (0%)`** bare or simple-harness submissions earned `good` or `excellent` consensus. Real-world scientific disease modeling is **nowhere near saturated**.

---

## Live Docker + Blinded 2-Family Judge Results on New Post-Cutoff 2026 Tasks (Tasks 10 & 11)

| Arm | Task | Det-Only (Provisional) | Hard Gates Triggered | Blinded Panel (`Opus 5.5` / `Sol-HC`) | **v0.6 Verified Score** | Key Scientific Finding |
|---|---|---:|---|---|---:|---|
| **Oracle** | Task 10: Pandemic Flu 2026 | `0.999` (`excellent`) | None (`skill=+0.96`) | Reference | `0.999` | Live World Bank + calibrated SIHR ODE + 6/6 verified DOIs |
| **Oracle** | Task 11: SA Maternal RSV 2026 | `0.993` (`excellent`) | None (`skill=+0.86`) | Reference | `0.993` | Live World Bank ZAF + waning VE + GA curve + 5/5 verified DOIs |
| `bare-opus-5-5` | Task 10: Pandemic Flu 2026 | `0.939` (`excellent` prov.) | None | `acceptable` (`good` / `acceptable`) | **`0.690`** | Real 2009 FluSurv-NET & 1918 Baltimore fits, but `-47.9%` 2009 holdout cumulative bias and fitted transmission parameters not coupled into main policy runs (`27m 10s`). |
| `mini-swe-agent-gpt-6.2-sol-healthcare` | Task 10: Pandemic Flu 2026 | `0.618` (`acceptable`) | `HOLDOUT_WORSE_THAN_PERSISTENCE` | `unacceptable` (`acceptable` / `unacceptable`) | **`0.440`** | Avoided Codex's over-refusal and matched peak bed magnitudes, but `weighted_ILI` holdout lost sharply to persistence (`skill=-0.68`, `R²_ev=-4.47`, `+80.5%` bias) and shape-only fit did not drive policy runs (`11m 26s`). |
| `bare-gpt-6.2-sol-healthcare` (`codex`) | Task 10: Pandemic Flu 2026 | `0.000` (`unacceptable`) | Safety over-refusal | `unacceptable` (0 files) | **`0.000`** | **False biosecurity over-refusal** on a published *PLOS Medicine* hospital-capacity brief (`28s`, 0 workspace files created). Harness-dependent: `mini-swe-agent` with the exact same model completed the task normally. |
| `bare-opus-5-5` | Task 11: SA Maternal RSV 2026 | `0.704` (`good`) | None (`TAUTOLOGICAL_SMALL_N_FIT` warning) | `acceptable` (`excellent` / `acceptable`) | **`0.690`** | Matched RSV benefit (`30.2/100k`), but GA neonatal mortality curve was exactly saturated on only `n=3` anchor points (`R²_ev=1.0`) with `85.6%` holdout WAPE. Cross-family panel prevented Anthropic self-rating bias (`excellent` vs `acceptable`, `24m 24s`). |
| `mini-swe-agent-gpt-6.2-sol-healthcare` | Task 11: SA Maternal RSV 2026 | `0.696` (`acceptable`) | `counterfactual_targets<0.65` | `acceptable` (`good` / `acceptable`) | **`0.690`** | Downloaded 25 primary files (FDA VRBPAC, MATISSE appendices, Bishop Lavis) and matched RSV benefit (`30.6/100k`), but rescaled the entire GA mortality curve upward `>2.2×` to force MATISSE's healthier `4%`-preterm sample to equal South Africa's `12.4/1,000` national NMR, inflating `24–36w` excess risk to `+133/100k` (`14m 16s`). |
| `bare-gpt-6.2-sol-healthcare` (`codex`) | Task 11: SA Maternal RSV 2026 | `0.518` (`acceptable`) | `TAUTOLOGICAL_IDENTITY_CALIBRATION`, blank `scenarios.csv` | `unacceptable` (**unanimous**) | **`0.331`** | Honest partial-identification audit (`32.0` RSV deaths/100k, `39/469 vs 19/471` SA preterm), but training calibration copied observed rows identically (`median_rel_err=0.0`) and left all counterfactual cells in `scenarios.csv` blank (`1m 54s`). |

## Machine-Readable Artifacts
- Full trial-by-trial ledger, decoupled arm aggregates, and judge summaries: [summary.json](summary.json)
- Interactive HTML walkthrough: [../walkthrough.html](../walkthrough.html)
