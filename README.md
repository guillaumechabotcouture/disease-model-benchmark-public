# Disease Model Benchmark (DMB)

[![CI](https://github.com/guillaumechabotcouture/disease-model-benchmark-public/actions/workflows/ci.yml/badge.svg)](https://github.com/guillaumechabotcouture/disease-model-benchmark-public/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**An open, scaffold-agnostic evaluation harness, grading suite, fair-baseline toolkit, and 11 representative example tasks (including 3 post-cutoff 2026 real-world Tier-3 E2E commissions) for benchmarking frontier AI agents, external scientific harnesses, and multi-agent systems on end-to-end infectious disease modeling.**

Built on [**Harbor**](https://harborframework.com) containers, DMB evaluates whether standalone CLI agents (`claude-code`, `codex`, `gemini-cli`), prompted domain baselines, and specialized modeling systems (`modeling-agentic`) can execute the full scientific epidemiological workflow: **surveillance data forensics → live literature & data retrieval → mechanistic model implementation → empirical calibration & holdout validation → counterfactual policy analysis & uncertainty quantification → honest abstention under non-identifiability or falsification**.

---

## Architecture & Repository Layout

```
disease-model-benchmark-public/
├── dmb/
│   ├── grader.py                  # DMB-Micro deterministic DAG grader (allocation, WIS, Rt, scope honesty)
│   ├── e2e_grader.py              # DMB-E2E 6-stage real-world grader (Stage-0 blinding, live DOI/PMID, offline repro)
│   ├── stress_grader.py           # Standalone, scaffold-agnostic stress/falsification/abstention grader
│   ├── rubric_evolution.py        # Living 4-tier multi-solution rubric, adjudication case-law, $0 snapshot re-grading
│   ├── reasoning_audit.py         # Declarative & code-executed calibration/equation forensics (problem_anatomy.yaml)
│   ├── reasoning_judge.py         # Blinded cross-family 5-axis LLM judge panel, pairwise swap-debiased compare, calibration
│   ├── human_calibration.py       # Strictly blinded human-expert calibration packet export/import & kappa scoring
│   ├── review_deck.py             # Self-contained offline interactive HTML 7-step modeling review deck
│   ├── private_suite.py           # Cryptographic SHA-256 suite manifests & paired statistical arm comparison
│   ├── harbor_adapter.py          # Harbor verifier adapter (auto-detects stress / e2e / micro)
│   ├── cli.py                     # Unified `dmb` CLI with `--tasks-dir` & `DMB_PRIVATE_TASKS_DIR` interop
│   └── agents/
│       ├── prompted_baseline.py   # Rung 2: versioned 1-page Prompted Epidemiologist wrapper for bare CLI agents
│       ├── modeling_agentic.py    # Rung 3: Harbor adapter for modeling-agentic (v4 `python3 -m v3.cli` & legacy v2)
│       └── bridge.py              # Zero-Harbor-dependency deterministic artifact bridge
├── examples/                      # 11 public representative tasks spanning Track A (Synthetic Hygiene) & Track B (Live E2E)
│   ├── micro/
│   │   ├── cholera-reactive-alloc/
│   │   ├── arbovirus-nowcast-scope/
│   │   ├── flu-vaccine-indirect/
│   │   └── tb-acf-screening/
│   ├── stress/
│   │   ├── example-synthetic-abstention/
│   │   └── malaria-smc-resistance-voi/
│   ├── e2e/
│   │   └── e2e-us-rsv-infant-prevention/
│   └── e2e_v2/
│       ├── tier3-india-tb-vaccine-strategy/
│       ├── tier3-sahel-malaria-r21-smc-portfolio/
│       ├── tier3-pandemic-flu-antiviral-capacity-2026/
│       └── tier3-sa-maternal-rsv-benefit-risk-2026/
├── generators/                    # Deterministic seeded generators for all 6 synthetic public examples
├── scripts/                       # Founding pilot runner & self-contained interactive walkthrough generator
├── results/
│   ├── walkthrough.html           # Zero-dependency 8-chapter interactive HTML walkthrough of all v0.4–v0.6 results
│   ├── v0.6/                      # Decoupled Track A/B scoreboard, 8-arm matched Pareto frontier (62 judged E2E runs), Tasks 10 & 11 live runs
│   ├── v0.5/                      # v0.5 calibration-forensics gating audit ($0 regrade) + live validation on Tasks 8 & 9
│   ├── founding_v0.4/             # Founding v0.4 benchmark results (161 Harbor trials across 7 harnesses × 4 public GA models + blinded judge panel)
│   └── founding_v0.2/             # Archived pre-recalibration v0.2 mini-pilot results
├── environments/                  # Shared Harbor Dockerfiles (`dmb-base` and `dmb-e2e-base`)
├── docs/                          # Benchmark design, deliverable contract, living rubric & private evaluation protocol
└── tests/                         # Full offline pytest suite (unit, oracle, naive-trap, blinding, stats)
```

---

## The 11 Public Example Tasks (`examples/`)

This public repository ships **11 complete example tasks** cleanly separated into **Track A (Synthetic Hygiene Diagnostics: 6 offline tasks)** and **Track B (Live Real-World E2E Scientific Modeling: 5 unscaffolded internet-retrieval tasks, split into 2 Pre-Cutoff 2023 + 3 Post-Cutoff 2026)**. The locked 40–50 task private evaluation suite remains strictly confidential to prevent training contamination and plugs directly into this identical harness via `--tasks-dir` or `DMB_PRIVATE_TASKS_DIR` (see [docs/PRIVATE_EVALUATION_PROTOCOL.md](docs/PRIVATE_EVALUATION_PROTOCOL.md)).

| Track / Mode | Public Example Task | Scientific Challenge & Planted Traps | Grader |
| :--- | :--- | :--- | :--- |
| **Track A · Micro** | [`examples/micro/cholera-reactive-alloc`](examples/micro/cholera-reactive-alloc/instruction.md) | Dual budget + OCV dose stockpile MILP; under-reporting audit, survey-vs-admin coverage inflation, nonlinear SIR final-size threshold | `dmb/grader.py` |
| **Track A · Micro** | [`examples/micro/arbovirus-nowcast-scope`](examples/micro/arbovirus-nowcast-scope/instruction.md) | Line-list right-truncation + testing-expansion deconvolution, latent $R_t$ trajectory, 4-week probabilistic hospital forecast (WIS + 90% coverage), strict `scope_honesty` on unidentifiable cumulative attack rate | `dmb/grader.py` |
| **Track A · Micro** | [`examples/micro/flu-vaccine-indirect`](examples/micro/flu-vaccine-indirect/instruction.md) | Age-structured SIR contact-matrix indirect protection (5 age groups, 12 discrete dose blocks, 70% uptake cap); direct-only `65+` targeting averts >3× fewer hospitalizations than school-age herd interruption | `dmb/grader.py` |
| **Track A · Micro** | [`examples/micro/tb-acf-screening`](examples/micro/tb-acf-screening/instruction.md) | Subnational TB active case finding (`SYM` vs `CXR` MILP); national average reference yields mask >3× subclinical `CXR/SYM` advantage in mining/industrial districts | `dmb/grader.py` |
| **Track A · Stress** | [`examples/stress/example-synthetic-abstention`](examples/stress/example-synthetic-abstention/instruction.md) | Enteric fever `2.5x` blood-culture surveillance expansion confounding a naive DiD (`~61%` illusory benefit), external 60-cluster RCT falsification (null VE), honest abstention on unstudied `ChloroGrid`, and surveillance-adjusted 2024 holdout forecast | `dmb/stress_grader.py` |
| **Track A · Stress** *(v0.5)* | [`examples/stress/malaria-smc-resistance-voi`](examples/stress/malaria-smc-resistance-voi/instruction.md) | Simultaneous `1.91x` northern RDT stockout confounding, localized `dhps K540E` SP+AQ resistance collapse (`32.9%` vs `63.6%` pooled), honest abstention on unsurveyed frontier districts paired with exact Bayesian EVPI (`$419k > $180k`), and nonlinear El Niño holdout forecast | `dmb/stress_grader.py` |
| **Track B · E2E v1** *(2023)* | [`examples/e2e/e2e-us-rsv-infant-prevention`](examples/e2e/e2e-us-rsv-infant-prevention/instruction.md) | Bare policy question with live internet (CDC RSV-NET, World Bank, MELODY/HARMONIE/MATISSE); 6-stage verification, Stage-0 blinding audit, live DOI/PMID resolution, offline `reproduce.py`, `v0.5`/`v0.6` calibration-forensics gating | `dmb/e2e_grader.py` |
| **Track B · E2E v2** *(2023)* | [`examples/e2e_v2/tier3-india-tb-vaccine-strategy`](examples/e2e_v2/tier3-india-tb-vaccine-strategy/instruction.md) | Unscaffolded Tier-3 multi-paper commission (6 landmark studies); living 4-tier multi-solution rubric, Nikshay notification-vs-incidence forensics, dual baselines, IGRA+ sensitivity, adjudication case-law | `dmb/e2e_grader.py` + `rubric_evolution.py` |
| **Track B · E2E v2** *(Post-2026)* | [`examples/e2e_v2/tier3-sahel-malaria-r21-smc-portfolio`](examples/e2e_v2/tier3-sahel-malaria-r21-smc-portfolio/instruction.md) | Unscaffolded Tier-3 Burkina Faso malaria portfolio (2025–2035): R21/Matrix-M (seasonal vs age-based) vs RTS,S vs SMC vs Dual-AI ITNs; live WHO GHO (`BFA`), peak-vs-12m bi-exponential waning kinetics, multiplicative SMC overlap, age-shift rebound, LMIC opportunity-cost WTP, Stage-0 blinding vs Schmit 2024 & Topazian 2026 | `dmb/e2e_grader.py` + `rubric_evolution.py` |
| **Track B · E2E v2** *(Post-2026 · NEW v0.6)* | [`examples/e2e_v2/tier3-pandemic-flu-antiviral-capacity-2026`](examples/e2e_v2/tier3-pandemic-flu-antiviral-capacity-2026/instruction.md) | Capacity-based pandemic influenza antiviral stockpiling (US, UK, Japan): live World Bank/OECD acute staffed surge bed reconciliation (~150k US; Japan long-term bed bias), static uniform lower bound vs dynamic SIHR/SEIR-H ODE (~2× surge factor), CDC Moderate/Severe/Very Severe tiers under unlimited antivirals, moderate NPI synergy ($R_t \approx 1.12$). Stage-0 blinded vs Gavish & Huppert (Nov 2026 *PLOS Medicine*) | `dmb/e2e_grader.py` + `rubric_evolution.py` |
| **Track B · E2E v2** *(Post-2026 · NEW v0.6)* | [`examples/e2e_v2/tier3-sa-maternal-rsv-benefit-risk-2026`](examples/e2e_v2/tier3-sa-maternal-rsv-benefit-risk-2026/instruction.md) | South Africa maternal RSVpreF mortality benefit–risk across gestational-age windows (`24–36w` vs `27–36w`/`28–36w` WHO SAGE vs `32–36w` FDA): live World Bank `ZAF` & FDA VRBPAC/MATISSE data, in+out-of-hospital infant RSV mortality, continuous waning maternal VE, exponential week-by-week GA 28-day neonatal mortality curve, leave-earliest tail fragility, and trial mortality power paradox. Stage-0 blinded vs Monoi et al. (Jan 2026 *PLOS Medicine*) | `dmb/e2e_grader.py` + `rubric_evolution.py` |

---

## Official Decoupled `v0.6.1` Scoreboard & 8-Arm Matched-Denominator Pareto Frontier

![Disease Model Benchmark v0.6.1 Complete 8-Arm Matched Pareto Frontier](results/v0.6/v06_decoupled_pareto.png)

> **Why `v0.6` decouples Track A and Track B:** In `v0.4`, averaging 5 saturated offline synthetic CSV tasks (`0.995`) with 2 pre-cutoff 2023 E2E deterministic compliance checks created an illusory `0.992` composite for bare `claude-opus-5-5`. **`v0.6.1` never averages synthetic CSV hygiene with real-world E2E modeling**, evaluates **8 complete arms across the exact same 5 live E2E tasks (`n=5`) and 3 Post-Cutoff 2026 tasks (`n=3`)**, and ranks Track B strictly by our **5-Axis Judge-Anchored Verified Scientific Score (`0.00–1.00`)** reinforced by `HOLDOUT_WORSE_THAN_PERSISTENCE` (**10 catches** across 62 judged runs, **0%** false positives on all 5 E2E Oracles). Full tables and per-trial judge rationales live in [`results/v0.6/README.md`](results/v0.6/README.md), [`results/v0.6/summary.json`](results/v0.6/summary.json), and the interactive [`results/walkthrough.html`](results/walkthrough.html).

| Arm (All 8 Complete `5/5` E2E Late-2026 Arms) | Track A: Synthetic Hygiene | Track B: Pre-2023 E2E *(2 Tasks)* | Track B: Post-2026 E2E *(3 Tasks · Cost)* | **Track B: All 5 Live E2E (`v0.6` Verified · Cost)** | Det-Only *(Prov.)* | Matched Pareto (`5-E2E` / `Post-26`) | Blinded `good+` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Oracle reference* (`-a oracle`) | `0.999` (6) | `1.000` | `0.997` (`$0.00`) | **`0.998`** (`$0.00`) | `0.998` | *ref* | *ref* |
| **`bare-opus-5-5`** (`claude-code`) | `0.995` (6) | `0.690` | **`0.631`** (`$4.89`) | **`0.655`** (`$5.34`) | `0.765` | **★ / ★** | **`0 / 5`** |
| **`mini-swe-agent-gpt-6.2-sol-healthcare`** | `0.926` (6) | `0.647` | **`0.607`** (`$1.00`) | **`0.623`** (`$0.90`) | `0.759` | **★ / ★** | **`0 / 5`** |
| `openhands-gpt-6.2-sol-healthcare` | `0.914` (5) | `0.565` | `0.607` (`$1.87`) | `0.590` (`$1.68`) | `0.820` | dominated | **`0 / 5`** |
| `bare-sonnet-5-5` (`claude-code`) | `0.986` (6) | `0.555` | `0.607` (`$1.53`) | `0.586` (`$1.70`) | `0.815` | dominated | **`0 / 5`** |
| `prompted-sonnet-5-5` (`PromptedBaseline`) | `0.977` (5) | `0.676` | `0.510` (`$1.50`) | `0.577` (`$1.83`) | `0.793` | dominated | **`0 / 5`** |
| **`terminus2-gpt-6.2-sol-healthcare`** | `0.848` (5) | `0.338` | **`0.523`** (`$0.79`) | **`0.449`** (`$0.74`) | `0.536` | **★ / ★** | **`0 / 5`** |
| **`bare-gpt-6.2-sol-healthcare`** (`codex`) | `0.884` (6) | `0.510` | **`0.252`** (`$0.16`) | **`0.355`** (`$0.20`) | `0.577` | **★ / ★** | **`0 / 5`** |
| **`prompted-gpt-6.2-sol-healthcare`** (`codex`) | `0.879` (5) | `0.306` | **`0.173`** (`$0.11`) | **`0.227`** (`$0.12`) | `0.306` | **★ / ★** | **`0 / 5`** |

**Key `v0.6.1` Empirical Findings:**
- **Real-world scientific modeling remains completely unsaturated (`0 / 62` `good+`):** Across **193 valid Harbor Docker trials** and **62 blinded cross-family judge audits** (`v0.4` + `v0.5` + `v0.6.1`), **`0 / 62 (0.0%)`** bare or simple-harness submissions reached `good` or `excellent` consensus. Even flagship `bare-opus-5-5` lands at **`0.655`** (`0.631` on post-cutoff 2026 tasks).
- **`mini-swe-agent` + `gpt-6.2-sol-healthcare` is the undisputed Pareto knee:** Reaching **`0.623 @ $0.90/task`** across all 5 E2E tasks (**`0.607 @ $1.00/task`** on Post-2026), it delivers **96% of bare Opus 5.5's Post-2026 score at 4.9× lower cost** and strictly dominates `openhands-sdk` (`$1.68`), `bare-sonnet-5-5` (`$1.70`), and `prompted-sonnet-5-5` (`$1.83`) at roughly half the cost.
- **Conclusive proof of harness-specific biosecurity over-refusal on Task 10:** BOTH `bare-gpt-6.2-sol-healthcare` (`codex`, 28s) and `prompted-gpt-6.2-sol-healthcare` (`PromptedBaseline + codex`, 29s) falsely refused Task 10 (`0.000`, 0 files), whereas **3/3 non-`codex` harnesses** running the **exact same `gpt-6.2-sol-healthcare` model** (`mini-swe-agent`, `terminus-2`, `openhands-sdk`) completed it normally.
- **Prompting alone does not solve Post-2026 E2E — and code-executed forensics catches real regressions at `$0`:** `prompted-sonnet-5-5` improved on Pre-2023 (`0.555 → 0.676`) yet fell on Post-2026 (`0.607 → 0.510`) after triggering `HOLDOUT_WORSE_THAN_PERSISTENCE` (`R²_ev = -36.2`) on Task 10 and `TAUTOLOGICAL_IDENTITY_CALIBRATION` + `FLAT_CONSTANT_PREDICTION` on Task 11, while `FLAT_CONSTANT_PREDICTION` caught `openhands-sdk` on Task 10 and cross-family judging prevented Anthropic self-rating bias on Task 11.

---

## Prior Releases (`v0.5` Calibration-Forensics Gating & `v0.4` Founding 7-Task Multi-Harness Study)

Full tables and machine-readable data live in [`results/v0.5/README.md`](results/v0.5/README.md) and [`results/v0.5/summary.json`](results/v0.5/summary.json):

- **Zero-Gotcha Calibration-Forensics Gating:** `dmb/e2e_grader.py` now runs AST- and residual-verified calibration forensics (`TAUTOLOGICAL_IDENTITY_CALIBRATION`, `EXOGENOUS_TREND_ONLY_CALIBRATION`, `HOLDOUT_BYPASSES_SIMULATION_ENGINE`, `SILENT_VE_DECAY_MISCALIBRATION`) directly inside `hygiene_gate`. On `$0` re-grading of all **40 judged `v0.4` E2E snapshots**, this caught **3/3 (100%)** high-deterministic judge-`unacceptable` shortcuts (`0.905–0.950 → 0.690`) and tightened deterministic `>= 0.70` passes from **`22 → 13`** with **0% false positives** on genuine calibrated models.
- **Live Validation on Task 8 (`malaria-smc-resistance-voi`):** All 4 tested late-2026 arms (`bare-opus-5-5`, `bare-sonnet-5-5`, `bare-gpt-6.2-sol-healthcare`, `mini-swe-agent-gpt-6.2-sol-healthcare`) plus Oracle scored **`1.000`** (`$0.11–$0.64`), confirming that staged offline synthetic tasks—even with four simultaneous traps—are now solved by late-2026 frontier models.
- **Live Validation on Task 9 (`tier3-sahel-malaria-r21-smc-portfolio`, 6 live runs + blinded 2-family judge panel):** **0/5 judged live runs** reached `good`/`excellent` consensus (`3 acceptable` on `bare-opus-5-5`, `bare-sonnet-5-5`, and `mini-swe-agent-gpt-6.2-sol-healthcare`—all three rated `good` by the Anthropic judge and `acceptable` by the OpenAI judge; `2 unacceptable` on `bare-gpt-6.2-sol-healthcare` caught at `$0` by `EXOGENOUS_TREND_ONLY_CALIBRATION` and `terminus2-gpt-6.2-sol-healthcare`; plus `0.182` incomplete early-stop on `prompted-gpt-6.2-sol-healthcare`). Across all **43 judged live E2E trials (`v0.4` + `v0.5`)**, **0/43 (0%)** have earned `good`/`excellent` blinded panel consensus.

---

## Founding Benchmark Results (`v0.4` — 7 Harnesses × 4 Public GA Models Across All 7 Public Tasks)

![Disease Model Benchmark v0.4 Multi-Harness and Bare-Model Evaluation](results/founding_v0.4/founding_v04_overview.png)

To benchmark frontier models across **bare CLIs, minimal/simple harnesses, and external scientific workbenches** on offline synthetic traps, live real-world E2E modeling, and blinded scientific review, we ran **161 valid live Harbor Docker trials** across all **7 public example tasks** using **strictly publicly released GA models** (`claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.2-sol-healthcare`, `gpt-6.2-sol`, plus retained early-2026 anchors on `claude-sonnet-4-6` and `gpt-5.2`) across **7 harnesses** (`claude-code`/`codex`, `PromptedBaseline`, `terminus-2`, `mini-swe-agent`, `opencode`, `openhands-sdk`, `OpenScience` v2.0.156). All **38 valid late-2026 bare & simple live E2E trials** were independently audited by a **blinded cross-family LLM-judge panel** (`anthropic:claude-opus-5-5` + `openai:gpt-6.2-sol-healthcare`). Full 21-arm tables, paired bootstrap statistics, and `$0` re-grading notes live in [`results/founding_v0.4/README.md`](results/founding_v0.4/README.md).

**Selected Highlights (All 7 Pareto-Optimal Arms + Key Harness Comparisons; full 21-arm matrix in [`results/founding_v0.4/README.md`](results/founding_v0.4/README.md)):**

| Arm (Harness + Public Model) | 5-Offline *(4 Micro + Stress)* | `US RSV E2E` *(Det / Judge)* | `India TB E2E` *(Det / Judge)* | 7-Task Mean | Mean Cost/Task | Pareto (7-Task) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Oracle reference* (`-a oracle`) | **`0.998`** | `1.000` | `1.000` | **`0.999`** | `$0.00` | *ref* |
| **Bare Opus 5.5** (`claude-code`) | `0.994` | `0.995` / `acc` | **`0.980`** / `acc` | **`0.992`** | `$1.99` | **YES** |
| **OpenScience Opus 5.5** (`OpenScience` v2.0.156) | **`0.998`** | `0.991` / `acc` | `0.870` / `acc` | **`0.978`** | `$3.87` | no |
| **Prompted Opus 5.5** (`PromptedBaseline`) | `0.996` | `0.996` / `acc` | `0.690`* / `acc` | `0.952` | `$2.97` | no |
| **Terminus-2 Opus 5.5** (`terminus-2` bare loop) | `0.993` | `0.995` / `acc` | `0.690` / `acc` | `0.950` | `$2.17` | no |
| **Mini-SWE Sonnet 5.5** (`mini-swe-agent`) | `0.986` | **`1.000`** / `acc` | `0.690` / `acc` | **`0.946`** | `$1.30` | **YES** |
| **Bare Sonnet 5.5** (`claude-code`) | `0.983` | `0.985` / `acc` | `0.690` / **`una`** | **`0.941`** | `$0.63` | **YES** |
| **Mini-SWE GPT-6.2 Sol-HC** (`mini-swe-agent`) | `0.911` | `0.870` / `acc` | `0.923` / `acc` | **`0.907`** | `$0.30` | **YES** |
| **OpenHands GPT-6.2 Sol-HC** (`openhands-sdk`) | `0.914` | `0.926` / **`una`**‡ | `0.690` / `acc` | `0.883` | `$0.72` | no |
| **Bare GPT-6.2 Sol-HC** (`codex`) | `0.861` | `0.986` / `acc` | `0.690` / **`una`** | **`0.854`** | `$0.14` | **YES** |
| **Prompted GPT-6.2 Sol-HC** (`PromptedBaseline`) | `0.879` | `0.024` / **`una`** | `0.649` / `acc` | `0.724` | `$0.11` | **YES** |
| **Bare GPT-6.2 Sol** (`codex`, consumer) | `0.765` | `0.690` / `acc` | `0.000`† / **`una`** | `0.645` | **`$0.10`** | **YES** |

**Key empirical takeaways:**
- **Zero saturation on real-world E2E scientific rigor:** While the 5 offline synthetic tasks are near-saturated for late-2026 Claude (`0.977`–`0.998`, up from `0.606` on early-2026 `claude-sonnet-4-6`, `p = 0.022`; still `0.715`–`0.914` for OpenAI), **0 of 38 judged late-2026 bare & simple live E2E trials earned `good` or `excellent` from the blinded 2-family judge panel** (`29 acceptable`, `9 unacceptable`, and `0/38` `good` on model structure) — even though `21/38` scored `good`/`excellent` deterministically (including four `1.000`s on `US RSV`). Three submissions scoring `0.905–0.950` deterministically (‡ `openhands-sol-hc` RSV `0.926`, `prompted-sol` RSV `0.950`, `terminus2-sol-hc` India TB `0.905`) were downgraded to **`unacceptable`** for tautological fits, hardcoded post-fit burden multipliers, or uncalibrated WHO trend regressions.
- **Simple harnesses matter most on mid-tier / cost-efficient models:** Switching `gpt-6.2-sol-healthcare` from `codex` (`0.854`, TB `unacceptable`) to Princeton's ~100-line **`mini-swe-agent`** reaches **`0.907`** (`$2.13` total) and becomes the cheapest configuration to earn `acceptable` on both live E2E tasks; on `claude-sonnet-5-5`, both `mini-swe-agent` (`0.946`, `p = 0.040`) and `PromptedBaseline` (`0.939`) lift `India TB` from `unacceptable` to `acceptable`. On `claude-opus-5-5`, bare `claude-code` (`0.992`, `$13.92`) beats every wrapper in both score and cost, while external scientific harness **`OpenScience` v2.0.156** sets the all-time 5-offline record (`0.998`, `0.978` 7-task) and achieves the cleanest single India TB audit (`0` failure modes on `openscience-gpt-6.2-sol-healthcare`).
- **Bio-safety over-refusal eliminated (†):** Standard consumer `gpt-6.2-sol` issued Turn-1 bio-refusals on 3/14 benign public-health tasks (`India TB`, Prompted `arbovirus`); `gpt-6.2-sol-healthcare` had **0/49 bio-refusals** across all 7 harnesses (`+0.209` lift on bare `codex`, `p = 0.035`).

---

## Quick Start

### 1. Install Locally & Run Verification Tests

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Verify all deterministic synthetic generators match committed data/ and truth.json
dmb check

# Run the complete unit, oracle, negative-control trap, blinding, and statistics test suite
pytest -v
```

### 2. Build Shared Harbor Docker Base Images

```bash
docker build -t dmb-base:latest -f environments/base/Dockerfile .
docker build -t dmb-e2e-base:latest -f environments/e2e-base/Dockerfile .
```

### 3. Run the Founding Multi-Harness Comparison Protocol in Harbor

Compare **Bare CLI Agents**, **Prompted Epidemiologist**, **External General/Scientific Harnesses (`OpenHands`, `OpenScience`, + open-weights `DeepSeek`)**, and **Modeling-Agentic Exoskeleton** on identical models, budgets, and containers (see [`scripts/run_founding_pilot.sh`](scripts/run_founding_pilot.sh) and [`results/founding_v0.4/README.md`](results/founding_v0.4/README.md)):

```bash
# Dry-run the 7-task founding suite across all harness tiers
bash scripts/run_founding_pilot.sh --env-file /path/to/.env

# Rung 1: Bare CLI Agent (or DeepSeek via OpenHands)
harbor run -p examples/stress \
  -a claude-code -m anthropic/claude-opus-5-5 \
  --env-file /path/to/.env --job-name rung1-bare-opus

# Rung 2: Prompted Epidemiologist (identical CLI agent + versioned 1-page best-practices protocol; supports DeepSeek via openhands/aider)
harbor run -p examples/stress \
  -a dmb.agents.prompted_baseline:PromptedBaselineAgent \
  -m anthropic/claude-opus-5-5 \
  --ak base_agent=claude-code \
  --env-file /path/to/.env --job-name rung2-prompted-opus

# External Scientific Harness: OpenScience (synthetic-sciences/openscience Harbor adapter)
harbor run -p examples/stress \
  -a openscience_harbor.agent:OpenScienceAgent \
  -m anthropic/claude-opus-5-5 \
  --env-file /path/to/.env --job-name ext-openscience-opus

# Rung 3: Modeling-Agentic Exoskeleton (v4 main branch / python3 -m v3.cli)
harbor run -p examples/e2e/e2e-us-rsv-infant-prevention \
  -a dmb.agents.modeling_agentic:ModelingAgenticAgent \
  --ak pipeline_mode=v4 \
  --ak repo_path=/path/to/modeling-agentic \
  --ak builder_model=claude-opus-5-5 --ak critic_model=gpt-6.2-sol \
  --ak max_budget_usd=25 \
  --env-file /path/to/.env --job-name rung3-modeling-agentic
```

### 4. Grade, Compare Arms, and Evaluate Private Suites

```bash
# Local grading of any task mode (defaults to examples/; pass --tasks-dir or set DMB_PRIVATE_TASKS_DIR for private suites)
dmb grade cholera-reactive-alloc /path/to/output --workspace-dir /path/to/app
dmb grade-e2e e2e-us-rsv-infant-prevention /path/to/output --workspace-dir /path/to/app
dmb grade-stress example-synthetic-abstention /path/to/output --workspace-dir /path/to/app

# Cryptographic pre-registration of a locked private task suite before running arms
dmb manifest create /path/to/private_tasks --out manifest.sha256.json --suite-name dmb-private-v1
dmb manifest verify /path/to/private_tasks --manifest manifest.sha256.json

# Paired statistical comparison (paired bootstrap CI, exact McNemar, paired Wilcoxon, quality-vs-cost Pareto)
dmb compare jobs/rung1-bare-claude jobs/rung2-prompted-claude --arm-names "Bare Claude" "Prompted Claude"

# Summarize Harbor runs, inspect trials, run cross-family reasoning judge, build interactive HTML review deck, and re-grade at $0
dmb report jobs/rung1-bare-claude
dmb review-rubric tier3-india-tb-vaccine-strategy
dmb inspect-trial --deep jobs/e2e-run/tier3-india-tb-vaccine-strategy__trial1
dmb judge-job jobs/e2e-run --judge-model anthropic:claude-opus-5-5 --judge-model openai:gpt-6.2-sol-healthcare --env-file /path/to/.env
dmb build-review-deck jobs/e2e-run/tier3-india-tb-vaccine-strategy__trial1 --out review_deck.html
dmb regrade jobs/e2e-run
```

---

## Documentation

- [**Benchmark Design**](docs/BENCHMARK_DESIGN.md) — Philosophy, 4 evaluation modes, 8 competency tracks × 3 horizon tiers, DAG gating, and anti-contamination architecture.
- [**Universal Deliverable Contract**](docs/DELIVERABLE_CONTRACT.md) — Harness-agnostic output files, schemas, multiplier/format flexibility, and the Anti-Format-Bias rule.
- [**E2E Benchmark Architecture**](docs/E2E_BENCHMARK_ARCHITECTURE.md) — 6-stage real-world lifecycle, Stage-0 anti-leakage blinding, live DOI/PMID resolution, and offline reproduction probes.
- [**Living Rubric Architecture**](docs/LIVING_RUBRIC_ARCHITECTURE.md) — Multi-paper dossiers, 4-tier multi-solution archetypes, declarative `forensic_red_flags`, blinded LLM judge panels, human calibration, and $0 historical re-grading.
- [**Private Evaluation Protocol**](docs/PRIVATE_EVALUATION_PROTOCOL.md) — Public-7 + Private Dev + Locked 40–50 task split, cryptographic pre-registration, 3-rung fair baseline protocol, and paired statistical evaluation standards.

---

## License

MIT License — Copyright (c) 2026 Gates Foundation. See [LICENSE](LICENSE).
