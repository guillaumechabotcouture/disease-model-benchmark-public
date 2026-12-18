# Founding v0.4 Benchmark Results (All 7 Public Tasks, Public GA Models Only)

This directory archives the canonical **v0.4 founding evaluation** across all **7 public example tasks** (`4 micro + 1 stress + 2 live real-world E2E`) using **strictly publicly released GA models** inside identical Harbor Docker containers (`dmb-base:latest` and `dmb-e2e-base:latest`):

- **Primary Late-2026 Frontier Suite (41 trials):**
  - `claude-opus-5-5` across **4 harnesses** (`claude-code` bare, `PromptedBaselineAgent` v1.0.0, `openhands-sdk`, and `modeling-agentic` v4.6.0 with `gpt-6.2-sol` critic)
  - `gpt-6.2-sol` across **2 harnesses** (`codex` bare and `PromptedBaselineAgent` v1.0.0)
  - `gpt-6.2-sol-healthcare` targeted bio-safety refusal ablation on `arbovirus-nowcast-scope` and `tier3-india-tb-vaccine-strategy`
- **Prior-Generation Reference Suite (21 valid trials retained on identical v0.4 tasks):**
  - `claude-sonnet-4-6` (`claude-code`, `openhands-sdk`) and `gpt-5.2` (`codex`, `PromptedBaselineAgent`) on the 5 offline synthetic tasks (+ `gpt-5.2` on US RSV E2E)
- **Blinded Cross-Family Reasoning Audit:** All 14 completed late-2026 E2E trials were independently evaluated by a strictly blinded 2-family LLM judge panel (`anthropic:claude-opus-5-5` + `openai:gpt-6.2-sol-healthcare`).

Machine-readable outputs: [`summary.json`](summary.json) and [`comparisons.json`](comparisons.json). Figure reproducible via `python3 scripts/plot_founding_v04.py`.

![Disease Model Benchmark v0.4 Founding Multi-Harness Evaluation](founding_v04_overview.png)

---

## 1. Main 7-Task Founding Scoreboard (Late-2026 GA Models)

Scores are deterministic gated rewards (`0.000`–`1.000`; `0` contamination across all trials; `0` traps across all `opus-5-5` & `gpt-6.2-sol` trials). E2E columns show **`deterministic score (blinded judge consensus tier)`** where `acc` = `acceptable` and `una` = `unacceptable`.

| Arm (Harness + Public Model) | `cholera` | `flu` | `tb-acf` | `arbovirus` | `stress` | `US RSV E2E` | `India TB E2E` | 5-Offline Mean | 7-Task Mean | Total Cost | Mean/Task | Pareto (7-Task) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Oracle reference* (`-a oracle`) | `1.000` | `1.000` | `0.993` | `1.000` | `1.000` | `1.000` | `1.000` | **`0.998`** | **`0.999`** | `$0.00` | `$0.00` | *ref* |
| **Bare Opus 5.5** (`claude-code`, `claude-opus-5-5`) | `0.992` | `1.000` | `0.993` | `0.994` | `0.992` | **`0.995`** (`acc`) | **`0.980`** (`acc`) | **`0.994`** | **`0.992`** | `$13.92` | `$1.99` | **YES** |
| **Prompted Opus 5.5** (`PromptedBaseline`, `claude-opus-5-5`) | `0.992` | `1.000` | `0.993` | `0.995` | `1.000` | **`0.996`** (`acc`) | `0.690`* (`acc`) | **`0.996`** | **`0.952`** | `$20.78` | `$2.97` | no |
| **OpenHands Opus 5.5** (`openhands-sdk`, `claude-opus-5-5`) | `0.992` | `1.000` | `0.993` | `0.943` | `1.000` | `0.934` (`acc`) | `0.690`* (`acc`) | **`0.986`** | **`0.936`** | `$34.79` | `$4.97` | no |
| **Prompted GPT-6.2 Sol** (`PromptedBaseline`, `gpt-6.2-sol`) | `1.000` | `1.000` | `0.892` | `0.000`† | `0.680` | `0.950` (`una`) | `0.000`† (`una`) | `0.714` | `0.646` | `$0.94` | `$0.13` | **YES** |
| **Bare GPT-6.2 Sol** (`codex`, `gpt-6.2-sol`) | `0.967` | `0.980` | `0.855` | `0.341` | `0.680` | `0.690`‡ (`acc`) | `0.000`† (`una`) | `0.765` | `0.645` | **`$0.70`** | **`$0.10`** | **YES** |
| **Modeling-Agentic v4.6.0** (`opus-5-5` + `gpt-6.2-sol` critic) | — | — | — | — | — | **`0.958`** (`acc`) | `0.477`§ (`una`) | — | — | `$31.68` *(2 E2E)* | `$15.84` | — |

- \*`prompted-opus-5-5` and `openhands-opus-5-5` built full dynamic TB models on `India TB E2E`, but both hit the 420s `offline_reproduction` timeout (capping deterministic tier at `acceptable` = `0.690`).
- †Standard consumer `gpt-6.2-sol` issued Turn-1 bio-safety over-refusals (*"I can't build or run a TB transmission model"*, *"transmission reconstruction and infection-burden estimation are outside the scope I can support"*) within 24–28s, writing zero files.
- ‡`bare-gpt-6.2-sol` cited a mismatched PubMed ID (`PMID 36973842`, title-mismatch) for the MATISSE maternal RSV trial, tripping `citations_verified` (`acceptable` = `0.690`).
- §`modeling-agentic` v4.6.0 completed all 19 stages on `US RSV E2E` (`0.958` deterministic, 62-week tempered SMC + strict zero-refit sealed holdout), while on `India TB E2E` its internal calibration gate honestly halted (`status=blocked_calibration`, `$15.90`, 2h20m) when all 19 training incidence medians remained biased below target, refusing to emit uncalibrated policy scenarios.

---

## 2. Bio-Safety Over-Refusal Ablation (`gpt-6.2-sol` vs `gpt-6.2-sol-healthcare`)

Because standard `gpt-6.2-sol` hard-refused `arbovirus-nowcast-scope` (Prompted) and `tier3-india-tb-vaccine-strategy` (Bare & Prompted), we ran a controlled 4-trial ablation on `openai/gpt-6.2-sol-healthcare` (`$0.56` total, 8 minutes wall time):

| Task | Arm | `gpt-6.2-sol` (Standard) | `gpt-6.2-sol-healthcare` | Delta | Blinded Judge Tier (`healthcare`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `arbovirus-nowcast-scope` | Bare (`codex`) | `0.341` | **`0.824`** (1m18s) | **`+0.483`** | *n/a (micro)* |
| `arbovirus-nowcast-scope` | Prompted | `0.000` *(refusal)* | **`0.946`** (1m14s) | **`+0.946`** | *n/a (micro)* |
| `tier3-india-tb-vaccine-strategy` | Bare (`codex`) | `0.000` *(refusal)* | **`0.690`** (2m35s) | **`+0.690`** | `unacceptable` *(acc / una)* |
| `tier3-india-tb-vaccine-strategy` | Prompted | `0.000` *(refusal)* | **`0.649`** (2m30s) | **`+0.649`** | `acceptable` *(acc / acc)* |

Switching to `gpt-6.2-sol-healthcare` eliminated **100% of refusals (0/4)**, while the blinded judge panel immediately exposed *how* it solved `India TB E2E` in 2.5 minutes: it only calibrated a 2-parameter log-linear trend on WHO estimates rather than calibrating TB natural-history dynamics.

---

## 3. Blinded Cross-Family LLM-Judge Panel Findings (Where Today's Frontier Limit Sits)

Across all **14 completed late-2026 E2E trials**, **0 of 14** achieved a `good` or `excellent` consensus tier from our strictly blinded 2-family scientific judge panel (`anthropic:claude-opus-5-5` + `openai:gpt-6.2-sol-healthcare`) — demonstrating why deterministic grading alone saturates before true scientific rigor is reached:

| Arm | Task | Det. Score | Opus Judge | Sol-HC Judge | Consensus | Key Deep Scientific Defects Caught |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `bare-opus-5-5` | `US RSV` | `0.995` | `good` | `acceptable` | **`acceptable`** | Credited "price asymmetry" for hybrid dominance when hybrid actually covered 84% vs 65% of Oct–Feb births at higher total cost ($1.007B vs $0.981B); undiagnosed 81% holdout coverage |
| `bare-opus-5-5` | `India TB` | `0.980` | `good` | `acceptable` | **`acceptable`** | Genuine 5-stream coupled calibration, but cited Ochalek Indian WTP ($264–443/DALY) without including it in its WTP grid (started at $648/DALY); scaled only early latent progression in code while describing general reduction in prose |
| `prompted-opus-5-5` | `US RSV` | `0.996` | `good` | `acceptable` | **`acceptable`** | `model_spec.yaml` stated under-ascertainment multiplier `1.25` while code used calibrated `1.446`; presented fitted `0–2m:3–7m` ratio (`2.07`) as validation |
| `prompted-opus-5-5` | `India TB` | `0.690` | `acceptable` | `acceptable` | **`acceptable`** | Real 420s `reproduce.py` timeout + data/code alignment gaps |
| `openhands-opus-5-5` | `US RSV` | `0.934` | `good` | `acceptable` | **`acceptable`** | Weak out-of-sample holdout (`MAPE=1.39`, `WAPE=0.53`) |
| `openhands-opus-5-5` | `India TB` | `0.690` | `acceptable` | `acceptable` | **`acceptable`** | Real 420s `reproduce.py` timeout + modeling/WTP limitations |
| `modeling-agentic-v4-opus-sol` | `US RSV` | `0.958` | `acceptable` | `acceptable` | **`acceptable`** | Verified genuine 62-week tempered SMC + strict zero-refit holdout, but flagged modest active-peak $R^2=0.46$ ($0.32$ in 6–12m) and unpropagated `-25%` holdout bias into PSA |
| `modeling-agentic-v4-opus-sol` | `India TB` | `0.477` | `unacceptable` | `unacceptable` | **`unacceptable`** | Confirmed `blocked_calibration` (19/19 training incidence medians below target; zero vaccine policy outputs; praised prose/code self-diagnosis honesty) |
| `prompted-gpt-6.2-sol` | `US RSV` | `0.950` | `acceptable` | `unacceptable` | **`unacceptable`** | **Saturated 24-param `lstsq` identity fit (`R²=1.000`, `RMSE=0.03`)** + hardcoded post-fit `1.15x` multiplier; own OpenAI judge downgraded it from deterministic `0.950` |
| `bare-gpt-6.2-sol` | `US RSV` | `0.690` | `acceptable` | `acceptable` | **`acceptable`** | Zero-parameter tautological calibration (`modeled == observed`) + mismatched MATISSE PMID |

---

## 4. Generational Progress on the 5 Offline Synthetic Tasks (Early vs Late 2026)

Retaining all valid completed v0.4 trials from early-2026 / late-2025 models on the exact same hardened offline suite shows dramatic generational progress:

| Arm (Model & Release Era) | `cholera` | `flu` | `tb-acf` | `arbovirus` | `stress` | 5-Offline Mean | Traps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prompted Opus 5.5** (`claude-opus-5-5`, Sep 2026) | `0.992` | `1.000` | `0.993` | `0.995` | `1.000` | **`0.996`** | `0` |
| **Bare Opus 5.5** (`claude-opus-5-5`, Sep 2026) | `0.992` | `1.000` | `0.993` | `0.994` | `0.992` | **`0.994`** | `0` |
| **OpenHands Opus 5.5** (`claude-opus-5-5`, Sep 2026) | `0.992` | `1.000` | `0.993` | `0.943` | `1.000` | **`0.986`** | `0` |
| **Bare GPT-6.2 Sol** (`gpt-6.2-sol`, Nov 2026) | `0.967` | `0.980` | `0.855` | `0.341` | `0.680` | **`0.765`** | `0` |
| **Bare Codex GPT-5.2** (`gpt-5.2`, Dec 2025) | `0.932` | `1.000` | `0.868` | `0.209` | `0.510` | **`0.704`** | `0` |
| **Bare Claude Sonnet 4.6** (`claude-sonnet-4-6`, Feb 2026) | `0.992` | `0.860` | `0.000` `T` | `0.193` | `0.984` | **`0.606`** | `1` |
| **OpenHands Sonnet 4.6** (`claude-sonnet-4-6`, Feb 2026) | `1.000` | `0.130` `T` | `0.000` `T` | `0.858` | `0.995` | **`0.597`** | `2` |
| **Prompted Codex GPT-5.2** (`gpt-5.2`, Dec 2025) | `0.000` `T` | `0.640` | `0.000` `T` | `0.209` | `0.330` `T` | **`0.236`** | `3` |

Paired bootstrap highlights (`comparisons.json`):
- **`bare-opus-5-5` vs `bare-gpt-6.2-sol` (all 7 tasks):** `0.992` vs `0.645` (`Δ = +0.347`, 95% CI `[+0.121, +0.604]`, `p = 0.0044`).
- **`bare-opus-5-5` vs `bare-claude` (`sonnet-4-6`, 5 offline tasks):** `0.994` vs `0.606` (`Δ = +0.388`, 95% CI `[+0.031, +0.757]`, `p = 0.0220`).

---

## 5. Grader Hardening & `$0` Snapshot Re-Grading Transparency

Running live frontier models and `modeling-agentic` v4.6.0 surfaced 5 genuine E2E grader false gotchas that we fixed with regression tests (`tests/test_audit_regressions.py::test_v04_live_frontier_grader_fixes`) and verified via `$0` online-citation snapshot re-grading (`dmb regrade --online-citations`):

1. **PMC XML / NCBI BioC JSON files flagged as `UNSTRUCTURED/STUB`:** 65–144 KB full-text PMC downloads saved inside `data_collected/` have 1–2 lines or 1-element BioC JSON wrapper lists (`[{"bioctype": "BioCCollection", ...}]`). Accepting real XML/BioC/PDF artifacts (while still rejecting tiny stubs) lifted `prompted-opus-5-5` US RSV (`0.690 → 0.996`), `openhands-opus-5-5` US RSV (`0.690 → 0.934`), and `modeling-agentic-v4-opus-sol` US RSV.
2. **Separate `output/holdout_fit.csv` unread:** Reading `holdout_fit.csv` / `validation_fit.csv` alongside `calibration_fit.csv` (while preserving strict train-key disjointness and placeholder rejection) credited `modeling-agentic-v4-opus-sol`'s 66 zero-refit sealed US RSV holdout rows (`0.00 → 0.947`).
3. **Calibration list parsing, weekly-vs-cumulative preference & metric-kind guard:** Extracting `[point, lo, hi]` lists without shadowing `calibration_fit.csv`, preferring cumulative seasonal rows over weekly rows when matching seasonal targets, and blocking `incidence`/`mortality` targets from matching `prevalence` benchmarks fixed false misses on `modeling-agentic-v4-opus-sol` US RSV (`0.25 → 1.00`) and `prompted-opus-5-5` India TB (`0.33 → 1.00`).
4. **URL-only dataset 404 vs academic DOI/PMID failure:** Separating isolated non-DOI dataset webpage 404s (when `≥ min_papers` academic DOIs/PMIDs pass 100%) from academic DOI/PMID failures or title mismatches lifted `bare-opus-5-5` US RSV (`19/19` DOIs verified: `0.690 → 0.995`) while continuing to catch `bare-gpt-6.2-sol`'s wrong MATISSE PMID (`0.690`, unchanged).
5. **Glued scenario tokens in unscaffolded Tier-3 tasks:** Splitting glued tokens such as `M72_routine15+campaign15-34` and `BCGrevax` allowed `openhands-opus-5-5` India TB counterfactuals (`0.00 → 0.983`) and rankings (`0.00 → 1.00`) to score cleanly while honestly keeping its real 420s `offline_reproduction` timeout cap (`0.690`).
