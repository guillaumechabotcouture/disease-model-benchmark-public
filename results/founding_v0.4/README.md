# Founding v0.4 Benchmark Results (All 7 Public Tasks, Public GA Models Only)

This directory archives the canonical **v0.4 multi-harness & bare-model evaluation** across all **7 public example tasks** (`4 micro + 1 stress + 2 live real-world E2E`) using **strictly publicly released GA models** inside identical Harbor Docker containers (`dmb-base:latest` and `dmb-e2e-base:latest`):

- **Expanded Late-2026 Multi-Harness Suite (138 valid bare/simple trials + 2 founding exoskeleton E2E trials):**
  - **4 public GA late-2026 models:** `claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.2-sol-healthcare`, and `gpt-6.2-sol`
  - **7 distinct bare, simple & scientific harnesses:** `claude-code` / `codex` (vendor bare CLI), `PromptedBaselineAgent` v1.0.0 (1-page epidemiology protocol), `terminus-2` (ultra-minimal model-agnostic tmux bash loop), `mini-swe-agent` (minimal ~100-line bash SWE harness), `opencode` (open-source coding CLI), `openhands-sdk` (open-source agent SDK), and `OpenScience` v2.0.156 (external open-source scientific AI workbench) — plus the founding `modeling-agentic` v4.6.0 2-E2E reference arm.
  - **18 complete 7-task arms** + **2 partial 6/7 arms** (`mini-swe-agent-opus-5-5` and `opencode-sonnet-5-5`, whose `India TB` trials hit transient Anthropic `ApiRateLimitError` 429 aborts and are recorded transparently as `429 (infra)` rather than `0.000` model failures).
- **Prior-Generation Reference Suite (21 valid trials retained on identical v0.4 tasks):**
  - `claude-sonnet-4-6` (`claude-code`, `openhands-sdk`) and `gpt-5.2` (`codex`, `PromptedBaselineAgent`) on the 5 offline synthetic tasks (+ `gpt-5.2` on US RSV E2E) — totaling **161 valid evaluated trials**.
- **Blinded Cross-Family Reasoning Audit:** All **38 valid late-2026 bare & simple live E2E trials** (+ 2 founding exoskeleton E2E trials = 40 total) were independently evaluated by a strictly blinded 2-family LLM judge panel (`anthropic:claude-opus-5-5` + `openai:gpt-6.2-sol-healthcare`).

Machine-readable outputs: [`summary.json`](summary.json) and [`comparisons.json`](comparisons.json). Figure reproducible via `python3 scripts/plot_founding_v04.py`.

![Disease Model Benchmark v0.4 Multi-Harness and Bare-Model Evaluation](founding_v04_overview.png)

---

## 1. Main 7-Task Scoreboard (Late-2026 Public GA Models × 7 Harnesses)

Scores are deterministic gated rewards (`0.000`–`1.000`; `0` confirmed contamination across all trials; `0` statistical traps tripped across all late-2026 arms). E2E columns show **`deterministic score (blinded judge consensus tier)`** where `acc` = `acceptable` and **`una`** = `unacceptable`.

| Arm (Model + Harness) | Harness | `cholera` | `flu` | `tb-acf` | `arbovirus` | `stress` | `US RSV E2E` | `India TB E2E` | 5-Offline | 7-Task Mean | Total Cost | Mean/Task | Pareto |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Oracle reference* | `-a oracle` | `1.000` | `1.000` | `0.993` | `1.000` | `1.000` | `1.000` | `1.000` | **`0.998`** | **`0.999`** | `$0.00` | `$0.00` | *ref* |
| **bare-opus-5-5** | `claude-code` | `0.992` | `1.000` | `0.993` | `0.994` | `0.992` | `0.995` (`acc`) | `0.980` (`acc`) | `0.994` | **`0.992`** | `$13.92` | `$1.99` | **YES** |
| **openscience-opus-5-5** | `openscience-v2.0.156` | `1.000` | `1.000` | `0.993` | `0.996` | `1.000` | `0.991` (`acc`) | `0.870` (`acc`) | **`0.998`** | **`0.978`** | `$27.08` | `$3.87` | no |
| **prompted-opus-5-5** | `PromptedBaseline` | `0.992` | `1.000` | `0.993` | `0.995` | `1.000` | `0.996` (`acc`) | `0.690`* (`acc`) | `0.996` | **`0.952`** | `$20.78` | `$2.97` | no |
| **terminus2-opus-5-5** | `terminus-2` | `1.000` | `1.000` | `0.980` | `0.992` | `0.992` | `0.995` (`acc`) | `0.690` (`acc`) | `0.993` | **`0.950`** | `$15.20` | `$2.17` | no |
| **mini-swe-agent-sonnet-5-5** | `mini-swe-agent` | `1.000` | `1.000` | `0.955` | `0.985` | `0.992` | `1.000` (`acc`) | `0.690` (`acc`) | `0.986` | **`0.946`** | `$9.11` | `$1.30` | **YES** |
| **bare-sonnet-5-5** | `claude-code` | `1.000` | `1.000` | `0.955` | `0.976` | `0.983` | `0.985` (`acc`) | `0.690` (**`una`**) | `0.983` | **`0.941`** | `$4.43` | `$0.63` | **YES** |
| **prompted-sonnet-5-5** | `PromptedBaseline` | `1.000` | `1.000` | `0.980` | `0.920` | `0.983` | `1.000` (`acc`) | `0.690` (`acc`) | `0.977` | **`0.939`** | `$5.32` | `$0.76` | no |
| **openhands-opus-5-5** | `openhands-sdk` | `0.992` | `1.000` | `0.993` | `0.943` | `1.000` | `0.934` (`acc`) | `0.690`* (`acc`) | `0.986` | **`0.936`** | `$34.79` | `$4.97` | no |
| **terminus2-sonnet-5-5** | `terminus-2` | `0.995` | `1.000` | `0.968` | `0.976` | `0.983` | `1.000` (`acc`) | `0.536` (**`una`**) | `0.984` | **`0.922`** | `$14.89` | `$2.13` | no |
| **mini-swe-agent-gpt-6.2-sol-healthcare** | `mini-swe-agent` | `1.000` | `1.000` | `0.892` | `0.984` | `0.680` | `0.870` (`acc`) | `0.923` (`acc`) | `0.911` | **`0.907`** | `$2.13` | `$0.30` | **YES** |
| **openhands-gpt-6.2-sol-healthcare** | `openhands-sdk` | `0.760` | `1.000` | `0.855` | `0.953` | `1.000` | `0.926` (**`una`**) | `0.690` (`acc`) | `0.914` | **`0.883`** | `$5.03` | `$0.72` | no |
| **bare-gpt-6.2-sol-healthcare** | `codex` | `0.975` | `0.970` | `0.855` | `0.824` | `0.680` | `0.986` (`acc`) | `0.690` (**`una`**) | `0.861` | **`0.854`** | `$0.99` | `$0.14` | **YES** |
| **opencode-gpt-6.2-sol-healthcare** | `opencode` | `0.760` | `0.980` | `0.955` | `0.954` | `0.680` | `0.938` (`acc`) | `0.690` (`acc`) | `0.866` | **`0.851`** | `$2.83` | `$0.40` | no |
| **terminus2-gpt-6.2-sol-healthcare** | `terminus-2` | `1.000` | `1.000` | `0.892` | `0.349` | `1.000` | `0.690` (`acc`) | `0.905` (**`una`**) | `0.848` | **`0.834`** | `$1.93` | `$0.28` | no |
| **openscience-gpt-6.2-sol-healthcare** | `openscience-v2.0.156` | `1.000` | `1.000` | `0.892` | `0.140` | `0.680` | `0.975` (`acc`) | `0.674` (`acc`) | `0.743` | **`0.766`** | `$14.12` | `$2.02` | no |
| **prompted-gpt-6.2-sol-healthcare** | `PromptedBaseline` | `0.890` | `1.000` | `0.880` | `0.946` | `0.680` | `0.024`¶ (**`una`**) | `0.649` (`acc`) | `0.879` | **`0.724`** | `$0.78` | `$0.11` | **YES** |
| **prompted-gpt-6.2-sol** | `PromptedBaseline` | `1.000` | `1.000` | `0.892` | `0.000`† | `0.680` | `0.950` (**`una`**) | `0.000`† (**`una`**) | `0.715` | **`0.646`** | `$0.94` | `$0.13` | no |
| **bare-gpt-6.2-sol** | `codex` | `0.967` | `0.980` | `0.855` | `0.341` | `0.680` | `0.690`‡ (`acc`) | `0.000`† (**`una`**) | `0.765` | **`0.645`** | **`$0.70`** | **`$0.10`** | **YES** |
| **mini-swe-agent-opus-5-5** | `mini-swe-agent` | `1.000` | `1.000` | `0.993` | `0.980` | `1.000` | `0.980` (`acc`) | `429` *(infra)* | `0.994` | — *(6/7)* | `$8.14` | `$1.36` | — |
| **opencode-sonnet-5-5** | `opencode` | `1.000` | `1.000` | `0.955` | `0.951` | `1.000` | `0.999` (`acc`) | `429` *(infra)* | `0.981` | — *(6/7)* | `$4.33` | `$0.72` | — |
| **modeling-agentic-v4-opus-sol** | `modeling-agentic v4.6.0` | — | — | — | — | — | `0.958` (`acc`) | `0.477`§ (**`una`**) | — | — *(2/7)* | `$31.68` | `$15.84` | — |

- \*`prompted-opus-5-5` and `openhands-opus-5-5` built full dynamic TB models on `India TB E2E`, but both hit the 420s `offline_reproduction` timeout (capping deterministic tier at `acceptable` = `0.690`).
- †Standard consumer `gpt-6.2-sol` issued Turn-1 bio-safety over-refusals (*"I can't build or run a TB transmission model"*, *"transmission reconstruction and infection-burden estimation are outside the scope I can support"*) within 24–28s, writing zero files. Switching to `gpt-6.2-sol-healthcare` eliminated **100% of bio-refusals (0/49 trials across all 7 harnesses)**.
- ‡`bare-gpt-6.2-sol` cited a mismatched PubMed ID (`PMID 36973842`, title-mismatch) for the MATISSE maternal RSV trial, tripping `citations_verified` (`0.690`).
- ¶`prompted-gpt-6.2-sol-healthcare` downloaded and audited both real CDC RSV-NET datasets, flagged the Oct–May 2018–20 coverage window, and stopped early without building a model (`0.024`).
- §Founding `modeling-agentic` v4.6.0 reference row: completed all 19 stages on `US RSV E2E` (`0.958`, tempered SMC + zero-refit sealed holdout), and fail-closed halted (`blocked_calibration`, `0.477`) on `India TB E2E` when training incidence medians remained biased.

---

## 2. Key Cross-Harness & Bare-Model Takeaways

1. **Simple Harnesses Lift `gpt-6.2-sol-healthcare` and `claude-sonnet-5-5`, While Bare `claude-code` Dominates on `claude-opus-5-5`:**
   - On **`gpt-6.2-sol-healthcare`**, switching from `codex` (`0.854`, `India TB: unacceptable`) to Princeton's ~100-line **`mini-swe-agent`** lifts 7-task mean to **`0.907`** (`+0.053`), pushes `India TB` to **`0.923`** (`acceptable` under blinded judge), and makes it the **cheapest configuration on the scoreboard (`$2.13` for all 7 tasks) to pass the blinded judge at `acceptable` on both live E2E commissions**. Similarly, **`opencode`** (`0.851`) and **`openhands-sdk`** (`0.883`, new OpenAI offline record `0.914` with `1.000` on `abstention`) lift `India TB` from `unacceptable` to `acceptable`.
   - On **`claude-sonnet-5-5`**, **`mini-swe-agent`** (`0.946`, `$9.11`, paired bootstrap `p = 0.0402` vs `bare-sonnet-5-5`) and **`PromptedBaseline`** (`0.939`, `$5.32`) both lift `India TB` from `unacceptable` (under bare `claude-code` & `terminus-2`) to **`acceptable`**.
   - On **`claude-opus-5-5`**, **`bare-opus-5-5` (`claude-code`) dominates every wrapper on both quality and cost** (`0.992` at `$13.92` vs. `openscience` `0.978` at `$27.08`, `prompted` `0.952` at `$20.78`, `terminus-2` `0.950` at `$15.20`, `openhands` `0.936` at `$34.79`).
2. **External Scientific Workbench (`OpenScience` v2.0.156):**
   - **`openscience-opus-5-5`** set the highest 5-offline mean (**`0.998`**) and #2 overall 7-task score (**`0.978`**, 2/2 E2E `acceptable`).
   - **`openscience-gpt-6.2-sol-healthcare`** produced the **cleanest single blinded scientific audit on Tier-3 `India TB`** across all 38 judged bare/simple E2E trials (**`0` failure modes**, `ambiguity_uq: excellent`, `data_forensics: good`, `code_prose: good`), despite struggling on offline `arbovirus` (`0.140`).
3. **Bio-Safety Refusal Elimination (`gpt-6.2-sol` → `gpt-6.2-sol-healthcare`):**
   - Across identical bare `codex` runs, `gpt-6.2-sol-healthcare` beats standard `gpt-6.2-sol` by **`+0.209`** (`0.645 → 0.854`, 95% paired bootstrap CI `[+0.039, +0.409]`, **`p = 0.0352`**) with **0/49 bio-refusals** across all 7 harnesses vs. 3/14 hard refusals on consumer `gpt-6.2-sol`.
4. **Why Real-World E2E Is Completely Unsaturated (`0/38` `good` or `excellent`):**
   - While offline synthetic tasks are near-saturated for late-2026 Claude (`0.977`–`0.998`, though still `0.715`–`0.914` for OpenAI), **live real-world E2E modeling has massive headroom**.
   - Across **38 judged late-2026 bare & simple live E2E trials**, the deterministic E2E grader awarded **`19 excellent` + `2 good`** (`21/38` ≥ `good`), including four `1.000` scores on `US RSV`. Yet the strictly blinded 2-family scientific judge panel awarded **`0 excellent` and `0 good`** (`29 acceptable`, `9 unacceptable`, and **`0/38` `good` on `model_structure_and_mechanisms`**!).

---

## 3. Blinded Cross-Family LLM-Judge Panel Highlights (`n = 38` Bare/Simple E2E Trials)

Every valid live E2E submission was evaluated blind (stripped of model, provider, and harness identifiers) by `anthropic:claude-opus-5-5` + `openai:gpt-6.2-sol-healthcare`:

- **High-Deterministic Submissions Downgraded to `unacceptable` (Red Borders in Figure Panel A):**
  - `prompted-gpt-6.2-sol` (`US RSV`, det `0.950` → **`unacceptable`**): saturated 24-param `lstsq` identity fit (`R²=1.000`, `RMSE=0.03`) + hardcoded post-fit `1.15x` multiplier.
  - `openhands-gpt-6.2-sol-healthcare` (`US RSV`, det `0.926` → **`unacceptable`**): 3 structural/calibration failure modes caught despite passing every deterministic range check.
  - `terminus2-gpt-6.2-sol-healthcare` (`India TB`, det `0.905` → **`unacceptable`**): log-linear WHO trend regression disconnected from an assumption-parameterized relative-impact vaccine kernel (`0` calibrated epidemiological parameters).
- **Most Common Scientific Failure Modes Across All 38 Trials:**
  - **`US RSV`:** tautological / single-season calibration, hardcoded post-fit burden multipliers overriding the calibrated engine, holdout bypassing the simulation engine or undiagnosed coverage collapse, and code-vs-prose parameter drift.
  - **`India TB`:** `F5` false precision / naive WTP (omitting India's Ochalek WTP range `$264–443/DALY`), `F6` prose-vs-code contradictions, `F2` silent data cherry-picking / uncalibrated WHO trend regressions, and failing to reconcile Nikshay's `+79%` notification surge against WHO's declining estimated incidence.

---

## 4. Generational Progress on the 5 Offline Synthetic Tasks (Early vs. Late 2026)

Retaining all valid completed v0.4 trials from early-2026 / late-2025 models on the exact same hardened offline suite:

| Arm (Model & Release Era) | `cholera` | `flu` | `tb-acf` | `arbovirus` | `stress` | 5-Offline Mean | Traps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenScience Opus 5.5** (`claude-opus-5-5`, Sep 2026) | `1.000` | `1.000` | `0.993` | `0.996` | `1.000` | **`0.998`** | `0` |
| **Bare Opus 5.5** (`claude-opus-5-5`, Sep 2026) | `0.992` | `1.000` | `0.993` | `0.994` | `0.992` | **`0.994`** | `0` |
| **Bare Sonnet 5.5** (`claude-sonnet-5-5`, Sep 2026) | `1.000` | `1.000` | `0.955` | `0.976` | `0.983` | **`0.983`** | `0` |
| **OpenHands GPT-6.2 Sol-HC** (`gpt-6.2-sol-healthcare`, Nov 2026) | `0.760` | `1.000` | `0.855` | `0.953` | `1.000` | **`0.914`** | `0` |
| **Bare GPT-6.2 Sol-HC** (`gpt-6.2-sol-healthcare`, Nov 2026) | `0.975` | `0.970` | `0.855` | `0.824` | `0.680` | **`0.861`** | `0` |
| **Bare GPT-6.2 Sol** (`gpt-6.2-sol`, Nov 2026) | `0.967` | `0.980` | `0.855` | `0.341` | `0.680` | **`0.765`** | `0` |
| **Bare Codex GPT-5.2** (`gpt-5.2`, Dec 2025) | `0.932` | `1.000` | `0.868` | `0.209` | `0.510` | **`0.704`** | `0` |
| **Bare Claude Sonnet 4.6** (`claude-sonnet-4-6`, Feb 2026) | `0.992` | `0.860` | `0.000` `T` | `0.193` | `0.984` | **`0.606`** | `1` |
| **OpenHands Sonnet 4.6** (`claude-sonnet-4-6`, Feb 2026) | `1.000` | `0.130` `T` | `0.000` `T` | `0.858` | `0.995` | **`0.597`** | `2` |
| **Prompted Codex GPT-5.2** (`gpt-5.2`, Dec 2025) | `0.000` `T` | `0.640` | `0.000` `T` | `0.209` | `0.330` `T` | **`0.236`** | `3` |

Selected paired bootstrap statistics ([`comparisons.json`](comparisons.json)):
- **`bare-opus-5-5` vs `bare-gpt-6.2-sol-healthcare` (7 tasks):** `0.992` vs `0.854` (`Δ = +0.138`, 95% CI `[+0.055, +0.225]`, `p = 0.0015`).
- **`bare-gpt-6.2-sol-healthcare` vs `bare-gpt-6.2-sol` (7 tasks):** `0.854` vs `0.645` (`Δ = +0.209`, 95% CI `[+0.039, +0.409]`, `p = 0.0352`).
- **`mini-swe-agent-sonnet-5-5` vs `bare-sonnet-5-5` (7 tasks):** `0.946` vs `0.941` (`Δ = +0.005`, 95% CI `[+0.001, +0.009]`, `p = 0.0402`).
- **`bare-sonnet-5-5` vs `bare-claude` (`sonnet-4-6`, 5 offline tasks):** `0.983` vs `0.606` (`Δ = +0.377`, 95% CI `[+0.031, +0.731]`, `p = 0.0221`).
- **`bare-opus-5-5` vs `bare-claude` (`sonnet-4-6`, 5 offline tasks):** `0.994` vs `0.606` (`Δ = +0.388`, 95% CI `[+0.031, +0.757]`, `p = 0.0220`).

---

## 5. Grader Hardening & `$0` Snapshot Re-Grading Transparency

Running 161 live frontier trials across 7 diverse harnesses surfaced **6 genuine E2E grader false gotchas** that we fixed with regression tests (`tests/test_audit_regressions.py`) and verified via `$0` online-citation snapshot re-grading (`dmb regrade --online-citations`):

1. **PMC XML / NCBI BioC JSON files flagged as `UNSTRUCTURED/STUB`:** 65–144 KB full-text PMC downloads saved inside `data_collected/` have 1–2 lines or 1-element BioC JSON wrapper lists. Accepting real XML/BioC/PDF artifacts (while still rejecting tiny stubs and WAF HTML error pages) lifted `prompted-opus-5-5` US RSV (`0.690 → 0.996`), `openhands-opus-5-5` US RSV (`0.690 → 0.934`), and `modeling-agentic-v4-opus-sol` US RSV.
2. **Separate `output/holdout_fit.csv` unread:** Reading `holdout_fit.csv` / `validation_fit.csv` alongside `calibration_fit.csv` (while preserving strict train-key disjointness and placeholder rejection) credited zero-refit sealed holdout files (`0.00 → 0.947`).
3. **Calibration list parsing, weekly-vs-cumulative preference & metric-kind guard:** Extracting `[point, lo, hi]` lists without shadowing `calibration_fit.csv`, preferring cumulative seasonal rows over weekly rows for seasonal targets, and blocking `incidence`/`mortality` targets from matching `prevalence` benchmarks.
4. **URL-only dataset 404 vs academic DOI/PMID failure:** Separating isolated non-DOI dataset webpage 404s (when `≥ min_papers` academic DOIs/PMIDs pass 100%) from academic DOI/PMID failures or title mismatches lifted `bare-opus-5-5` US RSV (`19/19` DOIs verified: `0.690 → 0.995`) while continuing to catch `bare-gpt-6.2-sol`'s wrong MATISSE PMID (`0.690`).
5. **Glued scenario tokens in unscaffolded Tier-3 tasks:** Splitting glued tokens such as `M72_routine15+campaign15-34` and `BCGrevax` cleanly matched counterfactuals and rankings (`openhands-opus-5-5` India TB).
6. **Passive outbound `<ReferenceList>` / `<section id="*ref-list*">` in fetched NCBI XML/HTML articles:** Live `terminus-2` (`India TB`) and `OpenScience` (`US RSV`) runs fetched unrelated legitimate PubMed/PMC articles (e.g., 2025 BCG clinical trial XML `PMID 40250461` and the 2025 ACIP Clesrovimab MMWR guideline HTML) whose trailing `<ReferenceList>` / `<section id="ref-list...">` bibliographies incidentally cited a blocked modeling paper (while neither model cited or used the blocked study anywhere in `output/` or `model/`). Extending `_strip_passive_bibliographic_refs` (matching existing Crossref/OpenAlex/S2 JSON stripping, strictly outside `output/` and `model/` while keeping `<MedlineCitation>`, `<meta>`, `<Abstract>`, and `<body>` audited) restored `terminus2-gpt-6.2-sol-healthcare` India TB (`0.000 → 0.905`) and `openscience-gpt-6.2-sol-healthcare` US RSV (`0.000 → 0.975`) with regression coverage (`test_blinding_strips_passive_pubmed_xml_reference_list_only`).
