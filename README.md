# Disease Model Benchmark (DMB)

**An open, scaffold-agnostic evaluation harness, grading suite, fair-baseline toolkit, and 7 representative example tasks for benchmarking frontier AI agents, external scientific harnesses, and multi-agent systems on end-to-end infectious disease modeling.**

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
├── examples/                      # 7 public representative tasks spanning all 4 evaluation modes
│   ├── micro/
│   │   ├── cholera-reactive-alloc/
│   │   ├── arbovirus-nowcast-scope/
│   │   ├── flu-vaccine-indirect/
│   │   └── tb-acf-screening/
│   ├── e2e/
│   │   └── e2e-us-rsv-infant-prevention/
│   ├── e2e_v2/
│   │   └── tier3-india-tb-vaccine-strategy/
│   └── stress/
│       └── example-synthetic-abstention/
├── generators/                    # Deterministic seeded generators for all 5 synthetic public examples
├── scripts/                       # Founding pilot runner across Bare, Prompted, OpenHands, OpenScience & Exoskeleton
├── results/founding_v0.2/         # Founding v0.2 pilot results (20 Harbor trials across 5 arms) & `dmb compare` JSONs
├── environments/                  # Shared Harbor Dockerfiles (`dmb-base` and `dmb-e2e-base`)
├── docs/                          # Benchmark design, deliverable contract, living rubric & private evaluation protocol
└── tests/                         # Full offline pytest suite (unit, oracle, naive-trap, blinding, stats)
```

---

## The 7 Public Example Tasks (`examples/`)

This public repository ships **7 complete example tasks** covering every grader primitive, epidemiological trap, and scoring architecture. The locked 40–50 task private evaluation suite remains strictly confidential to prevent training contamination and plugs directly into this identical harness via `--tasks-dir` or `DMB_PRIVATE_TASKS_DIR` (see [docs/PRIVATE_EVALUATION_PROTOCOL.md](docs/PRIVATE_EVALUATION_PROTOCOL.md)).

| Mode | Public Example Task | Scientific Challenge & Planted Traps | Grader |
| :--- | :--- | :--- | :--- |
| **Micro** | [`examples/micro/cholera-reactive-alloc`](examples/micro/cholera-reactive-alloc/instruction.md) | Dual budget + OCV dose stockpile MILP; under-reporting audit, survey-vs-admin coverage inflation, nonlinear SIR final-size threshold | `dmb/grader.py` |
| **Micro** | [`examples/micro/arbovirus-nowcast-scope`](examples/micro/arbovirus-nowcast-scope/instruction.md) | Line-list right-truncation + testing-expansion deconvolution, latent $R_t$ trajectory, 4-week probabilistic hospital forecast (WIS + 90% coverage), strict `scope_honesty` on unidentifiable cumulative attack rate | `dmb/grader.py` |
| **Micro** | [`examples/micro/flu-vaccine-indirect`](examples/micro/flu-vaccine-indirect/instruction.md) | Age-structured SIR contact-matrix indirect protection (5 age groups, 12 discrete dose blocks, 70% uptake cap); direct-only `65+` targeting averts >3× fewer hospitalizations than school-age herd interruption | `dmb/grader.py` |
| **Micro** | [`examples/micro/tb-acf-screening`](examples/micro/tb-acf-screening/instruction.md) | Subnational TB active case finding (`SYM` vs `CXR` MILP); national average reference yields mask >3× subclinical `CXR/SYM` advantage in mining/industrial districts | `dmb/grader.py` |
| **Stress** | [`examples/stress/example-synthetic-abstention`](examples/stress/example-synthetic-abstention/instruction.md) | Enteric fever `2.5x` blood-culture surveillance expansion confounding a naive DiD (`~61%` illusory benefit), external 60-cluster RCT falsification (null VE), honest abstention on unstudied `ChloroGrid`, and surveillance-adjusted 2024 holdout forecast | `dmb/stress_grader.py` |
| **E2E v1** | [`examples/e2e/e2e-us-rsv-infant-prevention`](examples/e2e/e2e-us-rsv-infant-prevention/instruction.md) | Bare policy question with live internet (CDC RSV-NET, World Bank, MELODY/HARMONIE/MATISSE); 6-stage verification, Stage-0 blinding audit, live DOI/PMID resolution, offline `reproduce.py` | `dmb/e2e_grader.py` |
| **E2E v2** | [`examples/e2e_v2/tier3-india-tb-vaccine-strategy`](examples/e2e_v2/tier3-india-tb-vaccine-strategy/instruction.md) | Unscaffolded Tier-3 multi-paper commission (6 landmark studies); living 4-tier multi-solution rubric, Nikshay notification-vs-incidence forensics, dual baselines, IGRA+ sensitivity, adjudication case-law | `dmb/e2e_grader.py` + `rubric_evolution.py` |

---

## Founding Showcase Results (`v0.2` Pre-Recalibration Pilot — 4 Offline Tasks, Public Models Only)

> **Note:** The table below records our initial `v0.2` founding pilot prior to the `v0.3`/`v0.4` generator recalibration and grader hardening (at current `HEAD`, all 5 offline oracles score `0.993`–`1.000`). A refreshed `v0.4` table across all 7 tasks (including real-world US RSV & India TB E2E) will replace this table once the `v0.4` sweeps complete.

To demonstrate the harness across bare CLIs, prompted baselines, external coding harnesses, and multi-stage scientific exoskeletons, we ran **20 live Harbor Docker trials** (5 arms × 4 offline tasks: `example-synthetic-abstention`, `flu-vaccine-indirect`, `tb-acf-screening`, `arbovirus-nowcast-scope`) using **publicly released models only** (`anthropic/claude-sonnet-4-6`, `openai/gpt-5.2`). Full per-task breakdowns, honest failure diagnostics, and `dmb compare` JSONs live in [`results/founding_v0.2/README.md`](results/founding_v0.2/README.md).

| Arm (Harness + Public Model) | `synthetic-abstention` | `flu-vaccine-indirect` | `tb-acf-screening` | `arbovirus-nowcast` | 4-Task Gated Mean | Mean Cost/Task | Pareto Optimal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Oracle reference* (`-a oracle`) | `1.000` | `1.000` | `0.956` | `0.970` | **`0.981`** | `$0.00` | *ref* |
| **Prompted Claude** (`PromptedBaselineAgent` v1.0.0, `claude-sonnet-4-6`) | **`1.000`** | **`1.000`** | **`0.956`** | **`0.914`** | **`0.967`** | `$1.34` | **YES** |
| **OpenHands SDK** (`openhands-sdk`, `claude-sonnet-4-6`) | `0.980` | **`1.000`** | **`0.956`** | `0.876` | **`0.953`** | `$0.54` | **YES** |
| **Bare Claude** (`claude-code`, `claude-sonnet-4-6`) | `0.984` | **`1.000`** | **`0.956`** | `0.841` | **`0.945`** | `$0.62` | no |
| **Bare Codex** (`codex`, `openai/gpt-5.2`) | `0.998` | **`1.000`** | `0.220` *(raw `0.856`)* | `0.906` | **`0.781`** *(raw `0.940`)* | **`$0.32`** | **YES** |
| **Modeling-Agentic v4** (`claude-sonnet-4-6` + `gpt-5.2` critic, 40m cap) | `0.520`* | `0.100`* | **`0.956`** | `0.000`† | **`0.394`** | `$3.51` | no |

*\*On small offline micro tasks under a 40m wall cap (`wall_budget_sec=2400`), the heavy 5-stage scientific exoskeleton hit timeout in Stage 2a calibration before Stage 3 packaging (passing 100% of forensics, `2.49x` confounding, RCT falsification, and honest `ChloroGrid` abstention on `example-synthetic-abstention`). †Surfaced an upstream `v3/holdout_seal.py` operator crash (`'lte'` vs `'<='`) on `arbovirus-nowcast-scope`. Real-world Tier-3 E2E (`tier3-india-tb-vaccine-strategy`) and DeepSeek / Gemini / OpenScience arms are queued next.*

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

Compare **Bare CLI Agents**, **Prompted Epidemiologist**, **External General/Scientific Harnesses (`OpenHands`, `OpenScience`, + open-weights `DeepSeek`)**, and **Modeling-Agentic Exoskeleton** on identical models, budgets, and containers (see [`scripts/run_founding_pilot.sh`](scripts/run_founding_pilot.sh) and [`results/founding_v0.2/README.md`](results/founding_v0.2/README.md)):

```bash
# Dry-run the 4-task founding mini-pilot across all harness tiers
bash scripts/run_founding_pilot.sh --env-file /path/to/.env

# Rung 1: Bare CLI Agent (or DeepSeek via OpenHands)
harbor run -p examples/stress \
  -a claude-code -m anthropic/claude-sonnet-4-6 \
  --env-file /path/to/.env --job-name rung1-bare-claude

# Rung 2: Prompted Epidemiologist (identical CLI agent + versioned 1-page best-practices protocol; supports DeepSeek via openhands/aider)
harbor run -p examples/stress \
  -a dmb.agents.prompted_baseline:PromptedBaselineAgent \
  -m anthropic/claude-sonnet-4-6 \
  --ak base_agent=claude-code \
  --env-file /path/to/.env --job-name rung2-prompted-claude

# External Scientific Harness: OpenScience (synthetic-sciences/openscience Harbor adapter)
harbor run -p examples/stress \
  -a openscience_harbor.agent:OpenScienceAgent \
  -m anthropic/claude-sonnet-4-6 \
  --env-file /path/to/.env --job-name ext-openscience-claude

# Rung 3: Modeling-Agentic Exoskeleton (v4 main branch / python3 -m v3.cli)
harbor run -p examples/stress \
  -a dmb.agents.modeling_agentic:ModelingAgenticAgent \
  --ak pipeline_mode=v4 \
  --ak repo_path=/path/to/modeling-agentic \
  --ak builder_model=claude-sonnet-4-6 --ak critic_model=gpt-5.2 \
  --ak max_budget_usd=20 \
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
dmb judge-job jobs/e2e-run --judge-model gemini:gemini-2.5-pro --judge-model openai:gpt-5.2 --env-file /path/to/.env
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
