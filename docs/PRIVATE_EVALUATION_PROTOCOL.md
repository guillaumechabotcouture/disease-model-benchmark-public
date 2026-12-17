# Private Evaluation Protocol & Fair-Comparison Standard

To support credible, publication-grade comparisons of frontier LLMs and epidemiological modeling harnesses without training-data contamination or format bias, DMB separates **open evaluation infrastructure** from **held-out private test tasks** and enforces a strict 3-rung experimental design.

---

## 1. Three-Split Task Governance (Public-7 + Private Dev + Locked 40–50)

| Split | Location | Visibility | Purpose |
| :--- | :--- | :--- | :--- |
| **Public-7 Examples** | `examples/{micro,e2e,e2e_v2,stress}/` | Public (this repo) | Open reference tasks demonstrating every grader primitive, deliverable schema, oracle solver, and naive trap (4 Micro, 1 Stress, 1 E2E v1, 1 E2E v2). Safe for open debugging, unit testing, and external audits. |
| **Private Dev Suite** | External private repo (`DMB_PRIVATE_TASKS_DIR`) | Private (internal) | Iterative harness development, rubric stress-testing, and human calibration anchor creation. Never reported as held-out test performance. |
| **Private Locked Suite (40–50 Tasks)** | External private repo (`DMB_PRIVATE_TASKS_DIR`) | Strictly Private & Frozen | Pre-registered held-out benchmark suite spanning all 8 competency tracks and 3 horizon tiers (Micro, Stress, E2E v1, E2E v2). Evaluated once per release candidate under fixed protocol. |

### Private Suite Interoperability

Every `dmb` CLI command accepts `--tasks-dir <path>` and honors the `DMB_PRIVATE_TASKS_DIR` environment variable (supporting one or more `:`-separated paths, searched ahead of public `examples/`):

```bash
export DMB_PRIVATE_TASKS_DIR=/path/to/private_tasks
dmb grade-stress <private-task-id> /path/to/output --workspace-dir /path/to/app
dmb grade-e2e <private-e2e-task-id> /path/to/output --workspace-dir /path/to/app
dmb regrade jobs/locked-eval-run
```

Private tasks can define domain-specific automated forensic checks privately via `forensic_red_flags` in their own `tests/problem_anatomy.yaml` without adding any task details to the public `dmb` codebase.

---

## 2. Cryptographic Pre-Registration (`dmb manifest`)

Before launching any official evaluation sweep on the locked 40–50 task private suite, lock and commit a cryptographic SHA-256 manifest of the entire task directory:

```bash
# 1. Pre-register the frozen private suite (publishes ONLY hashes & task counts—never task contents!)
dmb manifest create /path/to/locked_private_suite \
  --out locked_suite.manifest.sha256.json \
  --suite-name dmb-locked-v1

# 2. Verify zero tampering or drift before and after executing all arms
dmb manifest verify /path/to/locked_private_suite \
  --manifest locked_suite.manifest.sha256.json
```

The manifest records:
- Per-file SHA-256 digests for every file inside each task (`instruction.md`, `task.toml`, `environment/`, `tests/`)
- Per-task canonical `task_sha256`
- A single canonical `suite_sha256` commitment over all sorted `(task_id, task_sha256)` pairs

Only the resulting `suite_sha256` hash (or anonymized manifest metadata) needs to be timestamped in a public pre-registration record prior to running evaluation arms.

---

## 3. Anti-Format-Bias Rule

A common methodological failure in agent benchmarks is awarding grader credit to scaffold-specific file schemas that standalone CLI agents were never instructed to create. DMB enforces four hard rules:

1. **Universal Deliverable Surface Only:** Headline scores (`quality`, `quality_gated`, `quality_living`, `reward`) read exclusively from universal deliverables documented in [DELIVERABLE_CONTRACT.md](DELIVERABLE_CONTRACT.md) and each task's `instruction.md`.
2. **Zero-Weight Scaffold Telemetry:** `dmb/stress_grader.py` isolates optional framework files under `scaffold_telemetry` (`scored: false`), guaranteeing identical headline scores with or without framework artifacts.
3. **Format-Agnostic Parsing:** Numeric multipliers accept `2.5x`, `x2.5`, `2.5×`, `×2.5`, `2.5-fold`, `2.5 times`, `factor of 2.5`, equivalent percentage increases, and structured `answer.json` scalars interchangeably; forensics prose is scanned across both `output/report.md` and `data_collected/data_forensics.md`.
4. **Blinded Cross-Family Reasoning Audits:** LLM and human adjudication packets strip all agent/model identifiers (`_blind_prompt_text`) and use neutral third-family or balanced multi-family panels with position-swap debiasing (`dmb compare-trials`).

---

## 4. Three-Rung Fair Baseline & External Harness Protocol

To attribute gains accurately between **base model capability**, **domain-specific prompting**, **general/scientific agent scaffolds**, and **epidemiological verification architecture**, official DMB evaluations compare controlled arms under identical publicly released base models, containers, timeouts, and cost caps:

| Arm / Rung | Description | Harbor Agent Adapter | What Differs From Prior Rung |
| :--- | :--- | :--- | :--- |
| **Rung 1: Bare CLI Agent** | Off-the-shelf CLI agent receiving raw `/app/instruction.md` | `claude-code`, `codex`, `gemini-cli`, or `openhands` (e.g., for `deepseek/deepseek-reasoner`) | Baseline (raw model + standard CLI shell/file tools) |
| **Rung 2: Prompted Epidemiologist** | Identical CLI agent + identical model prepending the public, versioned 1-page epidemiological best-practices protocol (`PROMPT_VERSION = "1.0.0"`) | `dmb.agents.prompted_baseline:PromptedBaselineAgent` | Pure prompt-level scientific discipline (zero custom tools or multi-agent orchestration) |
| **External General / Scientific Harnesses** | Independent general or scientific research scaffolds evaluated on the same base models | `openhands`, `openscience_harbor.agent:OpenScienceAgent` (`synthetic-sciences/openscience`) | General-purpose / general-science agent loop without epi-specific gates |
| **Rung 3: Modeling-Agentic Exoskeleton** | Full multi-agent pipeline with structured specification, verification gates, and deterministic artifact bridge | `dmb.agents.modeling_agentic:ModelingAgenticAgent` (`pipeline_mode=v4`) | Domain-specialized epidemiological verification & calibration scaffolding |

Every Rung 2 trial logs `prompt_version` and `prompt_sha256` into `AgentContext.metadata` for exact reproducibility.

---

## 5. Paired Statistical Evaluation & Quality-vs-Cost Pareto Reporting (`dmb compare`)

Because all arms are evaluated on the exact same locked set of $N$ tasks, unpaired summaries discard pairing structure and overstate variance. `dmb compare` performs task-paired inference directly from `dmb_report.json` + Harbor trial cost logs:

```bash
dmb compare jobs/rung1-bare jobs/rung2-prompted \
  --arm-names "Rung 1 (Bare)" "Rung 2 (Prompted)" \
  --metric quality_gated \
  --pass-threshold 0.70 \
  --bootstrap 10000 \
  --out comparison_r1_vs_r2.json
```

Reported statistics:
1. **Paired Bootstrap CI (10,000 resamples):** Mean and median task-paired delta ($\Delta = \text{Arm B} - \text{Arm A}$), standard error, 95% percentile CI, and two-sided bootstrap $p$-value.
2. **Paired Wilcoxon Signed-Rank Test:** Non-parametric two-sided rank test on task-paired deltas (robust to bounded $[0, 1]$ score skewness).
3. **Exact Two-Sided McNemar Tests:** Exact binomial tests on discordant paired task outcomes for both (a) pass rate (`quality_gated >= 0.70` and uncontaminated) and (b) trap avoidance (`not fell_for_trap`).
4. **Quality-vs-Cost Pareto Summary:** Mean/total USD spend per task, paired bootstrap CI on cost delta, `quality_per_usd`, and Pareto-frontier dominance flags so accuracy gains are always interpreted alongside compute cost.
