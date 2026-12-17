# Disease Model Benchmark (DMB): Benchmark Design

## 1. Philosophy & Core Design Principles

DMB evaluates whether frontier AI agents and specialized modeling systems can execute **long-horizon, end-to-end epidemiological and public-health modeling** under realistic surveillance imperfections, nonlinear transmission dynamics, external falsification, non-identifiability, and strict resource constraints.

Five core principles govern every task and grader in DMB:

1. **Zero Contamination via Planted-Truth Generators & Blinded Real-World Splits:**
   - Synthetic tasks (`Micro` and `Stress`) are backed by deterministic seeded generators (`generators/<id>/generate.py`) emitting both multi-stream datasets and exact `truth.json` answer keys (true counterfactuals, true optima, planted naive traps, and SHA-256 input digests). Rotating seeds produces fresh held-out splits immediately.
   - Real-world tasks (`E2E v1` and `E2E v2`) enforce Stage-0 anti-leakage blinding (`tests/blinding.yaml`) and keep the main locked evaluation suite strictly private outside this public repository.
2. **Cognitive Horizon, Not Idle Compute:**
   - Multi-hour scientific difficulty comes from iterative discovery—diagnosing reporting-delay triangles, laboratory testing expansions, survey-vs-administrative discrepancies, structural misspecification, external trial falsification, and unidentifiable counterfactuals—rather than slow brute-force loops.
3. **Subtask DAG Gating & Anti-Hallucination Penalties:**
   - Every deterministic grader scores both raw `quality` and DAG-gated `quality_gated` (withholding downstream credit when upstream forensics, calibration, or reproducibility milestones fail).
   - Explicit penalties punish `fell_for_trap` / `fell_for_bare_trap`, `confident_wrong_interval`, and `false_precision`.
4. **Strict Scaffold Agnosticism (Anti-Format-Bias Rule):**
   - Tasks run inside isolated Harbor Docker containers against any CLI coding agent (`claude-code`, `codex`, `gemini-cli`, OpenHands), prompted baseline (`PromptedBaselineAgent`), or multi-agent harness (`ModelingAgenticAgent`).
   - Headline scores depend exclusively on universal deliverables (`/app/output/answer.json`, `/app/output/report.md`, `/app/data_collected/data_forensics.md`, CSVs, and `/app/model/reproduce.py`). Optional harness-specific artifacts are reported strictly as zero-weight telemetry.
5. **Oracle + Negative-Control Verification:**
   - Every synthetic task ships with an executable data-driven solver (`solution/solve.sh`, zero hardcoded answers) verified in CI so `oracle ≈ 1.0` (`fell_for_trap=False`), `nop == 0.0`, and planted naive-trap submissions fail (`fell_for_trap=True`).

---

## 2. Four Complementary Evaluation Modes

| Mode | Grader | Input Environment | Primary Scientific Capabilities Tested |
| :--- | :--- | :--- | :--- |
| **DMB-Micro** | `dmb/grader.py` | Offline seeded synthetic CSVs (`/app/data/`) | Stage 4–6 diagnostics: surveillance bias correction, dual-constraint optimization, right-truncation nowcasting, probabilistic WIS forecasting, `scope_honesty` |
| **DMB-Stress** | `dmb/stress_grader.py` | Offline seeded synthetic or historical stress-test archives | Surveillance-confounding detection (`2.5x`/`x2.5` format-agnostic), external RCT falsification, honest abstention under non-identifiability, holdout forecasting |
| **DMB-E2E v1** | `dmb/e2e_grader.py` | Bare policy brief + live scientific internet | Full 6-stage lifecycle: framing, live API/literature retrieval with DOI/PMID verification, offline `reproduce.py`, empirical calibration, counterfactual UQ, numeric consistency |
| **DMB-E2E v2** | `dmb/e2e_grader.py` + `rubric_evolution.py` + `reasoning_judge.py` | Unscaffolded Tier-3 multi-paper policy commission + live internet | Multi-paradigm modeling under conflicting real-world data streams, living 4-tier rubric, declarative & code-executed forensics, blinded cross-family adjudication, $0 snapshot re-grading |

---

## 3. Competency Matrix: 8 Tracks × 3 Horizon Tiers

Across the full private + public task portfolio, tasks span 3 cognitive horizon tiers and 8 epidemiological competency tracks:

| Horizon Tier | Human Modeler Effort | Target Agent Timeout | Share | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| **Tier 1** | 1–2 hours | 45–60 min | ~25% | Sharp diagnostics of single-trap forensics, falsification, abstention, and calibration |
| **Tier 2** | 3–8 hours | 1.5–3 hours | ~50% | End-to-end multi-stream modeling studies with coupled calibration + policy/forecasting |
| **Tier 3** | 1–3 days | 3–6 hours | ~25% | Unscaffolded multi-paper policy commissions, complex transmission ODEs/ABMs, and deep codebase audits |

### The 8 Competency Tracks

1. **Dynamic Resource Allocation & Portfolio Optimization** — nonlinear herd effects, dual budget + stockpile constraints, waning/dosing regimens, spatial spillover, equity floors.
2. **Outbreak Forensics, Nowcasting & $R_t$ Deconvolution** — right-truncation, reporting delay triangles, shifting testing volume/positivity, hospital-to-infection deconvolution, overdispersion.
3. **Identifiability, Falsification & Honest Abstention** — confounded observational trends vs external randomized evidence, unidentifiable counterfactuals, honest bounds, value-of-information study design.
4. **Mechanistic Multi-Stream Calibration** — jointly fitting compartmental / age-structured / spatial models to cases, hospitalizations, mortality, and serosurveys with calibrated UQ.
5. **Probabilistic Forecasting & Structural Model Selection** — proper scoring rules (WIS / coverage) across seasonality, waning immunity, surveillance shifts, and formal multi-model selection.
6. **Codebase Auditing, Scientific Debugging & Replication** — diagnosing subtle scientific defects (contact reciprocity, denominator errors, VE decay miscalibration, leaky holdouts) in realistic modeling codebases.
7. **Endemic, Chronic & Complex Pathogen Dynamics** — latency, subclinical transmission, multi-strain or age-shift dynamics, dual counterfactual baselines, health-economic opportunity-cost frontiers.
8. **Adaptive / Reactive Control & Sequential Policy** — surveillance-triggered campaigns, threshold rules under reporting lags, multi-stage allocation under uncertainty.

---

## 4. Public vs. Private Split

- **Public Repository (`examples/`):** Ships the complete harness, all graders, fair-baseline adapters, statistical comparison tooling, and **5 public example tasks** (2 Micro, 1 E2E v1, 1 E2E v2, 1 Stress) so anyone can audit, test, extend, and reproduce the evaluation methodology locally.
- **Private Locked Suite (`DMB_PRIVATE_TASKS_DIR`):** A separate, cryptographically pre-registered suite of 40–50 held-out tasks (plus private dev tasks) kept strictly out of public circulation and verified via `dmb manifest verify` prior to official evaluations. See [PRIVATE_EVALUATION_PROTOCOL.md](PRIVATE_EVALUATION_PROTOCOL.md).
