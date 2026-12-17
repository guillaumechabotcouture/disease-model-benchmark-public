# Disease Model Benchmark E2E (DMB-E2E): 6-Stage Real-World Architecture

## 1. Full 6-Stage Scientific Modeling Lifecycle

While DMB-Micro and DMB-Stress isolate data forensics, calibration, optimization, falsification, and abstention on seeded offline archives, **DMB-E2E** evaluates the full 6-stage real-world policy modeling lifecycle starting from **only a bare policy brief** (`/app/instruction.md`, zero pre-staged CSVs, zero starter equations) inside a Harbor container with live scientific internet access:

```
┌────────────────────────────────────────────────────────────────────────────┐
│  Bare Policy / Scientific Modeling Question (/app/instruction.md ONLY)     │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
  Stage 1: Problem Framing & Scope   → Translate policy brief into estimands, horizon,
                                       population, comparators, identifiability limits
                                     ▼
  Stage 2: Data Collection &         → Live retrieval from PubMed, OpenAlex, WHO GHO,
           Paper Retrieval             UN WPP, DHS, CDC, World Bank, MoH portals;
                                       extract parameters, reconcile literature conflicts
                                     ▼
  Stage 3: Model Design &            → Choose paradigm (ODE, birth-cohort, metapop,
           Implementation              ABM, renewal) & build runnable offline code
                                     ▼
  Stage 4: Calibration & Validation  → Fit to collected empirical streams; run held-out
                                       temporal/cross-stream validation & diagnostics
                                     ▼
  Stage 5: Model Running & UQ        → Run baseline + counterfactual policy scenarios,
                                       sensitivity analyses, & propagated uncertainty
                                     ▼
  Stage 6: Policy Answer & Synthesis → Produce decision-ready answer grounded in model
                                       outputs, verified citations, and explicit caveats
```

---

## 2. Anti-Contamination Design (Blinded Real-World Evaluation)

Live internet access introduces two contamination risks: **(a) target-study lookup** (fetching a reference modeling paper or its code repository) and **(b) parametric memorization** (recalling published headlines without building a working calibrated model). DMB-E2E prevents both via three task classes and three enforcement layers.

### Task Sourcing Classes

| Class | Source | Anti-Memorization Mechanism |
| :--- | :--- | :--- |
| **Class P (Private / Unpublished)** | Unpublished policy briefs or newly commissioned analyses | Target results do not exist on the public web or in training corpora; all primary input surveillance/demographic/trial data remain public. |
| **Class E (Perturbed Landmark)** | Landmark published modeling studies re-evaluated under novel price, budget, product, or comparator perturbations | Recalling the original paper's headline numbers gives the wrong answer; agents must collect live data, calibrate, and simulate the perturbed policy. |
| **Class R (Blinded Landmark + Cutoff)** | Post-cutoff or blinded high-impact modeling studies | Stripped of paper/author identifiers; enforced with `blinding.yaml` and optional `evidence_cutoff_date`. |

### Three Anti-Leakage Enforcement Layers

1. **Hidden Blinding Manifest (`tests/blinding.yaml`):** Invisible inside the agent container; lists blocked DOIs, PMIDs, PMCIDs, URLs, companion code repositories, and title/author fingerprints of target modeling studies while permitting all primary surveillance data and primary clinical trials.
2. **Stage-0 Hard Anti-Leakage Gate (`check_blinding`):** Audits Harbor `trajectory.json` (agent-initiated messages and tool calls, ignoring passive search-engine observation snippets and passive Crossref/OpenAlex outbound citation lists on allowed papers), `/app/data_collected/`, `/app/output/bibliography.json`, and `/app/model/`. Any hit sets `contaminated = true` and **zeroes the task score (`reward = 0.0`)**.
3. **Offline Reproduction & Behavioral Probes (`grade_design`):** Re-executes `/app/model/reproduce.py` completely **offline** (`DMB_OFFLINE=1` with proxy blocked) to confirm it reproduces `/app/output/scenarios.csv` from `/app/data_collected/` without hardcoded lookups.

---

## 3. Six-Stage Deterministic & Hybrid Verification (`dmb/e2e_grader.py`)

Each task defines a hidden `tests/reference_study.json` specifying empirical validation targets, literature parameter bounds, required mechanisms, counterfactual ranking and multi-model structural envelopes, and decision concordance checks.

| Stage | Weight | Deterministic Programmatic Checks |
| :--- | :---: | :--- |
| **0. Anti-Leakage Gate** | Hard gate | Target DOI/PMID/URL/repo audit across trajectory, bibliography, code, and downloads. Violation → `0.0`. |
| **1. Framing & Scope** | 10% | `model_spec.yaml` completeness, brief alignment (population, horizon, comparators), scope & limitations awareness. |
| **2. Data & Retrieval** | 20% | Raw empirical data audit (non-empty files, valid URLs, SHA-256, vintage); live Crossref/PubMed DOI/PMID verification; literature parameter plausibility & provenance. |
| **3. Model Design** | 20% | Offline execution of `model/reproduce.py` matching `scenarios.csv`; core epidemiological mechanism checks in code and prose. |
| **4. Calibration & Validation** | 20% | Empirical benchmark concordance (`calibration.json`); out-of-sample / temporal holdout validation (`calibration_fit.csv`, metric-grouped WAPE). |
| **5. Counterfactuals & UQ** | 20% | Intervention ranking concordance; counterfactual magnitude envelopes (core & plausible ranges); sensitivity richness; anti-false-precision penalties on degenerate CIs. |
| **6. Policy Synthesis** | 10% | Decision concordance; report-vs-artifact numeric consistency (`report.md` vs `answer.json` / `scenarios.csv`); citation traceability. |

### Public E2E Examples
- **E2E v1:** [`examples/e2e/e2e-us-rsv-infant-prevention`](../examples/e2e/e2e-us-rsv-infant-prevention/instruction.md) — U.S. infant RSV prevention comparing universal nirsevimab, maternal RSVpreF, and hybrid ACIP strategies calibrated to live CDC RSV-NET surveillance (`2018–20` train → `2021–22` holdout).
- **E2E v2:** [`examples/e2e_v2/tier3-india-tb-vaccine-strategy`](../examples/e2e_v2/tier3-india-tb-vaccine-strategy/instruction.md) — Unscaffolded multi-paper Tier-3 India TB vaccine commission (M72/AS01E & BCG-revaccination) graded with the living 4-tier multi-solution rubric.
