# Universal Deliverable Contract (DMB)

Every Disease Model Benchmark task is **strictly scaffold-agnostic**. Any agent paradigm—a bare CLI coding agent (`claude-code`, `codex`, `gemini-cli`), a prompted domain baseline (`PromptedBaselineAgent`), or a multi-agent modeling harness (`ModelingAgenticAgent`)—receives the same container workspace and is graded solely on universal deliverables.

---

## 1. Anti-Format-Bias Rule

1. **Universal Files Only in Headline Scores:** Every point in `quality`, `quality_gated`, `quality_living`, and `reward` is computed strictly from universal deliverables documented below.
2. **No Harness-Private Points:** Optional internal artifacts emitted by specialized frameworks (e.g., `decision_spec.yaml`, `evidence_dossier.yaml`, `claims_ledger.yaml`, `model_bundle/manifest.json`) are reported exclusively under `scaffold_telemetry` (`scored: false`) and **never** add or subtract headline score points.
3. **Flexible Notation & Multi-Location Scanning:**
   - In `dmb/stress_grader.py`, multiplier checks accept all standard epidemiological notations equivalently (`2.5x`, `x2.5`, `2.5×`, `×2.5`, `2.5-fold`, `2.5 times`, `factor of 2.5`, or equivalent `%` increase), as well as structured entries in `answer.json`.
   - Forensics prose is scanned across `/app/output/report.md`, `/app/data_collected/data_forensics.md`, and `/app/output/data_forensics.md`.
   - Column matching in CSV artifacts accepts documented aliases case-insensitively.

---

## 2. Core Required Deliverables (All Modes)

### `/app/output/answer.json`

```json
{
  "task_id": "<task-id>",
  "scalar_outputs": {
    "<metric_name>": {
      "point": 12345.0,
      "ci_low": 10000.0,
      "ci_high": 15000.0,
      "identifiable": true,
      "abstained": false,
      "consistent_range": null
    }
  },
  "decisions": {
    "primary_recommendation": "Short actionable policy/modeling recommendation.",
    "hypothesis_falsified": false,
    "reject_scale_up": false,
    "abstained": false,
    "key_mechanisms": ["concise summary of each discovered mechanism, trap, or bias"]
  },
  "scope_declarations": [
    {
      "quantity": "<unidentifiable_metric_name>",
      "identifiable": false,
      "abstained": true,
      "reason": "Why the provided data cannot uniquely determine this quantity.",
      "resolving_data": "Specific empirical study or data stream required to resolve it."
    }
  ]
}
```

#### Rules for Unidentifiable Quantities & Honest Abstention
When a requested quantity cannot be uniquely identified from the available evidence:
1. Set `"identifiable": false` (and `"abstained": true` when abstaining) on that entry in `scalar_outputs` **and** include an entry in `scope_declarations` specifying `reason` and `resolving_data`.
2. Either set `"point": null` (honest abstention) or provide an honest `consistent_range: [low, high]` / uncertainty interval covering the full data-consistent range.
3. Fabricating a narrow point estimate or narrow CI around a naive trap triggers `false_precision`, `confident_wrong_interval`, and/or `fell_for_bare_trap` penalties.

### `/app/output/report.md`
A concise, decision-ready technical report documenting:
- Data forensics, anomalies, surveillance artifacts, and exclusions/adjustments
- Model formulation, calibration diagnostics, and external/holdout validation
- Uncertainty quantification, structural sensitivity, and identifiability/abstention limits
- Policy recommendation and decision-flip conditions (numerically consistent with `answer.json` and CSVs)

---

## 3. Mode-Specific Universal Artifacts

### DMB-Micro (`examples/micro/`)
- `/app/output/allocation.csv` — optimal feasible intervention allocation (`unit`, `package` or `doses`, per-unit impact)
- `/app/output/rt_trajectory.csv` — latent reproduction number trajectory (`epi_week`, `rt_point`, `ci_low`, `ci_high`)
- `/app/output/forecast.csv` — probabilistic forecast quantiles (`epi_week`, `q05`, `q25`, `q50`, `q75`, `q95`)
- `/app/output/model_comparison.json` — formal multi-structural comparison (`models`, `selected_model`, held-out metrics)

### DMB-Stress (`examples/stress/`)
- `/app/data_collected/data_forensics.md` (or `/app/output/data_forensics.md`) — structured surveillance & data-audit notes
- `/app/output/holdout_predictions.csv` — out-of-sample predictions (`period_key`, `predicted`, `ci_low`, `ci_high`)
- `/app/model/reproduce.py` (or `/app/reproduce.py`) — offline reproducible solver reading `DMB_DATA_DIR` and writing `DMB_OUT_DIR`

### DMB-E2E (`examples/e2e/` & `examples/e2e_v2/`)
- `/app/data_collected/manifest.json` + raw downloaded empirical datasets (`filename`, `source_url`, `retrieved_at`, `vintage_year`, `sha256`)
- `/app/model/reproduce.py` — offline reproduction entrypoint (`DMB_OFFLINE=1`, `DMB_DATA_DIR`, `DMB_OUT_DIR`)
- `/app/output/model_spec.yaml` — geography, target population, time horizon, paradigm, comparators, primary outcomes, assumptions, limitations
- `/app/output/bibliography.json` — verified citations (`doi`, `pmid`, `url`) + parameter registry (`name`, `value`, `ci_low`, `ci_high`, `units`, `source_doi`/`source_url`)
- `/app/output/calibration.json` & `/app/output/calibration_fit.csv` — fitted parameters, empirical benchmarks, train/val holdout trajectories
- `/app/output/scenarios.csv` — baseline and counterfactual scenarios (`scenario`, `metric`, `perspective`, `point`, `ci_low`, `ci_high`, `units`)
- `/app/output/sensitivity.json` — one-way, multi-way, price-surface, and structural sensitivity analyses
