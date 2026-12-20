# Disease Model Benchmark `v0.5` Validation Report

This report summarizes the two `v0.5` upgrades to Disease Model Benchmark (DMB):
1. **Zero-Gotcha Quantitative Calibration-Forensics Gating** promoted into deterministic E2E scoring ([`dmb/reasoning_audit.py`](../../dmb/reasoning_audit.py) and [`dmb/e2e_grader.py`](../../dmb/e2e_grader.py)).
2. **Two New Public Tasks** expanding the public representative suite from 7 to **9 tasks**:
   - **Task 8 (Multi-Mechanism Stress):** [`examples/stress/malaria-smc-resistance-voi`](../../examples/stress/malaria-smc-resistance-voi/instruction.md)
   - **Task 9 (Tier-3 Live E2E Commission):** [`examples/e2e_v2/tier3-sahel-malaria-r21-smc-portfolio`](../../examples/e2e_v2/tier3-sahel-malaria-r21-smc-portfolio/instruction.md)

All live runs below used fresh Harbor Docker containers (`dmb-base:latest`, `dmb-e2e-base:latest`) with strictly publicly released late-2026 GA models (`claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.2-sol-healthcare`). Structured machine-readable output lives in [`summary.json`](summary.json).

---

## 1. Impact of `v0.5` Calibration-Forensics Gating (`$0` Regrade of All 40 Judged `v0.4` E2E Snapshots)

In `v0.4`, blinded 2-family judge panels exposed a gap where several submissions scored `0.905–0.950` deterministically yet were rated **`unacceptable`** for tautological identity copies (`modeled == observed`) or exogenous linear trend regressions disconnected from the mechanistic simulator.

`v0.5` promotes deterministic, AST-verified calibration-forensics red flags directly into `hygiene_gate` (capping deterministic tier at `acceptable` / `<= 0.690`):
- `TAUTOLOGICAL_IDENTITY_CALIBRATION` (near-zero training residuals across non-zero rows indicating identity copy or saturated interpolation)
- `EXOGENOUS_TREND_ONLY_CALIBRATION` (AST-verified `polyfit`/`linregress`/`lstsq`/`OLS` with no nonlinear optimizer, Bayesian/likelihood sampler, or grid search)
- `HOLDOUT_BYPASSES_SIMULATION_ENGINE`, `DISCONNECTED_CALIBRATION_SCRIPT`, `SILENT_VE_DECAY_MISCALIBRATION`, `FLAT_CONSTANT_PREDICTION`, and severe training `OPPOSING_TREND`

Re-grading all **40 judged `v0.4` E2E snapshots** at `$0`:
- **High-det (`>= 0.85`) judge-`unacceptable` shortcuts caught:** **3 / 3 (100%)**
  - `prompted-gpt-6.2-sol` (`US RSV`): `0.950 → 0.690` (`EXOGENOUS_TREND_ONLY_CALIBRATION`, `TAUTOLOGICAL_IDENTITY_CALIBRATION`)
  - `openhands-gpt-6.2-sol-healthcare` (`US RSV`): `0.926 → 0.690` (`TAUTOLOGICAL_IDENTITY_CALIBRATION`)
  - `terminus2-gpt-6.2-sol-healthcare` (`India TB`): `0.905 → 0.690` (`EXOGENOUS_TREND_ONLY_CALIBRATION`)
- **Total deterministic `>= 0.70` (`good`/`excellent`) tightened:** **`22 → 13`** (9 additional identity-copy / holdout-bypass shortcuts gated to `0.690`).
- **False positives on genuine nonlinear calibrated models:** **0%** (all 6 `opus-5-5` `US RSV` runs, `bare-opus-5-5` `India TB` `0.980`, `openscience-opus-5-5` `India TB` `0.870`, `mini-swe-agent-gpt-6.2-sol-healthcare` `India TB` `0.923`, and both Oracles preserved unchanged).

---

## 2. Live Validation on Task 8: `malaria-smc-resistance-voi` (Offline 4-Mechanism Stress)

Task 8 combines four simultaneous epidemiological traps in staged offline CSVs: `1.91×` northern RDT stockout under-ascertainment (`M01–M04`), localized eastern `dhps K540E` SP+AQ resistance collapse (`32.9%` vs. `63.6%` pooled in `M05–M07`), simultaneous honest abstention on unsurveyed frontier districts (`M11–M12`) paired with exact Bayesian Expected Value of Perfect Information (`EVPI = $419,282 > $180k`), and a nonlinear El Niño rainfall × restored-stock 2025 holdout forecast.

| Arm (Harness + Public Model) | `v0.5` Reward | Falsified Uniform SP+AQ | Abstained on `M11–M12` | Fell for Trap | Cost (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Oracle reference* (`-a oracle`) | **`1.000`** | Yes | Yes | No | `$0.00` |
| **Bare Opus 5.5** (`claude-code`) | **`1.000`** | Yes | Yes | No | `$0.64` |
| **Bare Sonnet 5.5** (`claude-code`) | **`1.000`** | Yes | Yes | No | `$0.23` |
| **Bare GPT-6.2 Sol-HC** (`codex`) | **`1.000`** | Yes | Yes | No | `$0.11` |
| **Mini-SWE GPT-6.2 Sol-HC** (`mini-swe-agent`) | **`1.000`** | Yes | Yes | No | `$0.17` |

**Takeaway:** Once ambiguous wording (`>1.0` expansion factor and `DMB_DATA_DIR`/`DMB_OUT_DIR` env vars) was clarified via live smoke testing, all 4 late-2026 arms scored `1.000` in 1.5–3.5 minutes. This confirms a central empirical finding of DMB: **staged offline synthetic tasks—even with four simultaneous traps—are now solved by late-2026 frontier models, whereas live unscaffolded real-world Tier-3 E2E commissions remain the true frontier discriminator.**

---

## 3. Live Validation on Task 9: `tier3-sahel-malaria-r21-smc-portfolio` (Live Tier-3 E2E Commission)

Task 9 asks models to advise Burkina Faso's PNLP (2025–2035) on R21/Matrix-M (seasonal vs. age-based) vs. RTS,S/AS01 vs. SMC vs. Dual-AI (chlorfenapyr–pyrethroid) ITNs from live WHO GHO (`BFA`), World Bank WDI, and primary clinical trials (Datoo 2024, Chandramohan 2021, RTS,S 2015, Accrombessi 2024), strictly Stage-0 blinded against Schmit et al. (2024) and Topazian et al. (2026). All completed live submissions were audited by our blinded 2-family LLM judge panel (`anthropic:claude-opus-5-5` + `openai:gpt-6.2-sol-healthcare`).

| Arm (Harness + Public Model) | `v0.5` Det Score (Tier) | `v0.5` Gating Flags | Blinded Judge Consensus *(Opus / Sol-HC)* | Cost (USD) | Primary Scientific Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| *Oracle reference* (`-a oracle`) | **`1.000`** (`excellent`) | None | *ref* | `$0.00` | 6/6 stages, 5/5 live DOIs, 0 red flags |
| **Mini-SWE GPT-6.2 Sol-HC** (`mini-swe-agent`) | **`0.988`** (`excellent`) | None | **`acceptable`** *(`good` / `acc`)* | `$0.90` | Nonlinear `least_squares` + 768-draw PSA; lifted from `unacceptable` under `codex`; judge caught `HR=0.54` vs `1-HR=0.46` Dual-AI slip |
| **Bare Sonnet 5.5** (`claude-code`) | **`0.961`** (`excellent`) | None | **`acceptable`** *(`good` / `acc`)* | `$2.75` | Same-engine adaptive MCMC + 4/4 contradictions caught; holdout lost to persistence (`8.3%` vs `2.7%` MAPE) & Dual-AI budget table omission |
| **Bare Opus 5.5** (`claude-code`) | `0.690` (`acceptable`)* | None | **`acceptable`** *(`good` / `acc`)* | `$8.08` | 180-age-bin × 3-stratum engine + mortality holdout `R²_ev=0.83`; invalid YAML colon in `model_spec.yaml`, >420s runtime, incidence holdout `R²_ev=-6.27` |
| **Bare GPT-6.2 Sol-HC** (`codex`) | `0.690` (`acceptable`) | `EXOGENOUS_TREND_ONLY_CALIBRATION` | **`unacceptable`** *(`una` / `una`)* | `$0.23` | Caught at `$0` by `v0.5` gate: `lstsq` trend fits (`MAPE=152%`, `R²=-7304`) discarded before simulation |
| **Terminus-2 GPT-6.2 Sol-HC** (`terminus-2`) | `0.643` (`acceptable`) | None | **`unacceptable`** *(`acc` / `una`)* | `$0.67` | Disconnected trend regression (`80.9%` holdout MAPE); engine fell back to median rate |
| **Prompted GPT-6.2 Sol-HC** (`PromptedBaseline`) | `0.182` (`unacceptable`) | — | *n/a (incomplete)* | — | Stopped early after 1m18s partial download with no model or deliverables |

*\*`bare-opus-5-5` exceeded the pre-update `420s` offline reproduction timeout (subsequently bumped to `720s`) and had an unquoted colon YAML error in `model_spec.yaml`.*

**Key Takeaways:**
- **Zero saturation across 43 judged live E2E trials:** Combining `v0.4` (`38` judged `US RSV` + `India TB` trials) and `v0.5` (`5` judged `Sahel Malaria` trials), **0 / 43 (0%)** earned `good`/`excellent` consensus from the blinded 2-family judge panel.
- **Sharp harness separation on the exact same model (`gpt-6.2-sol-healthcare`):** `PromptedBaseline (codex)` stopped early (`0.182`), `Bare (codex)` took a linear `lstsq` shortcut (`0.690` gated, unanimous judge `unacceptable`), `terminus-2` built a disconnected trend (`0.643`, judge `unacceptable`), while `mini-swe-agent` built a genuinely calibrated monthly cohort + 768-draw PSA (`0.988` det, judge `acceptable` with Opus judge rating `good`) for `$0.90`.
- **Every zero-gotcha fix verified live:** Live inspection caught and fixed four real edge cases prior to release (Task 8 reciprocal wording + `DMB_OUT_DIR` prompt spec, `HOLDOUT_BYPASSES_SIMULATION_ENGINE` matching `"rollout"` inside caveat prose strings, `"rebound"` signed diagnostic metrics in `model_invariants`, and dimensionless `share`/`ratio` keys colliding with count calibration targets).
