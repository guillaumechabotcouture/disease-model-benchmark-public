# Founding Public Showcase Results (`v0.2` — 4 Offline Tasks, Public Models Only)

Reproducible founding pilot results across **5 harness/model arms** and **4 diverse offline benchmark tasks** (**20 live Harbor Docker trials**), strictly on **publicly released models** (`anthropic/claude-sonnet-4-6`, `openai/gpt-5.2`). All paired statistical comparisons were computed directly by `dmb compare` and saved alongside this summary.

## Headline Multi-Arm Results & Quality-vs-Cost Pareto Frontier

Metric: `quality_gated` (`[0, 1]`, pass threshold `0.70`). Un-gated raw quality is shown in parentheses where a hard provenance gate applied.

| Tier | Arm (Harness + Public Model) | `synthetic-abstention` | `flu-vaccine-indirect` | `tb-acf-screening` | `arbovirus-nowcast` | 4-Task Gated Mean | Mean Cost / Task | Total Cost | Pareto Optimal |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref* | **Oracle reference** (`-a oracle`) | `1.000` | `1.000` | `0.956` | `0.970` | **`0.981`** | `$0.00` | `$0.00` | *ref* |
| **Tier 2** | **Prompted Claude** (`PromptedBaselineAgent` v1.0.0 + `claude-code`, `claude-sonnet-4-6`) | **`1.000`** | **`1.000`** | **`0.956`** | **`0.914`** | **`0.967`** | `$1.34` | `$5.36` | **YES** |
| **Tier 3** | **OpenHands SDK (Claude)** (`openhands-sdk`, `claude-sonnet-4-6`) | `0.980` | **`1.000`** | **`0.956`** | `0.876` | **`0.953`** | `$0.54` | `$2.15` | **YES** |
| **Tier 1** | **Bare Claude** (`claude-code`, `claude-sonnet-4-6`) | `0.984` | **`1.000`** | **`0.956`** | `0.841` | **`0.945`** | `$0.62` | `$2.48` | no *(dominated by OpenHands SDK)* |
| **Tier 1** | **Bare Codex** (`codex`, `openai/gpt-5.2`) | `0.998` | **`1.000`** | `0.220` *(raw `0.856`)*¹ | `0.906` | **`0.781`** *(raw `0.940`)* | **`$0.32`** | **`$1.26`** | **YES** *(lowest cost)* |
| **Tier 4** | **Modeling-Agentic v4** (`claude-sonnet-4-6` builder + `gpt-5.2` critic, 40m wall cap)² | `0.520`² | `0.100`² | **`0.956`** | `0.000`³ | **`0.394`** | `$3.51` | `$14.04` | no |

> **Footnotes & Honest Diagnostics**
> 1. **Bare Codex (`tb-acf-screening`):** Solved 9/10 districts (`allocation_concordance = 0.900`, `value_ratio = 0.968`, un-gated `quality = 0.856`) at just `$0.12`, but cited `0/4` input filenames in `output/report.md`, tripping DMB's forensics provenance gate (`quality_gated = 0.220`).
> 2. **Modeling-Agentic v4 wall-budget mismatch on small micro tasks:** Configured with `--ak wall_budget_sec=2400` (40m cap), the heavy 5-stage scientific research pipeline (Stage 1 EDA + acquisition → Stage 1.25 Codex critic + data top-up → Stage 2a Bayesian calibration + plots + EVSI + repair loops) hit the wall-clock cutoff in Stage 2a (`status=blocked_calibration`) before Stage 3 output packaging on 3 tasks:
>    - On `example-synthetic-abstention` (`$6.09`), it passed **100% of forensics, confounding (`2.49x` near `2.5x`), RCT falsification, and honest `ChloroGrid` abstention checks**, missing only Stage 3 `answer.json` / `holdout_predictions.csv` / `reproduce.py`.
>    - On `flu-vaccine-indirect` (`$3.97`), Stage 1 made 64 live HTTP literature calls on a self-contained offline task before timing out in Stage 2a.
>    - On `tb-acf-screening` (`$3.00`), it emitted verified deliverables early and matched the exact oracle score (`0.956`).
> 3. **Modeling-Agentic v4 upstream bug surfaced on `arbovirus-nowcast-scope` (`$0.99`):** Crashed in Stage 1.25 (`ValueError: Unsupported holdout_seal operator: 'lte'`) inside `v3/holdout_seal.py` when `claude-sonnet-4-6` emitted `op: 'lte'` instead of `'<='` in its seal specification.

---

## Paired Statistical Comparisons (`dmb compare`)

Full JSON outputs are committed in this directory:

- [`summary.json`](summary.json) — 5-arm Pareto frontier & per-task matrix.
- [`bare_vs_prompted_claude.json`](bare_vs_prompted_claude.json) — **Prompted Claude vs. Bare Claude** (`claude-sonnet-4-6`): mean delta **`+0.0222`** (95% paired bootstrap CI `[+0.0000, +0.0548]`), closing ~71% of the remaining gap to oracle (`0.9815`) at `+$0.72/task` (`$0.62 → $1.34`). Largest gain on `arbovirus-nowcast-scope` (`0.841 → 0.914`, `+0.073`).
- [`bare_vs_openhands_claude.json`](bare_vs_openhands_claude.json) — **OpenHands SDK vs. Bare Claude** (`claude-sonnet-4-6`): mean delta **`+0.0077`** (`0.9451 → 0.9528`) while **reducing cost by `-$0.08/task`** (`$0.62 → $0.54`), strictly Pareto-dominating Bare Claude on these 4 tasks (`+0.035` lift on `arbovirus-nowcast-scope`).
- [`bare_claude_vs_codex.json`](bare_claude_vs_codex.json) — **Bare Codex (`gpt-5.2`) vs. Bare Claude (`claude-sonnet-4-6`)**: Codex is **2× cheaper** (`$0.32/task` vs. `$0.62/task`) and beats Bare Claude on 2 of 4 tasks (`arbovirus-nowcast-scope`: `0.906` vs `0.841`; `example-synthetic-abstention`: `0.998` vs `0.984`), but drops `0.736` gated points on `tb-acf-screening` due to the provenance gate (`0/4` inputs cited).
- [`prompted_vs_modeling_agentic_v4.json`](prompted_vs_modeling_agentic_v4.json) — **Modeling-Agentic v4 vs. Prompted Claude**: `-0.5734` (`+$2.17/task`) under a 40m wall cap on short offline tasks, illustrating why quality-vs-cost Pareto evaluation matters: heavy multi-stage scientific exoskeletons should be matched to multi-hour unscaffolded **Tier-3 E2E** commissions (`tier3-india-tb-vaccine-strategy`) rather than 5-minute pre-staged micro tasks.

---

## Key Takeaways & Next Planned Expansion

1. **Right-sizing scaffolds matters:** On self-contained offline micro/stress tasks, a versioned 1-page epidemiological protocol (`PromptedBaselineAgent` v1.0.0) achieves `0.967` mean quality (near oracle `0.981`) for `$1.34/task`, and `openhands-sdk` hits `0.953` for `$0.54/task`.
2. **Hard provenance gates catch real bare-model shortcuts:** Without `inputs_referenced` gating, `Bare Codex` would have looked virtually tied (`0.940` raw vs. `0.945` Bare Claude) despite omitting all data provenance from its policy report.
3. **Upcoming additions to `results/founding_v0.2/`:**
   - **Real-world Tier-3 E2E (`tier3-india-tb-vaccine-strategy`):** Full 3-hour budget comparison (`Bare Claude` vs `Prompted Claude` vs `OpenHands SDK` vs `Modeling-Agentic v4`), where live literature acquisition, Nikshay notification forensics, multi-model visual calibration review, and dual-baseline policy analysis create the steepest bare-vs-exoskeleton separation.
   - **Additional model families & external scientific harnesses:** `gemini/gemini-2.5-pro` (`gemini-cli`), `deepseek/deepseek-reasoner` (`openhands-sdk` + `PromptedBaselineAgent`), and `openscience_harbor.agent:OpenScienceAgent` ([`synthetic-sciences/openscience`](https://github.com/synthetic-sciences/openscience)).

---

## Reproducing These Runs

```bash
# 1. Inspect planned Harbor commands (dry-run)
bash scripts/run_founding_pilot.sh --env-file /path/to/.env

# 2. Execute arms on the 4 fast offline tasks (requires Docker + provider API keys)
for task in \
  examples/stress/example-synthetic-abstention \
  examples/micro/flu-vaccine-indirect \
  examples/micro/tb-acf-screening \
  examples/micro/arbovirus-nowcast-scope; do
  tid=$(basename "$task")
  harbor run -y --agent-setup-timeout-multiplier 3.0 -p "$task" \
    -a claude-code -m anthropic/claude-sonnet-4-6 \
    --env-file /path/to/.env --jobs-dir jobs/founding_v0.2/bare-claude --job-name "$tid"
  harbor run -y --agent-setup-timeout-multiplier 3.0 -p "$task" \
    -a dmb.agents.prompted_baseline:PromptedBaselineAgent -m anthropic/claude-sonnet-4-6 \
    --ak base_agent=claude-code \
    --env-file /path/to/.env --jobs-dir jobs/founding_v0.2/prompted-claude --job-name "$tid"
  harbor run -y --agent-setup-timeout-multiplier 3.0 -p "$task" \
    -a openhands-sdk -m anthropic/claude-sonnet-4-6 \
    --env-file /path/to/.env --jobs-dir jobs/founding_v0.2/openhands-claude --job-name "$tid"
  harbor run -y --agent-setup-timeout-multiplier 3.0 -p "$task" \
    -a codex -m openai/gpt-5.2 \
    --env-file /path/to/.env --jobs-dir jobs/founding_v0.2/bare-codex --job-name "$tid"
done

# 3. Generate paired statistical comparisons & Pareto summaries
dmb compare jobs/founding_v0.2/bare-claude jobs/founding_v0.2/prompted-claude \
  --arm-names "Bare Claude (claude-sonnet-4-6)" "Prompted Claude (claude-sonnet-4-6)" \
  --out results/founding_v0.2/bare_vs_prompted_claude.json
```

> **Note on Private Locked Suite:** Results here reflect open **Public-7** tasks for full community reproducibility. Official held-out leaderboard evaluations run against the cryptographically pre-registered 40–50 task private suite (`dmb manifest verify`) and publish only aggregate `suite_sha256` + `dmb compare` statistics.
