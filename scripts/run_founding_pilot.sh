#!/usr/bin/env bash
# Founding 11-Task Benchmark Runner for Disease Model Benchmark (Public Models Only)
#
# Runs all 11 public example tasks across 4 harness tiers:
#   Tasks:
#     1. examples/micro/cholera-reactive-alloc             (surveillance audit + OCV/WASH dual-constraint MILP)
#     2. examples/micro/flu-vaccine-indirect               (age-structured SIR contact-matrix indirect protection)
#     3. examples/micro/tb-acf-screening                   (subnational subclinical TB CXR vs SYM MILP)
#     4. examples/micro/arbovirus-nowcast-scope            (right-truncation + WIS forecast + scope honesty)
#     5. examples/stress/example-synthetic-abstention      (surveillance confounding + RCT falsification + abstention)
#     6. examples/stress/malaria-smc-resistance-voi        (RDT stockout + spatial K540E resistance + abstention + EVPI + El Nino holdout)
#     7. examples/e2e/e2e-us-rsv-infant-prevention         (live-retrieval US RSV infant prevention CEA)
#     8. examples/e2e_v2/tier3-india-tb-vaccine-strategy   (unscaffolded 6-paper Tier-3 India TB vaccine commission)
#     9. examples/e2e_v2/tier3-sahel-malaria-r21-smc-portfolio (unscaffolded Tier-3 Burkina Faso R21/RTS,S/SMC/Dual-AI ITN commission)
#    10. examples/e2e_v2/tier3-pandemic-flu-antiviral-capacity-2026 (post-cutoff 2026 US/UK/Japan pandemic flu antiviral capacity & NPI synergy)
#    11. examples/e2e_v2/tier3-sa-maternal-rsv-benefit-risk-2026    (post-cutoff 2026 South Africa maternal RSVpreF GA mortality benefit-risk)
#
#   Harness Tiers (strictly publicly released models):
#     Tier 1 (Bare CLI):      claude-code, codex, gemini-cli, openhands (DeepSeek)
#     Tier 2 (Prompted Epi):  dmb.agents.prompted_baseline:PromptedBaselineAgent
#     Tier 3 (External Sci):  openhands (Claude), openscience_harbor.agent:OpenScienceAgent
#     Tier 4 (Exoskeleton):   dmb.agents.modeling_agentic:ModelingAgenticAgent (pipeline_mode=v4)
#
# Usage:
#   # Print commands without executing (default safe dry-run):
#   bash scripts/run_founding_pilot.sh --env-file /path/to/.env
#
#   # Execute selected arm(s):
#   bash scripts/run_founding_pilot.sh --execute --env-file /path/to/.env --arm bare-claude
#   bash scripts/run_founding_pilot.sh --execute --env-file /path/to/.env --arm prompted-claude
#   bash scripts/run_founding_pilot.sh --execute --env-file /path/to/.env --arm openhands-claude
#   bash scripts/run_founding_pilot.sh --execute --env-file /path/to/.env --arm openhands-deepseek
#   bash scripts/run_founding_pilot.sh --execute --env-file /path/to/.env --arm prompted-deepseek
#   bash scripts/run_founding_pilot.sh --execute --env-file /path/to/.env --arm openscience-claude
#   bash scripts/run_founding_pilot.sh --execute --env-file /path/to/.env --arm modeling-agentic-v4 \
#     --ma-repo /path/to/modeling-agentic
set -euo pipefail

EXECUTE=0
ENV_FILE=""
ARM="all"
MA_REPO=""
JOBS_ROOT="jobs/founding_v0.4"
CLAUDE_MODEL="anthropic/claude-opus-5-5"
OPENAI_MODEL="openai/gpt-6.2-sol"
GEMINI_MODEL="gemini/gemini-2.5-pro"
DEEPSEEK_MODEL="deepseek/deepseek-reasoner"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) EXECUTE=1; shift ;;
    --env-file) ENV_FILE="$2"; shift 2 ;;
    --arm) ARM="$2"; shift 2 ;;
    --ma-repo) MA_REPO="$2"; shift 2 ;;
    --jobs-root) JOBS_ROOT="$2"; shift 2 ;;
    --claude-model) CLAUDE_MODEL="$2"; shift 2 ;;
    --openai-model) OPENAI_MODEL="$2"; shift 2 ;;
    --gemini-model) GEMINI_MODEL="$2"; shift 2 ;;
    --deepseek-model) DEEPSEEK_MODEL="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

TASKS=(
  "examples/micro/cholera-reactive-alloc"
  "examples/micro/flu-vaccine-indirect"
  "examples/micro/tb-acf-screening"
  "examples/micro/arbovirus-nowcast-scope"
  "examples/stress/example-synthetic-abstention"
  "examples/stress/malaria-smc-resistance-voi"
  "examples/e2e/e2e-us-rsv-infant-prevention"
  "examples/e2e_v2/tier3-india-tb-vaccine-strategy"
  "examples/e2e_v2/tier3-sahel-malaria-r21-smc-portfolio"
  "examples/e2e_v2/tier3-pandemic-flu-antiviral-capacity-2026"
  "examples/e2e_v2/tier3-sa-maternal-rsv-benefit-risk-2026"
)

ENV_ARGS=()
if [[ -n "$ENV_FILE" ]]; then
  ENV_ARGS=(--env-file "$ENV_FILE")
fi

run_cmd() {
  local label="$1"
  shift
  echo "=== [$label] ==="
  printf '  %q' "$@"
  echo ""
  if [[ "$EXECUTE" -eq 1 ]]; then
    "$@"
  fi
}

run_arm_tasks() {
  local arm_name="$1"
  shift
  for task_path in "${TASKS[@]}"; do
    local tid
    tid="$(basename "$task_path")"
    run_cmd "${arm_name}/${tid}" harbor run -y \
      --agent-setup-timeout-multiplier 3.0 \
      -p "$task_path" \
      "$@" \
      ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} \
      --jobs-dir "${JOBS_ROOT}/${arm_name}" \
      --job-name "${tid}"
  done
}

should_run() {
  [[ "$ARM" == "all" || "$ARM" == "$1" ]]
}

if should_run "bare-claude"; then
  run_arm_tasks "bare-claude" -a claude-code -m "$CLAUDE_MODEL"
fi

if should_run "prompted-claude"; then
  run_arm_tasks "prompted-claude" \
    -a dmb.agents.prompted_baseline:PromptedBaselineAgent \
    -m "$CLAUDE_MODEL" \
    --ak base_agent=claude-code
fi

if should_run "bare-codex"; then
  run_arm_tasks "bare-codex" -a codex -m "$OPENAI_MODEL"
fi

if should_run "prompted-codex"; then
  run_arm_tasks "prompted-codex" \
    -a dmb.agents.prompted_baseline:PromptedBaselineAgent \
    -m "$OPENAI_MODEL" \
    --ak base_agent=codex
fi

if should_run "bare-gemini"; then
  run_arm_tasks "bare-gemini" -a gemini-cli -m "$GEMINI_MODEL"
fi

if should_run "prompted-gemini"; then
  run_arm_tasks "prompted-gemini" \
    -a dmb.agents.prompted_baseline:PromptedBaselineAgent \
    -m "$GEMINI_MODEL" \
    --ak base_agent=gemini-cli
fi

if should_run "openhands-claude"; then
  run_arm_tasks "openhands-claude" -a openhands-sdk -m "$CLAUDE_MODEL"
fi

if should_run "openhands-deepseek"; then
  run_arm_tasks "openhands-deepseek" -a openhands-sdk -m "$DEEPSEEK_MODEL"
fi

if should_run "prompted-deepseek"; then
  run_arm_tasks "prompted-deepseek" \
    -a dmb.agents.prompted_baseline:PromptedBaselineAgent \
    -m "$DEEPSEEK_MODEL" \
    --ak base_agent=openhands-sdk
fi

if should_run "openscience-claude"; then
  # Requires `synthetic-sciences/openscience` Harbor adapter (`tooling/harbor`) installed in the active env.
  run_arm_tasks "openscience-claude" \
    -a openscience_harbor.agent:OpenScienceAgent \
    -m "$CLAUDE_MODEL"
fi

if should_run "modeling-agentic-v4"; then
  MA_ARGS=(--ak pipeline_mode=v4 --ak builder_model=claude-opus-5-5 --ak critic_model=gpt-6.2-sol --ak max_budget_usd=25)
  if [[ -n "$MA_REPO" ]]; then
    MA_ARGS+=(--ak "repo_path=${MA_REPO}")
  fi
  run_arm_tasks "modeling-agentic-v4" \
    -a dmb.agents.modeling_agentic:ModelingAgenticAgent \
    "${MA_ARGS[@]}"
fi

if [[ "$EXECUTE" -eq 0 ]]; then
  echo ""
  echo "(Dry-run complete. Re-run with --execute and --arm <name> to run Harbor trials.)"
  echo "Post-run comparison examples:"
  echo "  dmb compare ${JOBS_ROOT}/bare-claude ${JOBS_ROOT}/prompted-claude --arm-names 'Bare Claude' 'Prompted Claude'"
  echo "  dmb compare ${JOBS_ROOT}/openhands-claude ${JOBS_ROOT}/modeling-agentic-v4 --arm-names 'OpenHands' 'Modeling-Agentic v4'"
fi
