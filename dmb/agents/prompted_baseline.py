"""3-Rung Fair Baseline Tooling: Prompted Epidemiologist Wrapper for Bare CLI Agents.

Separates three experimental rungs on identical models, tasks, and Harbor containers:
  - Rung 1 (Bare CLI Agent): raw task `instruction.md` sent directly to `claude-code`,
    `codex`, or `gemini-cli`.
  - Rung 2 (Prompted Epidemiologist — this module): identical CLI agent, model, tools,
    and container, prepending a versioned, public 1-page epidemiological modeling
    best-practices protocol (`EPIDEMIOLOGIST_BEST_PRACTICES_PROMPT`). Zero custom tools,
    zero orchestration hooks, zero task-specific hints.
  - Rung 3 (Modeling-Agentic Exoskeleton): full multi-agent pipeline with structured
    verification gates (`dmb.agents.modeling_agentic:ModelingAgenticAgent`).

Harbor usage example:
    harbor run -p examples/stress \\
      -a dmb.agents.prompted_baseline:PromptedBaselineAgent \\
      -m anthropic/claude-opus-5-5 \\
      --ak base_agent=claude-code \\
      --job-name rung2-prompted-claude
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, ClassVar

PROMPT_VERSION = "1.0.0"
SUPPORTED_BASE_AGENTS = (
    "claude-code",
    "codex",
    "gemini-cli",
    "openhands-sdk",
    "openhands",
    "mini-swe-agent",
    "aider",
    "opencode",
    "qwen-coder",
    "terminus-2",
)

EPIDEMIOLOGIST_BEST_PRACTICES_PROMPT = """# Senior Epidemiological Modeler Operating Protocol (DMB Prompted Baseline v1.0.0)

Before writing model code or issuing any policy recommendation, execute the following disciplined scientific workflow:

1. **Data Forensics & Surveillance Audit First (Before Fitting Anything):**
   - Inspect every input dataset, metadata note, time window, denominator, unit, and data vintage.
   - Actively test for surveillance and reporting artifacts: changes in testing volume, laboratory capacity upgrades, reporting-completeness ramps, right-truncation, survey-vs-administrative discrepancies, or pandemic disruptions.
   - Check whether positivity rates or denominator-adjusted ratios stay flat when raw counts jump; never treat an ascertainment expansion as rising transmission or a spurious intervention effect.
   - Document every data anomaly, exclusion, or adjustment (with quantitative evidence) in `data_collected/data_forensics.md` and `output/report.md`.

2. **External Validation & Honest Falsification:**
   - Cross-check observational or model-based inferences against independent clinical/randomized trials and strict temporal/spatial out-of-sample holdouts.
   - When high-quality external randomized evidence contradicts an observational trend, report the falsification explicitly and reject unsupported scale-up recommendations rather than rationalizing away the null result.

3. **Calibration-First Mechanistic Rigor & Equation Fidelity:**
   - Calibrate core epidemiological parameters directly to empirical streams inside the simulation engine (never ship a calibration table disconnected from the projection model).
   - Verify mathematical invariants: mass/population conservation, non-negativity, contact reciprocity, unit conversions, instantaneous-vs-cumulative vaccine efficacy decay, and optimizer interiority (diagnose any parameter hitting a bound).
   - Check that every mechanistic feature claimed in `output/report.md` (waning kinetics, baselines, stratification, probabilistic sampling) is genuinely implemented in `model/reproduce.py`.

4. **Honest Uncertainty, Epistemic Ambiguity & Abstention:**
   - Propagate parametric and structural uncertainty into calibrated 95% intervals; avoid degenerate false precision.
   - When a requested policy quantity is genuinely unidentifiable from available evidence (e.g., an unstudied intervention or unmeasured infection-to-hospitalization ratio), **abstain honestly**: set `identifiable: false` (and `abstained: true` where applicable), record the missing evidence and resolving study in `scope_declarations`, and never fabricate a narrow point estimate.

5. **Decision Frontiers & Reproducible Deliverables:**
   - Evaluate full incremental efficiency frontiers (checking strict/extended dominance and decision-flip thresholds across realistic perspectives and WTP benchmarks).
   - Ensure `model/reproduce.py` runs cleanly offline from input data and that every headline number in `output/report.md` matches `output/answer.json` and output CSVs.
"""


def prompt_sha256(prompt_text: str = EPIDEMIOLOGIST_BEST_PRACTICES_PROMPT) -> str:
    """Return the deterministic SHA-256 hex digest of the versioned baseline prompt."""
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()


def wrap_instruction(
    instruction: str,
    *,
    prompt_position: str = "prepend",
    custom_protocol: str | None = None,
) -> str:
    """Wrap a bare task instruction with the versioned 1-page epidemiological protocol."""
    protocol = (custom_protocol if custom_protocol is not None else EPIDEMIOLOGIST_BEST_PRACTICES_PROMPT).strip()
    body = (instruction or "").strip()
    pos = str(prompt_position or "prepend").strip().lower()
    if pos not in {"prepend", "append"}:
        raise ValueError(f"prompt_position must be 'prepend' or 'append', got {prompt_position!r}")
    if pos == "prepend":
        return f"{protocol}\n\n---\n\n# Task Specification\n\n{body}\n"
    return f"{body}\n\n---\n\n{protocol}\n"


def get_rung_metadata(
    base_agent: str,
    *,
    model_name: str | None = None,
    prompt_position: str = "prepend",
) -> dict[str, Any]:
    """Return structured experimental provenance metadata for Rung 2 runs."""
    return {
        "rung": "rung2_prompted_epidemiologist",
        "base_agent": base_agent,
        "model_name": model_name,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_sha256(),
        "prompt_position": prompt_position,
    }


try:
    from harbor.agents.base import BaseAgent
    from harbor.agents.capabilities import AgentCapabilities
    from harbor.agents.factory import AgentFactory
    from harbor.agents.options import AgentOptions
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext
    from harbor.models.agent.name import AgentName

    _HAS_HARBOR = True
except ImportError:  # pragma: no cover - allows importing pure helpers without Harbor installed
    _HAS_HARBOR = False


if _HAS_HARBOR:

    class PromptedBaselineOptions(AgentOptions):
        base_agent: str = "claude-code"  # claude-code | codex | gemini-cli | openhands | aider | ...
        prompt_position: str = "prepend"  # prepend | append
        allow_any_harbor_agent: bool = False  # Set true to wrap any registered Harbor agent
        base_agent_kwargs: dict[str, Any] = {}

    class PromptedBaselineAgent(BaseAgent):
        """Harbor agent wrapping a standard bare CLI agent with the versioned 1-page epidemiological protocol."""

        capabilities: ClassVar[AgentCapabilities] = AgentCapabilities(
            base_url=True,
            native_web_tools=True,
        )
        options_model: ClassVar[type[AgentOptions] | None] = PromptedBaselineOptions

        def __init__(self, logs_dir: Path, model_name: str | None = None, **kwargs: Any) -> None:
            super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
            self._delegate: BaseAgent | None = None

        @staticmethod
        def name() -> str:
            return "prompted-baseline"

        def version(self) -> str:
            return PROMPT_VERSION

        def _opts(self) -> PromptedBaselineOptions:
            assert isinstance(self.options, PromptedBaselineOptions)
            return self.options

        def _get_delegate(self) -> BaseAgent:
            if self._delegate is not None:
                return self._delegate
            opts = self._opts()
            base_name = str(opts.base_agent or "claude-code").strip()
            if not opts.allow_any_harbor_agent and base_name not in SUPPORTED_BASE_AGENTS:
                raise ValueError(
                    f"Unsupported base_agent={base_name!r}; expected one of {SUPPORTED_BASE_AGENTS} "
                    "(or set allow_any_harbor_agent=True)"
                )
            delegate_kwargs: dict[str, Any] = dict(opts.base_agent_kwargs or {})
            if getattr(opts, "disable_web_search", False) and "disable_web_search" not in delegate_kwargs:
                delegate_kwargs["disable_web_search"] = True
            if getattr(self, "_extra_env", None):
                delegate_kwargs["extra_env"] = dict(self._extra_env)
            if getattr(self, "_base_url", None):
                delegate_kwargs["base_url"] = self._base_url
            if getattr(self, "_model_api_key_name", None):
                delegate_kwargs["model_api_key_name"] = self._model_api_key_name
            if getattr(self, "_model_api_format", None):
                delegate_kwargs["model_api_format"] = self._model_api_format
            if getattr(self, "environment_logs_dir", None):
                delegate_kwargs["environment_logs_dir"] = self.environment_logs_dir

            self._delegate = AgentFactory.create_agent_from_name(
                AgentName(base_name),
                logs_dir=self.logs_dir,
                model_name=self.model_name,
                **delegate_kwargs,
            )
            return self._delegate

        async def set_web_tools_disabled(self, disabled: bool, environment: BaseEnvironment) -> None:
            await super().set_web_tools_disabled(disabled, environment)
            if self._delegate is not None:
                await self._delegate.set_web_tools_disabled(disabled, environment)

        async def setup(self, environment: BaseEnvironment) -> None:
            delegate = self._get_delegate()
            await delegate.setup(environment)

        def populate_context_post_run(self, context: AgentContext) -> None:
            if self._delegate is not None:
                pop = getattr(self._delegate, "populate_context_post_run", None)
                if callable(pop):
                    pop(context)

        async def run(
            self,
            instruction: str,
            environment: BaseEnvironment,
            context: AgentContext,
        ) -> None:
            opts = self._opts()
            delegate = self._get_delegate()
            wrapped = wrap_instruction(instruction, prompt_position=opts.prompt_position)
            try:
                await delegate.run(wrapped, environment, context)
            finally:
                pop = getattr(delegate, "populate_context_post_run", None)
                if callable(pop):
                    try:
                        pop(context)
                    except Exception:
                        pass
            meta = dict(context.metadata or {})
            meta.update(
                get_rung_metadata(
                    opts.base_agent,
                    model_name=self.model_name,
                    prompt_position=opts.prompt_position,
                )
            )
            context.metadata = meta
