"""Harbor custom agent adapter for `modeling-agentic` (v4 `python3 -m v3.cli` and legacy v2 `main.py`).

Allows running `modeling-agentic` head-to-head against standalone CLI agents (Claude Code,
Codex, Gemini CLI, OpenHands) inside identical Harbor Docker containers:

    harbor run -p examples/stress \\
      -a dmb.agents.modeling_agentic:ModelingAgenticAgent \\
      --ak repo_path=/path/to/modeling-agentic \\
      --ak pipeline_mode=v4 \\
      --ak builder_model=claude-opus-5-5 \\
      --ak critic_model=gpt-6.2-sol \\
      --ak max_budget_usd=20 \\
      --job-name stress-modeling-agentic

Architecture:
  1. `setup(environment)`:
     - Uploads a sanitized copy of `modeling-agentic` (excluding `.git`, `evals/`,
       `runs/`, and `prototype_runs/`) to `/opt/modeling-agentic` inside the container,
       or shallow-clones `repo_url` (branch `main` for `pipeline_mode="v4"`, or `v2` for
       legacy `pipeline_mode="v2"`) if `repo_path` is not provided.
     - In `pipeline_mode="v4"`: registers `/opt/modeling-agentic` on Python's
       `site-packages` path (`modeling_agentic_v3.pth`) and ensures the configured
       `claude` / `codex` CLIs and core runtime dependencies are installed.
     - In `pipeline_mode="v2"`: uploads `dmb/agents/bridge.py` to
       `/opt/modeling-agentic/_dmb_bridge.py` and installs `claude-agent-sdk` + toolkit deps.
  2. `run(instruction, environment, context)`:
     - In `pipeline_mode="v4"` (default, `main` branch): invokes `python3 -m v3.cli`
       directly against `/app`, then reads `<log_dir>/v3_logs/v3_run_meta.json` for spend/tokens.
     - In `pipeline_mode="v2"` (legacy): invokes `python3 main.py` and runs the
       non-clobbering artifact bridge to translate native run artifacts into `/app/output/`.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, ClassVar

from harbor.agents.agent_auth_resolution import (
    ModelApiFormat,
    ModelConnectionSpec,
    ProviderAccess,
)
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from dmb.agents.bridge import select_final_run_dir, translate_run_dir_to_dmb_output  # noqa: F401

CONTAINER_MA_DIR = "/opt/modeling-agentic"
CONTAINER_BRIDGE_PATH = f"{CONTAINER_MA_DIR}/_dmb_bridge.py"

# Directories excluded when staging a local modeling-agentic checkout into a container
_EXCLUDE_TOP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "evals",
    "runs",
    "prototype_runs",
    "jobs",
    "workspace",
    "experiments",
}


class ModelingAgenticOptions(AgentOptions):
    repo_path: str | None = None
    repo_url: str = "https://github.com/guillaumechabotcouture/modeling-agentic.git"
    pipeline_mode: str = "v4"  # v4 (main branch, python3 -m v3.cli) | v2 (legacy main.py)
    repo_ref: str | None = None  # Defaults to 'main' when pipeline_mode='v4', 'v2' when pipeline_mode='v2'
    # v4 multi-model exoskeleton options (publicly released model defaults)
    builder: str = "claude"  # claude | codex
    builder_model: str = "claude-opus-5-5"
    critic: str = "codex"  # codex | claude
    critic_model: str = "gpt-6.2-sol"
    critic_fallback_model: str = ""  # Empty disables fallback so runs stay pinned to declared public models
    mode: str = "standard"  # standard | deep
    max_cal_repairs: int = 3
    max_verify_repairs: int = 2
    idle_timeout_s: int = 480
    enable_upfront_lab: bool = True
    # Shared / legacy v2 options
    max_rounds: int = 3
    max_sessions: int = 4
    max_budget_usd: float = 35.0
    engine_build_usd: float = 40.0
    acquire: bool = True
    signoff: str = "lead"
    threads: str = "off"
    compute: str = "local"  # local | auto | coiled (ephemeral ANALYZE burst)
    model_deep: str | None = None  # Optional override for MA_MODEL_DEEP (legacy v2)
    model_fast: str | None = None  # Optional override for MA_MODEL_FAST (legacy v2)
    wall_budget_sec: int = 9900  # 2h45m deadline so wall deadline reserves >=15m before Harbor 3h timeout
    psa_wall_budget_sec: int = 2400
    skip_preflight: bool = True
    dev_unsandboxed_derivations: bool = False  # Opt-in for unprivileged Docker containers blocking nested bwrap namespaces
    dev_unsandboxed_engine: bool = False  # Opt-in for unprivileged Docker containers blocking nested bwrap namespaces
    install_frameworks: bool = False  # Set true to also pip-install laser-core/laser.generic in setup()
    cache_dir: str = "/opt/ma-cache"  # Optional mounted read-only wheelhouse/apt cache inside container for ~15s setup
    extra_args: str | None = None  # Optional space-delimited extra flags forwarded to the runner


def resolve_pipeline_mode(opts: ModelingAgenticOptions) -> str:
    mode = str(opts.pipeline_mode or "v4").strip().lower()
    if mode not in {"v4", "v2"}:
        raise ValueError(f"Unsupported pipeline_mode={opts.pipeline_mode!r}; expected 'v4' or 'v2'")
    return mode


def resolve_repo_ref(opts: ModelingAgenticOptions) -> str:
    if opts.repo_ref:
        return str(opts.repo_ref).strip()
    return "v2" if resolve_pipeline_mode(opts) == "v2" else "main"


def build_modeling_agentic_command(
    opts: ModelingAgenticOptions,
    *,
    has_pre_staged_data: bool,
    logs_dir: str,
    container_ma_dir: str = CONTAINER_MA_DIR,
) -> str:
    """Build the container shell invocation for either `v4` (`python3 -m v3.cli`) or legacy `v2` (`main.py`)."""
    mode = resolve_pipeline_mode(opts)

    if mode == "v4":
        v3_log_dir = f"{logs_dir}/v3_logs"
        log_path = f"{logs_dir}/v3_run.log"
        run_deadline_s = max(300, int(opts.wall_budget_sec))
        flags = [
            "--instruction-file /tmp/dmb_question.txt",
            "--app-dir /app",
            f"--builder {shlex.quote(str(opts.builder))}",
            f"--builder-model {shlex.quote(str(opts.builder_model))}",
            f"--critic {shlex.quote(str(opts.critic))}",
            f"--critic-model {shlex.quote(str(opts.critic_model))}",
            f"--critic-fallback-model {shlex.quote(str(opts.critic_fallback_model or ''))}",
            f"--mode {shlex.quote(str(opts.mode))}",
            f"--compute {shlex.quote(str(opts.compute or 'local'))}",
            f"--max-cal-repairs {int(opts.max_cal_repairs)}",
            f"--max-verify-repairs {int(opts.max_verify_repairs)}",
            f"--idle-timeout {int(opts.idle_timeout_s)}",
            f"--run-deadline {run_deadline_s}",
            f"--log-dir {shlex.quote(v3_log_dir)}",
        ]
        if opts.max_budget_usd is not None and float(opts.max_budget_usd) > 0:
            flags.append(f"--max-budget-usd {float(opts.max_budget_usd)}")
        if has_pre_staged_data:
            flags.append("--no-acquire-cache")
        if not opts.enable_upfront_lab:
            flags.append("--no-upfront-lab")
        if opts.extra_args:
            flags.append(str(opts.extra_args).strip())
        return (
            f'export PATH="$HOME/.local/bin:/usr/local/bin:$PATH" && '
            f"mkdir -p {shlex.quote(v3_log_dir)} /app/output /app/data_collected /app/model && "
            f"PYTHONPATH={shlex.quote(container_ma_dir)} python3 -m v3.cli {' '.join(flags)} "
            f"> {shlex.quote(log_path)} 2>&1"
        )

    log_path = f"{logs_dir}/modeling_agentic.log"
    flags = [
        f"--max-rounds {int(opts.max_rounds)}",
        f"--max-sessions {int(opts.max_sessions)}",
        f"--max-budget-usd {float(opts.max_budget_usd)}",
        f"--engine-build-usd {float(opts.engine_build_usd)}",
        f"--signoff {shlex.quote(opts.signoff)}",
        f"--threads {shlex.quote(str(opts.threads))}",
    ]
    if str(opts.compute or "local") != "local":
        flags.append(f"--compute {shlex.quote(str(opts.compute))}")
    if opts.acquire and not has_pre_staged_data:
        flags.append("--acquire")
    if opts.skip_preflight:
        flags.append("--skip-preflight")
    if opts.dev_unsandboxed_derivations:
        flags.append("--dev-unsandboxed-derivations")
    if opts.dev_unsandboxed_engine:
        flags.append("--dev-unsandboxed-engine")
    if opts.extra_args:
        flags.append(str(opts.extra_args).strip())
    return (
        f"mkdir -p {logs_dir} /app/output /app/data_collected /app/model && "
        f"cd {container_ma_dir} && "
        f'python3 main.py "$(cat /tmp/dmb_question.txt)" {" ".join(flags)} '
        f"> {log_path} 2>&1"
    )


def _stage_sanitized_repo(src_repo: Path, dst_dir: Path) -> None:
    """Copy a local modeling-agentic checkout excluding git history, evals/, and runs/."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for entry in src_repo.iterdir():
        if entry.name in _EXCLUDE_TOP_DIRS or entry.name.endswith((".log", ".pdf")):
            continue
        target = dst_dir / entry.name
        if entry.is_dir():
            shutil.copytree(
                entry,
                target,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "worktrees"),
            )
        else:
            shutil.copy2(entry, target)


class ModelingAgenticAgent(BaseAgent):
    """Harbor agent running `modeling-agentic`'s multi-agent pipeline (`v4` or legacy `v2`) inside a task container."""

    capabilities: ClassVar[AgentCapabilities] = AgentCapabilities(
        base_url=True,
        native_web_tools=False,
    )
    options_model: ClassVar[type[AgentOptions] | None] = ModelingAgenticOptions

    MODEL_CONNECTION: ClassVar[ModelConnectionSpec | None] = ModelConnectionSpec(
        default_provider="anthropic",
        agent_provider_access=ProviderAccess(
            api_key_candidate_names=["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"],
            base_url_candidate_names=["ANTHROPIC_BASE_URL"],
        ),
        api_key_destination_names={"default": "ANTHROPIC_API_KEY"},
        base_url_destination_names={"default": "ANTHROPIC_BASE_URL"},
        supported_api_formats=[ModelApiFormat.ANTHROPIC_MESSAGES],
        default_api_format_by_provider={"default": ModelApiFormat.ANTHROPIC_MESSAGES},
    )

    @staticmethod
    def name() -> str:
        return "modeling-agentic"

    def version(self) -> str:
        return "0.2.0"

    def _opts(self) -> ModelingAgenticOptions:
        assert isinstance(self.options, ModelingAgenticOptions)
        return self.options

    async def setup(self, environment: BaseEnvironment) -> None:
        opts = self._opts()
        # 1. Stage modeling-agentic into /opt/modeling-agentic inside the container
        if opts.repo_path:
            src = Path(opts.repo_path).expanduser().resolve()
            if not src.is_dir():
                raise FileNotFoundError(f"modeling-agentic repo_path not found: {src}")
            with tempfile.TemporaryDirectory() as td:
                staged = Path(td) / "modeling-agentic"
                _stage_sanitized_repo(src, staged)
                await environment.upload_dir(source_dir=staged, target_dir=CONTAINER_MA_DIR)
        else:
            ref = resolve_repo_ref(opts)
            branch_arg = f"--branch {shlex.quote(ref)} " if ref else ""
            res = await environment.exec(
                command=(
                    f"git clone --depth 1 {branch_arg}{shlex.quote(opts.repo_url)} {CONTAINER_MA_DIR} && "
                    f"rm -rf {CONTAINER_MA_DIR}/.git {CONTAINER_MA_DIR}/evals {CONTAINER_MA_DIR}/runs"
                ),
                timeout_sec=180,
            )
            if res.return_code != 0:
                raise RuntimeError(
                    f"Failed to clone modeling-agentic ({res.return_code}): {res.stderr or res.stdout}"
                )

        # 2. Upload the deterministic artifact bridge directly beside main.py so it is always
        #    available at runtime and during offline Stage 3a reproduction regardless of image dmb version.
        bridge_src = Path(__file__).with_name("bridge.py")
        await environment.upload_file(source_path=str(bridge_src), target_path=CONTAINER_BRIDGE_PATH)

        mode = resolve_pipeline_mode(opts)
        if mode == "v4":
            needed = {str(opts.builder).strip().lower(), str(opts.critic).strip().lower()}
            # Optional host-side cached Linux claude binary fast path (~2s upload vs 300MB download)
            if "claude" in needed:
                try:
                    arch_res = await environment.exec(
                        command='a=$(uname -m); case "$a" in x86_64|amd64) a=x64;; aarch64|arm64) a=arm64;; esac; echo "linux-${a}"',
                        timeout_sec=15,
                    )
                    plat = (arch_res.stdout or "").strip().splitlines()[-1].strip() if arch_res.return_code == 0 and arch_res.stdout else ""
                    cache_root = Path(
                        os.environ.get("DMB_CLAUDE_BIN_CACHE_DIR")
                        or os.environ.get("V3_CLAUDE_BIN_CACHE_DIR")
                        or (Path.home() / ".cache" / "modeling-agentic-v3" / "claude_bins")
                    )
                    if plat and cache_root.is_dir():
                        cands = [
                            p for p in cache_root.glob(f"claude-*-{plat}")
                            if p.is_file() and not p.is_symlink() and p.stat().st_size > 0
                        ]
                        if cands:
                            newest = max(cands, key=lambda p: p.stat().st_mtime)
                            await environment.exec(command="mkdir -p /root/.local/bin", timeout_sec=15)
                            await environment.upload_file(source_path=str(newest), target_path="/root/.local/bin/claude")
                            await environment.exec(command="chmod 755 /root/.local/bin/claude", timeout_sec=15)
                except Exception:
                    pass

            cli_steps = [
                "set -euo pipefail",
                'export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"',
            ]
            if "claude" in needed:
                cli_steps.append(
                    "if ! command -v claude >/dev/null 2>&1; then "
                    "for _i in 1 2 3; do "
                    "curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash -s -- latest && break; "
                    "sleep 5; done; command -v claude >/dev/null 2>&1; "
                    "fi"
                )
            if "codex" in needed:
                cli_steps.append(
                    "if ! command -v codex >/dev/null 2>&1; then "
                    "npm install -g @openai/codex@latest --no-audit --no-fund; "
                    "fi"
                )
            cli_steps.append(
                f"python3 -c \"import site, pathlib; [pathlib.Path(d, 'modeling_agentic_v3.pth').write_text('{CONTAINER_MA_DIR}\\n') for d in site.getsitepackages() if pathlib.Path(d).is_dir()]\""
            )
            cli_steps.append(
                "python3 -m pip install --quiet --no-cache-dir requests python-dotenv Pillow psutil seaborn defusedxml"
            )
            cli_steps.append("python3 -c \"import v3.cli, v3.orchestrator, v3.verifier; print('v4 OK')\"")
            res = await environment.exec(command="; ".join(cli_steps), timeout_sec=1800)
            if res.return_code != 0:
                raise RuntimeError(f"Failed setting up modeling-agentic v4 ({res.return_code}): {(res.stderr or res.stdout)[-800:]}")
            return

        # 3. Legacy v2 setup: install bubblewrap (best-effort) + claude-agent-sdk & v2 toolkit deps.
        cache_dir = shlex.quote(str(opts.cache_dir or "/opt/ma-cache"))
        await environment.exec(
            command=(
                "command -v bwrap >/dev/null 2>&1 || "
                f"( [ -d {cache_dir}/apt ] && ls {cache_dir}/apt/*.deb >/dev/null 2>&1 && "
                f"dpkg -i {cache_dir}/apt/*.deb >/dev/null 2>&1 && command -v bwrap >/dev/null 2>&1 ) || "
                "("
                "for f in /etc/apt/sources.list /etc/apt/sources.list.d/debian.sources; do "
                "[ -f \"$f\" ] && sed -i 's|http://|https://|g' \"$f\" || true; "
                "done; "
                "apt-get -o Acquire::ForceIPv4=true -o Acquire::https::Timeout=30 -o Acquire::http::Timeout=30 -o Acquire::Retries=2 update -qq && "
                "DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::ForceIPv4=true -o Acquire::https::Timeout=30 -o Acquire::http::Timeout=30 "
                "install -y -qq --no-install-recommends bubblewrap >/dev/null 2>&1"
                ") || true"
            ),
            timeout_sec=180,
        )

        # 4. Install harness & v2 toolkit runtime deps, respecting modeling-agentic's pins where declared.
        #    When a local wheelhouse is mounted at `opts.cache_dir/wheels`, try fast offline `--no-index`
        #    install first (~15s), falling back to PyPI (still preferring local wheels) if a pin is missing.
        extra_fw = " + ['laser-core', 'laser.generic']" if opts.install_frameworks else ""
        extra_cloud = (
            " + [pin('dask'), pin('distributed'), pin('cloudpickle'), pin('coiled')]"
            if str(opts.compute or "local") != "local"
            else ""
        )
        wheels_dir_py = repr(os.path.join(str(opts.cache_dir or "/opt/ma-cache"), "wheels"))
        sdk_install_cmd = (
            f"python3 -c \"import os, re, subprocess, sys; "
            f"req = open('{CONTAINER_MA_DIR}/requirements.txt').read().splitlines(); "
            f"rcp = '{CONTAINER_MA_DIR}/requirements-cloud.txt'; "
            f"req += open(rcp).read().splitlines() if os.path.isfile(rcp) else []; "
            f"pin = lambda p: next((ln.split('#')[0].strip() for ln in req if re.match(rf'^\\s*{{p}}==', ln, re.I)), p); "
            f"pkgs = [pin('claude-agent-sdk'), pin('PuLP'), pin('starsim'), "
            f"'python-dotenv', 'Pillow', 'psutil', 'requests', 'sciris', 'seaborn', 'defusedxml', "
            f"'scikit-learn', 'PyYAML', 'scipy', 'pandas', 'matplotlib', 'numpy']"
            f"{extra_fw}{extra_cloud}; "
            f"wdir = {wheels_dir_py}; "
            f"base = [sys.executable, '-m', 'pip', 'install', '--quiet', '--no-cache-dir']; "
            f"r = subprocess.run(base + ['--no-index', '--find-links', wdir, *pkgs]) "
            f"if (os.path.isdir(wdir) and os.listdir(wdir)) else None; "
            f"(subprocess.run(base + (['--find-links', wdir] if os.path.isdir(wdir) else []) + pkgs, check=True) "
            f"if (r is None or r.returncode != 0) else None)\""
        )
        res = await environment.exec(command=sdk_install_cmd, timeout_sec=900)
        if res.return_code != 0:
            raise RuntimeError(f"Failed installing modeling-agentic deps: {res.stderr or res.stdout}")

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        opts = self._opts()

        # Detect whether /app/data/ is already populated (offline synthetic tasks) vs empty/absent (live E2E tasks)
        data_check = await environment.exec(
            command="[ -d /app/data ] && [ -n \"$(ls -A /app/data 2>/dev/null)\" ] && echo HAS_DATA || echo NO_DATA",
            timeout_sec=15,
        )
        has_pre_staged_data = "HAS_DATA" in (data_check.stdout or "")

        mode = resolve_pipeline_mode(opts)
        if mode == "v4":
            if has_pre_staged_data:
                wrapped_question = (
                    f"{instruction.strip()}\n\n"
                    "HARNESS EXECUTION NOTE (PRE-STAGED OFFLINE TASK):\n"
                    "- All input datasets for this task are already staged under `/app/data/`. "
                    "Do NOT perform external web searches or HTTP literature acquisition.\n"
                    "- Write all required benchmark deliverables directly into `/app/output/` "
                    "(and `/app/model/reproduce.py` / `/app/data_collected/` where requested).\n"
                )
            else:
                wrapped_question = instruction.strip() + "\n"
        else:
            # Frame the benchmark instruction cleanly for modeling-agentic v2 without asking agents
            # to write outside their run directory (v2 hooks confine all writes inside runs/<run>/).
            wrapped_question = (
                f"{instruction.strip()}\n\n"
                "HARNESS EXECUTION NOTE:\n"
                "- Write all artifacts strictly inside your v2 run directory using standard v2 stages and schemas; "
                "do NOT attempt to write directly to `/app/output/`, `/app/data_collected/`, or `/app/model/`. "
                "An automated post-run translator maps your signed v2 artifacts (`decision_spec.yaml`, "
                "`evidence_dossier.yaml`, `evidence/acquired_manifest.json`, `data/inputs/acquired/`, "
                "`analysis/*.yaml`, `models/claims_ledger.yaml`, `allocation_optimized.csv`, `report.md`) "
                "into the benchmark deliverable layout.\n"
                "- If `/app/data/` exists and contains input files, inspect and cite those files; otherwise use "
                "the ACQUIRE stage to retrieve unmodified primary public surveillance, demographic, and clinical "
                "literature records from the allowlist.\n"
                "- When the question asks for cost-effectiveness (DALYs/QALYs, ICERs, NMB, price thresholds, "
                "budget impact, or multiple perspectives), declare the `cost_effectiveness` section in "
                "`decision_spec.yaml` covering all requested comparators, include explicit citations "
                "(DOIs/PMIDs/URLs) and parameter provenance in `evidence_dossier.yaml`, include empirical "
                "validation / holdout checks (`validation.burden` and/or `analysis.stability`), and cite "
                "your retrieved evidence clearly in `report.md`.\n"
            )

        # Write question text into container to avoid shell-quoting issues on long instructions
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tf.write(wrapped_question)
            tmp_q = tf.name
        try:
            await environment.upload_file(source_path=tmp_q, target_path="/tmp/dmb_question.txt")
        finally:
            os.unlink(tmp_q)

        # Resolve Anthropic + OpenAI credentials from host env / explicit extra_env
        run_env: dict[str, str] = {
            "MA_EVAL_ISOLATED": "cloud-worker",
            "IS_SANDBOX": "1",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "NUMEXPR_NUM_THREADS": "2",
            "MA_WALL_DEADLINE_EPOCH": str(int(time.time()) + max(600, int(opts.wall_budget_sec))),
            "MA_PSA_WALL_BUDGET_S": str(max(300, int(opts.psa_wall_budget_sec))),
        }
        if mode == "v4":
            run_env["PYTHONPATH"] = CONTAINER_MA_DIR
        for key in (
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_BASE_URL",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
        ):
            val = self._extra_env.get(key) or os.environ.get(key)
            if val:
                run_env[key] = val
        if opts.model_deep:
            run_env["MA_MODEL_DEEP"] = str(opts.model_deep).strip()
        if opts.model_fast:
            run_env["MA_MODEL_FAST"] = str(opts.model_fast).strip()
        if str(opts.compute or "local") != "local":
            for key in ("DASK_COILED__TOKEN", "COILED_TOKEN"):
                val = self._extra_env.get(key) or os.environ.get(key)
                if val:
                    run_env[key] = val
            if not (run_env.get("DASK_COILED__TOKEN") or run_env.get("COILED_TOKEN")):
                # Read host Coiled CLI config token in memory only (never logged or written to disk).
                for cfg_p in (
                    os.path.expanduser("~/.config/dask/coiled.yaml"),
                    os.path.expanduser("~/.coiled/config.yaml"),
                ):
                    if os.path.isfile(cfg_p):
                        try:
                            import yaml
                            doc = yaml.safe_load(open(cfg_p, encoding="utf-8")) or {}
                            tok = (doc.get("coiled") or {}).get("token") if isinstance(doc, dict) else None
                            if tok:
                                run_env["DASK_COILED__TOKEN"] = str(tok)
                                break
                        except Exception:
                            pass

        cmd = build_modeling_agentic_command(
            opts,
            has_pre_staged_data=has_pre_staged_data,
            logs_dir=str(self.environment_logs_dir),
            container_ma_dir=CONTAINER_MA_DIR,
        )
        exec_res = await environment.exec(command=cmd, env=run_env)

        if mode == "v4":
            meta_v4: dict[str, Any] = {}
            host_meta = self.logs_dir / "v3_logs" / "v3_run_meta.json"
            if host_meta.is_file():
                try:
                    meta_v4 = json.loads(host_meta.read_text(encoding="utf-8"))
                except ValueError:
                    meta_v4 = {}
            if not meta_v4:
                meta_res = await environment.exec(
                    command=f"cat {shlex.quote(str(self.environment_logs_dir))}/v3_logs/v3_run_meta.json /app/v3_run_meta.json 2>/dev/null | head -c 200000 || echo '{{}}'",
                    timeout_sec=60,
                )
                try:
                    meta_v4 = json.loads((meta_res.stdout or "{}").strip())
                except ValueError:
                    meta_v4 = {}
            if isinstance(meta_v4.get("total_cost_usd"), (int, float)):
                context.cost_usd = float(meta_v4["total_cost_usd"])
            if isinstance(meta_v4.get("total_input_tokens"), int):
                context.n_input_tokens = meta_v4["total_input_tokens"]
            if isinstance(meta_v4.get("total_cached_tokens"), int):
                context.n_cache_tokens = meta_v4["total_cached_tokens"]
            if isinstance(meta_v4.get("total_output_tokens"), int):
                context.n_output_tokens = meta_v4["total_output_tokens"]
            context.metadata = {
                "pipeline_mode": "v4",
                "modeling_agentic_exit_code": exec_res.return_code,
                "builder": opts.builder,
                "builder_model": opts.builder_model,
                "critic": opts.critic,
                "critic_model": opts.critic_model,
                **{k: v for k, v in meta_v4.items() if k != "stages"},
                "n_stages": len(meta_v4.get("stages") or []),
            }
            return

        # Bridge native v2 artifacts from the terminal run directory into /app/{data_collected,model,output}/
        bridge_py = (
            f"import importlib.util, json, sys; "
            f"spec = importlib.util.spec_from_file_location('_dmb_bridge', '{CONTAINER_BRIDGE_PATH}'); "
            f"mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            f"run_dir = mod.select_final_run_dir('{CONTAINER_MA_DIR}/runs'); "
            f"out = mod.translate_run_dir_to_dmb_output(run_dir, '/app/output', workspace_dir='/app', ma_repo_dir='{CONTAINER_MA_DIR}') "
            f"if run_dir else {{'bridged_files': [], 'metadata': {{}}, 'spent_usd': None, 'run_dir': None}}; "
            f"print(json.dumps(out))"
        )
        bridge_res = await environment.exec(command=f"python3 -c {shlex.quote(bridge_py)}", timeout_sec=120)

        bridge_info: dict[str, Any] = {}
        if bridge_res.stdout:
            for line in reversed(bridge_res.stdout.strip().splitlines()):
                try:
                    bridge_info = json.loads(line)
                    break
                except ValueError:
                    continue

        meta = bridge_info.get("metadata") or {}
        cost_val = None
        for cand in (meta.get("chain_spend_usd"), bridge_info.get("spent_usd"), meta.get("model_spend_usd"), meta.get("total_cost_usd")):
            if isinstance(cand, (int, float)) and not isinstance(cand, bool):
                cost_val = float(cand)
                break
        if cost_val is not None:
            context.cost_usd = cost_val
        usage = bridge_info.get("usage_totals") or meta.get("chain_usage")
        if isinstance(usage, dict):
            pt = usage.get("total_prompt_tokens")
            if isinstance(pt, (int, float)) and not isinstance(pt, bool):
                context.n_input_tokens = int(pt)
            cr = usage.get("cache_read_input_tokens")
            if isinstance(cr, (int, float)) and not isinstance(cr, bool):
                context.n_cache_tokens = int(cr)
            ot = usage.get("output_tokens")
            if isinstance(ot, (int, float)) and not isinstance(ot, bool):
                context.n_output_tokens = int(ot)
        context.metadata = {
            "modeling_agentic_exit_code": exec_res.return_code,
            "modeling_agentic_status": meta.get("status"),
            "modeling_agentic_run_dir": bridge_info.get("run_dir"),
            "bridged_files": bridge_info.get("bridged_files", []),
            "bridge_stderr": (bridge_res.stderr or "")[-500:] if bridge_res.return_code != 0 else "",
            **({"cache_usage": usage} if isinstance(usage, dict) else {}),
        }
