"""What every candidate driver shares: flags, the run ledger, the final score.

Each ``candidates/<agent>/run.py`` is::

    args = parse(parser)                     # the common flags below + its own
    task, ledger = start(args, agent, config)
    best = <run the agent; return the path of its best module or None>
    finish(args, task, ledger, best)         # final.json via evograd.adbench_tools.score

For the OpenAI-compatible agents and Claude Code, ``--budget`` caps actual
model API requests, including initialization, reflection and retries, through
a shared local proxy (in front of OpenAI's or Anthropic's API). GEAK's requests
go through the same proxy and are counted, not capped: its budget unit is its
own optimization direction. Native iteration/evaluation limits remain stopping
controls, not API counters.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

DEFAULT_MODEL = os.environ.get("ADBENCH_MODEL", "gpt-5.5")
DEFAULT_API_BASE = os.environ.get("ADBENCH_API_BASE", "https://api.openai.com/v1")
DEFAULT_ANTHROPIC_API_BASE = os.environ.get("ADBENCH_ANTHROPIC_API_BASE",
                                            "https://api.anthropic.com")
DEFAULT_BUDGET = int(os.environ.get("ADBENCH_BUDGET", "10"))
METERED_AGENTS = frozenset({"evograd", "openevolve", "gepa", "kernelagent", "codex", "claude_code"})
# The agents that run the claude CLI, on Anthropic's API; GEAK is counted, not capped.
ANTHROPIC_AGENTS = frozenset({"claude_code", "geak"})
#: Seed frontends. D, the compiler-derived seed, is the framework's; the others are ablations.
FRONTENDS = ("d", "a", "b", "unified")
DEFAULT_FRONTEND = "d"


def search_set():
    """The committed search set's reader (``evograd.benchmark.search_set``), loaded by
    path: a launcher reads which cases are searched without importing torch."""
    import importlib.util

    path = REPO / "src" / "evograd" / "benchmark" / "search_set.py"
    spec = importlib.util.spec_from_file_location("adbench_search_set", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", type=Path, required=True, help="task pack (python -m evograd.adbench_tools task)")
    p.add_argument("--run-dir", type=Path, required=True, help="fresh directory for this run")
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET,
                   help="model API request cap per case (default $ADBENCH_BUDGET or 10; "
                        "GEAK's requests are only counted, see its --geak-budget)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="LLM for every agent call")
    p.add_argument("--api-base", default=DEFAULT_API_BASE,
                   help="OpenAI-compatible endpoint (key from $OPENAI_API_KEY); for Claude Code "
                        "and GEAK --backend claude, Anthropic's (default $ADBENCH_ANTHROPIC_API_BASE or "
                        "https://api.anthropic.com, key from $ANTHROPIC_API_KEY)")
    p.add_argument("--seed", type=int, default=0, help="the agent's own random seed")
    p.add_argument("--initial-program", type=Path, default=None,
                   help="start the search from this seed artifact (candidates/seed/run.py's "
                        "<run>/seed/initial_program_autograd_pair.py, with its contract beside "
                        "it) instead of the agent's own starting point")
    p.add_argument("--no-score", action="store_true",
                   help="skip the final measurement (run `python -m evograd.adbench_tools score` later)")
    return p


def start(args, agent: str, config: dict):
    from evograd.adbench_tools.ledger import RunLedger
    from evograd.adbench_tools.task import load

    task = load(args.task)
    search_feedback(task)
    if (args.run_dir / "run.json").exists():
        raise SystemExit(f"{args.run_dir} already holds a run; use a fresh --run-dir")
    if args.budget < 1:
        raise SystemExit("--budget must be >= 1")
    anthropic = config.get("api", "anthropic" if agent in ANTHROPIC_AGENTS else "openai") == "anthropic"
    if anthropic and not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set; the request proxy forwards with it")
    request_options = {}
    if getattr(args, "api_default_reasoning", False):
        request_options["default_reasoning"] = True
    if getattr(args, "min_output_tokens", None) is not None:
        request_options["min_output_tokens"] = args.min_output_tokens
    if (not anthropic and args.model == "gpt-6.2-sol"
            and args.api_base.rstrip("/") == "https://api.openai.com/v1"):
        request_options["gpt62_compat"] = True
    # A driver with its own budget unit (GEAK) overrides budget and budget_unit.
    initial = getattr(args, "initial_program", None)
    config = {"budget": args.budget,
              "budget_unit": "api_requests" if agent in METERED_AGENTS else "none",
              "model": args.model, "api_base": args.api_base,
              "seed": args.seed, "initial_program": str(initial) if initial else None,
              **request_options, **config}
    ledger = RunLedger(args.run_dir, agent=agent, task=task, config=config)
    if agent in METERED_AGENTS or anthropic or agent == "geak":
        from evograd.adbench_tools.llm_budget import LLMBudgetProxy

        key = (os.environ["ANTHROPIC_API_KEY"] if anthropic else
               os.environ.get("OPENAI_API_KEY") or os.environ.get("CODEX_API_KEY"))
        args._budget_proxy = LLMBudgetProxy(
            args.api_base, args.budget if agent in METERED_AGENTS else None,
            ledger.root / "api_calls.jsonl", api_key=key,
            api="anthropic" if anthropic else "openai", **request_options)
        args._budget_proxy.start()
        args._upstream_api_base = args.api_base
        args.api_base = args._budget_proxy.base_url
        # Drivers and their subprocesses only receive the metered endpoint and
        # a placeholder credential. The upstream key stays in the proxy.
        if anthropic:
            # The claude CLI appends /v1/messages. Its documented switches turn
            # off traffic that bypasses the proxy (telemetry, update and
            # availability checks) and the background session-title request.
            # A launching Claude Code session's entrypoint (claude-vscode)
            # would make the CLI ignore ANTHROPIC_API_KEY, so it is unset.
            environment = {"ANTHROPIC_API_KEY": "adbench-local",
                           "ANTHROPIC_BASE_URL": args.api_base,
                           "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                           "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
                           "CLAUDE_CODE_ENTRYPOINT": None}
        else:
            environment = {"OPENAI_API_KEY": "adbench-local", "CODEX_API_KEY": "adbench-local",
                           "OPENAI_BASE_URL": args.api_base, "OPENAI_API_BASE": args.api_base,
                           "ADBENCH_API_BASE": args.api_base}
        # Nor does the agent get the other provider's real key.
        environment.update({name: None for name in
                            (("OPENAI_API_KEY", "CODEX_API_KEY") if anthropic
                             else ("ANTHROPIC_API_KEY",))})
        for name in ("NO_PROXY", "no_proxy"):
            environment[name] = ",".join(filter(None, (os.environ.get(name), "127.0.0.1", "localhost")))
        args._budget_environment = {name: os.environ.get(name) for name in environment}
        _set_environment(environment)
        atexit.register(close_budget, args)
    print(f"[{agent}] task {task.task_id} -> {ledger.root}", flush=True)
    return task, ledger


def search_feedback(task) -> None:
    """Point every evaluator this run starts at the pack's search-correctness rule.

    Evaluators started through ``evograd.adbench_tools.evaluate`` read it from
    the pack; OpenEvolve's (``run_evolve``) are given it as well. The corpus and
    its named payloads must be there now: a run never starts on a rule it cannot
    apply, and never falls back.
    """
    from evograd.adbench_tools.evaluate import search_rule
    from evograd.verification.payloads.corpus import Corpus, CorpusError
    from evograd.verification.payloads.gate1 import SEARCH_CORRECTNESS_ENV

    search_rule(task)
    spec = task.spec["search_correctness"]
    try:
        corpus = Corpus.open(spec["corpus"]["manifest"])
        if corpus.corpus_id != spec["corpus"]["corpus_id"]:
            raise CorpusError(f"it is {corpus.corpus_id}, not {spec['corpus']['corpus_id']}")
        for payload_id in spec["payload_ids"]:
            corpus.payload(payload_id)
    except (CorpusError, OSError, ValueError) as exc:
        raise SystemExit(f"{task.task_id}: search feedback needs {spec['corpus']['manifest']}: {exc}")
    os.environ[SEARCH_CORRECTNESS_ENV] = str(task.root / "task.json")


def budget_exhausted(args) -> bool:
    proxy = getattr(args, "_budget_proxy", None)
    return proxy is not None and proxy.rejected_requests > 0


def close_budget(args) -> dict:
    proxy = getattr(args, "_budget_proxy", None)
    if proxy is None:
        return {}
    proxy.close()
    record = {"limit": proxy.budget, "used": proxy.calls_used,
              "rejected": proxy.rejected_requests, "unit": "api_requests"}
    _set_environment(args._budget_environment)
    args.api_base = args._upstream_api_base
    args._budget_proxy = None
    return record


def _set_environment(values: dict[str, str | None]) -> None:
    """Set each variable, or unset it where the value is ``None``."""
    for name, value in values.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def finish(args, task, ledger, best: Path | None, *, status: str | None = None,
           contract: Path | None = None, **extra) -> int:
    if budget_exhausted(args):
        status = "budget_exhausted"
    budget = close_budget(args)
    if budget:
        extra["llm_budget"] = budget
    status = status or ("completed" if best else "no_program")
    ledger.finish(status=status, best_program=best, **extra)
    if best is None:
        print(f"[{ledger.record['agent']}] produced no program", flush=True)
        return 1
    print(f"[{ledger.record['agent']}] best program: {best}", flush=True)
    if args.no_score:
        return 0
    from evograd.adbench_tools.score import score

    result = score(task.root, best, run_dir=ledger.root, agent=ledger.record["agent"],
                   contract=contract)
    print(json.dumps({k: result.get(k) for k in
                      ("agent", "accepted", "correct", "combined_score", "metrics")},
                     indent=2, default=str), flush=True)
    return 0 if result.get("accepted") and result.get("correct") else 1


def best_evaluated(ledger, fallback: Path | None = None, *,
                   correct_only: bool = False) -> Path | None:
    """Recover the highest-scoring correct artifact, with optional fallbacks."""
    from evograd.adbench_tools.ledger import EVALUATIONS_FILE, read_lines

    attempted = [entry for entry in read_lines(ledger.root / EVALUATIONS_FILE)
                 if entry.get("program") and Path(entry["program"]).is_file()]
    choices = [entry for entry in attempted if entry.get("correct")]
    if choices:
        entry = max(choices, key=lambda e: float(e.get("combined_score") or 0.0))
        return Path(entry["program"])
    if correct_only:
        return None
    if fallback is not None and fallback.is_file():
        return fallback
    return Path(attempted[-1]["program"]) if attempted else None


@contextmanager
def exit_on_sigterm():
    """Unwind process cleanup when the launcher receives SIGTERM."""
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def kill_group(proc: subprocess.Popen, *, grace_seconds: float = 5) -> None:
    """Stop a subprocess session and reap its leader."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        proc.wait()
        return
    except PermissionError:
        # macOS can report EPERM while the remaining group members exit.
        pass
    until = time.monotonic() + grace_seconds
    while time.monotonic() < until:
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            break
        except PermissionError:
            pass
        time.sleep(0.1)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            if proc.poll() is None:
                proc.kill()
    proc.wait()


def unified_seed(task, ledger, *, eval_timeout: int = 180) -> Path | None:
    """evograd's frontend on the task: ``evograd seed unified --pack`` at the
    task's exact configuration. No LLM call. Returns the accepted seed artifact,
    or ``None`` (``<run>/seed/failure.json`` says why)."""
    from evograd.pipelines.unified.synthesize import UnifiedSeedConfig, synthesize_unified_seed

    base = task.op()
    (workload,) = base.benchmark
    seed_dir = ledger.root / "seed"
    status = synthesize_unified_seed(UnifiedSeedConfig(
        op=base, workload=workload, output_dir=seed_dir, pack=task.root,
        eval_timeout=eval_timeout))
    seed = seed_dir / "initial_program_autograd_pair.py"
    if status != 0 or not seed.is_file():
        return None
    ledger.log_evaluation({"kind": "seed_acceptance", "origin": "unified", "correct": True,
                           "program": str(seed)})
    return seed


#: Seed acceptance timeout for A, B and D: Gate 1 on real-size payloads.
PIPELINE_EVAL_TIMEOUT = 900


def pipeline_seed(task, ledger, args) -> Path | None:
    """``evograd seed a|b|d --pack`` (``args.frontend``) with the task's grant.
    Returns the published seed, or ``None`` (``<run>/seed.log`` says why)."""
    from evograd.pipelines.shared.runner import evograd_env

    seed_dir = ledger.root / "seed"
    command = [sys.executable, "-m", "evograd.cli", "seed", args.frontend, "--pack", str(task.root),
               "--output-dir", str(seed_dir), "--eval-timeout", str(PIPELINE_EVAL_TIMEOUT)]
    for name in task.allowed_primitives:
        command += ["--allow-primitive", name]
    if args.frontend == "a":
        # The metered endpoint and its placeholder key; the proxy holds the real one.
        command += ["--api-base", args.api_base, "--api-key", "adbench-local", "--model", args.model]
    if args.frontend == "d":
        command += ["--static-shapes", "--no-autotune"]
    with open(ledger.root / "seed.log", "w", encoding="utf-8") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                env=evograd_env()).returncode
    seed = seed_dir / ("best" if args.frontend == "a" else "") / "initial_program_autograd_pair.py"
    # D publishes its seed before the static rules and seed acceptance run, so a
    # file alone does not mean the seed passed.
    if status != 0 or not seed.is_file():
        return None
    # Pinned as a unified seed is: the code outside its block is the harness's, so the
    # seed is submitted as it is only with this contract (adbench_tools.evaluate.check_unified).
    from evograd.pipelines.unified.contract import CONTRACT_FILE, build_contract

    (seed.parent / CONTRACT_FILE).write_text(
        json.dumps(build_contract(seed.read_text(encoding="utf-8")), indent=2, sort_keys=True)
        + "\n", encoding="utf-8")
    ledger.log_evaluation({"kind": "seed_acceptance", "origin": args.frontend, "correct": True,
                           "program": str(seed)})
    return seed


SEED_FILE = "initial_program_autograd_pair.py"


class Initial:
    """The seed an evolver starts from, in the run's own ``seed/`` directory.

    ``seed`` is the artifact: fixed code, one evolve block, fixed code. ``contract``
    pins the code outside the block, so an evaluation with it accepts a candidate
    only when just the block differs (``adbench_tools.evaluate.check_unified``).
    """

    def __init__(self, seed: Path, contract: Path):
        self.seed, self.contract = seed, contract
        self.text = seed.read_text(encoding="utf-8")

    def body(self) -> str:
        from evograd.adbench_tools.artifact import block_body

        return block_body(self.text)

    def artifact(self, candidate: str) -> str:
        """The seed with its block replaced by ``candidate``: a block body, or an
        artifact whose block is taken (``PackagingError`` for a malformed one)."""
        from evograd.adbench_tools.artifact import replace_block

        return replace_block(self.text, candidate)

    def statement(self, task, *, where: str) -> str:
        """The task's problem statement as an agent that starts from the seed gets it.
        ``where`` names what the agent edits (a file, or "the candidate")."""
        from evograd.adbench_tools.statement import with_starting_program

        return with_starting_program(task.statement, where)


def initial_program(args, task, ledger) -> Initial | None:
    """``--initial-program`` copied into ``<run>/seed/`` with its contract, or ``None``.

    The seed must be the artifact its contract pins under this pack's grant; it
    was accepted by Gate 1 when it was synthesized, so the run's ledger records
    it as a correct program a search that finds nothing better falls back to.
    """
    import shutil

    if getattr(args, "initial_program", None) is None:
        return None
    from evograd.adbench_tools.artifact import PackagingError
    from evograd.adbench_tools.evaluate import check_unified
    from evograd.pipelines.unified.contract import CONTRACT_FILE

    source = args.initial_program.resolve()
    contract = source.parent / CONTRACT_FILE
    if not source.is_file() or not contract.is_file():
        raise SystemExit(f"--initial-program needs {source} and {contract}")
    try:
        check_unified(task, source.read_text(encoding="utf-8"), contract)
    except PackagingError as exc:
        raise SystemExit(f"--initial-program {source}: {exc}") from exc
    seed_dir = ledger.root / "seed"
    seed_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, seed_dir / SEED_FILE)
    shutil.copy2(contract, seed_dir / CONTRACT_FILE)
    ledger.log_evaluation({"kind": "seed_acceptance", "origin": "initial_program",
                           "correct": True, "program": str(seed_dir / SEED_FILE)})
    return Initial(seed_dir / SEED_FILE, seed_dir / CONTRACT_FILE)


def import_evaluations_from_archive(ledger, archive: Path, origin: str) -> int:
    """Copy OpenEvolve evaluations beyond any already imported into the ledger."""
    from evograd.adbench_tools.ledger import EVALUATIONS_FILE, read_lines

    imported = sum(e.get("origin") == origin
                   for e in read_lines(ledger.root / EVALUATIONS_FILE))
    count = 0
    for entry in read_lines(archive / "index.jsonl")[imported:]:
        metrics = entry.get("metrics") or {}
        ledger.log_evaluation({
            "kind": "full", "origin": origin,
            "correct": float(metrics.get("correct", entry.get("correct", 0.0)) or 0.0) == 1.0,
            "combined_score": metrics.get("combined_score"),
            "program": str(archive / entry["file"]) if entry.get("file") else None,
            "duplicate": bool(entry.get("duplicate")),
        })
        count += 1
    return count
