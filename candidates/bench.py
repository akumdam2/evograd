#!/usr/bin/env python3
"""The benchmark run of one agent on one model: tasks, runs, the protocol, the summary.

    python candidates/bench.py tasks     --model M (--searched | --case-id C [C ...]) --corpus MANIFEST
    python candidates/bench.py run       --model M --agent A [--budget N] [--case-id C ...] [-- agent flags]
    python candidates/bench.py evaluate  --model M --agent A --corpus MANIFEST [--deadline-min 50]
    python candidates/bench.py summarize --model M --agent A [A ...] [--out summary.md]
    python candidates/bench.py optimize  --model M --corpus MANIFEST [--evolver A] [--budget N]

``optimize`` is the framework end to end, the four steps above in order: the task
packs, the seed synthesizer on each (``--agent seed``), the evolver started from
those seeds (``run --agent A --initial-from seed``; ``--evolver seed``, the
default, searches nothing), then the verifier and evaluator, whose
``evaluation/<A>/deployment.json`` is the result: the selected kernels and the
model sites they are bound to. It resumes like its steps do.

Each searched case of the model (``evograd evaluate``'s unit: an observed
configuration under the model's reference; which are searched is
``src/evograd/benchmark/search_set.json``) gets a task pack; the agent runs its
own loop on each pack (``candidates/<agent>/run.py --no-score``) and its best
program is repackaged from the evolve block into ``submission.py``; every
submission of the agent, plus the source model's submission for each
``identical_config_of`` case, then goes through the one protocol, ``evograd evaluate``, and
``summarize`` reports per level what the protocol counts. ``adbench_tools
score``/``compare`` (one configuration, seed acceptance, Tier 1 only) stay as
diagnostics and are not run here.

Layout under ``$ADBENCH_ROOT/<model>`` (default ``results/adbench/<model>``):

    tasks/<case>/                 task packs (case id with / as __)
    runs/<agent>/<case>/          the agent's run directory, + submission.py/.json
    runs/<agent>/<case>.log       the agent's output
    evaluation/<agent>/           evograd evaluate's DIR (evaluation.json), and
                                  selection.json: the submissions, reuses, search failures
    state/                        Gate 3 controls and Gate 2 calibrations, shared by every agent
    summary.{json,md}             summarize's output

Every step is resumable: a run directory that already holds a finished run is
kept, and ``evograd evaluate`` reuses its stages (``--deadline-min`` stops it
at a stage boundary with exit 3; rerun the same command).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from _common import (  # noqa: E402
    DEFAULT_BUDGET,
    METERED_AGENTS,
    SEED_FILE,
    best_evaluated,
    exit_on_sigterm,
    import_evaluations_from_archive,
    kill_group,
    parser as driver_parser,
)

SUBMISSION = "submission.py"
SUBMISSION_RECORD = "submission.json"


def root_for(model: str, root: str | None) -> Path:
    base = Path(root or os.environ.get("ADBENCH_ROOT") or REPO / "results" / "adbench")
    return (base / model).resolve()


def case_dir(case_id: str) -> str:
    return case_id.replace("/", "__")


def model_cases(model: str) -> dict[str, object]:
    from evograd.verification.integrations import load
    from evograd.verification.integrations.base import observed_cases

    return {c.case_id: c for c in observed_cases(load(model))}


def task_dirs(root: Path, case_ids: list[str]) -> dict[str, Path]:
    return {cid: root / "tasks" / case_dir(cid) for cid in case_ids}


def selected_cases(args) -> list[str]:
    """``--case-id`` as given, else the model's searched cases (``search_set.json``)."""
    if args.case_id:
        return list(args.case_id)
    from evograd.benchmark import search_set

    try:
        return search_set.searched(args.model)
    except KeyError as exc:
        raise SystemExit(f"{exc.args[0]}; name the cases with --case-id") from None


# ── tasks ────────────────────────────────────────────────────────────────────


def cmd_tasks(args) -> int:
    """Build the missing packs; fail (after building the others) when a kept pack was
    built under another Gate 1 rule (its statement tells agents that rule)."""
    from evograd.adbench_tools.evaluate import search_rule
    from evograd.adbench_tools.task import build_task, load
    from evograd.verification.gate1.tolerances import MODEL_POLICY

    cases = model_cases(args.model)
    selected = selected_cases(args)
    unknown = sorted(set(selected) - set(cases))
    if unknown:
        raise SystemExit(f"{args.model} has no cases {unknown}; known: {sorted(cases)}")
    failed = []
    for cid, directory in task_dirs(args.root, selected).items():
        if (directory / "task.json").is_file():
            task = load(directory)
            if task.spec.get("case_id") != cid or task.spec.get("model") != args.model:
                raise SystemExit(f"{directory} holds {task.task_id}, not {args.model} {cid}")
            rule = task.spec.get("gate1_tolerances", {}).get("policy", {}).get("schema")
            if rule != MODEL_POLICY:
                failed.append(f"{cid}: the kept pack {directory} was built under Gate 1 rule "
                              f"{rule}, not {MODEL_POLICY}; move it away and build it again")
                continue
            print(f"kept {task.task_id}: {directory} (search correctness {search_rule(task)})")
            continue
        task = build_task(directory, model=args.model, case_id=cid, library=args.library,
                          corpus=args.corpus)
        print(f"built {task.task_id}: {directory} (L{task.spec['level']}, "
              f"primitives {list(task.allowed_primitives)}, "
              f"search correctness {task.spec['search_correctness']['rule']})")
    if failed:
        print(f"{len(failed)} of {len(selected)} kept packs are stale:",
              *failed, sep="\n  ", file=sys.stderr, flush=True)
        return 1
    return 0


# ── run ──────────────────────────────────────────────────────────────────────


def submit(task, run_dir: Path, agent: str) -> dict:
    """``submission.py``: the agent's best program rebuilt from its evolve block.

    The first step of ``adbench_tools score``, on its own: nothing the agent's
    loop did outside the block reaches the protocol, and ``fixed_code_intact``
    records whether it tried.
    """
    from evograd.adbench_tools.evaluate import fixed_code_intact, prepare_program
    from evograd.pipelines.unified.contract import CONTRACT_FILE

    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    record = {"agent": agent, "task_id": task.task_id, "case_id": task.spec["case_id"],
              "level": task.spec["level"], "status": run.get("status"),
              "best_program": run.get("best_program"), "wall_seconds": run.get("wall_seconds")}
    best = run.get("best_program")
    if not best or not Path(best).is_file():
        record["submission"] = None
    else:
        source = Path(best).read_text(encoding="utf-8")
        record["fixed_code_intact"] = fixed_code_intact(task, source)
        # evograd's unified-seed lineage is taken as it is only with the contract
        # that pins it: next to the program, else the run's evolve or seed one.
        contract = next((path for path in (Path(best).parent / CONTRACT_FILE,
                                           run_dir / "evolve" / CONTRACT_FILE,
                                           run_dir / "seed" / CONTRACT_FILE)
                         if path.is_file()), None)
        try:
            packaged = prepare_program(task, source, run_dir / "final", origin=agent,
                                       repackage=True, contract=contract)
        except ValueError as exc:  # PackagingError: the module is not a pair
            record.update({"submission": None, "packaging_error": str(exc)})
        else:
            text = packaged.read_text(encoding="utf-8")
            (run_dir / SUBMISSION).write_text(text, encoding="utf-8")
            record["submission"] = str(run_dir / SUBMISSION)
            record["program_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    (run_dir / SUBMISSION_RECORD).write_text(json.dumps(record, indent=2, default=str) + "\n",
                                             encoding="utf-8")
    return record


def record_timeout(agent: str, task, run_dir: Path, driver_args: list[str], started: float) -> None:
    from evograd.adbench_tools.ledger import RUN_FILE, RunLedger

    if (run_dir / RUN_FILE).is_file():
        ledger = RunLedger(run_dir)
    else:
        parser = driver_parser("Recover a timed-out search")
        parser.allow_abbrev = False
        if agent == "geak":
            parser.add_argument("--backend", default="codex")
            parser.add_argument("--geak-budget", type=int)
        driver, _ = parser.parse_known_args(driver_args)
        config = {"model": driver.model, "budget": driver.budget,
                  "budget_unit": "api_requests" if agent in METERED_AGENTS else "none",
                  "initial_program": str(driver.initial_program) if driver.initial_program else None}
        if agent == "geak":
            config.update(backend=driver.backend,
                          api="openai" if driver.backend == "codex" else "anthropic",
                          budget=driver.geak_budget or max(2, driver.budget // 5),
                          budget_unit="optimization_directions")
        ledger = RunLedger(run_dir, agent=agent, task=task, config=config)
        ledger.record["started_unix"] = started
        ledger.record["started"] = datetime.fromtimestamp(started, timezone.utc).isoformat(
            timespec="seconds")
    if agent in ("openevolve", "evograd"):
        # These drivers usually import their evaluations when the search exits.
        import_evaluations_from_archive(ledger, run_dir / "evolve" / "programs", "openevolve")
    ledger.finish(status="time_limit", best_program=best_evaluated(ledger, correct_only=True))


def cmd_run(args) -> int:
    from evograd.adbench_tools.task import load

    driver = HERE / args.agent / "run.py"
    if args.budget < 1:
        raise SystemExit("--budget must be >= 1")
    if any(flag == "--budget" or flag.startswith("--budget=") for flag in args.agent_args):
        raise SystemExit("set --budget on bench.py, not in the agent flags")
    if not driver.is_file():
        raise SystemExit(f"no candidate driver {driver}")
    failures = 0
    for cid, directory in task_dirs(args.root, selected_cases(args)).items():
        if not (directory / "task.json").is_file():
            raise SystemExit(f"no task pack for {cid} at {directory}; run `tasks` first")
        task = load(directory)
        run_dir = args.root / "runs" / args.agent / case_dir(cid)
        run_json = run_dir / "run.json"
        done = run_json.is_file() and json.loads(run_json.read_text()).get("status") != "running"
        initial = None
        if getattr(args, "initial_from", None):
            # The seed synthesizer's output for this case: the artifact, its contract beside it.
            initial = args.root / "runs" / args.initial_from / case_dir(cid) / "seed" / SEED_FILE
            if not initial.is_file():
                print(f"[{args.agent}] {cid}: {args.initial_from} left no seed at {initial}; "
                      "not run", flush=True)
                failures += 1
                continue
        if done:
            config = json.loads(run_json.read_text()).get("config", {})
            if bool(config.get("initial_program")) != bool(initial):
                raise SystemExit(f"{run_dir} was {'' if config.get('initial_program') else 'not '}"
                                 "started from a seed; use a fresh --root for the other arm")
            if args.agent in METERED_AGENTS and (
                    config.get("budget_unit") != "api_requests" or
                    config.get("budget") != args.budget):
                raise SystemExit(f"{run_dir} was not run with the requested {args.budget}-request "
                                 "budget; use a fresh --root")
            print(f"[{args.agent}] {cid}: kept finished run at {run_dir}", flush=True)
        else:
            # Nothing here ever deletes a run: its files and API ledger are the
            # record of what was spent. An interrupted run is moved aside by hand.
            if run_dir.exists():
                raise SystemExit(f"{run_dir} contains an unfinished run; refusing to touch its "
                                 "API budget ledger. Inspect it and its .log; if the allocation "
                                 f"or node was interrupted, move both to {args.root / 'aborted'}/ "
                                 "and run the case again.")
            run_dir.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(driver), "--task", str(directory), "--run-dir",
                       str(run_dir), "--budget", str(args.budget), "--no-score",
                       *(["--initial-program", str(initial)] if initial else []),
                       *args.agent_args]
            print(f"[{args.agent}] {cid}: {' '.join(command)}", flush=True)
            with open(run_dir.with_suffix(".log"), "w", encoding="utf-8") as log:
                env = {**os.environ, "PYTHONPATH": os.pathsep.join(
                    [str(REPO / "src"), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
                started = time.time()
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                           start_new_session=True)
                try:
                    returncode = process.wait(timeout=args.time_limit or None)
                except subprocess.TimeoutExpired:
                    returncode = None
                finally:
                    # The batch launcher allows five seconds for bench itself to stop.
                    kill_group(process, grace_seconds=2)
            if returncode is None:
                record_timeout(args.agent, task, run_dir, command[2:], started)
                print(f"[{args.agent}] {cid}: time limit reached "
                      f"(see {run_dir.with_suffix('.log')})", flush=True)
            elif returncode != 0:
                print(f"[{args.agent}] {cid}: driver exited {returncode} "
                      f"(see {run_dir.with_suffix('.log')})", flush=True)
        if not run_json.is_file():
            failures += 1
            continue
        record = submit(task, run_dir, args.agent)
        print(f"[{args.agent}] {cid}: submission {record.get('submission') or 'none'} "
              f"({record.get('packaging_error') or record['status']})", flush=True)
        failures += record.get("submission") is None
    return 1 if failures else 0


# ── evaluate ─────────────────────────────────────────────────────────────────


def records(root: Path, agent: str) -> dict[str, tuple[Path, dict]]:
    """``{case_id: (submission.json, record)}`` of the agent's finished runs under ``root``."""
    found = {}
    for record_path in sorted((root / "runs" / agent).glob(f"*/{SUBMISSION_RECORD}")):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        found[record["case_id"]] = (record_path, record)
    return found


def cmd_evaluate(args) -> int:
    """Every submission of the agent, and for each ``identical_config_of`` case its
    source model's; a finished search without one is recorded in
    ``selection.json``'s ``search_failures``, as ``evaluate_model.py`` does."""
    from evograd.benchmark import search_set

    found = records(args.root, args.agent)
    reused = {}
    # An identical configuration is evaluated with its source model's submission.
    for cid, source in (search_set.evaluated(args.model) if search_set.entry(args.model) else {}).items():
        if source is None or (args.case_id and cid not in args.case_id):
            continue
        source_record = records(root_for(source[0], args.base), args.agent).get(source[1])
        if source_record is None:
            raise SystemExit(f"{cid} is evaluated with {':'.join(source)}'s submission, and "
                             f"{args.agent} has no finished run of it: run `bench.py run --model "
                             f"{source[0]} --agent {args.agent}` first")
        found[cid], reused[cid] = source_record, ":".join(source)
        print(f"{cid}: {reused[cid]}'s submission (identical configuration)", flush=True)
    if args.case_id:
        found = {cid: entry for cid, entry in found.items() if cid in args.case_id}
    chosen = {cid: Path(r["submission"]) for cid, (_, r) in found.items() if r.get("submission")}
    failures = {cid: {"status": r.get("status"), "record": str(path),
                      "packaging_error": r.get("packaging_error")}
                for cid, (path, r) in found.items() if not r.get("submission")}
    for cid, failure in sorted(failures.items()):
        print(f"{cid}: the search produced no submission ({failure['status']})", flush=True)
    if not chosen:
        raise SystemExit(f"no submissions of {args.agent} under {args.root / 'runs' / args.agent}")
    out = args.root / "evaluation" / args.agent
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps({
        "model": args.model, "agent": args.agent, "reused_from": reused,
        "candidates": {cid: str(path) for cid, path in sorted(chosen.items())},
        "search_failures": failures}, indent=2) + "\n", encoding="utf-8")
    from evograd.verification.reuse import FLAGS

    # Native controls and references run once per model and samples, shared by every
    # case (each comparison still checks the shared run's identity and content).
    command = [sys.executable, "-m", "evograd.evaluation.protocol", args.model,
               "--corpus", str(args.corpus), "--out", str(out), "--state", str(args.root / "state"),
               "--tier3-blocks", str(args.tier3_blocks),
               *(f"--{flag.replace('_', '-')}" for flag in FLAGS)]
    if args.deadline_min is not None:
        command += ["--deadline-min", str(args.deadline_min)]
    if args.operator_level:
        command += ["--operator-level"]
    from evograd.adbench_tools.task import load

    for cid, path in sorted(chosen.items()):
        # The grant of the pack the submission was searched on (the source model's
        # for an identical configuration): the protocol refuses a module declaring more.
        model, source_cid = reused[cid].split(":", 1) if cid in reused else (args.model, cid)
        pack = task_dirs(root_for(model, args.base), [source_cid])[source_cid]
        command += ["--candidate", f"{cid}={path}",
                    "--grant", f"{cid}={','.join(load(pack).allowed_primitives)}"]
    env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
           "PYTHONPATH": os.pathsep.join([str(REPO / "src"),
                                          os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    print(" ".join(command), flush=True)
    return subprocess.run(command, env=env).returncode


# ── summarize ────────────────────────────────────────────────────────────────


def cost(root: Path, agent: str) -> dict:
    """What the agent spent over its runs, from the ledgers."""
    from evograd.adbench_tools.ledger import RunLedger

    total = {"runs": 0, "evaluations": 0, "llm_calls_recorded": 0,
             "unmetered_runs": 0, "wall_seconds": 0.0}
    for run_json in sorted((root / "runs" / agent).glob("*/run.json")):
        summary = RunLedger(run_json.parent).summary()
        total["runs"] += 1
        total["evaluations"] += summary["evaluations"]
        if summary["llm_calls_recorded"] is None:
            total["unmetered_runs"] += 1
        else:
            total["llm_calls_recorded"] += summary["llm_calls_recorded"]
        total["wall_seconds"] += float(summary.get("wall_seconds") or 0.0)
    return total


def _cell(value, fmt="{:.2f}"):
    return "-" if value is None else fmt.format(value)


def summary_table(rows: dict[str, dict]) -> str:
    lines = ["| agent | level / tier | submitted | violation | executable | gate 1 | accepted | coverage "
             "| speedup vs eager | vs compile | evaluations | API requests | wall h |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for agent, entry in rows.items():
        summary, spent = entry["summary"], entry["cost"]
        calls = "unmetered" if spent.get("unmetered_runs") else str(spent["llm_calls_recorded"])
        for level in ("level1", "level2"):
            s = summary[level]
            f = s["funnel"]
            if not f["configurations"]:
                continue
            lines.append(
                f"| {agent} | L{level[-1]} / T2 | {f['submitted']}/{f['configurations']} | {f['violation']} "
                f"| {f['executable']} | {f['gate1']} | {f['accepted']} | {_cell(s['coverage'])} "
                f"| {_cell(s['speedup']['eager']['geomean'])} "
                f"| {_cell(s['speedup']['torch_compile']['geomean'])} "
                f"| {spent['evaluations']} | {calls} "
                f"| {spent['wall_seconds'] / 3600:.2f} |")
        for model, m in summary["level3"]["models"].items():
            for tier, execution, timed in (("T3-G", "cuda_graph", m["cuda_graph"]),
                                           ("T3", "eager", m)):
                primary = ", primary" if m.get("execution") == execution else ""
                lines.append(
                    f"| {agent} | L3 / {tier} ({model}{primary}) | {len(m['cases'])} combined "
                    f"| - | - | - "
                    f"| {'yes' if m['accepted'] else 'no'} | - | {_cell(timed['speedup'])} "
                    f"| {_cell(timed['speedup_vs_torch_compile'])} | - | - | - |")
    singles = []
    def interval(row):
        ci = row.get("ci95") or {}
        return f"[{_cell(ci.get('low'))}, {_cell(ci.get('high'))}]"

    for agent, entry in rows.items():
        executions = {model: m.get("execution")
                      for model, m in entry["summary"]["level3"]["models"].items()}
        for model, cases in entry["summary"]["level2"].get("tier3_single_site", {}).items():
            decides = "T3" if executions.get(model) == "eager" else "T3-G"
            for cid, case in cases.items():
                launched = case.get("tier3") or {}
                timed = launched.get("cuda_graph") or {}
                mark = "" if case["benchmark_row"] else " (not a benchmark row)"
                singles.append(
                    f"| {agent} | {model}: {cid}{mark} | {'yes' if case.get('accepted') else 'no'} "
                    f"| {_cell(timed.get('step_ms'))} | {_cell(timed.get('speedup'))} "
                    f"| {interval(timed)} | {_cell(launched.get('speedup'))} | {interval(launched)} "
                    f"| {decides} | {'yes' if case.get('positive') else 'no'} |")
    if singles:
        lines += ["", "L2 single-site Tier 3 (against eager; the model's primary execution decides "
                  "`positive`: T3-G, or T3 where the eager step cannot be captured; the benchmark "
                  "rows, and any other submitted case marked)", "",
                  "| agent | case | accepted | T3-G step ms | T3-G speedup | T3-G 95% interval "
                  "| T3 speedup | T3 95% interval | decides | positive |",
                  "|---|---|---|---|---|---|---|---|---|---|", *singles]
    return "\n".join(lines) + "\n"


def cmd_summarize(args) -> int:
    from evograd.evaluation.protocol import summarize

    rows = {}
    for agent in args.agent:
        path = args.root / "evaluation" / agent / "evaluation.json"
        if not path.is_file():
            print(f"{agent}: no {path}; run `evaluate` first", file=sys.stderr)
            continue
        evaluation = json.loads(path.read_text(encoding="utf-8"))
        try:
            summary = summarize([evaluation])
        except ValueError as exc:
            raise SystemExit(f"{agent}: {exc}") from exc
        rows[agent] = {"summary": summary, "cost": cost(args.root, agent),
                       "suspended": evaluation.get("suspended")}
    if not rows:
        return 1
    table = summary_table(rows)
    out = args.out or args.root / "summary.md"
    out.write_text(f"Model `{args.model}`\n\n{table}", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    print(table)
    for agent, entry in rows.items():
        if entry["suspended"]:
            print(f"note: {agent}'s evaluation is suspended ({entry['suspended']}); rerun `evaluate`")
    return 0


# ── optimize ─────────────────────────────────────────────────────────────────


def cmd_optimize(args) -> int:
    """Seed synthesizer, evolver, verifier and evaluator on one model, in order."""
    def step(command, **values):
        return command(argparse.Namespace(**{**vars(args), **values}))

    status = step(cmd_tasks, searched=not args.case_id, library="auto")
    if status:
        return status
    # A case without a seed (or without a submission) is reported by its step and
    # stays native; the others go on.
    step(cmd_run, agent="seed", initial_from=None, agent_args=[])
    if args.evolver != "seed":
        step(cmd_run, agent=args.evolver, initial_from="seed")
    status = step(cmd_evaluate, agent=args.evolver)
    if status == 3:  # suspended at a stage boundary: the same command continues
        return status
    step(cmd_summarize, agent=[args.evolver], out=None)
    manifest = args.root / "evaluation" / args.evolver / "deployment.json"
    if not manifest.is_file():
        print(f"no deployment manifest: evaluate exited {status}", file=sys.stderr)
        return status or 1
    deployed = json.loads(manifest.read_text(encoding="utf-8"))
    print(f"deployment ({deployed['status']}): {len(deployed['kernels'])} kernels, "
          f"{len(deployed['native'])} Level-2 sites native -> {manifest}", flush=True)
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--model", required=True, help="a verified model (evograd evaluate's)")
        p.add_argument("--root", default=None, help="default $ADBENCH_ROOT/<model>")

    p = sub.add_parser("tasks", help="task packs for the model's searched (or named) cases")
    common(p)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--searched", action="store_true",
                       help="every case search_set.json searches for the model")
    which.add_argument("--case-id", nargs="+", metavar="TASK/COMPONENT")
    p.add_argument("--library", default="auto")
    p.add_argument("--corpus", type=Path, default=None,
                   help="the model's payload corpus manifest (search feedback is Gate 1 on the "
                        "first, middle and last call of each calibration order)")
    p.set_defaults(run=cmd_tasks)

    p = sub.add_parser("run", help="one agent on the searched cases' packs (or --case-id), no scoring")
    common(p)
    p.add_argument("--agent", required=True, help="a directory under candidates/")
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET,
                   help="model API requests per agent/case, Claude Code's included "
                        "(default $ADBENCH_BUDGET or 10; GEAK: only counted, its "
                        "optimization directions are max(2, N // 5))")
    p.add_argument("--case-id", nargs="*", default=None)
    p.add_argument("--time-limit", type=int, default=0, help="seconds per case, 0 = none")
    p.add_argument("--initial-from", default=None, metavar="AGENT",
                   help="start each case from the seed that agent's run of it left "
                        "(runs/AGENT/<case>/seed/, i.e. `--agent seed`), as --initial-program")
    p.add_argument("agent_args", nargs=argparse.REMAINDER,
                   help="flags for the agent's run.py, after --")
    p.set_defaults(run=cmd_run)

    p = sub.add_parser("evaluate", help="evograd evaluate on the agent's submissions")
    common(p)
    p.add_argument("--agent", required=True)
    p.add_argument("--corpus", type=Path, required=True, help="real-payload corpus manifest")
    p.add_argument("--case-id", nargs="*", default=None)
    p.add_argument("--deadline-min", type=float, default=None)
    p.add_argument("--tier3-blocks", type=int, default=10)
    p.add_argument("--operator-level", action="store_true",
                   help="stop after Tier 2 (no model gates, Tier 3 or combination; MegaFold's "
                        "need a 192 GiB host)")
    p.set_defaults(run=cmd_evaluate)

    p = sub.add_parser("optimize", help="seeds, evolver, verification and evaluation: the "
                                        "model's deployment manifest")
    common(p)
    p.add_argument("--corpus", type=Path, required=True, help="real-payload corpus manifest")
    p.add_argument("--evolver", default="seed",
                   help="a directory under candidates/ started from the seeds (default seed: "
                        "the seeds themselves, no search)")
    p.add_argument("--budget", type=int, default=DEFAULT_BUDGET,
                   help="model API requests per case for the evolver")
    p.add_argument("--case-id", nargs="*", default=None,
                   help="default: the model's searched cases")
    p.add_argument("--time-limit", type=int, default=0, help="seconds per case, 0 = none")
    p.add_argument("--deadline-min", type=float, default=None)
    p.add_argument("--tier3-blocks", type=int, default=10)
    p.add_argument("--operator-level", action="store_true")
    p.add_argument("agent_args", nargs=argparse.REMAINDER,
                   help="flags for the evolver's run.py, after --")
    p.set_defaults(run=cmd_optimize)

    p = sub.add_parser("summarize", help="per-level table over agents")
    common(p)
    p.add_argument("--agent", nargs="+", required=True)
    p.add_argument("--out", type=Path, default=None)
    p.set_defaults(run=cmd_summarize)

    args = parser.parse_args(argv)
    args.base, args.root = args.root, root_for(args.model, args.root)
    if getattr(args, "agent_args", None) and args.agent_args[0] == "--":
        args.agent_args = args.agent_args[1:]
    if args.command == "run":
        with exit_on_sigterm():
            return args.run(args)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
