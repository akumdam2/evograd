"""A search started from a seed: ``--initial-program`` of the evolver drivers, the block
helpers behind it, and ``bench.py``'s ``--initial-from`` and ``optimize``. No GPU, no agent."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from evograd.adbench_tools.artifact import (
    PackagingError,
    block_body,
    replace_block,
    restore_tail,
    strip_tail,
)
from evograd.adbench_tools.evaluate import pinned
from evograd.adbench_tools.ledger import EVALUATIONS_FILE, RunLedger, read_lines
from evograd.adbench_tools.statement import with_starting_program
from evograd.pipelines.unified.contract import CONTRACT_FILE, build_contract
from tests.adbench_tools.test_adbench_tools import (
    SMALL_CASE,
    SMALL_MODEL,
    linear_payloads,
    payload_rule_task,
)

REPO = Path(__file__).resolve().parents[2]
#: A seed artifact in miniature: fixed code, one evolve block, a deployment entry.
SEED = ("import torch\n"
        "UNIFIED_EXTERNAL_REGIONS = [{'wrapper': '_kept', 'target': 'aten.addmm.default'}]\n"
        "def _kept(bias, x, w):\n    return torch.addmm(bias, x, w)\n"
        "# EVOLVE-BLOCK-START\n"
        "def pair(bias, x, w):\n    return _kept(bias, x, w)\n"
        "# EVOLVE-BLOCK-END\n"
        "DEPLOYMENT_ENTRY = pair\n")
BODY = "def pair(bias, x, w):\n    return _kept(bias, x, w) + 0\n"


def _candidates(name: str):
    sys.path.insert(0, str(REPO / "candidates"))
    try:
        spec = importlib.util.spec_from_file_location(f"initial_{name.replace('/', '_')}",
                                                      REPO / "candidates" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(REPO / "candidates"))
    return module


@pytest.fixture(scope="module")
def small_task(tmp_path_factory):
    return payload_rule_task(tmp_path_factory.mktemp("initial") / "task", SMALL_MODEL, SMALL_CASE,
                             payloads=linear_payloads())


@pytest.fixture
def seed(tmp_path):
    directory = tmp_path / "synth" / "seed"
    directory.mkdir(parents=True)
    path = directory / "initial_program_autograd_pair.py"
    path.write_text(SEED)
    (directory / CONTRACT_FILE).write_text(json.dumps(build_contract(SEED)))
    return path


def test_an_artifacts_block_is_read_and_replaced_with_the_code_around_it_kept():
    assert block_body(SEED) == "def pair(bias, x, w):\n    return _kept(bias, x, w)\n"
    replaced = replace_block(SEED, BODY)
    assert block_body(replaced) == BODY
    assert replaced.split("# EVOLVE-BLOCK-START")[0] == SEED.split("# EVOLVE-BLOCK-START")[0]
    assert replaced.split("# EVOLVE-BLOCK-END")[1] == SEED.split("# EVOLVE-BLOCK-END")[1]
    # A whole artifact as the candidate: its block is what is taken.
    assert replace_block(SEED, replaced) == replaced
    assert replace_block(SEED, block_body(SEED)) == SEED
    for malformed in ("x = 1\n", SEED + "# EVOLVE-BLOCK-END\n"):
        with pytest.raises(PackagingError, match="EVOLVE-BLOCK"):
            block_body(malformed)


def test_a_view_without_the_fixed_tail_turns_back_into_the_artifact():
    tail = "from adbench_primitives import vendor_gemm\n"
    view = strip_tail(SEED, tail)
    assert view.split("# EVOLVE-BLOCK-END")[0] == SEED.split("# EVOLVE-BLOCK-END")[0]
    assert "DEPLOYMENT_ENTRY" not in view and view.endswith(tail)
    assert restore_tail(view, SEED, tail) == SEED
    edited = replace_block(view, BODY)
    assert restore_tail(edited, SEED, tail) == replace_block(SEED, BODY)

    # Agents rewrite the whole file. Whatever is not the seed's fixed code goes into the
    # block, in order, and the seed's code around the block is kept.
    helper = "def helper():\n    return 0\n"
    hoisted = tail + edited.replace(tail, "") + helper
    folded = restore_tail(hoisted, SEED, tail)
    assert folded == replace_block(SEED, BODY + "\n" + helper)
    assert folded.split("# EVOLVE-BLOCK-END")[1] == SEED.split("# EVOLVE-BLOCK-END")[1]
    # Without markers the whole module is the block, less the seed's fixed statements.
    module = "import torch\n" + tail + helper + BODY
    # A narrower import of names the fixed code already imports is the fixed code's too.
    narrowed = SEED.replace("import torch\n", "import torch\nfrom torch import nn, cuda as tc\n", 1)
    assert restore_tail("from torch import cuda as tc\n" + module, narrowed, tail) == \
        replace_block(narrowed, helper + BODY)
    assert "import nn as tc" in block_body(restore_tail("from torch import nn as tc\n" + module,
                                                        narrowed, tail))
    assert block_body(restore_tail(module, SEED, tail)) == helper + BODY
    for broken, why in ((tail, "no code"), ("from __future__ import annotations\n" + BODY, "__future__"),
                        ("def pair(:\n", "SyntaxError"), (view + "# EVOLVE-BLOCK-END\n", "EVOLVE-BLOCK")):
        with pytest.raises(PackagingError, match=why):
            restore_tail(broken, SEED, tail)


def test_a_contract_applies_only_to_the_artifact_lineage_it_pins(tmp_path):
    contract = tmp_path / CONTRACT_FILE
    assert pinned(SEED, contract) == contract
    assert pinned("def pair(bias, x, w):\n    return bias\n", contract) is None  # a bare module
    assert pinned('"""adbench-tools artifact"""\n' + SEED, contract) is None  # a packaged one
    assert pinned(SEED, None) is None


def test_initial_program_copies_the_seed_and_its_contract_into_the_run(small_task, seed, tmp_path):
    common = _candidates("_common")
    ledger = RunLedger(tmp_path / "run", agent="gepa", task=small_task, config={})
    assert common.initial_program(argparse.Namespace(initial_program=None), small_task, ledger) is None
    initial = common.initial_program(argparse.Namespace(initial_program=seed), small_task, ledger)
    assert initial.seed == ledger.root / "seed" / common.SEED_FILE and initial.text == SEED
    assert initial.contract.read_text() == (seed.parent / CONTRACT_FILE).read_text()
    assert initial.body() == block_body(SEED) and initial.artifact(BODY) == replace_block(SEED, BODY)
    # The seed is the correct program a search that finds nothing better falls back to.
    (entry,) = read_lines(ledger.root / EVALUATIONS_FILE)
    assert entry["correct"] and entry["program"] == str(initial.seed)
    assert common.best_evaluated(ledger) == initial.seed
    # A seeded agent's statement is everyone's statement except for one place:
    # section 1 describes the seed instead of saying there is no starting program.
    statement = initial.statement(small_task, where="`candidate.py`")
    plain = small_task.statement
    opening = "There is no starting program: you write the module from scratch.\n"
    before, after = plain.split(opening)
    assert before.endswith("## 1. Starting point\n\n") and after.startswith("\n## 2. Operator")
    assert statement.startswith(before) and opening not in statement
    assert statement[len(before):].startswith("You start from a correct program. `candidate.py` holds")
    assert statement.endswith(after) and statement.count(after) == 1
    assert "EVOLVE-BLOCK-START" in statement[len(before):-len(after)]
    with pytest.raises(ValueError, match="no longer reads"):
        with_starting_program(plain.replace("There is no starting", "There is not a starting"), "x")


def test_initial_program_refuses_a_seed_its_contract_does_not_pin(small_task, seed, tmp_path):
    common = _candidates("_common")
    ledger = RunLedger(tmp_path / "run", agent="gepa", task=small_task, config={})
    seed.write_text(SEED.replace("torch.addmm(bias, x, w)", "torch.mm(x, w)"))
    with pytest.raises(SystemExit, match="fixed library/deployment code was changed"):
        common.initial_program(argparse.Namespace(initial_program=seed), small_task, ledger)
    (seed.parent / CONTRACT_FILE).unlink()
    with pytest.raises(SystemExit, match="needs"):
        common.initial_program(argparse.Namespace(initial_program=seed), small_task, ledger)


def test_a_coding_agent_starts_from_the_seed_and_falls_back_to_it(small_task, seed, tmp_path):
    shared = _candidates("codex/run")._coding_agent
    ledger = RunLedger(tmp_path / "run", agent="codex", task=small_task, config={})
    args = argparse.Namespace(workspace=tmp_path / "workspace", budget=10, eval_budget=3,
                              eval_timeout=300, initial_program=seed)
    workspace = shared.Workspace(small_task, ledger, "codex", args)
    assert (workspace.root / "candidate.py").read_text() == SEED
    assert workspace.evaluator.contract == ledger.root / "seed" / CONTRACT_FILE
    prompt = (ledger.root / shared.PROMPT).read_text()
    assert "It starts as a correct program (see section 1)" in prompt
    assert "You start from a correct program. `candidate.py` holds" in prompt
    assert "You start from a correct program" in (workspace.root / "TASK.md").read_text()
    # Untouched, the seed is no deliverable of the agent's: the run delivers the seed itself.
    best, extra = workspace.collect()
    assert best == ledger.root / "seed" / "initial_program_autograd_pair.py"
    assert extra["deliverable"] == "initial_program"
    assert extra["contract"] == ledger.root / "seed" / CONTRACT_FILE


def test_a_coding_agents_edited_block_is_its_deliverable(small_task, seed, tmp_path):
    shared = _candidates("codex/run")._coding_agent
    ledger = RunLedger(tmp_path / "run", agent="codex", task=small_task, config={})
    args = argparse.Namespace(workspace=tmp_path / "workspace", budget=10, eval_budget=None,
                              eval_timeout=300, initial_program=seed)
    workspace = shared.Workspace(small_task, ledger, "codex", args)
    edited = replace_block(SEED, BODY)
    (workspace.root / "candidate.py").write_text(edited)
    judged = ledger.root / "programs" / "a.py"
    judged.parent.mkdir()
    judged.write_text(edited)
    ledger.log_evaluation({"kind": "full", "origin": "codex", "correct": True,
                           "combined_score": 1.0, "program": str(judged)})
    best, extra = workspace.collect()
    assert best == ledger.root / "workspace" / "candidate.py" and extra["deliverable"] == "final"


def test_kernelagent_edits_a_seeded_kernel_without_the_fixed_tail(small_task, seed, tmp_path):
    kernelagent = _candidates("kernelagent/run")
    common = _candidates("_common")
    ledger = RunLedger(tmp_path / "run", agent="kernelagent", task=small_task, config={})
    initial = common.initial_program(argparse.Namespace(initial_program=seed), small_task, ledger)
    test = kernelagent.render_test(small_task, tmp_path, initial)
    compile(test, "test", "exec")
    assert f"'--contract', {str(initial.contract)!r}" in test and "'kernel_artifact.py'" in test
    assert str(initial.seed) in test and "restore_tail" in test
    unseeded = kernelagent.render_test(small_task, tmp_path)
    # Its prompts describe the seeded task: a starting program in kernel.py.
    description = kernelagent.problem_description(small_task, initial)
    assert "You start from a correct program. `kernel.py` holds" in description
    assert "no working starting program" not in description and "kernel_function" in description
    assert "CONTRACT = []" in unseeded and "'kernel.py'" in unseeded and "restore_tail" not in unseeded
    # The note at the top of a seeded kernel's block is comments only: the contract ignores it.
    seeded = initial.artifact(f"{kernelagent.BLOCK_NOTE}\n{initial.body()}")
    assert build_contract(seeded) == build_contract(SEED)
    # KernelAgent's bans scan the whole file; the seed's tail (here the deployment entry) is not
    # in the kernel it edits, and comes back unchanged.
    tail = kernelagent.primitive_import(small_task)
    view = strip_tail(seeded, tail)
    assert "DEPLOYMENT_ENTRY" not in view
    assert restore_tail(view, initial.text, tail) == seeded


def test_kernelagents_profiler_can_import_the_granted_primitives(tmp_path, monkeypatch):
    kernelagent = _candidates("kernelagent/run")
    task, ledger = SimpleNamespace(root=tmp_path / "pack"), SimpleNamespace(root=tmp_path / "run")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", "")
    kernelagent.importable(task, ledger, tmp_path / "KernelAgent")
    assert str(task.root) in os.environ["PYTHONPATH"].split(os.pathsep)
    # NCU's subprocess gets the worker's sys.path, inherited from the driver.
    assert sys.path[-1] == str(task.root)
    kernelagent.importable(task, ledger, tmp_path / "KernelAgent")
    assert sys.path.count(str(task.root)) == 1


def test_kernelagents_optimization_tests_get_the_generation_timeout(monkeypatch):
    kernelagent = _candidates("kernelagent/run")
    worker = pytest.importorskip("triton_kernel_agent.worker",
                                 reason="KernelAgent is not installed")
    init = worker.VerificationWorker.__init__
    monkeypatch.setattr(init, "__defaults__", init.__defaults__)
    kernelagent.optimization_test_timeout(1200)
    import inspect

    assert inspect.signature(init).parameters["test_timeout_s"].default == 1200
    assert inspect.signature(init).parameters["max_rounds"].default == 10


def test_kernelagents_optimization_prompt_asks_for_the_pair(small_task, tmp_path):
    kernelagent = _candidates("kernelagent/run")
    prompts = pytest.importorskip("triton_kernel_agent.prompt_manager",
                                  reason="KernelAgent is not installed")
    root = Path(prompts.__file__).resolve().parents[1]
    abi = small_task.spec["abi"]
    overrides = kernelagent.optimization_templates(small_task, tmp_path / "opt", root)
    template = Path(overrides["kernel_optimization"]).read_text()
    assert f"`{abi['forward_fn']}` and `{abi['backward_fn']}` with their helpers" in template
    assert "wrapper function (kernel_function)" not in template
    manager = prompts.PromptManager(template_overrides=overrides)
    assert manager.templates["kernel_optimization"].render is not None
    stale = tmp_path / "stale" / "triton_kernel_agent" / "templates"
    stale.mkdir(parents=True)
    (stale / "kernel_optimization.j2").write_text("Output the kernel.\n")
    with pytest.raises(RuntimeError, match="no longer reads"):
        kernelagent.optimization_templates(small_task, tmp_path / "opt2", tmp_path / "stale")


# ── bench.py ─────────────────────────────────────────────────────────────────


@pytest.fixture
def bench():
    return _candidates("bench")


def test_run_initial_from_hands_each_case_the_seed_of_that_agent(bench, tmp_path, monkeypatch):
    from evograd.adbench_tools import task as task_module

    root = tmp_path / "m"
    for case in ("t__1", "u__1"):
        (root / "tasks" / case).mkdir(parents=True)
        (root / "tasks" / case / "task.json").write_text("{}")
    seed = root / "runs" / "seed" / "t__1" / "seed" / bench.SEED_FILE
    seed.parent.mkdir(parents=True)
    seed.write_text(SEED)
    launched = {}

    def run(command, **kwargs):
        run_dir = Path(command[command.index("--run-dir") + 1])
        run_dir.mkdir()
        (run_dir / "run.json").write_text(json.dumps(
            {"status": "completed", "config": {"initial_program": str(seed), "budget": 10,
                                               "budget_unit": "api_requests"}}))
        launched[run_dir.name] = command[command.index("--initial-program") + 1]
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(task_module, "load", lambda directory: SimpleNamespace(root=directory))
    monkeypatch.setattr(bench.subprocess, "run", run)
    monkeypatch.setattr(bench, "submit", lambda task, run_dir, agent: {
        "submission": str(run_dir / "submission.py"), "status": "completed"})
    command = ["run", "--model", "m", "--agent", "gepa", "--root", str(tmp_path),
               "--case-id", "t/1", "u/1"]
    # u/1 has no seed: it is not run, and the step reports it.
    assert bench.main([*command, "--initial-from", "seed"]) == 1
    assert launched == {"t__1": str(seed)}
    # The finished seeded run is no run of the unseeded arm.
    with pytest.raises(SystemExit, match="started from a seed"):
        bench.main(command)


def test_optimize_runs_seeds_evolver_and_evaluation_in_order(bench, tmp_path, monkeypatch):
    steps = []

    def record(name, status=0):
        def step(args):
            steps.append((name, getattr(args, "agent", None), getattr(args, "initial_from", None)))
            if name == "evaluate":
                out = args.root / "evaluation" / args.agent
                out.mkdir(parents=True, exist_ok=True)
                (out / "deployment.json").write_text(json.dumps(
                    {"status": "empty", "kernels": [], "native": {"t/1": "no submission"}}))
            return status
        return step

    for name in ("tasks", "run", "evaluate", "summarize"):
        monkeypatch.setattr(bench, f"cmd_{name}", record(name))
    command = ["optimize", "--model", "m", "--root", str(tmp_path), "--corpus", "c.json"]
    assert bench.main(command) == 0
    assert steps == [("tasks", None, None), ("run", "seed", None), ("evaluate", "seed", None),
                     ("summarize", ["seed"], None)]
    steps.clear()
    assert bench.main([*command, "--evolver", "gepa", "--budget", "4"]) == 0
    assert steps[1:3] == [("run", "seed", None), ("run", "gepa", "seed")]
    assert steps[3] == ("evaluate", "gepa", None)
    # A suspended evaluation stops there: the same command continues it.
    steps.clear()
    monkeypatch.setattr(bench, "cmd_evaluate", record("evaluate", status=3))
    assert bench.main(command) == 3 and steps[-1][0] == "evaluate"

    steps.clear()
    monkeypatch.setattr(bench, "cmd_run", record("run", status=1))
    assert bench.main([*command, "--evolver", "gepa", "--search-only"]) == 1
    assert steps == [("tasks", None, None), ("run", "seed", None), ("run", "gepa", "seed")]


# ── the seed synthesizer's driver ────────────────────────────────────────────


@pytest.mark.parametrize("flags, used", [((), "d"), (("--frontend", "b"), "b"),
                                         (("--frontend", "unified"), "unified")])
def test_the_seed_driver_runs_frontend_d_unless_told_otherwise(tmp_path, monkeypatch, flags, used):
    driver = _candidates("seed/run")
    common, calls, finished = driver._common, [], {}
    seed = tmp_path / "seed" / "initial_program_autograd_pair.py"

    def pipeline_seed(task, ledger, args):
        calls.append(args.frontend)
        return seed

    def unified_seed(task, ledger, *, eval_timeout):
        calls.append("unified")
        return seed

    def finish(args, task, ledger, best, **extra):
        finished.update(best=best, **extra)
        return 0

    monkeypatch.setattr(common, "start", lambda args, agent, config: (
        SimpleNamespace(), SimpleNamespace(root=tmp_path)))
    monkeypatch.setattr(common, "pipeline_seed", pipeline_seed)
    monkeypatch.setattr(common, "unified_seed", unified_seed)
    monkeypatch.setattr(common, "finish", finish)
    assert driver.main(["--task", str(tmp_path), "--run-dir", str(tmp_path / "run"), *flags]) == 0
    assert calls == [used] and finished["seed_frontend"] == used
    assert finished["best"] == seed and finished["contract"] == seed.parent / CONTRACT_FILE
    # A needs a model: it is the evograd driver's, not the seed driver's.
    with pytest.raises(SystemExit):
        driver.main(["--task", str(tmp_path), "--run-dir", str(tmp_path / "x"), "--frontend", "a"])
