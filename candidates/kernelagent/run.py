#!/usr/bin/env python3
"""KernelAgent (Meta, ``triton_kernel_agent``) on an adbench-tools task.

    pip install -e references/KernelAgent        # at e0647170da36ef9b059ac0bd3d60103aa4ed378b
    python candidates/kernelagent/run.py --task TASK --run-dir RUN --budget 30

KernelAgent's two native stages, unchanged, with evograd's evaluator as the
only oracle:

1. **Generation** -- ``TritonKernelAgent.generate_kernel``: parallel workers
   write ``kernel.py``, run the test file, and refine on its output until one
   passes. ``problem_description`` is the task's problem statement plus the
   KernelAgent glue below. The test file is ours (``generate_default_test=False``):
   it runs ``python -m evograd.adbench_tools evaluate --correctness-only`` on
   ``kernel.py`` and prints the evaluator's feedback, and it checks that
   ``kernel_function`` is the pair it claims to be.
2. **Optimization** -- ``OptimizationManager`` with KernelAgent's own
   ``beam_search`` configuration: NCU profiling, roofline and bottleneck
   analysis, LLM rewrites, our test as the correctness gate, and KernelAgent's
   timing of ``kernel_function`` against ``problem.py``. KernelAgent times one
   callable, so ``problem.py`` presents the task as one *training step*: given
   the arguments and upstream gradients, return outputs and input gradients
   (eager autograd on the reference), and ``kernel_function`` does the same
   with the pair. That is the forward+backward step evograd's score weighs.
   The optimization prompts carry no problem statement of their own: their
   "problem description" is the text of ``problem.py``. So ``problem.py`` opens
   with the description generation gets, as comments, and every prompt of this
   stage states the rules and tolerances the test enforces.

Glue KernelAgent needs and the other agents do not: its harness calls
``kernel_function``, so the module must define it (verbatim, below), and
KernelAgent imports ``kernel.py`` directly, so a granted primitive is imported
from the task pack's ``adbench_primitives`` (packaging strips the import).
KernelAgent's own static bans (no ``torch.sigmoid`` etc.) are stricter than
evograd's and stay on: they are part of the agent.

With ``--initial-program SEED`` the seed takes the place of generation's result:
stage 1 is skipped, ``initial_kernel`` is the seed artifact with ``kernel_function``
appended inside its evolve block, the test judges it under the seed's contract
(only the block may change; a comment at the top of the block says so), and the
whole budget goes to optimization: ``max(1, budget // 4)`` rounds. KernelAgent's bans scan the whole
``kernel.py``, and the seed's fixed code after the block is not the agent's
(``torch.mm`` in a granted primitive, ``torch.nn.Module`` in the deployment
layer), so ``kernel.py`` ends at the block and imports the granted primitives
from ``adbench_primitives``, as without a seed; the test, and the driver for the
deliverable, put the seed's code after the block back (``restore_tail``) before
the evaluator judges it.

The shared proxy caps actual model requests, including concurrent workers and
retries. Native stopping controls split the budget between stages:
generation runs ``--gen-workers`` (default
4, KernelAgent's default) workers for ``ceil(budget / 2 / workers)`` rounds;
optimization runs ``max(1, budget // 2 // 4)`` rounds of beam search (4 workers
per round). The ledger counts every evaluation either stage requested.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402

AGENT = "kernelagent"
KERNELAGENT_COMMIT = "e0647170da36ef9b059ac0bd3d60103aa4ed378b"
DEFAULT_ROOT = _common.REPO / "references" / "KernelAgent"
#: The same GH100 die and SM count as GH200; KernelAgent's database has no GH200
#: entry and its roofline needs one. Override with --gpu-name.
DEFAULT_GPU = "NVIDIA H100 SXM5 80GB"


def kernel_function_source(task) -> str:
    abi = task.spec["abi"]
    args = [a["name"] for a in abi["arguments"]]
    scalars = [a["name"] for a in abi["arguments"] if a["kind"] == "scalar"]
    upstream = abi["upstream_grads"]
    params = ", ".join([*args, *upstream])
    grads_in = upstream[0] if len(upstream) == 1 else f"({', '.join(upstream)})"
    scalar_kw = "".join(f", {name}={name}" for name in scalars)
    return f'''def kernel_function({params}):
    """KernelAgent's entry: one forward+backward step through the pair."""
    outputs, saved = {abi['forward_fn']}({", ".join(args)})
    grads = {abi['backward_fn']}({grads_in}, saved{scalar_kw})
    outputs = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
    grads = grads if isinstance(grads, (tuple, list)) else (grads,)
    return torch.cat([t.float().reshape(-1) for t in (*outputs, *grads)])
'''


def primitive_import(task) -> str:
    """The import line that makes the task's granted primitives callable from ``kernel.py``."""
    granted = task.allowed_primitives
    return f"from adbench_primitives import {', '.join(granted)}\n" if granted else ""


def problem_description(task, initial: "_common.Initial | None" = None) -> str:
    granted = task.allowed_primitives
    primitives = (f"\n- Import granted primitives as `{primitive_import(task).strip()}`."
                  if granted else "")
    statement = (task.statement if initial is None
                 else initial.statement(task, where="`kernel.py`"))
    return f"""{statement}

## KernelAgent harness requirements

- Write the module as `kernel.py`. Besides the two pair functions, it must
  define this function verbatim (it is how this harness times one training
  step; do not optimize it, optimize the pair):

```python
{kernel_function_source(task)}```
- `import torch`, `import triton`, `import triton.language as tl` at the top.{primitives}
- The test prints the evograd evaluator's verdict; fix what it reports.
"""


def render_problem(task, description: str) -> str:
    """KernelBench-style problem: Model = one eager autograd step of the reference.

    KernelAgent's optimization stage reads this file as its problem description,
    so ``description`` (:func:`problem_description`) leads it, as comments.
    """
    abi = task.spec["abi"]
    commented = "\n".join(f"# {line}".rstrip() for line in description.rstrip().splitlines())
    return f'''"""One forward+backward step of {task.op_name}, KernelBench style (adbench-tools).

Model(*inputs) takes the declared arguments then the upstream gradients and
returns outputs and input gradients, flattened to one float32 vector, computed
by eager PyTorch autograd on the runtime reference. Inputs are the evaluator's
own inputs at the task's configuration. Generated; do not edit.

The comments below are the task: what kernel.py must define and the rules it is
checked against. The code after them is only the PyTorch
baseline this harness times kernel_function against.
"""
{commented}

import sys

sys.path.insert(0, {str(_common.REPO / "src")!r})
import torch

from evograd.adbench_tools.task import load as _load
from evograd.opdecl.importing import resolve_callable as _resolve
from evograd.opdecl.inputs import make_case_inputs as _inputs

_TASK = _load({str(task.root)!r})
_OP = _TASK.op()
_REFERENCE = _resolve(_OP.runtime_forward or _OP.forward)
_ARGS = {[a["name"] for a in abi["arguments"]]!r}
_ACTIVE = {{a.name: a.grad_name for a in _OP.active_args()}}
_UPSTREAM = {abi["upstream_grads"]!r}
_GRAD_ORDER = {abi["grad_order"]!r}


class Model(torch.nn.Module):
    def forward(self, *inputs):
        args = list(inputs[: len(_ARGS)])
        upstream = inputs[len(_ARGS):]
        leaves = {{}}
        for i, name in enumerate(_ARGS):
            if name in _ACTIVE:
                args[i] = args[i].detach().requires_grad_(True)
                leaves[_ACTIVE[name]] = args[i]
        with torch.enable_grad():
            out = _REFERENCE(*args)
            outs = tuple(out) if isinstance(out, (tuple, list)) else (out,)
            order = [leaves[g] for g in _GRAD_ORDER]
            grads = torch.autograd.grad(outs, order, upstream)
        return torch.cat([t.detach().float().reshape(-1) for t in (*outs, *grads)])


def get_inputs():
    values = _inputs(_OP, _OP.benchmark[0], device="cuda")
    return [values[name] for name in _ARGS] + [values[name] for name in _UPSTREAM]


def get_init_inputs():
    return []
'''


#: The first lines of a seeded kernel's evolve block (comments do not change the contract).
BLOCK_NOTE = """\
# Only the code between EVOLVE-BLOCK-START and EVOLVE-BLOCK-END is yours. The code before
# the block (imports, compiler runtime names) and the granted primitives' import after it
# are fixed: the test keeps the seed's version of both, moves any other code outside the
# block into it, and appends the fixed autograd deployment layer. Keep kernel_function,
# which must stay the forward+backward step of the pair.
"""


def render_test(task, run_dir: Path, initial: "_common.Initial | None" = None) -> str:
    """With a seed, the test evaluates ``kernel.py`` with the seed's code after the block put
    back (``kernel_artifact.py``), under the seed's contract."""
    abi = task.spec["abi"]
    contract = ["--contract", str(initial.contract)] if initial is not None else []
    arguments = abi["arguments"]
    scalar_indices = {arg["name"]: i for i, arg in enumerate(arguments) if arg["kind"] == "scalar"}
    restore = "" if initial is None else f'''
from evograd.adbench_tools.artifact import PackagingError, restore_tail
from pathlib import Path

try:
    artifact = restore_tail(Path("kernel.py").read_text(), Path({str(initial.seed)!r}).read_text(),
                            {primitive_import(task)!r})
except PackagingError as error:
    print(f"FAIL: {{error}}")
    sys.exit(1)
Path("kernel_artifact.py").write_text(artifact)
'''
    judged = "kernel.py" if initial is None else "kernel_artifact.py"
    return f'''"""evograd's oracle for this KernelAgent run (adbench-tools). Do not edit.

1. The evograd evaluator's correctness gate on kernel.py (static rules, every
   output and gradient against torch.autograd, the timed shape).
2. kernel_function must be the forward+backward step of the pair it defines.
"""
import json
import subprocess
import sys

TASK = {str(task.root)!r}
RUN = {str(run_dir)!r}
CONTRACT = {contract!r}
{restore}
proc = subprocess.run(
    [sys.executable, "-m", "evograd.adbench_tools", "evaluate", "--task", TASK, "--run-dir", RUN,
     "--correctness-only", "--origin", "kernelagent", *CONTRACT, {judged!r}],
    capture_output=True, text=True)
try:
    report = json.loads(proc.stdout)
except json.JSONDecodeError:
    print("evaluator did not return a report:\\n" + proc.stdout[-3000:] + proc.stderr[-3000:])
    sys.exit(1)
print(report["feedback"])
if not report["correct"]:
    print("FAIL: the evograd evaluator rejected kernel.py")
    sys.exit(1)

sys.path.insert(0, TASK)
import torch
import kernel
from problem import get_inputs

inputs = get_inputs()
upstream = inputs[{len(arguments)}:]
scalars = {{name: inputs[i] for name, i in {scalar_indices!r}.items()}}
outputs, saved = kernel.{abi['forward_fn']}(*inputs[:{len(arguments)}])
grads = kernel.{abi['backward_fn']}(
    upstream[0] if len(upstream) == 1 else tuple(upstream), saved, **scalars)
outputs = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
grads = grads if isinstance(grads, (tuple, list)) else (grads,)
expected = torch.cat([t.float().reshape(-1) for t in (*outputs, *grads)])
actual = kernel.kernel_function(*inputs)
error = float((actual.float() - expected).norm() / expected.norm().clamp_min(1e-12))
if actual.shape != expected.shape or not error < 1e-2:
    print(f"FAIL: kernel_function is not the pair's forward+backward step (relative error {{error:.3g}})")
    sys.exit(1)
print("PASS")
sys.exit(0)
'''


def importable(task, ledger, root: Path) -> None:
    """Make evograd, the task pack (``adbench_primitives``) and KernelAgent importable
    in KernelAgent's subprocesses. The test and the benchmark read ``PYTHONPATH``; the
    NCU profiler hands its subprocess the worker's ``sys.path`` instead, which a
    spawned worker inherits from this process, so the pack goes there too (last, so
    it shadows nothing)."""
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(_common.REPO / "src"), str(task.root), str(ledger.root), str(root),
         os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    if str(task.root) not in sys.path:
        sys.path.append(str(task.root))


#: KernelAgent's optimization prompt asks for one function; the evaluator deploys the pair.
_SINGLE_FUNCTION_RULES = {
    "3. Main function must be named 'kernel_function' wrapping the Triton kernel":
        "3. Keep {pair} (the evaluator deploys them as the forward and backward of an "
        "autograd.Function) and 'kernel_function', one forward+backward step through them",
    "Include only: imports, Triton kernel (@triton.jit), wrapper function (kernel_function).":
        "Include only: imports, Triton kernels (@triton.jit), {pair} with their helpers, and "
        "kernel_function.",
}


def optimization_templates(task, directory: Path, root: Path) -> dict[str, str]:
    """KernelAgent's optimization prompt with its one-function rules widened to the pair.

    The bundled ``kernel_optimization.j2`` says "Include only: imports, Triton
    kernel, wrapper function (kernel_function)", and models do as told: every
    first-round reply of the 2026-11-22 runs, seeded and unseeded, dropped the
    pair and failed evaluation. KernelAgent's ``templates`` setting replaces the
    template; only those two lines change.
    """
    abi = task.spec["abi"]
    pair = f"`{abi['forward_fn']}` and `{abi['backward_fn']}`"
    template = (root / "triton_kernel_agent" / "templates" / "kernel_optimization.j2").read_text()
    for old, new in _SINGLE_FUNCTION_RULES.items():
        if template.count(old) != 1:
            raise RuntimeError(f"KernelAgent's kernel_optimization.j2 no longer reads {old!r}; "
                               "update _SINGLE_FUNCTION_RULES")
        template = template.replace(old, new.format(pair=pair))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "kernel_optimization.j2"
    path.write_text(template, encoding="utf-8")
    return {"kernel_optimization": str(path)}


def optimization_test_timeout(seconds: int) -> None:
    """Give optimization's test runs generation's timeout (``--test-timeout``).

    KernelAgent's optimization stage builds every ``VerificationWorker`` (the
    initial kernel's check and each worker's) with the 30 s default and has no
    setting for it. The test runs evograd's evaluator -- a fresh interpreter, the
    kernels' compilation, every payload -- which outlasts 30 s on a node whose
    compile cache is cold. Workers fork from this process, so they inherit it.
    """
    import inspect

    from triton_kernel_agent.worker import VerificationWorker

    init = VerificationWorker.__init__
    names = list(inspect.signature(init).parameters)
    defaults = list(init.__defaults__)
    defaults[names.index("test_timeout_s") - (len(names) - len(defaults))] = seconds
    init.__defaults__ = tuple(defaults)


def register_model(model: str, api_base: str) -> None:
    """Route ``model`` to KernelAgent's OpenAI provider at ``api_base``."""
    from utils.providers import models
    from utils.providers.model_config import ModelConfig
    from utils.providers.openai_provider import OpenAIProvider

    os.environ["OPENAI_BASE_URL"] = api_base
    table = models._get_model_name_to_config()
    if model == "gpt-6.2-sol":
        class GPT62Provider(OpenAIProvider):
            def supports_multiple_completions(self) -> bool:
                # KernelAgent already generates one seed per request on this path.
                return False

        table[model] = ModelConfig(name=model, provider_classes=[GPT62Provider],
                                   description="registered by adbench-tools")
    elif model not in table:
        table[model] = ModelConfig(name=model, provider_classes=[OpenAIProvider],
                                   description="registered by adbench-tools")


def main(argv: list[str] | None = None) -> int:
    p = _common.parser(__doc__)
    p.add_argument("--kernelagent-root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--gen-workers", type=int, default=4)
    p.add_argument("--opt-strategy", default="beam_search",
                   help="a config name under KernelAgent's examples/configs (default beam_search)")
    p.add_argument("--gpu-name", default=DEFAULT_GPU)
    p.add_argument("--test-timeout", type=int, default=1200)
    p.add_argument("--api-default-reasoning", action="store_true",
                   help="use the API's default reasoning effort")
    p.add_argument("--min-output-tokens", type=int,
                   help="raise explicit API output caps below this number")
    p.add_argument("--skip-optimization", action="store_true")
    args = p.parse_args(argv)
    if args.min_output_tokens is not None and args.min_output_tokens < 1:
        p.error("--min-output-tokens must be positive")
    seeded = args.initial_program is not None
    gen_rounds = 0 if seeded else max(1, math.ceil(args.budget / 2 / args.gen_workers))
    opt_rounds = max(1, (args.budget if seeded else args.budget // 2) // 4)
    task, ledger = _common.start(args, AGENT, {
        "kernelagent_commit": KERNELAGENT_COMMIT, "gen_workers": args.gen_workers,
        "gen_rounds": gen_rounds, "opt_strategy": args.opt_strategy, "opt_rounds": opt_rounds,
        "gpu_name": args.gpu_name, "skip_optimization": args.skip_optimization,
    })

    root = args.kernelagent_root.resolve()
    sys.path.insert(0, str(root))
    importable(task, ledger, root)
    register_model(args.model, args.api_base)

    initial = _common.initial_program(args, task, ledger)
    contract = initial.contract if initial is not None else None
    description = problem_description(task, initial)
    problem = ledger.root / "problem.py"
    problem.write_text(render_problem(task, description), encoding="utf-8")
    test = render_test(task, ledger.root, initial)
    (ledger.root / "test_adbench_tools.py").write_text(test, encoding="utf-8")
    (ledger.root / "problem_description.md").write_text(description, encoding="utf-8")

    if initial is None:
        from triton_kernel_agent import TritonKernelAgent

        agent = TritonKernelAgent(num_workers=args.gen_workers, max_rounds=gen_rounds,
                                  log_dir=str(ledger.root / "generation"), model_name=args.model,
                                  test_timeout_s=args.test_timeout)
        generated = {}
        try:
            generated = agent.generate_kernel(problem_description=description, test_code=test,
                                              generate_default_test=False)
        except Exception:
            if not _common.budget_exhausted(args):
                raise
        finally:
            agent.cleanup()
        (ledger.root / "generation.json").write_text(
            json.dumps({k: v for k, v in generated.items() if k != "kernel_code"}, indent=2,
                       default=str), encoding="utf-8")
        if not generated.get("success"):
            if _common.budget_exhausted(args):
                return _common.finish(args, task, ledger, _common.best_evaluated(ledger))
            return _common.finish(args, task, ledger, None, status="generation_failed")
        kernel_code = generated["kernel_code"]
        best = ledger.root / "generated_kernel.py"
    else:
        # The seed stands in for generation's result; KernelAgent edits it without its tail.
        from evograd.adbench_tools.artifact import restore_tail, strip_tail

        seeded_kernel = initial.artifact(
            f"{BLOCK_NOTE}\n{initial.body()}\n\n{kernel_function_source(task)}")
        kernel_code = strip_tail(seeded_kernel, primitive_import(task))
        best = ledger.root / "initial_kernel.py"
    best.write_text(kernel_code if initial is None else seeded_kernel, encoding="utf-8")

    if not args.skip_optimization:
        from triton_kernel_agent.opt_manager import OptimizationManager

        optimization_test_timeout(args.test_timeout)
        config = root / "examples" / "configs" / f"{args.opt_strategy}.yaml"
        manager = OptimizationManager(
            config=str(config), max_rounds=opt_rounds, log_dir=ledger.root / "optimization",
            database_path=ledger.root / "optimization" / "program_db.json",
            openai_model=args.model, gpu_name=args.gpu_name,
            templates=optimization_templates(task, ledger.root / "optimization", root),
        )
        try:
            optimized = manager.run_optimization(initial_kernel=kernel_code,
                                                 problem_file=problem, test_code=[test])
        except Exception:
            if not _common.budget_exhausted(args):
                raise
            optimized = {"success": False, "stop_reason": "api_budget"}
        (ledger.root / "optimization.json").write_text(
            json.dumps({k: v for k, v in optimized.items() if k != "kernel_code"}, indent=2,
                       default=str), encoding="utf-8")
        if optimized.get("success") and optimized.get("kernel_code"):
            best = ledger.root / "optimized_kernel.py"
            code = optimized["kernel_code"]
            if initial is not None:
                code = restore_tail(code, initial.text, primitive_import(task))
            best.write_text(code, encoding="utf-8")
    return _common.finish(args, task, ledger, best, contract=contract)


if __name__ == "__main__":
    raise SystemExit(main())
