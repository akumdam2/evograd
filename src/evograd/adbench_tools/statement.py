"""The shared problem statement every agent is prompted with.

The statement is the task definition and nothing else: the goal, where the agent
starts, the operator, the deliverable and the rules. One template serves every
case; what differs between cases is filled in from the pack, never written by
hand:

* the operator is its PyTorch forward reference (``reference.py``), with the
  shapes and dtypes of the recorded training call;
* the deliverable is the pair's signatures, derived from the reference's;
* the rules are read from the code that enforces them
  (``pipelines.shared.primitives``), so the text cannot drift from what is checked;
* the goal names the score the evaluator ranks candidates by, with the pack's
  memory weight (``AgentTask.scoring_policy``).

There is no operator description in words, no gradient formula and no advice on
how to optimize: an agent derives the backward from the reference.

Agents embed this text in their own prompt slot (GEPA's ``background``,
KernelAgent's ``problem_description``, OpenEvolve's system message, the coding
agents' first message). Nothing agent-specific is added here.

An agent that starts from a seed gets :func:`with_starting_program`'s version:
the same text, except that section 1 describes the seed instead of saying there
is no starting program.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from evograd.adbench_tools.task import AgentTask


#: Section 1 without a seed: the one place where the statement of an agent that
#: starts from a seed differs from everyone else's (:func:`with_starting_program`).
_NO_STARTING_PROGRAM = "There is no starting program: you write the module from scratch.\n"


def with_starting_program(statement: str, where: str) -> str:
    """``statement`` for an agent that starts from a compiler-derived seed.

    ``where`` names what the agent edits (a file, or "the candidate"). The
    statement is the same text as every other agent's except in one place:
    section 1, which says there is no starting program, becomes the description
    of the one there is. Nothing is added anywhere else, so a seeded and an
    unseeded run differ in this section and in the program they start from.
    """
    if statement.count(_NO_STARTING_PROGRAM) != 1:
        raise ValueError(f"the problem statement no longer reads {_NO_STARTING_PROGRAM!r}")
    return statement.replace(_NO_STARTING_PROGRAM, f"""\
You start from a correct program. {where} holds an implementation of this task
that the PyTorch compiler derived: AOTAutograd differentiated the reference and
TorchInductor generated the Triton kernels of both passes.

- Only the code between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END` is yours
  to change. A candidate that changes anything outside it is rejected.
- Inside the block everything may change: the kernels, their launch code, and
  which tensors the forward saves.
- The rules of section 4 apply to the block.
""")


def reserved_names(task: "AgentTask") -> list[str]:
    """Names the harness defines around the agent's module."""
    from evograd.pipelines.shared.artifact import ArtifactContract
    from evograd.pipelines.shared.primitives import REGISTRY

    contract = ArtifactContract(task.op())
    names = {contract.function_cls, contract.module_cls, contract.entry,
             "DEPLOYMENT_ENTRY", "ARTIFACT_CONTRACT"}
    for spec in REGISTRY.values():
        names.update(spec.symbols)
    return sorted(names)


def _reference_code(source: str) -> str:
    """``reference.py`` without its module docstring, which says where the pack
    took the reference from and is no part of the operator."""
    tree = ast.parse(source)
    first = tree.body[0] if tree.body else None
    if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)):
        source = "\n".join(source.splitlines()[first.end_lineno:])
    return source.strip()


def _argument_table(abi: dict) -> str:
    rows = ["| name | shape | dtype | gradient |", "|---|---|---|---|"]
    for entry in abi["arguments"]:
        if entry["kind"] == "scalar":
            rows.append(f"| `{entry['name']}` | Python scalar, default {entry['default']!r} | | none |")
            continue
        gradient = f"`{entry['grad']}`" if entry["kind"] == "active" else "none"
        rows.append(f"| `{entry['name']}` | {entry['shape']} = {list(entry['size'])} "
                    f"| {entry['dtype']} | {gradient} |")
    for entry in abi["outputs"]:
        rows.append(f"| output `{entry['name']}` | {entry['shape']} = {list(entry['size'])} "
                    f"| {entry['dtype']} | upstream `{entry['grad']}` |")
    return "\n".join(rows)


def _goal(task: "AgentTask") -> str:
    """What a candidate is ranked by: the pack's scoring policy, in one sentence."""
    spec, policy = task.spec, task.scoring_policy()
    baseline = ("PyTorch eager autograd" if spec["performance_baseline"] == "pytorch_autograd"
                else f"the `{spec['performance_baseline']}` baseline")
    if policy.mode != "speed_memory" or policy.full_step_weight != 0.5:
        return (f"The goal is a pair that is correct and scores high under the evaluator's "
                f"`{policy.name}` policy against {baseline} at the given configuration.")
    if policy.memory_penalty_weight == 0:
        return (f"The goal is a pair that is correct and runs faster than {baseline} at\n"
                "the given configuration. Correct candidates are ranked by `speedup`: the mean "
                "of\nthe backward and the forward+backward speedups.")
    return (f"The goal is a pair that is correct, runs faster than {baseline} at\n"
            "the given configuration, and uses little GPU memory. Correct candidates are\n"
            f"ranked by `speedup / (1 + {policy.memory_penalty_weight:g} * peak_memory_ratio)`: "
            "`speedup` is the mean of\nthe backward and the forward+backward speedups, and "
            "`peak_memory_ratio` is the\npeak GPU memory of one forward+backward step divided by "
            "eager autograd's.")


def _granted(task: "AgentTask") -> str:
    from evograd.pipelines.shared.primitives import GRANT_SCOPE, REGISTRY, describe_grant

    granted = task.spec["allowed_primitives"]
    if not granted:
        return "  - none. Every contraction must be written in Triton (`tl.dot`)."
    symbols = [symbol for name in granted for symbol in REGISTRY[name].symbols]
    lines = [*describe_grant(granted, "The harness defines it outside your module"), GRANT_SCOPE,
             f"To run your module on its own, add `from adbench_primitives import "
             f"{', '.join(symbols)}` (the task pack ships that file); the harness removes "
             "that line and supplies its own definition."]
    return "\n".join(f"  - {line}" for line in lines)


def render_statement(task: "AgentTask") -> str:
    from evograd.pipelines.shared.primitives import describe_rules

    spec = task.spec
    abi = spec["abi"]
    workload = spec["workload"]
    dims = ", ".join(f"{k}={v}" for k, v in workload["dims"].items())
    reserved = ", ".join(f"`{name}`" for name in reserved_names(task))

    return f"""# Task: {spec['op']} ({spec['model']})

Write the forward and the backward of the operator below as one Python module.
{_goal(task)}

## 1. Starting point

{_NO_STARTING_PROGRAM}
## 2. Operator

The operator is defined by this PyTorch reference and nothing else. The
gradients are those `torch.autograd` gives for it.

```python
{_reference_code(task.reference_source)}
```

Configuration: {dims}, {workload['dtype']}, one CUDA device.

{_argument_table(abi)}

## 3. Deliverable

One self-contained module that defines:

```python
{abi['forward_signature']}:
    return {abi['forward_returns']}

{abi['backward_signature']}:
    return {abi['backward_returns']}
```

- `saved_tensors` is a tuple of tensors and Python scalars. You choose what the
  forward saves; the backward receives exactly that.
- Each gradient has its input's shape and dtype.
- The harness wraps the pair in a `torch.autograd.Function`. Do not write one.

## 4. Rules

- Write the math as Triton kernels (`@triton.jit`) and/or PyTorch tensor
  operations not listed below. Allocation, shape inspection and views in plain
  PyTorch are fine.
- Do not define these names; the harness defines them: {reserved}.
{describe_rules('Your module')}
- Library primitives granted to this task:
{_granted(task)}
"""
