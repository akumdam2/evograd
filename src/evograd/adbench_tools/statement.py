"""The shared problem statement every agent is prompted with.

Prompt parity is constructed rather than asserted:

* Section 1 is the evograd agent's own OpenEvolve system message for this
  operator, produced by ``evograd.evolve.run.render_config`` -- the function
  ``evograd evolve`` renders it with -- and copied verbatim. Its SHA-256 is
  recorded in ``task.json`` so a run can show it was not edited.
* Section 2 replaces what evograd's seed carries. The evograd LLM never sees
  the forward reference: it sees a working program that computes it. An agent
  without the frontend has no program, so it is given the reference source the
  frontend consumes, the fixed configuration, and the deliverable.
* Section 3 states the rules the evaluator enforces statically on every
  candidate, read from the enforcement code (``pipelines.shared.primitives``)
  so the text cannot drift from what is checked. evograd's seed already obeys
  them; a from-scratch agent would otherwise learn them only by failing.
* Section 4 is how the evaluator scores, which evograd's system message
  summarizes and which this repeats with the configuration's numbers.

Agents embed this text in their own prompt slot (GEPA's ``background``,
KernelAgent's ``problem_description``, GEAK's op spec and task steer,
OpenEvolve's system message). Nothing agent-specific is added here.

An agent that starts from a seed gets :func:`with_starting_program`'s version:
the same text with the two phrases that say there is no starting program
replaced, and a last section on the seed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from evograd.adbench_tools.task import AgentTask


#: Section 1's title, and what it is for an agent that starts from a seed.
_INSTRUCTIONS = "## 1. Instructions (identical to the evograd agent's)\n"
_INSTRUCTIONS_SEEDED = "## 1. Instructions\n"
#: Section 2's opening, and what it is for an agent that starts from a seed.
_NO_STARTING_PROGRAM = """There is no working starting program (at most an unimplemented skeleton):
where section 1 says "the code inside the EVOLVE-BLOCK", read "the module you
write" (section 3). The operator is
"""
_STARTING_PROGRAM = """You start from a correct program; the last section, "Starting program",
describes it. The operator is
"""


def with_starting_program(statement: str, where: str) -> str:
    """``statement`` for an agent that starts from a compiler-derived seed.

    ``where`` names what the agent edits (a file, or "the candidate"). The two
    phrases written for an agent without a program are replaced, so the text
    does not say both that there is no starting program and that there is one.
    """
    for old, new in ((_INSTRUCTIONS, _INSTRUCTIONS_SEEDED),
                     (_NO_STARTING_PROGRAM, _STARTING_PROGRAM)):
        if statement.count(old) != 1:
            raise ValueError(f"the problem statement no longer reads {old!r}")
        statement = statement.replace(old, new)
    return f"""{statement.rstrip()}

## Starting program

{where} holds a correct implementation of this task that the PyTorch compiler derived: \
AOTAutograd differentiated the reference, its min-cut partitioner chose \
which tensors the forward saves for the backward, and TorchInductor generated the Triton kernels \
of both passes. Library calls the compiler kept run through the granted primitives.

- Only the code between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END` is yours to change. The \
code before the block (imports and the compiler runtime names the kernels use, such as \
`triton_helpers`, `triton_heuristics` and `assert_size_stride`) and the code after it (the \
autograd deployment layer) are fixed: a candidate that changes them is rejected.
- Inside the block everything may change: the kernels, their launch code, where kernels are \
fused or split, and which tensors the forward saves and which the backward recomputes. The \
saved-tensor contract is private to the two pair functions.
- The rules above apply to the block exactly as they apply to a module written from scratch. \
This replaces the deliverable's "one self-contained module": what is measured is this program \
with your block.
"""


def system_message(task: "AgentTask") -> str:
    """evograd's OpenEvolve system message for this task's scoped operator."""
    import yaml

    from evograd.evolve.run import render_config

    config = yaml.safe_load(render_config(task.op()))
    return config["prompt"]["system_message"].strip() + "\n"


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


def _argument_lines(abi: dict) -> list[str]:
    lines = []
    for entry in abi["arguments"]:
        if entry["kind"] == "scalar":
            lines.append(f"- `{entry['name']}`: Python scalar, default {entry['default']!r} (inactive)")
            continue
        role = (f"active, receives gradient `{entry['grad']}`" if entry["kind"] == "active"
                else "inactive tensor, no gradient")
        size = ", ".join(str(v) for v in entry["size"])
        lines.append(f"- `{entry['name']}`: {entry['shape']} = [{size}], {entry['dtype']} ({role})")
    for entry in abi["outputs"]:
        size = ", ".join(str(v) for v in entry["size"])
        lines.append(f"- output `{entry['name']}`: {entry['shape']} = [{size}], {entry['dtype']}"
                     f" (upstream gradient `{entry['grad']}`)")
    return lines


def _tolerance_text(gate1: dict) -> str:
    """Gate 1's acceptance rule, from ``task.json``'s ``gate1_tolerances``."""
    policy = gate1["policy"]
    results = "\n".join(
        f"- `{name}` ({r['dtype']}): budget={r['budget']:.3g}"
        + (f" (the call's {r['budget_dtype']} precision)" if r["budget_dtype"] != r["dtype"] else "")
        for name, r in gate1["results"].items()
    )
    return f"""Acceptance compares every output and gradient, element by element in float64,
with the true values `t` on real recorded training calls whose values you are not
given: `|candidate - t| <= bound * max|t|`, where `t` is the reference computed with
its low-precision inputs widened to float32 and `max|t|` is the largest magnitude
of that output or gradient on that call. So every element may be off by `bound` of
the result's largest value; a gradient is judged at its own scale however small it
is, and a result whose true value is exactly zero must be exactly zero. `bound` is
the result's budget, or {policy['native_factor']:g} times the largest deviation of the
reference computed at the real dtypes (the model's own kernels) from `t` on the
judged calls where that is larger: where the model's own implementation is itself
that inaccurate (attention query and key gradients at low precision), a candidate
is held to its accuracy. The budget follows the least precise floating dtype of
the call:

{results}"""


def _search_text(spec: dict) -> str:
    """How the evaluator checks correctness during search (``search_correctness``)
    and what acceptance judges afterwards (``integrations.gates.PAYLOAD_SPLITS``)."""
    search = spec["search_correctness"]
    return (f" Its correctness check during search applies the acceptance rule of section 2 "
            f"to {len(search['payload_ids'])} recorded training calls (the first, middle and "
            "last call of this operator in each of two training steps). Acceptance then "
            "judges every recorded call of this operator in all four training steps, these "
            "calls included.")


def render_statement(task: "AgentTask") -> str:
    from evograd.pipelines.shared.primitives import describe_rules

    spec = task.spec
    abi = spec["abi"]
    workload = spec["workload"]
    dims = ", ".join(f"{k}={v}" for k, v in workload["dims"].items())
    tolerances = _tolerance_text(spec["gate1_tolerances"])
    granted = spec["allowed_primitives"]
    if granted:
        from evograd.pipelines.shared.primitives import GRANT_SCOPE, REGISTRY, describe_grant

        symbols = [symbol for name in granted for symbol in REGISTRY[name].symbols]
        library = "\n".join(
            f"  - {line}"
            for line in describe_grant(granted, "The harness defines it outside your module")
        ) + (
            f"\n  - {GRANT_SCOPE}"
            "\n  - To run your module on its own, add `from adbench_primitives import "
            f"{', '.join(symbols)}` (the task pack ships that file); the harness removes "
            "that line and supplies its own definition."
        )
    else:
        library = "  - none. Every contraction must be written in Triton (`tl.dot`)."
    reserved = ", ".join(f"`{name}`" for name in reserved_names(task))

    return f"""# Task {spec['task_id']}

Write a training-ready forward/backward pair for `{spec['op']}` that is
faster than PyTorch eager autograd at the configuration below, and correct
within the tolerances in section 2.

{_INSTRUCTIONS}
{system_message(task)}
## 2. What you are given

{_NO_STARTING_PROGRAM}defined by the PyTorch forward reference below and nothing else; the
gradients you return are checked against `torch.autograd` applied to it.

```python
{task.reference_source.rstrip()}
```

Fixed configuration: {dims}, dtype {workload['dtype']}, one CUDA device.

{chr(10).join(_argument_lines(abi))}

{tolerances}

## 3. Deliverable and rules

Return ONE self-contained Python module (source code only) that defines, at
module level:

```python
{abi['forward_signature']}:
    return {abi['forward_returns']}

{abi['backward_signature']}:
    return {abi['backward_returns']}
```

- `saved_tensors` is a tuple of tensors and/or immutable Python scalars; the
  backward receives exactly what the forward saved. Gradients are returned in
  the order `{', '.join(abi['grad_order'])}`, each with its input's shape and
  dtype; inactive arguments get no gradient.
- Write the math as Triton kernels (`@triton.jit`) launched from these two
  functions and/or PyTorch tensor operations not listed below. Allocation,
  shape inspection, views and launches in plain PyTorch are fine.
- The harness wires autograd and the deployment entry from the declaration.
  Do not write a `torch.autograd.Function` or an `nn.Module`, and do not define
  these reserved names: {reserved}.
{describe_rules('Every line of your module')}
- Library primitives this task grants:
{library}

## 4. How it is scored

The same evaluator scores every agent. A candidate that fails the static
rules, the import, any output or gradient check, or a run at the timed shape
scores as incorrect.{_search_text(spec)} A correct candidate is timed at the configuration above
against the `{spec['performance_baseline']}` baseline: forward, backward from
saved state, and the forward+backward step, with saved-tensor bytes reported
relative to input bytes. `combined_score` is evograd's `{spec['scoring']}`
policy over those measurements -- higher is better.
"""
