"""Assemble an evolvable autograd-pair seed from two Inductor-generated modules.

Inductor emits each graph as a standalone module: a shared import header, its
kernels registered through ``async_compile``, and a ``Runner.call`` wrapper that
allocates buffers and launches them. The forward and backward modules cannot
simply be concatenated -- both define ``call`` and their kernel symbols collide
-- so each is split into (header, kernels, call body), its generated symbols are
prefixed, and the pieces are re-emitted as one flat module.

One seed covers one dtype. Inductor specializes on dtype, and the specialized
kernels are not small variations of each other -- they differ in vector width,
inserted converts, and accumulator types -- so merging them would carry several
near-duplicate copies of the same algorithm through the search. Shapes are a
different matter: dynamic-shape capture makes a single kernel size-generic.

Everything the search may change -- kernels, buffer allocation, launch order,
and the saved-tensor contract -- lands inside the EVOLVE-BLOCK. Inductor's
library calls (extern GEMM, fused attention) are routed through the granted
trusted primitives, and the generated deployment layer follows the block.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any

from evograd.opdecl.activity import Inactive, OpDecl, format_default
from evograd.pipelines.d_inductor.capture import CapturedPair
from evograd.pipelines.shared.artifact import render_deployment_layer

_HEADER_END = re.compile(r"^async_compile\s*=\s*AsyncCompile\(\)\s*$")
_WAIT = re.compile(r"^async_compile\.wait\(globals\(\)\)\s*$")
_CALL_DEF = re.compile(r"^\s+def call\(self, args\):\s*$")
_RUNNER_INSTANCE = re.compile(r"^runner\s*=\s*Runner\(")
_KERNEL_ASSIGN = re.compile(r"^(\w+)\s*=\s*async_compile\.", re.MULTILINE)
#: Module-level handles Inductor binds for its runtime: ATen and extern-kernel
#: namespaces and the symmetric-memory allocator. Kept, they would let evolved
#: code reach library or private ATen entry points under names the static rules
#: do not recognise; the seed reaches GEMM and attention only through the
#: granted primitives instead.
_LIBRARY_ALIAS = re.compile(
    r"^(?:\w+ = torch\.(?:ops|_C\._distributed_c10d)\..*"
    r"|from torch\._inductor\.select_algorithm import extern_kernels)$"
)

_DTYPE_TAGS = {
    "float32": "f32",
    "float16": "f16",
    "bfloat16": "bf16",
    "float64": "f64",
}

_EXTRA_IMPORTS = """
# Available so evolved code can add plain Triton kernels alongside the
# Inductor-generated ones. Guarded because Triton is not installed on the
# CPU-only machines used to check seed assembly.
try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU capture
    triton = None
    tl = None
"""


def dtype_tag(name: str) -> str:
    return _DTYPE_TAGS.get(name, re.sub(r"\W", "_", name))


@dataclass(frozen=True)
class _Split:
    header: list[str]
    kernels: list[str]
    call_body: list[str]
    symbols: tuple[str, ...]


def _split_module(source: str, side: str) -> _Split:
    lines = [ln for ln in source.splitlines() if not _LIBRARY_ALIAS.match(ln)]

    header_end = next((i for i, ln in enumerate(lines) if _HEADER_END.match(ln)), None)
    if header_end is None:
        raise RuntimeError(f"{side}: no 'async_compile = AsyncCompile()' in generated module")

    wait_at = next((i for i, ln in enumerate(lines) if _WAIT.match(ln)), None)
    if wait_at is None:
        raise RuntimeError(f"{side}: no 'async_compile.wait(globals())' in generated module")

    call_at = next((i for i, ln in enumerate(lines) if _CALL_DEF.match(ln)), None)
    if call_at is None:
        raise RuntimeError(f"{side}: no 'def call(self, args)' in generated module")

    runner_at = next(
        (i for i, ln in enumerate(lines[call_at:], call_at) if _RUNNER_INSTANCE.match(ln)),
        len(lines),
    )

    kernels = lines[header_end + 1 : wait_at]
    body = lines[call_at + 1 : runner_at]
    while body and not body[-1].strip():
        body.pop()

    if any(re.search(r"\bself\b", ln) for ln in body):
        raise RuntimeError(
            f"{side}: generated call() references 'self' (subgraph partitioning); "
            "this pipeline supports single-partition graphs only"
        )

    return _Split(
        header=lines[: header_end + 1],
        kernels=kernels,
        call_body=body,
        symbols=tuple(_KERNEL_ASSIGN.findall("\n".join(kernels))),
    )


_TRITON_OPEN = re.compile(r"^(\w+)\s*=\s*async_compile\.triton\(\s*['\"](\w+)['\"]\s*,\s*'''\s*$")
_TRITON_CLOSE = re.compile(r"^'''\s*,.*\)\s*$")


def _hoist_leading_imports(body: list[str]) -> tuple[list[str], list[str]]:
    """Split a kernel body into (its leading imports, the rest).

    Every kernel Inductor emits opens with the same import preamble. Repeating
    it once per kernel is noise, so it is lifted to the top of the seed.
    """
    cut = 0
    imports = []
    for index, line in enumerate(body):
        stripped = line.strip()
        if not stripped:
            cut = index + 1
            continue
        if stripped.startswith(("import ", "from ")):
            imports.append(stripped)
            cut = index + 1
            continue
        break
    return imports, body[cut:]


def _inline_triton_kernels(lines: list[str]) -> tuple[list[str], list[str], int]:
    """Lift Triton kernels out of their ``async_compile.triton`` string.

    Inductor ships each kernel as source text handed to the async compiler.
    That text is already a self-contained module -- it imports triton and the
    inductor runtime helpers, and carries its own ``@triton_heuristics.*`` plus
    ``@triton.jit`` decorators -- so splicing it in at module level binds the
    same name to the same autotuner and leaves the ``.run(...)`` launch sites
    working. What changes is that the kernel becomes real code the search can
    read and edit, rather than a quoted blob.

    Returns the rewritten lines, the imports hoisted out of the kernel bodies,
    and how many kernels stayed in string form -- C++ bodies from a CPU capture
    cannot be inlined as Python.
    """
    out: list[str] = []
    hoisted: list[str] = []
    remaining = 0
    index = 0
    while index < len(lines):
        # Inductor prefixes each kernel with an absolute path into whoever's
        # cache produced it. That is machine-local and means nothing in a seed;
        # the ATen provenance comments beside it stay, since they say which ops
        # the kernel fused.
        if lines[index].lstrip().startswith("# kernel path:"):
            index += 1
            continue

        opened = _TRITON_OPEN.match(lines[index])
        if not opened:
            if re.match(r"^\w+\s*=\s*async_compile\.", lines[index]):
                remaining += 1
            out.append(lines[index])
            index += 1
            continue

        close = next(
            (j for j in range(index + 1, len(lines)) if _TRITON_CLOSE.match(lines[j])),
            None,
        )
        if close is None:
            raise RuntimeError(
                f"unterminated async_compile.triton block for {opened.group(1)!r}"
            )
        imports, body = _hoist_leading_imports(lines[index + 1 : close])
        for line in imports:
            if line not in hoisted:
                hoisted.append(line)
        out.append("")
        out.extend(body)
        out.append("")
        index = close + 1
    return out, hoisted, remaining


_HEURISTIC_OPEN = re.compile(r"^@triton_heuristics\.(\w+)\(\s*$")
_KERNEL_DEF = re.compile(r"^def (\w+)\(")


def _split_top_level(text: str) -> list[str]:
    """Split a call's argument text on commas that are not nested or quoted."""
    parts: list[str] = []
    depth = 0
    quote: str | None = None
    current: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if quote:
            if char == "\\":
                current.append(char)
                index += 1
                if index < len(text):
                    current.append(text[index])
                index += 1
                continue
            if text.startswith(quote, index):
                current.append(quote)
                index += len(quote)
                quote = None
                continue
        elif char in "\"'":
            quote = text[index : index + 3] if text.startswith(char * 3, index) else char
            current.append(quote)
            index += len(quote)
            continue
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append("".join(current))
            current = []
            index += 1
            continue
        current.append(char)
        index += 1
    if "".join(current).strip():
        parts.append("".join(current))
    return parts


def _pin_kernel_configs(
    lines: list[str], configs: dict[str, dict[str, Any]], side: str
) -> list[str]:
    """Replace autotuning decorators with ``fixed_config``, one config each.

    ``triton_heuristics.pointwise``/``.reduction`` exist to *generate* candidate
    configs from ``size_hints`` and sweep them at first call. ``fixed_config``
    takes a single decided config and skips the sweep. ``triton_meta`` and
    ``inductor_meta`` are carried over untouched -- they are not tuning inputs:
    the former is what Triton needs to compile, and the latter carries
    ``grid_type``, without which there is no launch grid.
    """
    out: list[str] = []
    index = 0
    while index < len(lines):
        opened = _HEURISTIC_OPEN.match(lines[index])
        if not opened or opened.group(1) == "fixed_config":
            out.append(lines[index])
            index += 1
            continue

        depth = 0
        close = index
        for close in range(index, len(lines)):
            depth += lines[close].count("(") - lines[close].count(")")
            if depth == 0:
                break
        else:
            raise RuntimeError(f"{side}: unterminated @triton_heuristics decorator")

        body = "\n".join(lines[index : close + 1])
        body = body[body.index("(") + 1 : body.rindex(")")]
        kept = {}
        for part in _split_top_level(body):
            name, separator, value = part.partition("=")
            if separator and name.strip() in ("filename", "triton_meta", "inductor_meta"):
                kept[name.strip()] = value.strip()

        kernel = next(
            (
                _KERNEL_DEF.match(lines[j]).group(1)
                for j in range(close + 1, min(close + 6, len(lines)))
                if _KERNEL_DEF.match(lines[j])
            ),
            None,
        )
        config = configs.get(kernel)
        if config is None:
            raise RuntimeError(
                f"{side}: no autotuner config recorded for {kernel!r}; cannot pin "
                "it. Re-capture with autotuning enabled, or file this as a bug."
            )

        out.append("@triton_heuristics.fixed_config(")
        out.append(f"    config={config!r},")
        for name in ("filename", "triton_meta", "inductor_meta"):
            if name in kept:
                out.append(f"    {name}={kept[name]},")
        out.append(")")
        index = close + 1
    return out


def _prefix_symbols(text: str, symbols: tuple[str, ...], prefix: str) -> str:
    """Rename generated kernel symbols so both halves can share a module.

    Applied uniformly, including inside the kernel source strings: Inductor
    passes the kernel name both as a Python identifier and as a lookup key into
    that string, so renaming both keeps them consistent.
    """
    for symbol in sorted(symbols, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(symbol)}\b", f"{prefix}{symbol}", text)
    return text


_ARGS_UNPACK = re.compile(r"^\s*([A-Za-z_][\w, ]*?),?\s*=\s*args\s*$")


def _named_parameters(body: list[str], side: str) -> tuple[list[str], list[str]]:
    """Replace Inductor's ``call(args)`` list protocol with named parameters.

    The generated wrapper opens by unpacking a list and clearing it, so callers
    have to pack a list and the signature says nothing about what goes in it.
    Lifting the names into the signature reads the way a hand-written launcher
    does. ``args.clear()`` exists to drop the caller's references early; with
    named parameters the local names are the only ones, and the ``del`` lines
    Inductor already emits still free them at the same points.
    """
    unpack_at = next(
        (i for i, line in enumerate(body) if _ARGS_UNPACK.match(line)), None
    )
    if unpack_at is None:
        raise RuntimeError(f"{side}: generated call() does not unpack 'args'")
    names = [
        n.strip()
        for n in _ARGS_UNPACK.match(body[unpack_at]).group(1).split(",")
        if n.strip()
    ]
    rest = [
        line
        for i, line in enumerate(body)
        if i != unpack_at and line.strip() != "args.clear()"
    ]
    return names, rest


#: Inductor's GEMM externs and the granted primitive that runs each on the same
#: operands: a plain, a biased (``addmm(bias, a, b)``) and a batched GEMM.
_EXTERN_GEMM = {"mm": "vendor_gemm", "addmm": "vendor_addmm", "bmm": "vendor_bmm"}
_EXTERN_MM = re.compile(rf"^(\s*)extern_kernels\.({'|'.join(_EXTERN_GEMM)})\((.*), out=(\w+)\)$")
#: Inductor's fused-attention externs (cuDNN and flash, and the efficient kernel
#: float32 runs): the granted primitive that runs the same kernel, the positions of
#: the tensors it takes, and where dropout_p, is_causal and attn_bias sit among the
#: captured call's positional arguments. A backward's last tensor is the logsumexp;
#: from there on its arguments are backend state handed back from the forward.
_ATTENTION = {
    "_scaled_dot_product_cudnn_attention": ("vendor_sdpa_forward", (0, 1, 2), 5, 6, 3),
    "_scaled_dot_product_efficient_attention": ("vendor_sdpa_forward", (0, 1, 2), 5, 6, 3),
    "_scaled_dot_product_flash_attention": ("vendor_sdpa_forward", (0, 1, 2), 3, 4, None),
    "_scaled_dot_product_cudnn_attention_backward":
        ("vendor_sdpa_backward", (0, 1, 2, 3, 4, 5), 13, 14, 8),
    "_scaled_dot_product_efficient_attention_backward":
        ("vendor_sdpa_backward", (0, 1, 2, 3, 5, 6), 9, 11, 4),
    "_scaled_dot_product_flash_attention_backward":
        ("vendor_sdpa_backward", (0, 1, 2, 3, 4, 5), 10, 11, None),
}
_ATTENTION_CALL = re.compile(
    rf"^(\s*)(\w+) = torch\.ops\.aten\.({'|'.join(_ATTENTION)})\.default\((.*)\)$"
)
#: Inductor's convolution externs: the forward (``extern_kernels.convolution``) and
#: the backward it leaves to ATen, both run by the ``vendor_conv`` primitive.
_EXTERN_CONV = re.compile(r"^(\s*)(\w+) = extern_kernels\.convolution\((.*)\)$")
_CONV_BACKWARD = re.compile(
    r"^(\s*)(\w+) = torch\.ops\.aten\.convolution_backward\.default\((.*)\)$")
#: Inductor's fallbacks to ATen's own kernels that are public tensor operations the
#: rules allow in the block (it generates its own sort only below 32767 elements).
_PUBLIC_FALLBACK = re.compile(r"^(\s*\w+ = )torch\.ops\.aten\.(sort|histc)\.\w+\((.*)\)$")
#: A mixture of experts' grouped GEMM, run by the ``vendor_grouped_mm`` primitive.
_GROUPED_MM = re.compile(r"^(\s*\w+ = )extern_kernels\._grouped_mm\((.*)\)$")
#: A layout assert on a library call's result (Inductor tags it with the call's name).
_ASSERT_RESULT = re.compile(
    r"^(\s*)assert_size_stride\((\w+), (\([^()]*\)), (\([^()]*\)), '[^']*'\)$")
_ASSERT_ON = re.compile(r"^\s*assert_(?:size_stride|alignment)\((\w+),")
#: The copy into the captured layout that ``_conform_parameters`` puts before an assert.
_CONFORM_ON = re.compile(r"^\s*(\w+) = _conform_layout\(\1,")
#: A library entry point left in launch code once the granted calls are routed.
_LIBRARY_CALL = re.compile(r"\b(?:extern_kernels|aten|inductor_ops|torch\.ops)\.")


def _require(allowed: tuple[str, ...], primitive: str, side: str, line: str) -> None:
    if primitive not in allowed:
        raise RuntimeError(
            f"{side}: {line.strip()!r} is a library call; routing it needs the "
            f"{primitive} grant (--allow-primitive {primitive})"
        )


def _all(text: str | None, value) -> bool:
    """Whether a captured argument is a sequence of ``value`` (``(1, 1)``, ``[0, 0]``)."""
    try:
        items = ast.literal_eval(text or "")
    except (SyntaxError, ValueError):
        return False
    return isinstance(items, (list, tuple)) and all(item == value for item in items)


def _vendor_conv(line: str, side: str) -> str | None:
    """A captured convolution call as the ``vendor_conv`` primitive's, or ``None``.

    The primitive is the plain case: no bias (and no bias gradient), no
    dilation, not transposed. Anything else has no granted primitive.
    """
    unsupported = RuntimeError(f"{side}: no granted primitive runs {line.strip()!r}")
    if conv := _EXTERN_CONV.match(line):
        indent, name, text = conv.groups()
        parts = [part.strip() for part in _split_top_level(text)]
        keywords = dict(part.split("=", 1) for part in parts if re.match(r"^\w+=", part))
        operands = [part for part in parts if not re.match(r"^\w+=", part)]
        if not (len(operands) == 2 and keywords.get("bias") == "None"
                and keywords.get("transposed") == "False" and _all(keywords.get("dilation"), 1)
                and _all(keywords.get("output_padding"), 0)
                and {"stride", "padding", "groups"} <= set(keywords)):
            raise unsupported
        return (f"{indent}{name} = vendor_conv_forward({operands[0]}, {operands[1]}, "
                f"stride={keywords['stride']}, padding={keywords['padding']}, "
                f"groups={keywords['groups']})")
    if back := _CONV_BACKWARD.match(line):
        indent, name, text = back.groups()
        args = [part.strip() for part in _split_top_level(text)]
        if len(args) != 11:
            raise unsupported
        # dout, x, weight, bias_sizes, stride, padding, dilation, transposed,
        # output_padding, groups, output_mask
        try:
            mask = ast.literal_eval(args[10])
        except (SyntaxError, ValueError):
            raise unsupported from None
        if not (_all(args[6], 1) and args[7] == "False" and _all(args[8], 0)
                and isinstance(mask, (list, tuple)) and len(mask) == 3 and not mask[2]):
            raise unsupported
        return (f"{indent}{name} = vendor_conv_backward({args[0]}, {args[1]}, {args[2]}, "
                f"stride={args[4]}, padding={args[5]}, groups={args[9]}, "
                f"input_grad={bool(mask[0])}, weight_grad={bool(mask[1])})")
    return None


_ASSERT_LAYOUT = re.compile(r"^(\s*)assert_size_stride\((\w+), (\(.*\)), (\(.*\))\)$")


def _conform_parameters(body: list[str], params: list[str]) -> list[str]:
    """Bring each parameter to the layout Inductor captured, before it is asserted.

    The generated code asserts its inputs' sizes and strides and indexes by
    them. One case's calls need not share a layout (a ``chunk`` half at some
    sites, a dense tensor at others), and an upstream gradient arrives in the
    caller's layout, not in the one AOTAutograd traced. ``_conform_layout`` is a
    no-op when the strides already match and the data is 16-byte aligned, and
    otherwise copies into the captured layout, so the seed is correct on every
    call; the search may drop it. Inductor compiles its kernels for aligned inputs
    and ``torch.compile`` copies a misaligned one at run time
    (``copy_misaligned_inputs``), such as labels shifted by one (``labels[..., 1:]``);
    the seed runs without that wrapper, so it does the same here.
    """
    out = []
    for line in body:
        if (m := _ASSERT_LAYOUT.match(line)) and m.group(2) in params:
            indent, name, size, stride = m.groups()
            out.append(f"{indent}{name} = _conform_layout({name}, {size}, {stride})")
        out.append(line)
    return out


def _legalize_launch_code(body: list[str], allowed: tuple[str, ...], side: str) -> list[str]:
    """Make a generated call body legal inside the evolve block.

    The private ``torch.cuda._DeviceGuard`` becomes the public
    ``torch.cuda.device``. Library calls run the same computation through the
    granted trusted primitives: ``extern_kernels.mm(a, b, out=buf)`` becomes
    ``buf = vendor_gemm(a, b)`` -- cuBLAS through ``torch.mm`` -- and the line
    that planned ``buf`` (a fresh allocation, or a dead buffer reused) goes, as
    nothing writes into it any more; ``extern_kernels.addmm(bias, a, b, alpha=1,
    beta=1, out=buf)`` and ``extern_kernels.bmm(a, b, out=buf)`` become
    ``vendor_addmm`` and ``vendor_bmm`` the same way. A plain convolution
    (``extern_kernels.convolution`` and ATen's ``convolution_backward``: no bias,
    no dilation, not transposed) becomes ``vendor_conv_forward`` and
    ``vendor_conv_backward``, whose ``(dx, dweight)`` the generated code indexes
    as it did ATen's result. Fused attention becomes
    ``vendor_sdpa_forward``/``vendor_sdpa_backward`` with the save-set kept:
    the primitive returns ``(out, logsumexp)`` and runs flash under
    deterministic algorithms, whose logsumexp layout is not cuDNN's, so the
    asserts on that backend state, and the copies into its captured layout, are
    dropped, and the rng state (no dropout) is ``None``; a mask (``attn_bias``)
    is passed on, and the results of a masked call are brought to the captured
    layout (the deterministic backend lays them out differently). A mixture of
    experts' ``extern_kernels._grouped_mm`` becomes ``vendor_grouped_mm``. ATen's
    sort and histc become the public ``torch.sort`` and ``torch.histc``. Any
    other library call is an error.
    """
    out: list[str] = []
    state: set[str] = set()
    result = None  # the forward attention call's result tuple
    masked: set[str] = set()  # result tuples of masked attention calls, and their items
    for line in body:
        line = line.replace("torch.cuda._DeviceGuard(", "torch.cuda.device(")
        if mm := _EXTERN_MM.match(line):
            indent, kernel, args, buf = mm.groups()
            primitive = _EXTERN_GEMM[kernel]
            _require(allowed, primitive, side, line)
            at = max((i for i, ln in enumerate(out)
                      if re.search(rf"\b{buf}\b", ln) and not ln.lstrip().startswith("#")),
                     default=None)
            planned = at is not None and re.match(
                rf"^(\s*){buf} = (?:empty_strided_\w+\(.*\)|.*; (del \w+)  # reuse)$", out[at]
            )
            if not planned:
                raise RuntimeError(
                    f"{side}: extern {kernel} writes into {buf}, which aliases a live "
                    f"buffer; {primitive} returns a fresh tensor"
                )
            if planned.group(2):
                out[at] = planned.group(1) + planned.group(2)
            else:
                del out[at]
            parts = [part.strip() for part in _split_top_level(args)]
            keywords = dict(part.split("=", 1) for part in parts if re.match(r"^\w+=", part))
            if any(value != "1" for value in keywords.values()):
                # addmm's alpha and beta: the primitive computes bias + a @ b.
                raise RuntimeError(f"{side}: no granted primitive runs {line.strip()!r}")
            operands = [part for part in parts if not re.match(r"^\w+=", part)]
            out.append(f"{indent}{buf} = {primitive}({', '.join(operands)})")
            continue
        if _EXTERN_CONV.match(line) or _CONV_BACKWARD.match(line):
            _require(allowed, "vendor_conv", side, line)
            out.append(_vendor_conv(line, side))
            continue
        if call := _ATTENTION_CALL.match(line):
            indent, name, kernel, text = call.groups()
            primitive, tensors, dropout_at, causal_at, bias_at = _ATTENTION[kernel]
            _require(allowed, "vendor_sdpa", side, line)
            parts = [part.strip() for part in _split_top_level(text)]
            args = [part for part in parts if not re.match(r"^\w+=", part)]
            scale = next((p.split("=", 1)[1] for p in parts if p.startswith("scale=")), "None")
            dropout = args[dropout_at] if len(args) > dropout_at else "0.0"
            if float(dropout) != 0.0:
                raise RuntimeError(f"{side}: aten.{kernel} with dropout has no granted primitive")
            causal = args[causal_at] if len(args) > causal_at else "False"
            bias = args[bias_at] if bias_at is not None else "None"
            mask = "" if bias == "None" else f", attn_bias={bias}"
            out.append(f"{indent}{name} = {primitive}("
                       f"{', '.join(args[i] for i in tensors)}, is_causal={causal}, scale={scale}{mask})")
            if primitive == "vendor_sdpa_forward":
                result = name
            else:  # logsumexp and the rng state, handed back from the forward
                state.update(set(args[tensors[-1]:]) - {bias})
            if mask:
                masked.add(name)
            continue
        if grouped := _GROUPED_MM.match(line):
            _require(allowed, "vendor_grouped_mm", side, line)
            parts = [part.strip() for part in _split_top_level(grouped.group(2))]
            keywords = dict(part.split("=", 1) for part in parts if re.match(r"^\w+=", part))
            if keywords.pop("out_dtype", "None") != "None" or set(keywords) - {"offs"}:
                raise RuntimeError(f"{side}: no granted primitive runs {line.strip()!r}")
            operands = [part for part in parts if not re.match(r"^\w+=", part)]
            operands += [f"offs={keywords['offs']}"] if "offs" in keywords else []
            out.append(f"{grouped.group(1)}vendor_grouped_mm({', '.join(operands)})")
            continue
        if public := _PUBLIC_FALLBACK.match(line):
            line = f"{public.group(1)}torch.{public.group(2)}({public.group(3)})"
        if (item := re.match(r"^\s*(\w+) = (\w+)\[\d+\]$", line)) and item.group(2) in masked:
            masked.add(item.group(1))
        if (laid := _ASSERT_RESULT.match(line)) and laid.group(2) in masked:
            # Under deterministic algorithms a masked call runs memory-efficient
            # attention, whose results are laid out differently from cuDNN's.
            indent, name, size, stride = laid.groups()
            out.append(f"{indent}{name} = _conform_layout({name}, {size}, {stride})")
        if result and (item := re.match(rf"^(\s*)(\w+) = {result}\[(\d+)\]$", line)):
            indent, name, index = item.groups()
            if index != "0":
                state.add(name)
            if int(index) > 1:
                line = f"{indent}{name} = None  # backend rng/sequence state; unused without dropout"
        if _LIBRARY_CALL.search(re.sub(r"'[^']*'|#.*", "", line)):
            raise RuntimeError(f"{side}: no granted primitive runs {line.strip()!r}")
        out.append(line)
    return [ln for ln in out
            if not ((m := _ASSERT_ON.match(ln) or _CONFORM_ON.match(ln)) and m.group(1) in state)]


def _dedent(lines: list[str], amount: int) -> list[str]:
    out = []
    for line in lines:
        if not line.strip():
            out.append("")
        elif line[:amount].strip():
            raise RuntimeError(f"cannot dedent line by {amount}: {line!r}")
        else:
            out.append(line[amount:])
    return out


def _merge_headers(first: list[str], second: list[str]) -> list[str]:
    merged = list(first)
    seen = set(merged)
    insert_at = len(merged) - 1  # keep 'async_compile = AsyncCompile()' last
    for line in second:
        if line not in seen:
            merged.insert(insert_at, line)
            seen.add(line)
            insert_at += 1
    return merged


def _tensor_args(op: OpDecl) -> list[str]:
    return [a.name for a in op.args if getattr(a, "shape", None) is not None]


def _scalar_inactive(op: OpDecl) -> list[Inactive]:
    return list(op.scalar_inactive_args())


def _dtype_guard(op: OpDecl, dtype: str) -> tuple[str, str]:
    """The tensor argument the seed checks, and the dtype it must have: the first
    argument whose dtype the declaration leaves to the case. One declared with its
    own dtype (MegaFold's float32 LayerNorm input in a bfloat16 case) says nothing
    about the case dtype the kernels were compiled for."""
    tensors = [a for a in op.args if getattr(a, "shape", None) is not None]
    for arg in tensors:
        if arg.dtype is None or "|" in arg.dtype:
            return arg.name, dtype
    return tensors[0].name, tensors[0].dtype


def _render_wrapper(op: OpDecl, dtype: str, captured: CapturedPair) -> str:
    tensor_names = _tensor_args(op)
    scalars = _scalar_inactive(op)
    guard_on, guard_dtype = _dtype_guard(op, dtype)

    scalar_sig = "".join(
        f", {c.name}" + (f"={format_default(c.default)}" if c.default is not None else "")
        for c in scalars
    )
    forward_sig = ", ".join(tensor_names) + scalar_sig
    # Inputs reach the generated code as they are; _fwd_call brings one whose
    # layout differs from the captured one to that layout (_conform_layout).
    fwd_args = ", ".join(tensor_names)
    # One upstream gradient per declared output; several arrive as one tuple.
    upstream = op.upstream_grad_parameter
    tangents = upstream if op.is_multi_output else f"({upstream},)"
    n_out = len(op.outputs)
    outputs = f"_out[:{n_out}]" if op.is_multi_output else "_out[0]"
    backward_sig = f"{upstream}, saved_tensors{scalar_sig}"
    unused = "".join(f"    _ = {c.name}\n" for c in scalars)
    picked = ", ".join(f"_grads[{i}]" for i in captured.grad_indices)

    baked_note = ""
    if captured.baked_scalars:
        pairs = ", ".join(f"{k}={v!r}" for k, v in captured.baked_scalars.items())
        baked_note = (
            f"    # Baked into the kernels at trace time ({pairs}); the parameter is\n"
            f"    # accepted for API compatibility. Changing it requires re-capturing,\n"
            f"    # or rewriting the kernels to take it as a runtime argument.\n"
        )

    return f'''

_SEED_DTYPE = torch.{guard_dtype}

# How to build the backward's argument list: ("s", i) takes saved[i], ("t", i)
# takes tangent i. AOTAutograd orders the backward's placeholders with symbolic
# sizes first while the forward returns them in graph order, so the save-set is
# a permutation apart rather than a pass-through.
_BWD_ARG_SPEC = {captured.backward_arg_spec}


def _check_dtype(tensor):
    if tensor.dtype is not _SEED_DTYPE:
        raise NotImplementedError(
            f"{op.name}: this seed is a {{_SEED_DTYPE}} specialist, got {{tensor.dtype}}"
        )


def _conform_layout(tensor, size, stride):
    """``tensor`` as the generated code was compiled for it: itself when its
    strides match and its data is 16-byte aligned, else a copy laid out with
    exactly ``stride`` (gaps allowed). One case's calls may hold different
    layouts; the code asserts one. Inductor's kernels assume aligned inputs, and
    torch.compile copies a misaligned one (a label slice ``labels[..., 1:]``)."""
    if tuple(tensor.stride()) == tuple(stride) and tensor.data_ptr() % 16 == 0:
        return tensor
    out = torch.empty_strided(size, stride, dtype=tensor.dtype, device=tensor.device)
    out.copy_(tensor)
    return out


def _build_backward_args(spec, saved, tangents):
    """Assemble the backward's argument list.

    Saved values pass through untouched: they came from this file's forward, so
    they already carry the exact strides the generated code asserts. Tangents
    arrive in the caller's layout; _bwd_call brings them to the captured one.
    """
    return [saved[i] if kind == "s" else tangents[i] for kind, i in spec]


def {op.forward_fn_name}({forward_sig}):
{baked_note}{unused}    _check_dtype({guard_on})
    _out = _fwd_call({fwd_args})
    return {outputs}, tuple(_out[{n_out}:])


def {op.backward_fn_name}({backward_sig}):
{unused}    _grads = _bwd_call(
        *_build_backward_args(_BWD_ARG_SPEC, saved_tensors, {tangents})
    )
    return ({picked},)
'''


def _render_banner(
    op: OpDecl, dtype: str, captured: CapturedPair, autotune: bool = True
) -> str:
    entries = "\n".join(f"    {s.describe()}" for s in captured.saved)
    shapes = (
        "generic: captured with dynamic shapes, so sizes arrive as runtime arguments"
        if captured.dynamic
        else "static: captured at the case shape, which the generated code asserts"
    )
    return f'''"""Pipeline D seed for `{op.name}` ({dtype}) -- Inductor's kernels and launch code.

Produced by AOTAutograd + min_cut_rematerialization_partition + Inductor. The
save-set below is the partitioner's choice, not a policy of this pipeline;
Pipeline B's inputs-only contract is the same decision at memory budget 0.
Inductor's library calls (extern GEMM, fused attention) run through the granted
trusted primitives defined after the evolve block.

Partitioner save-set -- {len(captured.saved)} entries,
{captured.saved_bytes_at_capture:,} bytes at the capture shape:
{entries}
(as captured; where a library call runs through a granted primitive the seed
saves what that primitive returns, e.g. no rng state for vendor_sdpa)

This is a {dtype} specialist, because Inductor specializes on dtype. Shapes are
{shapes}.

Launch configs are {"autotuned at first call" if autotune else "pinned to the config autotuning chose at capture"}.

The saved-tensor contract is a private agreement between the two functions in
this file, so the search may change it -- the forward's returns and the
backward's unpacking need only stay consistent. Correctness is checked against
`torch.autograd.grad` on the declared forward reference.

Captured on {captured.device}.
"""
'''


def generate_inductor_seed(
    op: OpDecl,
    dtype: str,
    captured: CapturedPair,
    autotune: bool = True,
    allowed_primitives: tuple[str, ...] = (),
) -> str:
    """Merge one dtype's forward and backward captures into one evolvable seed.

    With ``autotune=False`` each kernel's config is pinned to the one the
    autotuner chose during capture, so the seed keeps that performance without
    sweeping at first call -- deterministic, and the block size becomes an
    explicit constant the search can read and change.

    ``allowed_primitives`` is the run's grant: Inductor's library calls are
    routed through it, and the deployment layer records it."""
    fwd = _split_module(captured.forward_source, "forward")
    bwd = _split_module(captured.backward_source, "backward")

    fwd_lines, fwd_imports, fwd_left = _inline_triton_kernels(fwd.kernels)
    bwd_lines, bwd_imports, bwd_left = _inline_triton_kernels(bwd.kernels)
    if not autotune:
        fwd_lines = _pin_kernel_configs(
            fwd_lines, captured.kernel_configs.get("forward", {}), "forward"
        )
        bwd_lines = _pin_kernel_configs(
            bwd_lines, captured.kernel_configs.get("backward", {}), "backward"
        )
    needs_async_compile = bool(fwd_left + bwd_left)
    kernel_imports = fwd_imports + [i for i in bwd_imports if i not in fwd_imports]

    fwd_kernels = _prefix_symbols("\n".join(fwd_lines), fwd.symbols, "fwd_")
    bwd_kernels = _prefix_symbols("\n".join(bwd_lines), bwd.symbols, "bwd_")
    fwd_params, fwd_rest = _named_parameters(fwd.call_body, "forward")
    bwd_params, bwd_rest = _named_parameters(bwd.call_body, "backward")
    fwd_rest = _legalize_launch_code(_conform_parameters(fwd_rest, fwd_params),
                                     allowed_primitives, "forward")
    bwd_rest = _legalize_launch_code(_conform_parameters(bwd_rest, bwd_params),
                                     allowed_primitives, "backward")
    fwd_body = _prefix_symbols("\n".join(_dedent(fwd_rest, 4)), fwd.symbols, "fwd_")
    bwd_body = _prefix_symbols("\n".join(_dedent(bwd_rest, 4)), bwd.symbols, "bwd_")

    header = _merge_headers(fwd.header, bwd.header)
    if not needs_async_compile:
        header = [ln for ln in header if "AsyncCompile" not in ln]
    header += kernel_imports

    parts = [
        _render_banner(op, dtype, captured, autotune),
        "\n".join(header),
        # Only needed when no kernel brought a real `import triton` along.
        "" if kernel_imports else _EXTRA_IMPORTS,
        "",
        "# EVOLVE-BLOCK-START",
        "",
        "# ==== forward kernels " + "=" * 52,
        fwd_kernels,
        "",
        "# ==== backward kernels " + "=" * 51,
        bwd_kernels,
        "",
    ]
    if needs_async_compile:
        parts += ["async_compile.wait(globals())", "del async_compile", ""]
    parts += [
        "",
        f"def _fwd_call({', '.join(fwd_params)}):",
        fwd_body,
        "",
        "",
        f"def _bwd_call({', '.join(bwd_params)}):",
        bwd_body,
        "",
        _render_wrapper(op, dtype, captured).rstrip(),
        "",
        "# EVOLVE-BLOCK-END",
        render_deployment_layer(op, allowed_primitives=allowed_primitives),
    ]
    return "\n".join(parts)
