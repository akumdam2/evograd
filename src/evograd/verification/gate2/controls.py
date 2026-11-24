"""Gate 2's trusted controls: correct implementations of the replaced sites that round
differently from native.

* :func:`compile_control`: the native implementation under ``torch.compile``.
* :func:`float32_control` (model scope): the native implementation computed in float32.
"""

from __future__ import annotations

import itertools
import types
from typing import Any, Mapping, Sequence

import torch

from evograd.verification.common.execution import CONTROL, Deployment
from evograd.verification.gate1.runner import full_float32


def compile_control(adapter, patch_set: Sequence[str], *, backend: str = "inductor",
                    fullgraph: bool = True, options: Mapping[str, Any] | None = None
                    ) -> tuple[Deployment, dict[str, int]]:
    """The native implementation of every replaced site under ``torch.compile``.

    Installed at exactly the candidate's replacement sites and run through the
    same autograd path; where the adapter's deployment takes only some of a
    site's configurations (``control_site``), at exactly those calls. The
    returned counter records how many graphs the backend compiled per site.
    """
    from torch._dynamo import lookup_backend

    real = lookup_backend(backend)
    graphs: dict[str, int] = {site: 0 for site in patch_set}
    sites = {}
    for site in patch_set:
        def counting(gm, example_inputs, _site=site):
            graphs[_site] += 1
            return real(gm, example_inputs)

        compiled = torch.compile(_private_entry(adapter.native_site(site)), backend=counting,
                                 fullgraph=fullgraph, **dict(options or {}))
        install = getattr(adapter, "control_site", None)
        sites[site] = install(site, compiled) if install is not None else compiled
    identity = {"kind": "torch_compile", "backend": backend, "fullgraph": fullgraph,
                "options": dict(options or {}), "torch": torch.__version__,
                "compiles": "the native implementation of each replaced site"}
    return Deployment(f"torch_compile[{backend}]", CONTROL, sites, identity), graphs


def _private_entry(fn):
    """``fn`` behind a function with its own code object.

    Dynamo keeps compiled entries on the code object it traces. Compiling the
    same native function again (another case in the same process, a new
    counting backend) would pile entries onto one code object until the
    recompile limit turns the next control into a hard failure. A private
    code object gives each control its own cache, freed with the control.
    It also gets its own name: dynamo keeps automatic-dynamic shape state per
    (file, line, name), so entries sharing a name would let one site's shapes
    turn the next site's dynamic (a SymBool then reaches SDPA's bool arguments).
    """
    def site_entry(*args, **kwargs):
        return fn(*args, **kwargs)

    name = f"site_entry_{next(_ENTRY_IDS)}"
    return types.FunctionType(site_entry.__code__.replace(co_name=name, co_qualname=name),
                              site_entry.__globals__, name, None, site_entry.__closure__)


_ENTRY_IDS = itertools.count()


def float32_control(adapter, patch_set: Sequence[str]) -> tuple[Deployment, dict[str, int]]:
    """The native implementation of every replaced site computed in float32.

    Each call widens its floating arguments below float32 (inputs and parameters) to
    float32, runs the native implementation with TF32 and autocast off, and returns
    every output in the dtype native returns it in; the rest of the model is native.
    Autograd differentiates through the casts, so the site's backward is float32 too.
    This is the site at the accuracy of Gate 1's and operator Gate 2's truth: what it
    moves in the model is what native's own rounding at the site is worth there.

    The returned counter records, per site, the calls that widened something; a
    site with none (a float32 model) ran native as it is.
    """
    widened: dict[str, int] = {site: 0 for site in patch_set}
    sites = {}
    for site in patch_set:
        call = _in_float32(adapter.native_site(site), site, widened)
        install = getattr(adapter, "control_site", None)
        sites[site] = install(site, call) if install is not None else call
    identity = {"kind": "float32_site", "torch": torch.__version__,
                "computes": "the native implementation of each replaced site in float32 "
                            "(TF32 off), outputs returned in native's dtypes"}
    return Deployment("float32_site", CONTROL, sites, identity), widened


def _in_float32(native, site: str, widened: dict[str, int]):
    dtypes: dict[tuple, Any] = {}       # argument dtypes -> native's output dtypes

    def call(*args, **kwargs):
        wide_args, wide_kwargs = _map((args, kwargs), _widen)
        key = tuple(_dtypes((args, kwargs)))
        if key == tuple(_dtypes((wide_args, wide_kwargs))):
            return native(*args, **kwargs)
        widened[site] += 1
        if key not in dtypes:
            with torch.no_grad():
                dtypes[key] = _map(native(*args, **kwargs), lambda t: t.dtype)
        device = next(t.device.type for t in _tensors((args, kwargs)))
        with full_float32(), torch.autocast(device_type=device, enabled=False):
            out = native(*wide_args, **wide_kwargs)
        return _map2(out, dtypes[key], lambda t, dtype: t.to(dtype))

    return call


def _widen(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_floating_point() and torch.finfo(tensor.dtype).eps > torch.finfo(torch.float32).eps:
        return tensor.to(torch.float32)
    return tensor


def _map(tree, fn):
    if torch.is_tensor(tree):
        return fn(tree)
    if isinstance(tree, (tuple, list)):
        return type(tree)(_map(v, fn) for v in tree)
    if isinstance(tree, dict):
        return {k: _map(v, fn) for k, v in tree.items()}
    return tree


def _map2(tree, other, fn):
    if torch.is_tensor(tree):
        return fn(tree, other)
    if isinstance(tree, (tuple, list)):
        return type(tree)(_map2(v, o, fn) for v, o in zip(tree, other, strict=True))
    if isinstance(tree, dict):
        return {k: _map2(v, other[k], fn) for k, v in tree.items()}
    return tree


def _tensors(tree):
    if torch.is_tensor(tree):
        yield tree
    elif isinstance(tree, (tuple, list)):
        for v in tree:
            yield from _tensors(v)
    elif isinstance(tree, dict):
        for v in tree.values():
            yield from _tensors(v)


def _dtypes(tree):
    return [t.dtype for t in _tensors(tree)]
