# Task: qwen3_swiglu_mlp (qwen3_0_6b)

Write the forward and the backward of the operator below as one Python module.
The goal is a pair that is correct, runs faster than PyTorch eager autograd at
the given configuration, and uses little GPU memory. Correct candidates are
ranked by `speedup / (1 + 0.1 * peak_memory_ratio)`: `speedup` is the mean of
the backward and the forward+backward speedups, and `peak_memory_ratio` is the
peak GPU memory of one forward+backward step divided by eager autograd's.

## 1. Starting point

There is no starting program: you write the module from scratch.

## 2. Operator

The operator is defined by this PyTorch reference and nothing else. The
gradients are those `torch.autograd` gives for it.

```python
import torch
import torch.nn.functional as F


def gated_mlp_forward_model_dtype(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    """The spelling ``Qwen3MLP.forward`` actually executes: no float32 upcast.

    Not the declared reference -- kept so the verification can report what the
    upcast costs, rather than leaving the two contracts silently different.
    """
    gate = F.linear(x, gate_weight)
    up = F.linear(x, up_weight)
    return F.linear(F.silu(gate) * up, down_weight)

reference_forward = gated_mlp_forward_model_dtype
```

Configuration: B=2, T=2048, H=1024, I=3072, bfloat16, one CUDA device.

| name | shape | dtype | gradient |
|---|---|---|---|
| `x` | [B, T, H] = [2, 2048, 1024] | bfloat16 | `dx` |
| `gate_weight` | [I, H] = [3072, 1024] | bfloat16 | `dgate_weight` |
| `up_weight` | [I, H] = [3072, 1024] | bfloat16 | `dup_weight` |
| `down_weight` | [H, I] = [1024, 3072] | bfloat16 | `ddown_weight` |
| output `out` | [B, T, H] = [2, 2048, 1024] | bfloat16 | upstream `dout` |

## 3. Deliverable

One self-contained module that defines:

```python
def qwen3_swiglu_mlp_forward_with_saved(x, gate_weight, up_weight, down_weight):
    return out, saved_tensors

def qwen3_swiglu_mlp_backward_from_saved(dout, saved_tensors):
    return dx, dgate_weight, dup_weight, ddown_weight
```

- `saved_tensors` is a tuple of tensors and Python scalars. You choose what the
  forward saves; the backward receives exactly that.
- Each gradient has its input's shape and dtype.
- The harness wraps the pair in a `torch.autograd.Function`. Do not write one.

## 4. Rules

- Write the math as Triton kernels (`@triton.jit`) and/or PyTorch tensor
  operations not listed below. Allocation, shape inspection and views in plain
  PyTorch are fine.
- Do not define these names; the harness defines them: `ARTIFACT_CONTRACT`, `DEPLOYMENT_ENTRY`, `Qwen3SwigluMlpFunction`, `Qwen3SwigluMlpModule`, `_vendor_conv_args`, `_vendor_sdpa_backend`, `qwen3_swiglu_mlp_deployment`, `vendor_addmm`, `vendor_bmm`, `vendor_conv_backward`, `vendor_conv_forward`, `vendor_gemm`, `vendor_grouped_mm`, `vendor_sdpa_backward`, `vendor_sdpa_forward`.
- Your module is checked statically; a candidate that breaks a rule is rejected.
  A name counts however it is reached: called, read, imported, or through an alias
  (`from torch.X import Y`, `Y = torch.X`).
  - No library matrix product or contraction: the `@` and `@=` operators; `torch.<name>` and the method `.<name>()` on any object, for: __imatmul__, __matmul__, __rmatmul__, _grouped_mm, addbmm, addbmm_, addmm, addmm_, addmv, addmv_, addr, addr_, baddbmm, baddbmm_, bmm, einsum, ger, grouped_mm, imatmul, inner, kron, matmul, matrix_power, mm, mv, outer, rmatmul, smm, sspaddmm, vdot; `torch.<name>` for: cdist, chain_matmul, dot, dsmm, hsmm, hspmm, multi_dot, saddmm, sampled_addmm, spmm, tensordot, vecdot. Inside a Triton kernel, `tl.dot` is allowed.
  - No library implementation of an operator: any `torch.*` name containing, in any case, attention, batch_norm, cross_entropy, embedding, gemm, group_norm, instance_norm, layer_norm, linear, loss, rms_norm, softmax; `torch.kl_div`; the methods `.linear()`, `.log_softmax()`, `.softmax()`; the convolution and recurrent entry points (conv1d/2d/3d, conv_tbc, conv_transpose*, *convolution*; lstm, gru, rnn_tanh, rnn_relu (and their cells)).
  - Nothing that derives or generates the code for you: `.backward()`, `torch.compile`, `torch.vmap`, and anything under torch.autograd, torch.compiler, torch.export, torch.func, torch.fx, torch.jit, torch.utils.checkpoint.
  - No other route to a library: anything under torch.nn, torch.ops, torch.sparse, torch.utils.cpp_extension or a private torch name (`torch._*`, at any depth); imports of or calls into F, builtins, cffi, ctypes, evograd, functional, functorch, importlib, liger_kernel, sys, transformers; the builtins `__import__`, `eval`, `exec`, `getattr`, `globals`, `vars`; `from torch import *`; `torch` or a torch module used as a value (passed, returned or put in a container). Dtypes such as `torch.bfloat16` are fine.
- Library primitives granted to this task:
  - `vendor_gemm`: 2-D row-major GEMM through cuBLAS (torch.mm), no autograd. The harness defines it outside your module; call it by name, do not define or import it.
  - It is the only way to reach a vendor contraction, convolution or fused attention: every other contraction must be written in Triton (`tl.dot`).
  - To run your module on its own, add `from adbench_primitives import vendor_gemm` (the task pack ships that file); the harness removes that line and supplies its own definition.
