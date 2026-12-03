# Evaluation

## The benchmark protocol

Every submission is evaluated the same way, whoever generated it
(`protocol.py`, `evograd-evaluation-v5`). Evaluate each agent's submissions as
one run; its Level-3 combination is selected only from that agent's candidates:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 evograd evaluate qwen3_0_6b --corpus CORPUS/manifest.json \
  --out RUN --candidate qwen3_swiglu_mlp/swiglu_mlp=candidate.py [--candidate ...]
evograd summarize RUN_A/evaluation.json RUN_B/evaluation.json --out summary.json
```

0. **Static rules**: a submission is a packaged artifact whose `EVOLVE-BLOCK`
   passes `check_source` (no library contraction, normalization, attention or
   autograd call the run did not grant). A violation is recorded and the
   candidate is neither verified nor timed.
1. **Verify** each candidate on the model's real training payloads: Gate 1
   and operator Gate 2. A Level-2 candidate also gets model Gate 2 alone at its
   site and, after those three gates pass, single-site Gate 3 continuous
   training, where Gate 3 applies to the model (`Model.gate3_applies`; not
   MegaFold, which accepts on model Gate 2). Passing every applicable gate makes a candidate *accepted*;
   a skipped, failed or incomplete required gate cannot pass acceptance.
2. **Tier 2** times every *executable* Level-1/Level-2 candidate, accepted or
   not, on the recorded calls of its case: every call the verification corpus
   records in the training step of acceptance order 303, in call order (all of
   the case's calls, or the declared subset a model records: MegaFold keeps
   three per case). Candidate, eager, `torch.compile` and
   declared library baselines all run forward through their deployment path
   and backward through `torch.autograd.grad`, without an optimizer or `.grad`
   accumulation. The candidate uses its artifact's deployment entry, or
   `bind` for a legacy pair. Executable means this route, on the first of those
   calls, raises nothing, returns the declared outputs and gradients with the
   eager shapes and dtypes, and leaves the inputs unchanged. The fair timer
   uses `warmup=10`, `reps=50`, `blocks=3` and `seed=0` (call k of the step
   orders its blocks with seed k); it may reduce repetitions for expensive
   calls. Every provider gets its own copy of
   the call's recorded arguments, weights and output gradients, with the
   recorded strides, storage offsets and aliasing, made before timing; the
   backward differentiates the provider's own forward. The speedup is the
   ratio of per-call medians summed over the step; `candidate_ms` and
   `baseline_ms` are those sums, not single-call latencies. A missing or incomplete
   step stops the evaluation before verification: nothing is generated in its
   place. Results bind the corpus, the rule and the payload ids
   (`tier2_inputs`). Correctness is judged separately by the gates.
3. **Tier 3** times the training step with each executable Level-2 candidate
   alone at its site, against eager. Every provider is timed in two
   executions on the same model, batch and AdamW: **T3-G**, the primary
   result, replays forward, loss and backward from one CUDA graph and steps
   the optimizer eagerly; **T3** launches the same step eagerly. T3-G is timed
   only when the replayed loss reproduces the eager loss; a step that cannot
   be captured has a T3 row and a recorded capture failure.
4. The **combination** contains that agent's positive Level-2 candidates:
   *accepted* and single-site T3-G speedup over eager with a 95% bootstrap
   interval whose lower bound is strictly above one. A candidate without a
   T3-G result is not positive. A model whose eager step cannot be captured
   (MegaFold reads tensor data back to the host inside the step; OLMoE copies
   a pageable host tensor to the device) is
   judged by its T3 interval instead, and the summary lists it under
   `primary_speedup.eager_only`. These candidates are
   deployed together at their distinct model sites; Level-1 artifacts are not
   independently installed by this path. The combination gets model Gate 2
   and Gate 3 (where it applies) again, then Tier 3 timing against eager and whole-model
   `torch.compile`.
5. The **summary** reports, for Level 1 and Level 2, the Tier 2 geometric-mean
   speedup over accepted configurations (configuration, then task, then family), coverage
   (accepted configurations over the benchmark rows) and the funnel
   (submitted, violation, executable, Gate 1, accepted). Benchmark rows are the
   observed cases `src/evograd/benchmark/search_set.json` searches plus its
   `identical_config_of` cases; every observed case stays a row of
   `evaluation.json`, tagged `searched`/`reason`/`of`, and the rest count
   nowhere (v5; a model the search set does not list counts every row). Level 2's
   single-site list shows the benchmark rows, and any other submitted row marked
   `benchmark_row: false`. Level 3 reports each model's
   combination with its T3-G speedup, its T3 speedup and peak-memory ratio. There is no single
   overall score. Gate verdicts sit beside every runtime, so a rejected
   candidate's numbers are visible but counted nowhere.
6. The **deployment manifest**, `deployment.json` beside `evaluation.json`
   (`evograd-deployment/1`, `protocol.deployment`): what the evaluator returns for
   the model. `kernels` are the combination's members, each with its program and
   hash, the model site it is bound to, its gate verdicts, its Tier 2 speedup and
   its single-site training measurement in the model's primary execution;
   `combination` holds their joint verdicts, patch set, training-step speedup,
   interval, peak-memory ratio and speedup over whole-model `torch.compile`;
   `native` gives, for every other Level-2 benchmark case, the reason its site
   keeps the model's own computation. `status` is `deployable` (the combination
   passed its gates), `rejected`, `empty` (nothing selected), `not_applicable`
   (no model-scope gates) or `not_evaluated` (an operator-level or suspended run).
   It is a pure reading of `evaluation.json`.

Verification runs deterministic; timing runs with deterministic algorithms
off. Results are saved under `RUN` and reused on rerun when their bindings
match. `--deadline-min` suspends at a stage boundary or a Gate 3 checkpoint
(exit 3). Single-site Gate 3 records live in `gate3_single_site/<case>/`,
separate from `combination/`; both reuse compatible controls under `--state`.

Operator Gate 2 is not calibrated: on every payload of the case it measures
native and the compiled control against the float32 truth in the same run, and
holds the candidate to twice their largest error or a floor of one rounding
(`verification/gate2/operator.py`).

Model Gate 2's calibration caches bind compiler settings, floors, gamma, repeats, calibration
and validation samples, and calibration implementation. Stage verdicts also
bind verification implementation and environment. Older caches lacking these
bindings are recomputed automatically. These rules are shared by Qwen3-0.6B,
Llama, Qwen2-VL, ConvNeXt V2, DiT and DLRM; model-specific objectives and Gate 3
training settings still apply. A new output root keeps pre-change results
available for comparison when rerunning an experiment.

To add only formal eager and whole-model compile baselines to a previously
evaluated model, run inside a GPU allocation:

```bash
python candidates/evaluate_baselines.py qwen2_vl_2b --out-root "$HOME/adbench-evaluation-native-reuse-v1"
```

This reads `MODEL/all_agents.json` and the saved evaluation's workload and
Tier 3 timing settings. It runs no candidate verification, Gate 2 calibration,
Gate 3 trajectories or candidate timings. The compile provider still gets its
independent full-model correctness check. Results go to
`MODEL/shared/tier3/baselines_only.json`; existing candidate reports and the
group plan are not changed. A compatible successful baseline-only report is
reused; `--force` remeasures it. The report is separate evidence and does not
retroactively create paired confidence intervals against old candidate runs.

Tier 1 is used during search; it is not a
final benchmark metric. Formal Tier 2 results use the `tier2` settings, cache
and JSON fields. `summarize` requires v5 results: v4 and earlier counted every
observed case in the level summaries, v1 timed Tier 1 and v2 timed generated
inputs; older results must be reevaluated, not relabeled.

## What each tier measures

| Tier | Measured work |
| --- | --- |
| T1 | Call the forward/backward pair directly; search feedback |
| T2 | Run one operator's deployed forward and autograd backward, without an optimizer; the formal L1/L2 metric |
| T3 | Run the full model: forward/loss, backward, AdamW update and gradient reset |

Levels describe tasks: L1 primitive, L2 composite operator, L3 whole model.
An L2 candidate can be evaluated at T2 and installed in the T3 model.

## Seed admission and evolution

Every seed pipeline (`evograd seed {unified,a,b,c,d} --pack PACK`) publishes
only a seed that passes the task pack's search rule -- Gate 1 on the case's
calibration payloads (recorded training calls, against the model reference,
under Gate 1's fixed dtype rule) -- and then one forward and backward through
its deployment entry under native autograd on one of those payloads. The
isolated admission entry point is `evograd.evaluation.common.seed --pack`; it
runs without timing. No check judges a seed on generated inputs or by the
declaration's tolerances.

Evolution (`evograd evolve --pack PACK`) loads the pack's scoped declaration and
judges every candidate by the same search rule before it is timed: the
evaluator reads the pack's `task.json` from `EVOGRAD_SEARCH_CORRECTNESS` and
refuses to run without it. A declared library baseline is checked against
eager on the pack's first search payload before its timings score a candidate.
For a unified-lineage seed, evolution also pins `unified_contract.json` outside
generated candidates through `EVOGRAD_UNIFIED_CONTRACT_PATH`; it checks fixed
provider/deployment code and preserved call sites, then counts actual
external-library calls in forward and backward. NCU refinement inherits the
same pack and gates.

## Where shapes, inputs and gradients come from

Shapes follow the selected task's model configuration and harvest metadata.
**Model-derived dimensions do not mean the tensor values were captured.**
Read the case's provenance, not just its suite name.

| Scope | Inputs | Outputs and reference gradients |
| --- | --- | --- |
| T1 | Seeded task recipe: activations, weights, layouts and an external gradient for each output | Oracle and candidate on identical values |
| Formal T2 (`evograd evaluate`) | The verification corpus's recorded calls of the case in one training step: arguments, weights and output gradients | Candidate and every baseline on copies of the same calls; correctness is the gates' |
| Whole model | Checkpoint or seeded weights; real-text or synthetic token IDs and labels | The LM loss as `workload.loss` returns it (with any auxiliary term); backward supplies the intermediate and parameter gradients |

Capture hooks save detached CPU copies from a full-model forward/backward. A
historical capture need not use the same weights or data as a later
whole-model training experiment.

### Qwen/Llama L2 boundaries and canonical shapes

The current matrix uses BF16, `B=2`, `T=2048` and `rows=B*T=4096`.

| Dimension | Qwen3-0.6B | Llama-3.2-1B |
| --- | ---: | ---: |
| Layers | 28 | 16 |
| Hidden width `H` | 1024 | 2048 |
| MLP width `I` | 3072 | 8192 |
| Query / KV heads `HQ / HK` | 16 / 8 | 32 / 8 |
| Head dimension `D` | 128 | 64 |
| `QO=HQ*D` / `KVO=HK*D` | 2048 / 1024 | 2048 / 512 |

| L2 site | Inputs and weights | Outputs |
| --- | --- | --- |
| Attention block | `x[B,T,H]`, `Wq[QO,H]`, `Wk,Wv[KVO,H]`, `Wo[H,QO]`, rotary tables `[1,T,D]`; Qwen adds Q/K norm weights `[D]` | `[B,T,H]` |
| SwiGLU MLP | `x[B,T,H]`, gate/up weights `[I,H]`, down weight `[H,I]` | `[B,T,H]` |
| Residual + RMSNorm | `x,r[rows,H]`, weight `[H]`, epsilon | Normalized output and residual sum, both `[rows,H]` |
| LM head + cross entropy (Qwen) | `x[rows,H]`, tied head `[V,H]`, shifted labels `[rows]` | Mean loss |

The attention block is the whole attention module: projections, any Q/K
norms, RoPE, causal grouped-query SDPA and the output projection. It and the
MLP run once per decoder layer, the LM head with the loss once per step, and
full-model residual fusion also covers cross-layer/final norm boundaries: 56
calls for Qwen and 32 for Llama.

Sources: [model dimensions](../opdecl/models.py),
[Qwen sites](../benchmark/topdown/qwen3_0_6b/levels/level2/manifest.py),
[Llama sites](../benchmark/topdown/llama3_2_1b/levels/level2/manifest.py).
The generic Llama-3-8B operator grids are a different workload.

### Qwen3.5-4B L2 boundaries and canonical shapes

The hybrid linear-attention model: 32 layers (24 Gated DeltaNet, 8 gated full
attention), BF16, `B=1`, `T=2048`. Its six L2 sites, their contracts and
calibrated tolerances are described in [docs/QWEN3_5_4B.md](../../../docs/QWEN3_5_4B.md)
and [the package README](../benchmark/topdown/qwen3_5_4b/README.md).

## Reading Tier 3 timings

Whole-model timing includes forward/loss, backward, AdamW and gradient reset.
It reports the median per-step wall time across synchronized timing blocks.
Loading, compilation and checks are excluded; L2 is not flushed within a
training step. Short loss agreement does not establish long-term equivalence.

Report speedup as baseline time / candidate time. Separate execution memory
from allocations retained by numerical checking.

Further details: [Qwen usage](../../../docs/QWEN3_LEVEL3.md),
[result storage](../../../docs/RESULTS_LAYOUT.md).
