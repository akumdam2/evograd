# DeltaAI GH200 evaluation: ADopt-OpenEvolve (evograd), OpenEvolve and GEPA on nine models

**The three search methods end close to each other, and the compiler seed gives ADopt-OpenEvolve
(`evograd`) no measurable advantage over OpenEvolve started from an empty skeleton (`openevolve`) or
over GEPA (`gepa`).** Nearly every submitted Level 1 program is accepted and about four in five
Level 2 programs are, for all three methods. In the training step (Level 3) the methods tie on
dit_s_2 and llama_3_2_1b, GEPA is ahead on qwen3_0_6b and qwen2_vl_2b, and OpenEvolve is ahead on
olmoe_1b_7b and qwen3_5_4b. One case decides the largest gap: on qwen3_5_4b OpenEvolve's hand-written
chunked `gated_delta_rule` makes the step 9.6× faster than eager, where evograd's program, expanded
from the compiler seed, reaches 1.83× (the speed of whole-model `torch.compile`) and GEPA's does
not compile. Against whole-model `torch.compile` most combinations are slower; they come within 1%
of it or beat it only on dit_s_2, GEPA's torchrec_dlrm, OpenEvolve's olmoe_1b_7b, evograd's and
OpenEvolve's qwen3_5_4b, and MegaFold (where `torch.compile` itself is slower than eager).

This directory holds the summary tables below, every case's raw Tier 2 and Tier 3 measurements
(`summary/cases.csv`, and the "Per case" section), the combinations (`summary/combinations.csv`)
and the protocol's own record for each method and model
(`<model>/evaluation/<method>/evaluation.json`). Read "Limits of these numbers" before comparing
methods within a few percent.

Tables generated 2026-12-06 13:20 (US Central) from the `evaluation.json` files copied into this directory.

## What was evaluated

| model | L1 configurations | L2 configurations | searched cases | evograd programs | openevolve programs | gepa programs | T3 blocks × steps | corpus |
|---|---|---|---|---|---|---|---|---|
| convnextv2_tiny | 3 | 2 | 5 | 5 | 5 | 5 | 10 × 10 | `d37b5d92f78d5dab` |
| dit_s_2 | 0 | 3 | 3 | 3 | 3 | 3 | 10 × 10 | `c419dbd3ad643901` |
| torchrec_dlrm | 1 | 1 | 2 | 1 | 2 | 2 | 10 × 10 | `209f439bcaeb6c76` |
| qwen3_0_6b | 4 | 4 | 8 | 8 | 8 | 8 | 10 × 10 | `97ecb5d09245717b` |
| llama_3_2_1b | 4 | 3 | 7 | 7 | 7 | 7 | 10 × 10 | `69a6b4291a0c24e7` |
| qwen2_vl_2b | 4 | 6 | 10 | 9 | 10 | 10 | 10 × 10 | `a164d24766cc5f53` |
| olmoe_1b_7b | 4 | 3 | 7 | 7 | 7 | 7 | 10 × 10 | `3b70d1027ccde41d` |
| qwen3_5_4b | 8 | 6 | 14 | 14 | 14 | 14 | 10 × 10 | `4f30edde55f86b9a` |
| megafold | 8 | 7 | 15 | 14 | 15 | 15 | 2 × 10 | `02756ec482916d94` |
| **total** | **36** | **35** | **71** | **68** | **71** | **71** | | |

A configuration is one benchmark case of the model: a Level 1 case is a basic operator, a Level 2
case a composite site. All of them were searched; "programs" counts the cases for which the search
left a submission.

- **Search.** hding4's runs under `/work/hdd/bcjw/hding4/adbench-sol-azure`: LLM `gpt-6.2-sol`, 10
  requests per case. `evograd` is ADopt-OpenEvolve (`frontend: d`: the compiler-generated seed, then
  OpenEvolve); `openevolve` is OpenEvolve alone (`frontend: null, seed: skeleton, prompt: statement`);
  `gepa` is GEPA.

## How it was measured

Protocol `evograd-evaluation-v6` at commit `8166185`, settings as in
`candidates/EVALUATION_SETTINGS.md`, one NVIDIA GH200 120GB per evaluation (NCSA DeltaAI), 8 CPU
threads, PyTorch 2.11.0+cu128, 2026-12-04 to 2026-12-06.

- **Acceptance.** Static rules, then Gate 1 (every recorded payload within tolerance of the
  reference) and operator-scope Gate 2 (errors within the threshold calibrated from `torch.compile`
  on the same payloads). Level 2 adds model-scope Gate 2 (the whole model with the site replaced,
  seeds 101/202/303/404, against native eager) and Gate 3 (training trajectory against native runs
  and a compiled-site run). MegaFold has no Gate 3 (`not_applicable`).
- **Tier 2 (operator speed).** Forward + autograd backward over every recorded call of the case in
  the acceptance step (data order 303), against eager autograd and `torch.compile`; 10 warmups,
  3 blocks × 50 repetitions; speedup = sum of the baseline's per-call medians / the candidate's;
  95% block-bootstrap interval (2000 iterations).
- **Tier 3 (training-step speed).** One whole training step (forward, loss, backward, optimizer),
  launched eagerly, with the site(s) replaced, against the eager model; 3 warmups, 10 blocks × 10
  steps (MegaFold: 2 blocks × 10 steps), each provider in its own process; 95% bootstrap interval
  over the block means; peak-memory ratio against eager. The eager baseline is measured once per
  method and model and reused by the single-site and combination measurements.
- **Every executable program is timed**, accepted or not; only accepted programs enter the
  geomeans and the combination.
- **Combination (L3).** Every accepted Level 2 program whose single-site Tier 3 interval has its
  lower bound above 1; the combination is verified again (model Gate 2 and Gate 3) and timed
  against eager and against whole-model `torch.compile` (measured for all nine models).
- **CUDA-graph replay (T3-G)** of the same step is recorded, not judged; it is in the CSV files and
  in `evaluation.json` only.
- **Pooling.** Geometric mean over accepted configurations, then tasks, then families
  (`protocol.summarize`). Coverage = accepted / configurations.

## Results across the models

L1/L2 speedups are Tier 2 geomeans over accepted configurations; L3 is the training-step geomean of the accepted combinations (`protocol.summarize` over the models each method finished). A model without an accepted combination is not in the L3 geomean; it lowers the coverage.

| agent | level | configurations | submitted | violation | executable | Gate 1 | accepted | coverage | × eager | × torch.compile |
|---|---|---|---|---|---|---|---|---|---|---|
| evograd | L1 | 36 | 34 | 0 | 34 | 34 | **34** | 0.944 | 1.944 | 1.508 |
| evograd | L2 | 35 | 34 | 0 | 34 | 34 | **28** | 0.800 | 1.638 | 1.252 |
| evograd | L3 | 9 models | 7 with a combination | | | | **7** | 0.778 | 1.250 (training step) | 0.908 (training step, the same 7 models) |
| openevolve | L1 | 36 | 36 | 0 | 35 | 35 | **35** | 0.972 | 1.632 | 1.466 |
| openevolve | L2 | 35 | 35 | 0 | 35 | 35 | **29** | 0.829 | 2.139 | 1.645 |
| openevolve | L3 | 9 models | 8 with a combination | | | | **8** | 0.889 | 1.548 (training step) | 1.118 (training step, the same 8 models) |
| gepa | L1 | 36 | 36 | 0 | 36 | 35 | **35** | 0.972 | 1.745 | 1.544 |
| gepa | L2 | 35 | 35 | 0 | 34 | 34 | **27** | 0.771 | 1.852 | 1.475 |
| gepa | L3 | 9 models | 8 with a combination | | | | **7** | 0.778 | 1.190 (training step) | 0.874 (training step, the same 7 models) |

Peak-memory ratio of the accepted combinations against eager (geomean): evograd 0.986, openevolve 0.892, gepa 0.948.

## Per model and agent

| model | agent | L1 submitted | L1 accepted | L1 × eager / × compile | L2 submitted | L2 Gate 1 | L2 accepted | L2 × eager / × compile |
|---|---|---|---|---|---|---|---|---|
| convnextv2_tiny | evograd | 3 | **3** | 0.995 / 1.541 | 2 | 2 | **2** | 0.843 / 1.142 |
| convnextv2_tiny | openevolve | 3 | **3** | 0.882 / 1.315 | 2 | 2 | **2** | 0.804 / 1.066 |
| convnextv2_tiny | gepa | 3 | **3** | 0.833 / 1.340 | 2 | 2 | **2** | 0.897 / 1.203 |
| dit_s_2 | evograd | 0 | **0** | — / — | 3 | 3 | **3** | 1.694 / 1.107 |
| dit_s_2 | openevolve | 0 | **0** | — / — | 3 | 3 | **3** | 1.740 / 1.166 |
| dit_s_2 | gepa | 0 | **0** | — / — | 3 | 3 | **2** | 2.154 / 1.145 |
| torchrec_dlrm | evograd | 0 | **0** | — / — | 1 | 1 | **1** | 1.125 / 1.227 |
| torchrec_dlrm | openevolve | 1 | **1** | 0.832 / 2.247 | 1 | 1 | **1** | 3.526 / 3.764 |
| torchrec_dlrm | gepa | 1 | **1** | 0.923 / 2.408 | 1 | 1 | **1** | 3.189 / 3.665 |
| qwen3_0_6b | evograd | 4 | **4** | 1.923 / 1.409 | 4 | 4 | **3** | 1.788 / 1.413 |
| qwen3_0_6b | openevolve | 4 | **4** | 1.895 / 1.351 | 4 | 4 | **3** | 1.349 / 1.102 |
| qwen3_0_6b | gepa | 4 | **4** | 1.843 / 1.371 | 4 | 4 | **3** | 1.654 / 1.331 |
| llama_3_2_1b | evograd | 4 | **4** | 2.381 / 1.387 | 3 | 3 | **3** | 1.484 / 1.230 |
| llama_3_2_1b | openevolve | 4 | **4** | 2.361 / 1.366 | 3 | 3 | **3** | 1.458 / 1.204 |
| llama_3_2_1b | gepa | 4 | **4** | 2.568 / 1.394 | 3 | 3 | **3** | 1.351 / 1.111 |
| qwen2_vl_2b | evograd | 4 | **4** | 0.901 / 1.666 | 5 | 5 | **5** | 1.293 / 1.297 |
| qwen2_vl_2b | openevolve | 4 | **4** | 0.763 / 1.606 | 6 | 6 | **6** | 1.163 / 1.266 |
| qwen2_vl_2b | gepa | 4 | **4** | 0.704 / 1.562 | 6 | 6 | **6** | 1.264 / 1.364 |
| olmoe_1b_7b | evograd | 4 | **4** | 2.228 / 1.277 | 3 | 3 | **2** | 1.603 / 1.121 |
| olmoe_1b_7b | openevolve | 4 | **4** | 2.082 / 1.189 | 3 | 3 | **3** | 1.565 / 1.100 |
| olmoe_1b_7b | gepa | 4 | **4** | 2.436 / 1.405 | 3 | 3 | **2** | 1.687 / 1.110 |
| qwen3_5_4b | evograd | 8 | **8** | 2.497 / 1.770 | 6 | 6 | **5** | 1.684 / 1.121 |
| qwen3_5_4b | openevolve | 8 | **8** | 2.143 / 1.560 | 6 | 6 | **5** | 2.162 / 1.474 |
| qwen3_5_4b | gepa | 8 | **8** | 2.222 / 1.537 | 6 | 5 | **4** | 1.551 / 1.083 |
| megafold | evograd | 7 | **7** | 0.904 / 1.312 | 7 | 7 | **4** | 2.565 / 1.369 |
| megafold | openevolve | 8 | **7** | 0.828 / 1.216 | 7 | 7 | **3** | 2.662 / 1.298 |
| megafold | gepa | 8 | **7** | 0.839 / 1.227 | 7 | 7 | **4** | 2.801 / 1.630 |

## Level 3: combinations

| model | agent | node | cases | Gate 2 model / Gate 3 | T3 × eager [95% CI] | peak memory ratio | eager step ms | combination step ms | whole-model compile × eager [95% CI] | combination × whole-model compile |
|---|---|---|---|---|---|---|---|---|---|---|
| convnextv2_tiny | evograd | gh066 | — (none qualified) | — / — | — | — | 28.1 | — | 1.261 [1.249, 1.273] | — |
| convnextv2_tiny | openevolve | gh113 | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | passed / passed | 1.011 [1.005, 1.015] | 0.89 | 30.6 | 30.3 | 1.306 [1.298, 1.310] | 0.774 |
| convnextv2_tiny | gepa | gh152 | — (none qualified) | — / — | — | — | 29.3 | — | 1.219 [1.213, 1.235] | — |
| dit_s_2 | evograd | gh066 | `dit_s_2_dit_adaln_residual/blocks.residual`, `dit_s_2_dit_attention/blocks.attention`, `dit_s_2_dit_mlp/blocks.mlp` | passed / passed | 1.144 [1.142, 1.146] | 0.91 | 287.6 | 251.3 | 1.140 [1.138, 1.142] | 1.003 |
| dit_s_2 | openevolve | gh113 | `dit_s_2_dit_adaln_residual/blocks.residual`, `dit_s_2_dit_attention/blocks.attention`, `dit_s_2_dit_mlp/blocks.mlp` | passed / passed | 1.149 [1.147, 1.152] | 0.81 | 288.8 | 251.5 | 1.139 [1.137, 1.140] | 1.009 |
| dit_s_2 | gepa | gh027 | `dit_s_2_dit_adaln_residual/blocks.residual`, `dit_s_2_dit_attention/blocks.attention` | passed / passed | 1.136 [1.135, 1.137] | 0.91 | 289.3 | 254.6 | 1.137 [1.136, 1.137] | 0.999 |
| torchrec_dlrm | evograd | gh113 | — (none qualified) | — / — | — | — | 7.5 | — | 1.022 [1.011, 1.045] | — |
| torchrec_dlrm | openevolve | gh113 | — (none qualified) | — / — | — | — | 7.6 | — | 1.046 [1.035, 1.086] | — |
| torchrec_dlrm | gepa | gh027 | `torchrec_dlrm_dlrm_interaction/interaction` | passed / passed | 1.071 [1.052, 1.088] | 1.00 | 7.9 | 7.3 | 1.079 [1.061, 1.097] | 0.993 |
| qwen3_0_6b | evograd | gh109 | `qwen3_attention_block/attention_block`, `qwen3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.494 [1.491, 1.499] | 0.85 | 132.0 | 88.3 | 2.097 [2.090, 2.104] | 0.712 |
| qwen3_0_6b | openevolve | gh113 | `fused_add_rms_norm/residual_rmsnorm`, `qwen3_attention_block/attention_block`, `qwen3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.430 [1.419, 1.440] | 0.84 | 138.7 | 97.0 | 2.255 [2.229, 2.266] | 0.634 |
| qwen3_0_6b | gepa | gh027 | `fused_add_rms_norm/residual_rmsnorm`, `qwen3_attention_block/attention_block`, `qwen3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.776 [1.773, 1.781] | 0.85 | 130.5 | 73.5 | 2.159 [2.153, 2.167] | 0.823 |
| llama_3_2_1b | evograd | gh109 | `llama3_attention_block/attention_block`, `llama3_residual_rmsnorm/residual_rmsnorm`, `llama3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.212 [1.209, 1.215] | 0.91 | 111.8 | 92.3 | 1.281 [1.278, 1.285] | 0.946 |
| llama_3_2_1b | openevolve | gh113 | `llama3_attention_block/attention_block`, `llama3_residual_rmsnorm/residual_rmsnorm`, `llama3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.228 [1.224, 1.230] | 0.91 | 112.9 | 92.0 | 1.289 [1.286, 1.292] | 0.952 |
| llama_3_2_1b | gepa | gh027 | `llama3_attention_block/attention_block`, `llama3_residual_rmsnorm/residual_rmsnorm`, `llama3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.204 [1.199, 1.208] | 0.90 | 113.2 | 94.0 | 1.272 [1.268, 1.276] | 0.946 |
| qwen2_vl_2b | evograd | gh109 | `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | passed / passed | 1.086 [1.075, 1.093] | 1.00 | 225.0 | 207.2 | 1.294 [1.288, 1.300] | 0.839 |
| qwen2_vl_2b | openevolve | gh152 | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn`, `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | passed / passed | 1.161 [1.151, 1.170] | 1.00 | 212.7 | 183.2 | 1.209 [1.198, 1.224] | 0.961 |
| qwen2_vl_2b | gepa | gh009 | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn`, `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | passed / passed | 1.245 [1.240, 1.250] | 1.00 | 215.2 | 172.9 | 1.300 [1.296, 1.303] | 0.958 |
| olmoe_1b_7b | evograd | gh083 | `olmoe_attention_block/attention_block`, `olmoe_residual_rmsnorm/residual_rmsnorm` | passed / passed | 1.137 [1.135, 1.138] | 1.00 | 258.0 | 226.9 | 1.334 [1.332, 1.336] | 0.852 |
| olmoe_1b_7b | openevolve | gh152 | `olmoe_attention_block/attention_block`, `olmoe_moe_experts/moe_experts`, `olmoe_residual_rmsnorm/residual_rmsnorm` | passed / passed | 1.364 [1.362, 1.400] | 1.00 | 260.2 | 190.8 | 1.330 [1.329, 1.366] | 1.025 |
| olmoe_1b_7b | gepa | gh079 | `olmoe_attention_block/attention_block`, `olmoe_moe_experts/moe_experts` | passed / failed | 1.298 [1.256, 1.334] | 1.00 | 262.8 | 202.5 | 1.351 [1.335, 1.389] | 0.961 |
| qwen3_5_4b | evograd | gh011 | `qwen3_5_gated_delta_rule/gated_delta_rule` | passed / passed | 1.834 [1.820, 1.848] | 1.30 | 2522.5 | 1375.2 | 1.806 [1.799, 1.810] | 1.016 |
| qwen3_5_4b | openevolve | gh011 | `qwen3_5_attention_block/attention_block`, `qwen3_5_gated_delta_rule/gated_delta_rule`, `qwen3_5_residual_rmsnorm/residual_rmsnorm` | passed / passed | 9.616 [9.371, 9.859] | 0.73 | 2894.6 | 301.0 | 2.013 [1.962, 2.062] | 4.777 |
| qwen3_5_4b | gepa | gh011 | `qwen3_5_attention_block/attention_block` | passed / passed | 1.029 [1.024, 1.032] | 0.99 | 2672.7 | 2597.7 | 2.071 [1.929, 2.085] | 0.497 |
| megafold | evograd | gh118 | `megafold_msa_pair_weighted_averaging/msa_module.layers.0`, `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending`, `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | passed / not_applicable | 1.018 [1.012, 1.024] | 1.00 | 13065.6 | 12836.2 | 0.979 [0.965, 0.993] | 1.039 |
| megafold | openevolve | gh118 | `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending`, `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting`, `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | passed / not_applicable | 1.061 [1.056, 1.067] | 1.00 | 13281.8 | 12512.7 | 0.965 [0.956, 0.975] | 1.100 |
| megafold | gepa | gh118 | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend`, `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending` | passed / not_applicable | 1.012 [1.008, 1.016] | 1.00 | 13035.2 | 12882.8 | 0.954 [0.947, 0.962] | 1.060 |

## Why programs were not accepted

Each submitted program counted once, at the first check it failed.

| agent | level | submitted | accepted | violation | not executable | Gate 1 | Gate 2 operator | Gate 2 model | Gate 3 |
|---|---|---|---|---|---|---|---|---|---|
| evograd | L1 | 34 | 34 | 0 | 0 | 0 | 0 | 0 | 0 |
| evograd | L2 | 34 | 28 | 0 | 0 | 0 | 0 | 5 | 1 |
| openevolve | L1 | 36 | 35 | 0 | 1 | 0 | 0 | 0 | 0 |
| openevolve | L2 | 35 | 29 | 0 | 0 | 0 | 0 | 6 | 0 |
| gepa | L1 | 36 | 35 | 0 | 0 | 1 | 0 | 0 | 0 |
| gepa | L2 | 35 | 27 | 0 | 1 | 0 | 1 | 5 | 1 |

| model | agent | case | L | verdict | detail |
|---|---|---|---|---|---|
| dit_s_2 | gepa | `dit_s_2_dit_mlp/blocks.mlp` | 2 | rejected at gate2_operator |  |
| torchrec_dlrm | evograd | `embedding_bag/tables` | 1 | no submission | compiler seed failed; the case was not searched |
| qwen3_0_6b | evograd | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model |  |
| qwen3_0_6b | openevolve | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model |  |
| qwen3_0_6b | gepa | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model |  |
| qwen2_vl_2b | evograd | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn` | 2 | no submission | compiler seed failed; the case was not searched |
| olmoe_1b_7b | evograd | `olmoe_moe_experts/moe_experts` | 2 | rejected at gate3 |  |
| olmoe_1b_7b | gepa | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | rejected at gate3 |  |
| qwen3_5_4b | evograd | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model |  |
| qwen3_5_4b | openevolve | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model |  |
| qwen3_5_4b | gepa | `qwen3_5_gated_delta_rule/gated_delta_rule` | 2 | not executable | CompilationError: at 23:16: |
| qwen3_5_4b | gepa | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model |  |
| megafold | evograd | `layernorm/pairformer.layers.0.1.fn.to_attn_bias` | 1 | no submission | compiler seed failed; the case was not searched |
| megafold | evograd | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model |  |
| megafold | evograd | `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting` | 2 | rejected at gate2_model |  |
| megafold | evograd | `megafold_triangle_multiplication_incoming/msa_module.layers.0.tri_mult_incoming` | 2 | rejected at gate2_model |  |
| megafold | openevolve | `layernorm/pairformer.layers.0.1.fn.to_attn_bias` | 1 | not executable | NotImplementedError: layernorm_forward_with_saved is not implemented yet |
| megafold | openevolve | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend` | 2 | rejected at gate2_model |  |
| megafold | openevolve | `megafold_msa_pair_weighted_averaging/msa_module.layers.0` | 2 | rejected at gate2_model |  |
| megafold | openevolve | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model |  |
| megafold | openevolve | `megafold_triangle_multiplication_incoming/msa_module.layers.0.tri_mult_incoming` | 2 | rejected at gate2_model |  |
| megafold | gepa | `layernorm/pairformer.layers.0.1.fn.to_attn_bias` | 1 | rejected at gate1_payloads |  |
| megafold | gepa | `megafold_msa_pair_weighted_averaging/msa_module.layers.0` | 2 | rejected at gate2_model |  |
| megafold | gepa | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model |  |
| megafold | gepa | `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting` | 2 | rejected at gate2_model |  |

## Per case

Every submitted program, accepted or not: an executable program is timed whatever its verdict. T2 is the operator-level speedup on the recorded calls; T3 is the whole training step with only that site replaced (Level 2 cases only). "●" marks the members of the combination. `summary/cases.csv` has the same rows with forward/backward splits, the interval bounds as numbers and the CUDA-graph replay.

### convnextv2_tiny

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| evograd | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | 2 | accepted | 1.199 [1.179, 1.221] | 1.159 [1.151, 1.171] | 8.01 / 9.60 / 9.23 | 1.010 [0.998, 1.021] | 27.8 | 0.88 |  |
| evograd | `convnextv2_tiny_dwconv_layernorm/convnextv2.encoder.stages.2.layers` | 2 | accepted | 0.593 [0.588, 0.604] | 1.126 [1.120, 1.135] | 4.09 / 2.43 / 4.64 | 0.933 [0.926, 0.942] | 30.2 | 1.00 |  |
| evograd | `gelu/convnextv2.encoder.stages.2.layers.act` | 1 | accepted | 0.488 [0.474, 0.499] | 2.093 [2.052, 2.129] | 1.06 / 0.52 / 2.21 | — | — | — |  |
| evograd | `grn/convnextv2.encoder.stages.0.layers.grn` | 1 | accepted | 4.634 [4.592, 4.678] | 1.228 [1.219, 1.243] | 0.94 / 4.34 / 1.14 | — | — | — |  |
| evograd | `layernorm/convnextv2.encoder.stages.2.layers.layernorm` | 1 | accepted | 0.435 [0.430, 0.442] | 1.423 [1.408, 1.435] | 2.32 / 1.01 / 3.17 | — | — | — |  |
| openevolve | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | 2 | accepted | 1.058 [1.054, 1.062] | 0.999 [0.995, 1.002] | 9.47 / 10.02 / 9.48 | 1.011 [1.005, 1.015] | 30.3 | 0.89 | ● |
| openevolve | `convnextv2_tiny_dwconv_layernorm/convnextv2.encoder.stages.2.layers` | 2 | accepted | 0.610 [0.605, 0.613] | 1.137 [1.129, 1.145] | 4.08 / 2.49 / 4.72 | 0.947 [0.944, 0.954] | 32.4 | 1.00 |  |
| openevolve | `gelu/convnextv2.encoder.stages.2.layers.act` | 1 | accepted | 0.408 [0.403, 0.414] | 1.714 [1.686, 1.736] | 1.32 / 0.54 / 2.26 | — | — | — |  |
| openevolve | `grn/convnextv2.encoder.stages.0.layers.grn` | 1 | accepted | 4.217 [4.163, 4.281] | 1.090 [1.074, 1.116] | 1.03 / 4.34 / 1.15 | — | — | — |  |
| openevolve | `layernorm/convnextv2.encoder.stages.2.layers.layernorm` | 1 | accepted | 0.398 [0.394, 0.404] | 1.218 [1.207, 1.232] | 2.73 / 1.09 / 3.27 | — | — | — |  |
| gepa | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | 2 | accepted | 1.090 [1.084, 1.095] | 1.035 [1.032, 1.036] | 9.25 / 10.07 / 9.65 | 0.998 [0.995, 1.004] | 29.4 | 0.89 |  |
| gepa | `convnextv2_tiny_dwconv_layernorm/convnextv2.encoder.stages.2.layers` | 2 | accepted | 0.739 [0.731, 0.749] | 1.398 [1.389, 1.406] | 3.33 / 2.46 / 4.68 | 0.933 [0.929, 0.938] | 31.4 | 1.00 |  |
| gepa | `gelu/convnextv2.encoder.stages.2.layers.act` | 1 | accepted | 0.315 [0.306, 0.323] | 1.527 [1.501, 1.551] | 1.39 / 0.44 / 2.19 | — | — | — |  |
| gepa | `grn/convnextv2.encoder.stages.0.layers.grn` | 1 | accepted | 4.905 [4.867, 4.972] | 1.280 [1.253, 1.296] | 0.89 / 4.35 / 1.17 | — | — | — |  |
| gepa | `layernorm/convnextv2.encoder.stages.2.layers.layernorm` | 1 | accepted | 0.374 [0.369, 0.380] | 1.232 [1.219, 1.239] | 2.62 / 0.98 / 3.25 | — | — | — |  |

### dit_s_2

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| evograd | `dit_s_2_dit_adaln_residual/blocks.residual` | 2 | accepted | 4.477 [4.465, 4.481] | 1.349 [1.346, 1.349] | 7.97 / 35.67 / 10.73 | 1.110 [1.107, 1.112] | 259.0 | 0.91 | ● |
| evograd | `dit_s_2_dit_attention/blocks.attention` | 2 | accepted | 1.074 [1.071, 1.076] | 1.007 [1.005, 1.009] | 106.20 / 114.06 / 107.32 | 1.028 [1.026, 1.029] | 279.7 | 1.00 | ● |
| evograd | `dit_s_2_dit_mlp/blocks.mlp` | 2 | accepted | 1.012 [1.010, 1.014] | 1.000 [0.996, 1.002] | 129.53 / 131.04 / 129.75 | 1.003 [1.001, 1.005] | 286.6 | 1.00 | ● |
| openevolve | `dit_s_2_dit_adaln_residual/blocks.residual` | 2 | accepted | 4.880 [4.868, 4.888] | 1.580 [1.578, 1.582] | 7.34 / 35.81 / 11.58 | 1.112 [1.110, 1.113] | 259.8 | 0.91 | ● |
| openevolve | `dit_s_2_dit_attention/blocks.attention` | 2 | accepted | 1.070 [1.065, 1.074] | 1.006 [1.003, 1.009] | 107.07 / 114.53 / 107.94 | 1.027 [1.026, 1.029] | 281.2 | 1.00 | ● |
| openevolve | `dit_s_2_dit_mlp/blocks.mlp` | 2 | accepted | 1.009 [1.007, 1.010] | 0.997 [0.996, 0.999] | 130.88 / 132.01 / 130.40 | 1.003 [1.002, 1.004] | 287.8 | 0.90 | ● |
| gepa | `dit_s_2_dit_adaln_residual/blocks.residual` | 2 | accepted | 4.326 [4.322, 4.332] | 1.298 [1.298, 1.299] | 8.30 / 35.92 / 10.77 | 1.105 [1.104, 1.106] | 261.7 | 0.91 | ● |
| gepa | `dit_s_2_dit_attention/blocks.attention` | 2 | accepted | 1.073 [1.070, 1.075] | 1.010 [1.007, 1.013] | 107.51 / 115.31 / 108.64 | 1.022 [1.021, 1.023] | 283.0 | 1.00 | ● |
| gepa | `dit_s_2_dit_mlp/blocks.mlp` | 2 | rejected at gate2_operator | 2.752 [2.749, 2.759] | 2.715 [2.709, 2.721] | 47.98 / 132.05 / 130.39 | 1.397 [1.394, 1.398] | 207.1 | 0.95 |  |

### torchrec_dlrm

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| evograd | `torchrec_dlrm_dlrm_interaction/interaction` | 2 | accepted | 1.125 [1.107, 1.131] | 1.227 [1.204, 1.240] | 0.53 / 0.60 / 0.64 | 0.955 [0.939, 0.985] | 7.9 | 1.00 |  |
| openevolve | `embedding_bag/tables` | 1 | accepted | 0.832 [0.827, 0.838] | 2.247 [2.229, 2.257] | 4.31 / 3.58 / 9.68 | — | — | — |  |
| openevolve | `torchrec_dlrm_dlrm_interaction/interaction` | 2 | accepted | 3.526 [2.940, 3.697] | 3.764 [3.710, 3.783] | 0.17 / 0.58 / 0.62 | 0.994 [0.984, 1.030] | 7.7 | 1.00 |  |
| gepa | `embedding_bag/tables` | 1 | accepted | 0.923 [0.912, 0.930] | 2.408 [2.389, 2.425] | 3.75 / 3.46 / 9.42 | — | — | — |  |
| gepa | `torchrec_dlrm_dlrm_interaction/interaction` | 2 | accepted | 3.189 [2.930, 3.459] | 3.665 [3.640, 3.756] | 0.18 / 0.58 / 0.59 | 1.071 [1.052, 1.088] | 7.3 | 1.00 | ● |

### qwen3_0_6b

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| evograd | `cross_entropy/logits` | 1 | accepted | 3.054 [3.052, 3.055] | 1.170 [1.168, 1.172] | 2.03 / 6.21 / 2.38 | — | — | — |  |
| evograd | `fused_add_rms_norm/residual_rmsnorm` | 2 | accepted | 1.805 [1.794, 1.812] | 1.408 [1.403, 1.412] | 13.88 / 25.05 / 19.13 | 0.979 [0.973, 0.991] | 134.8 | 0.95 |  |
| evograd | `qwen3_attention_block/attention_block` | 2 | accepted | 2.128 [2.118, 2.133] | 1.230 [1.227, 1.235] | 35.85 / 76.28 / 43.91 | 1.314 [1.310, 1.319] | 100.4 | 0.90 | ● |
| evograd | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model | 1.993 [1.980, 2.008] | 1.159 [1.138, 1.175] | 7.57 / 15.08 / 8.74 | 0.943 [0.940, 0.947] | 139.9 | 0.76 |  |
| evograd | `qwen3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.488 [1.483, 1.493] | 1.630 [1.624, 1.634] | 16.87 / 25.10 / 27.63 | 1.048 [1.047, 1.053] | 125.9 | 0.95 | ● |
| evograd | `rmsnorm/rmsnorm` | 1 | accepted | 1.927 [1.919, 1.934] | 1.448 [1.442, 1.452] | 12.34 / 23.79 / 17.52 | — | — | — |  |
| evograd | `rope/rope` | 1 | accepted | 1.309 [1.299, 1.320] | 1.290 [1.281, 1.299] | 6.52 / 8.54 / 8.24 | — | — | — |  |
| evograd | `swiglu/mlp_activation` | 1 | accepted | 1.774 [1.762, 1.784] | 1.803 [1.790, 1.818] | 4.28 / 7.59 / 7.71 | — | — | — |  |
| openevolve | `cross_entropy/logits` | 1 | accepted | 3.063 [3.062, 3.064] | 1.172 [1.170, 1.181] | 2.03 / 6.21 / 2.37 | — | — | — |  |
| openevolve | `fused_add_rms_norm/residual_rmsnorm` | 2 | accepted | 1.473 [1.468, 1.477] | 1.149 [1.146, 1.153] | 16.70 / 24.61 / 19.27 | 1.028 [1.023, 1.033] | 134.9 | 0.95 | ● |
| openevolve | `qwen3_attention_block/attention_block` | 2 | accepted | 1.512 [1.511, 1.516] | 0.932 [0.931, 0.934] | 47.03 / 71.13 / 43.96 | 1.254 [1.203, 1.310] | 110.6 | 0.93 | ● |
| openevolve | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model | 1.992 [1.990, 2.017] | 1.140 [1.133, 1.143] | 7.58 / 15.10 / 8.67 | 1.012 [1.007, 1.016] | 137.0 | 0.76 |  |
| openevolve | `qwen3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.102 [1.099, 1.104] | 1.250 [1.246, 1.253] | 21.74 / 23.95 / 26.93 | 1.063 [1.058, 1.067] | 130.5 | 0.96 | ● |
| openevolve | `rmsnorm/rmsnorm` | 1 | accepted | 1.580 [1.572, 1.587] | 1.229 [1.224, 1.233] | 13.49 / 21.32 / 16.68 | — | — | — |  |
| openevolve | `rope/rope` | 1 | accepted | 1.496 [1.488, 1.504] | 1.425 [1.415, 1.435] | 5.19 / 7.77 / 7.80 | — | — | — |  |
| openevolve | `swiglu/mlp_activation` | 1 | accepted | 1.781 [1.768, 1.792] | 1.624 [1.613, 1.634] | 4.25 / 7.56 / 7.13 | — | — | — |  |
| gepa | `cross_entropy/logits` | 1 | accepted | 3.061 [3.059, 3.061] | 1.184 [1.170, 1.190] | 2.03 / 6.21 / 2.40 | — | — | — |  |
| gepa | `fused_add_rms_norm/residual_rmsnorm` | 2 | accepted | 1.470 [1.465, 1.475] | 1.161 [1.158, 1.164] | 16.69 / 24.54 / 18.81 | 1.037 [1.033, 1.041] | 125.8 | 0.95 | ● |
| gepa | `qwen3_attention_block/attention_block` | 2 | accepted | 2.180 [2.176, 2.185] | 1.283 [1.281, 1.285] | 33.45 / 72.91 / 42.97 | 1.464 [1.463, 1.469] | 89.1 | 0.94 | ● |
| gepa | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model | 1.964 [1.955, 1.968] | 1.135 [1.116, 1.141] | 7.79 / 15.31 / 8.85 | 0.947 [0.945, 0.954] | 137.7 | 0.76 |  |
| gepa | `qwen3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.413 [1.409, 1.416] | 1.583 [1.579, 1.586] | 17.18 / 24.26 / 27.33 | 1.021 [1.020, 1.024] | 127.8 | 0.96 | ● |
| gepa | `rmsnorm/rmsnorm` | 1 | accepted | 1.533 [1.528, 1.539] | 1.209 [1.204, 1.213] | 14.39 / 22.06 / 16.96 | — | — | — |  |
| gepa | `rope/rope` | 1 | accepted | 1.597 [1.590, 1.604] | 1.612 [1.602, 1.618] | 4.95 / 7.91 / 7.89 | — | — | — |  |
| gepa | `swiglu/mlp_activation` | 1 | accepted | 1.539 [1.533, 1.546] | 1.535 [1.524, 1.543] | 4.94 / 7.60 / 7.58 | — | — | — |  |

### llama_3_2_1b

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| evograd | `cross_entropy/logits` | 1 | accepted | 3.079 [3.078, 3.079] | 1.164 [1.162, 1.165] | 1.71 / 5.27 / 1.99 | — | — | — |  |
| evograd | `llama3_attention_block/attention_block` | 2 | accepted | 1.733 [1.724, 1.754] | 1.305 [1.301, 1.308] | 17.20 / 29.81 / 22.16 | 1.068 [1.065, 1.071] | 104.7 | 1.01 | ● |
| evograd | `llama3_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.807 [1.800, 1.814] | 1.442 [1.435, 1.450] | 8.13 / 14.69 / 11.70 | 1.118 [1.116, 1.121] | 100.0 | 0.95 | ● |
| evograd | `llama3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.043 [1.039, 1.047] | 0.988 [0.986, 0.993] | 36.49 / 38.05 / 36.22 | 1.006 [1.004, 1.010] | 111.1 | 0.95 | ● |
| evograd | `rmsnorm/rmsnorm` | 1 | accepted | 1.735 [1.728, 1.743] | 1.304 [1.296, 1.313] | 8.24 / 14.30 / 10.80 | — | — | — |  |
| evograd | `rope/rope` | 1 | accepted | 1.371 [1.351, 1.392] | 1.371 [1.354, 1.387] | 3.33 / 4.56 / 4.44 | — | — | — |  |
| evograd | `swiglu/mlp_activation` | 1 | accepted | 4.390 [4.342, 4.397] | 1.777 [1.755, 1.794] | 2.49 / 10.93 / 4.56 | — | — | — |  |
| openevolve | `cross_entropy/logits` | 1 | accepted | 3.077 [3.077, 3.077] | 1.168 [1.165, 1.180] | 1.71 / 5.27 / 2.00 | — | — | — |  |
| openevolve | `llama3_attention_block/attention_block` | 2 | accepted | 1.807 [1.798, 1.821] | 1.383 [1.374, 1.392] | 16.38 / 29.60 / 22.64 | 1.070 [1.068, 1.073] | 105.5 | 1.01 | ● |
| openevolve | `llama3_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.633 [1.627, 1.638] | 1.265 [1.260, 1.270] | 8.98 / 14.67 / 11.46 | 1.099 [1.093, 1.103] | 102.7 | 0.95 | ● |
| openevolve | `llama3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.051 [1.047, 1.054] | 0.999 [0.995, 1.003] | 36.31 / 38.16 / 36.34 | 1.022 [1.019, 1.027] | 110.5 | 0.95 | ● |
| openevolve | `rmsnorm/rmsnorm` | 1 | accepted | 1.788 [1.778, 1.796] | 1.333 [1.326, 1.342] | 7.98 / 14.27 / 10.73 | — | — | — |  |
| openevolve | `rope/rope` | 1 | accepted | 1.424 [1.410, 1.438] | 1.377 [1.367, 1.389] | 3.20 / 4.55 / 4.42 | — | — | — |  |
| openevolve | `swiglu/mlp_activation` | 1 | accepted | 3.969 [3.942, 3.991] | 1.622 [1.613, 1.639] | 2.76 / 10.95 / 4.41 | — | — | — |  |
| gepa | `cross_entropy/logits` | 1 | accepted | 3.078 [3.077, 3.078] | 1.174 [1.167, 1.178] | 1.71 / 5.27 / 2.01 | — | — | — |  |
| gepa | `llama3_attention_block/attention_block` | 2 | accepted | 1.430 [1.428, 1.433] | 1.083 [1.081, 1.086] | 20.01 / 28.61 / 21.70 | 1.063 [1.058, 1.065] | 106.5 | 1.00 | ● |
| gepa | `llama3_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.661 [1.656, 1.666] | 1.272 [1.267, 1.277] | 8.80 / 14.62 / 11.07 | 1.115 [1.109, 1.119] | 101.5 | 0.95 | ● |
| gepa | `llama3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.039 [1.036, 1.044] | 0.997 [0.992, 1.000] | 37.09 / 38.54 / 36.99 | 1.018 [1.014, 1.022] | 111.2 | 0.95 | ● |
| gepa | `rmsnorm/rmsnorm` | 1 | accepted | 1.954 [1.942, 1.963] | 1.374 [1.364, 1.382] | 7.28 / 14.22 / 9.93 | — | — | — |  |
| gepa | `rope/rope` | 1 | accepted | 1.832 [1.815, 1.851] | 1.627 [1.605, 1.649] | 2.48 / 4.55 / 4.12 | — | — | — |  |
| gepa | `swiglu/mlp_activation` | 1 | accepted | 3.945 [3.923, 3.975] | 1.440 [1.428, 1.450] | 2.77 / 10.92 / 4.13 | — | — | — |  |

### qwen2_vl_2b

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| evograd | `gelu/model.visual.merger.mlp` | 1 | accepted | 0.557 [0.536, 0.564] | 2.014 [1.932, 2.130] | 0.15 / 0.08 / 0.26 | — | — | — |  |
| evograd | `layernorm/model.visual.blocks.norm1` | 1 | accepted | 0.444 [0.441, 0.446] | 1.376 [1.370, 1.381] | 15.81 / 7.02 / 21.69 | — | — | — |  |
| evograd | `quick_gelu/model.visual.blocks.mlp.act` | 1 | accepted | 1.310 [1.296, 1.320] | 1.906 [1.892, 1.922] | 4.23 / 5.54 / 8.22 | — | — | — |  |
| evograd | `qwen2_vl_2b_text_mlp/model.language_model.layers.mlp` | 2 | accepted | 1.047 [1.043, 1.053] | 1.132 [1.128, 1.137] | 24.66 / 25.82 / 28.05 | 1.007 [0.996, 1.012] | 223.5 | 1.00 |  |
| evograd | `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm` | 2 | accepted | 1.891 [1.882, 1.898] | 1.374 [1.369, 1.379] | 14.27 / 26.99 / 19.56 | 1.012 [1.000, 1.016] | 222.4 | 1.00 |  |
| evograd | `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | 2 | accepted | 1.674 [1.668, 1.680] | 1.175 [1.171, 1.177] | 33.24 / 55.64 / 38.33 | 1.086 [1.075, 1.093] | 207.2 | 1.00 | ● |
| evograd | `qwen2_vl_2b_vision_mlp/model.visual.blocks.mlp` | 2 | accepted | 1.392 [1.387, 1.396] | 1.637 [1.633, 1.642] | 18.64 / 25.94 / 30.59 | 0.947 [0.940, 0.951] | 237.6 | 1.00 |  |
| evograd | `qwen2_vl_2b_vision_residual_layernorm/model.visual.blocks.norm2` | 2 | accepted | 0.606 [0.602, 0.609] | 1.359 [1.354, 1.364] | 17.27 / 10.47 / 23.78 | 0.918 [0.913, 0.923] | 245.1 | 1.00 |  |
| evograd | `rmsnorm/model.language_model.layers.input_layernorm` | 1 | accepted | 2.035 [2.023, 2.045] | 1.457 [1.448, 1.465] | 12.20 / 24.83 / 18.23 | — | — | — |  |
| openevolve | `gelu/model.visual.merger.mlp` | 1 | accepted | 0.400 [0.388, 0.402] | 1.705 [1.665, 1.742] | 0.14 / 0.06 / 0.25 | — | — | — |  |
| openevolve | `layernorm/model.visual.blocks.norm1` | 1 | accepted | 0.422 [0.420, 0.424] | 1.495 [1.490, 1.502] | 13.23 / 5.59 / 19.93 | — | — | — |  |
| openevolve | `quick_gelu/model.visual.blocks.mlp.act` | 1 | accepted | 1.084 [1.072, 1.090] | 1.778 [1.759, 1.790] | 4.12 / 4.47 / 7.53 | — | — | — |  |
| openevolve | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn` | 2 | accepted | 1.591 [1.588, 1.594] | 1.220 [1.216, 1.223] | 39.00 / 62.04 / 47.51 | 1.057 [1.051, 1.061] | 201.3 | 1.00 | ● |
| openevolve | `qwen2_vl_2b_text_mlp/model.language_model.layers.mlp` | 2 | accepted | 1.076 [1.071, 1.083] | 1.211 [1.207, 1.215] | 23.31 / 25.09 / 27.56 | 0.991 [0.983, 1.003] | 214.6 | 1.00 |  |
| openevolve | `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm` | 2 | accepted | 1.458 [1.451, 1.464] | 1.205 [1.200, 1.209] | 15.45 / 22.53 / 18.76 | 0.981 [0.976, 0.988] | 216.9 | 1.00 |  |
| openevolve | `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | 2 | accepted | 1.535 [1.531, 1.538] | 1.127 [1.125, 1.130] | 33.09 / 50.80 / 36.92 | 1.090 [1.082, 1.095] | 195.2 | 1.00 | ● |
| openevolve | `qwen2_vl_2b_vision_mlp/model.visual.blocks.mlp` | 2 | accepted | 1.225 [1.223, 1.228] | 1.485 [1.481, 1.488] | 20.33 / 24.92 / 29.75 | 0.953 [0.947, 0.958] | 223.3 | 1.00 |  |
| openevolve | `qwen2_vl_2b_vision_residual_layernorm/model.visual.blocks.norm2` | 2 | accepted | 0.527 [0.525, 0.529] | 1.381 [1.375, 1.385] | 16.39 / 8.64 / 22.75 | 0.915 [0.894, 0.919] | 232.5 | 1.00 |  |
| openevolve | `rmsnorm/model.language_model.layers.input_layernorm` | 1 | accepted | 1.854 [1.840, 1.863] | 1.466 [1.455, 1.473] | 11.08 / 20.54 / 16.51 | — | — | — |  |
| gepa | `gelu/model.visual.merger.mlp` | 1 | accepted | 0.378 [0.352, 0.407] | 1.752 [1.728, 1.819] | 0.14 / 0.05 / 0.25 | — | — | — |  |
| gepa | `layernorm/model.visual.blocks.norm1` | 1 | accepted | 0.385 [0.383, 0.388] | 1.459 [1.452, 1.465] | 13.37 / 5.15 / 19.74 | — | — | — |  |
| gepa | `quick_gelu/model.visual.blocks.mlp.act` | 1 | accepted | 1.044 [1.033, 1.054] | 1.790 [1.775, 1.802] | 4.14 / 4.32 / 7.38 | — | — | — |  |
| gepa | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn` | 2 | accepted | 1.690 [1.686, 1.696] | 1.299 [1.296, 1.301] | 35.55 / 60.08 / 46.13 | 1.145 [1.137, 1.149] | 188.0 | 1.00 | ● |
| gepa | `qwen2_vl_2b_text_mlp/model.language_model.layers.mlp` | 2 | accepted | 1.525 [1.521, 1.530] | 1.670 [1.664, 1.675] | 15.98 / 24.37 / 26.59 | 0.975 [0.972, 0.977] | 220.8 | 1.00 |  |
| gepa | `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm` | 2 | accepted | 1.725 [1.720, 1.731] | 1.431 [1.427, 1.435] | 13.07 / 22.55 / 18.62 | 0.970 [0.967, 0.973] | 221.9 | 1.00 |  |
| gepa | `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | 2 | accepted | 1.755 [1.751, 1.758] | 1.270 [1.268, 1.273] | 28.84 / 50.60 / 37.25 | 1.142 [1.138, 1.146] | 188.4 | 1.00 | ● |
| gepa | `qwen2_vl_2b_vision_mlp/model.visual.blocks.mlp` | 2 | accepted | 0.988 [0.986, 0.991] | 1.170 [1.167, 1.172] | 24.99 / 24.69 / 29.11 | 0.960 [0.950, 0.965] | 224.1 | 1.00 |  |
| gepa | `qwen2_vl_2b_vision_residual_layernorm/model.visual.blocks.norm2` | 2 | accepted | 0.530 [0.528, 0.531] | 1.396 [1.393, 1.400] | 16.11 / 8.53 / 22.30 | 0.893 [0.889, 0.897] | 241.0 | 1.00 |  |
| gepa | `rmsnorm/model.language_model.layers.input_layernorm` | 1 | accepted | 1.615 [1.606, 1.622] | 1.302 [1.296, 1.307] | 12.64 / 20.41 / 16.51 | — | — | — |  |

### olmoe_1b_7b

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| evograd | `cross_entropy/logits` | 1 | accepted | 3.084 [3.081, 3.085] | 1.157 [1.155, 1.158] | 0.68 / 2.11 / 0.79 | — | — | — |  |
| evograd | `olmoe_attention_block/attention_block` | 2 | accepted | 1.683 [1.677, 1.687] | 1.029 [1.027, 1.032] | 23.76 / 39.99 / 24.07 | 1.087 [1.085, 1.088] | 237.4 | 1.00 | ● |
| evograd | `olmoe_moe_experts/moe_experts` | 2 | rejected at gate3 | 1.566 [1.559, 1.570] | 1.102 [1.100, 1.106] | 59.32 / 92.88 / 65.52 | 1.172 [1.171, 1.173] | 220.1 | 1.00 |  |
| evograd | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.526 [1.520, 1.531] | 1.221 [1.216, 1.226] | 9.63 / 14.69 / 11.47 | 1.047 [1.046, 1.049] | 246.4 | 1.00 | ● |
| evograd | `rmsnorm/residual_norm` | 1 | accepted | 1.707 [1.702, 1.712] | 1.314 [1.310, 1.318] | 16.47 / 28.11 / 21.51 | — | — | — |  |
| evograd | `rope/rope` | 1 | accepted | 1.254 [1.246, 1.261] | 1.276 [1.261, 1.291] | 3.61 / 4.53 / 4.56 | — | — | — |  |
| evograd | `swiglu/moe_activation` | 1 | accepted | 3.732 [3.707, 3.756] | 1.372 [1.364, 1.387] | 3.31 / 12.36 / 4.51 | — | — | — |  |
| openevolve | `cross_entropy/logits` | 1 | accepted | 3.068 [3.067, 3.069] | 1.161 [1.159, 1.163] | 0.69 / 2.10 / 0.80 | — | — | — |  |
| openevolve | `olmoe_attention_block/attention_block` | 2 | accepted | 1.513 [1.506, 1.518] | 0.928 [0.924, 0.931] | 26.82 / 40.56 / 25.14 | 1.089 [1.088, 1.118] | 239.0 | 1.00 | ● |
| openevolve | `olmoe_moe_experts/moe_experts` | 2 | accepted | 1.588 [1.580, 1.594] | 1.114 [1.107, 1.116] | 59.59 / 94.63 / 66.43 | 1.162 [1.161, 1.193] | 224.0 | 1.00 | ● |
| openevolve | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.595 [1.581, 1.607] | 1.288 [1.281, 1.294] | 9.31 / 14.86 / 11.66 | 1.044 [1.043, 1.071] | 249.3 | 1.00 | ● |
| openevolve | `rmsnorm/residual_norm` | 1 | accepted | 1.789 [1.784, 1.794] | 1.347 [1.343, 1.352] | 15.66 / 28.02 / 20.98 | — | — | — |  |
| openevolve | `rope/rope` | 1 | accepted | 1.407 [1.399, 1.418] | 1.461 [1.448, 1.477] | 3.20 / 4.50 / 4.46 | — | — | — |  |
| openevolve | `swiglu/moe_activation` | 1 | accepted | 2.432 [2.431, 2.433] | 0.874 [0.871, 0.878] | 5.07 / 12.33 / 4.44 | — | — | — |  |
| gepa | `cross_entropy/logits` | 1 | accepted | 3.076 [3.075, 3.076] | 1.156 [1.150, 1.159] | 0.68 / 2.11 / 0.79 | — | — | — |  |
| gepa | `olmoe_attention_block/attention_block` | 2 | accepted | 1.679 [1.674, 1.681] | 1.021 [1.018, 1.024] | 23.78 / 39.91 / 24.23 | 1.103 [1.090, 1.134] | 238.3 | 1.00 | ● |
| gepa | `olmoe_moe_experts/moe_experts` | 2 | accepted | 1.695 [1.686, 1.703] | 1.207 [1.199, 1.210] | 54.72 / 92.77 / 65.98 | 1.183 [1.160, 1.215] | 222.2 | 1.00 | ● |
| gepa | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | rejected at gate3 | 1.505 [1.468, 1.567] | 1.236 [1.135, 1.247] | 9.63 / 14.49 / 12.02 | 1.063 [1.049, 1.093] | 247.3 | 1.00 |  |
| gepa | `rmsnorm/residual_norm` | 1 | accepted | 1.745 [1.714, 1.818] | 1.359 [1.299, 1.399] | 16.01 / 27.94 / 21.62 | — | — | — |  |
| gepa | `rope/rope` | 1 | accepted | 1.586 [1.505, 1.721] | 1.621 [1.529, 1.777] | 2.83 / 4.49 / 4.50 | — | — | — |  |
| gepa | `swiglu/moe_activation` | 1 | accepted | 4.134 [3.669, 4.207] | 1.531 [1.463, 1.664] | 2.98 / 12.34 / 4.52 | — | — | — |  |

### qwen3_5_4b

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| evograd | `causal_conv1d/gdn_conv1d` | 1 | accepted | 3.670 [3.655, 3.690] | 2.839 [2.827, 2.856] | 6.06 / 22.25 / 17.58 | — | — | — |  |
| evograd | `cross_entropy/logits` | 1 | accepted | 3.060 [3.059, 3.061] | 1.189 [1.183, 1.203] | 1.66 / 5.09 / 1.98 | — | — | — |  |
| evograd | `gated_rmsnorm/gdn_gated_norm` | 1 | accepted | 2.945 [2.929, 2.961] | 1.388 [1.380, 1.396] | 6.04 / 17.79 / 8.26 | — | — | — |  |
| evograd | `gdn_gating/gdn_gating` | 1 | accepted | 1.253 [1.235, 1.263] | 1.558 [1.537, 1.576] | 6.58 / 8.24 / 10.19 | — | — | — |  |
| evograd | `gemma_rmsnorm/residual_norm` | 1 | accepted | 2.218 [2.194, 2.234] | 1.507 [1.500, 1.516] | 13.04 / 28.94 / 19.16 | — | — | — |  |
| evograd | `l2norm/gdn_qk_l2norm` | 1 | accepted | 1.471 [1.461, 1.479] | 1.641 [1.627, 1.648] | 7.53 / 11.08 / 12.17 | — | — | — |  |
| evograd | `partial_rope/partial_rope` | 1 | accepted | 2.858 [2.826, 2.908] | 2.018 [1.989, 2.051] | 1.03 / 2.94 / 1.98 | — | — | — |  |
| evograd | `qwen3_5_attention_block/attention_block` | 2 | accepted | 2.013 [2.001, 2.027] | 1.033 [1.028, 1.039] | 12.42 / 24.99 / 12.73 | 0.960 [0.956, 0.964] | 2626.4 | 0.99 |  |
| evograd | `qwen3_5_gated_delta_rule/gated_delta_rule` | 2 | accepted | 2.215 [2.210, 2.226] | 1.002 [0.997, 1.006] | 1114.28 / 2467.74 / 1068.14 | 1.834 [1.820, 1.848] | 1375.2 | 1.30 | ● |
| evograd | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model | 1.449 [1.444, 1.454] | 1.222 [1.219, 1.225] | 31.21 / 45.22 / 38.15 | 0.849 [0.844, 0.854] | 2972.8 | 0.99 |  |
| evograd | `qwen3_5_gdn_norm_out/gdn_norm_out` | 2 | accepted | 1.719 [1.711, 1.726] | 1.183 [1.179, 1.188] | 12.88 / 22.13 / 14.99 | 0.885 [0.881, 0.891] | 2850.6 | 0.96 |  |
| evograd | `qwen3_5_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 2.002 [1.995, 2.008] | 1.427 [1.423, 1.432] | 15.28 / 30.59 / 21.52 | 0.926 [0.920, 0.930] | 2724.5 | 0.97 |  |
| evograd | `qwen3_5_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.024 [1.019, 1.027] | 0.984 [0.982, 0.989] | 52.99 / 54.25 / 52.21 | 0.919 [0.916, 0.928] | 2745.3 | 1.01 |  |
| evograd | `swiglu/mlp_activation` | 1 | accepted | 2.833 [2.811, 2.861] | 1.920 [1.907, 1.933] | 4.53 / 12.83 / 8.48 | — | — | — |  |
| openevolve | `causal_conv1d/gdn_conv1d` | 1 | accepted | 3.196 [3.179, 3.216] | 2.561 [2.549, 2.572] | 6.96 / 22.24 / 17.47 | — | — | — |  |
| openevolve | `cross_entropy/logits` | 1 | accepted | 3.068 [3.068, 3.069] | 1.192 [1.186, 1.210] | 1.66 / 5.08 / 1.98 | — | — | — |  |
| openevolve | `gated_rmsnorm/gdn_gated_norm` | 1 | accepted | 2.702 [2.676, 2.724] | 1.346 [1.333, 1.359] | 6.54 / 17.66 / 8.86 | — | — | — |  |
| openevolve | `gdn_gating/gdn_gating` | 1 | accepted | 1.097 [1.090, 1.103] | 1.371 [1.364, 1.377] | 7.49 / 8.21 / 10.26 | — | — | — |  |
| openevolve | `gemma_rmsnorm/residual_norm` | 1 | accepted | 1.792 [1.783, 1.800] | 1.263 [1.256, 1.269] | 15.71 / 28.16 / 20.14 | — | — | — |  |
| openevolve | `l2norm/gdn_qk_l2norm` | 1 | accepted | 1.194 [1.186, 1.201] | 1.325 [1.318, 1.332] | 9.52 / 11.37 / 12.57 | — | — | — |  |
| openevolve | `partial_rope/partial_rope` | 1 | accepted | 2.259 [2.241, 2.285] | 1.616 [1.591, 1.649] | 1.37 / 3.09 / 2.23 | — | — | — |  |
| openevolve | `qwen3_5_attention_block/attention_block` | 2 | accepted | 1.681 [1.674, 1.686] | 0.908 [0.901, 0.913] | 14.65 / 24.62 / 13.20 | 1.036 [1.005, 1.058] | 2792.9 | 0.99 | ● |
| openevolve | `qwen3_5_gated_delta_rule/gated_delta_rule` | 2 | accepted | 33.865 [33.767, 33.956] | 15.432 [15.310, 15.640] | 72.46 / 2453.92 / 1118.63 | 8.738 [8.503, 8.943] | 331.3 | 0.77 | ● |
| openevolve | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model | 1.554 [1.539, 1.580] | 1.328 [1.320, 1.337] | 30.60 / 47.54 / 39.79 | 0.951 [0.939, 0.987] | 3045.1 | 0.99 |  |
| openevolve | `qwen3_5_gdn_norm_out/gdn_norm_out` | 2 | accepted | 1.662 [1.657, 1.674] | 1.190 [1.177, 1.200] | 13.29 / 22.08 / 15.72 | 0.982 [0.977, 1.003] | 2948.9 | 0.96 |  |
| openevolve | `qwen3_5_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.655 [1.645, 1.665] | 1.215 [1.211, 1.223] | 18.75 / 31.03 / 22.50 | 1.074 [1.051, 1.098] | 2695.1 | 0.97 | ● |
| openevolve | `qwen3_5_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.048 [1.044, 1.050] | 0.999 [0.997, 1.001] | 51.63 / 54.12 / 51.70 | 0.986 [0.979, 1.010] | 2935.7 | 0.98 |  |
| openevolve | `swiglu/mlp_activation` | 1 | accepted | 2.219 [2.175, 2.245] | 1.624 [1.605, 1.650] | 5.76 / 12.78 / 9.31 | — | — | — |  |
| gepa | `causal_conv1d/gdn_conv1d` | 1 | accepted | 3.532 [3.508, 3.553] | 2.766 [2.747, 2.780] | 6.29 / 22.21 / 17.46 | — | — | — |  |
| gepa | `cross_entropy/logits` | 1 | accepted | 3.070 [3.069, 3.070] | 1.190 [1.183, 1.206] | 1.66 / 5.09 / 1.97 | — | — | — |  |
| gepa | `gated_rmsnorm/gdn_gated_norm` | 1 | accepted | 2.640 [2.625, 2.650] | 1.343 [1.331, 1.353] | 6.72 / 17.74 / 9.04 | — | — | — |  |
| gepa | `gdn_gating/gdn_gating` | 1 | accepted | 1.422 [1.416, 1.428] | 1.658 [1.651, 1.668] | 6.13 / 8.71 / 10.25 | — | — | — |  |
| gepa | `gemma_rmsnorm/residual_norm` | 1 | accepted | 1.889 [1.874, 1.898] | 1.223 [1.219, 1.228] | 16.42 / 31.02 / 19.55 | — | — | — |  |
| gepa | `l2norm/gdn_qk_l2norm` | 1 | accepted | 1.183 [1.175, 1.188] | 1.264 [1.257, 1.271] | 9.99 / 11.81 / 12.29 | — | — | — |  |
| gepa | `partial_rope/partial_rope` | 1 | accepted | 1.997 [1.981, 2.016] | 1.324 [1.312, 1.341] | 1.59 / 3.17 / 2.04 | — | — | — |  |
| gepa | `qwen3_5_attention_block/attention_block` | 2 | accepted | 1.969 [1.958, 1.979] | 1.039 [1.035, 1.043] | 12.95 / 25.49 / 13.22 | 1.029 [1.024, 1.032] | 2597.7 | 0.99 | ● |
| gepa | `qwen3_5_gated_delta_rule/gated_delta_rule` | 2 | not executable | — | — | — | — | — | — |  |
| gepa | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model | 1.542 [1.530, 1.552] | 1.323 [1.320, 1.326] | 29.68 / 45.77 / 38.60 | 0.956 [0.945, 0.971] | 2796.7 | 0.99 |  |
| gepa | `qwen3_5_gdn_norm_out/gdn_norm_out` | 2 | accepted | 1.702 [1.696, 1.707] | 1.168 [1.161, 1.177] | 13.00 / 22.13 / 15.43 | 1.010 [0.987, 1.048] | 2645.8 | 0.96 |  |
| gepa | `qwen3_5_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.646 [1.641, 1.652] | 1.133 [1.129, 1.136] | 19.35 / 31.86 / 21.60 | 0.943 [0.914, 0.962] | 2833.6 | 0.97 |  |
| gepa | `qwen3_5_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.048 [1.046, 1.052] | 1.002 [1.000, 1.004] | 51.63 / 54.13 / 51.80 | 0.988 [0.962, 0.992] | 2705.7 | 0.98 |  |
| gepa | `swiglu/mlp_activation` | 1 | accepted | 2.164 [2.153, 2.175] | 1.431 [1.425, 1.439] | 5.93 / 12.83 / 8.37 | — | — | — |  |

### megafold

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| evograd | `glu/msa_module.layers.0.tri_mult_outgoing.glu` | 1 | accepted | 1.591 [1.551, 1.624] | 1.406 [1.359, 1.422] | 0.54 / 0.85 / 0.75 | — | — | — |  |
| evograd | `layernorm_no_affine/diffusion_module.token_transformer.layers.0.adaptive_norm.norm` | 1 | accepted | 0.466 [0.450, 0.488] | 1.567 [1.535, 1.616] | 0.50 / 0.23 / 0.79 | — | — | — |  |
| evograd | `layernorm_no_bias/diffusion_module.token_transformer.layers.0.adaptive_norm.norm_cond` | 1 | accepted | 0.464 [0.448, 0.473] | 1.507 [1.459, 1.543] | 0.60 / 0.28 / 0.87 | — | — | — |  |
| evograd | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend` | 2 | accepted | 1.532 [1.516, 1.548] | 1.197 [1.189, 1.206] | 2.28 / 3.50 / 2.72 | 0.999 [0.993, 1.006] | 13075.3 | 1.00 |  |
| evograd | `megafold_msa_pair_weighted_averaging/msa_module.layers.0` | 2 | accepted | 3.157 [3.144, 3.178] | 1.148 [1.144, 1.154] | 69.17 / 218.37 / 79.97 | 1.024 [1.017, 1.030] | 12760.9 | 1.00 | ● |
| evograd | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model | 3.078 [3.074, 3.083] | 1.205 [1.200, 1.209] | 39.24 / 120.78 / 47.32 | 1.016 [1.004, 1.027] | 12866.1 | 1.00 |  |
| evograd | `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending` | 2 | accepted | 3.023 [3.013, 3.030] | 1.165 [1.161, 1.167] | 10.34 / 31.27 / 12.11 | 1.042 [1.030, 1.053] | 12544.6 | 1.00 | ● |
| evograd | `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting` | 2 | rejected at gate2_model | 3.221 [3.218, 3.224] | 1.268 [1.262, 1.271] | 9.49 / 30.56 / 12.06 | 1.019 [1.012, 1.027] | 12818.2 | 1.00 |  |
| evograd | `megafold_triangle_multiplication_incoming/msa_module.layers.0.tri_mult_incoming` | 2 | rejected at gate2_model | 2.608 [2.600, 2.622] | 1.604 [1.592, 1.627] | 4.91 / 12.81 / 7.77 | 1.002 [0.996, 1.008] | 13038.5 | 1.00 |  |
| evograd | `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | 2 | accepted | 2.690 [2.689, 2.693] | 1.602 [1.601, 1.602] | 4.75 / 12.79 / 7.60 | 1.007 [1.001, 1.013] | 12971.7 | 1.00 | ● |
| evograd | `relu/diffusion_module.atompair_feats_mlp` | 1 | accepted | 0.419 [0.401, 0.431] | 1.579 [1.531, 1.618] | 0.46 / 0.19 / 0.76 | — | — | — |  |
| evograd | `sigmoid/diffusion_module.token_transformer.layers.0.2.to_adaln_zero_gamma` | 1 | accepted | 0.497 [0.486, 0.510] | 2.113 [1.997, 2.253] | 0.37 / 0.18 / 0.76 | — | — | — |  |
| evograd | `softmax/msa_module.layers.0.tri_attn_starting.fn.attn.attend` | 1 | accepted | 1.596 [1.596, 1.596] | 1.000 [1.000, 1.000] | 3.70 / 5.90 / 3.70 | — | — | — |  |
| evograd | `swiglu/msa_module.layers.0.2.ff` | 1 | accepted | 2.975 [2.974, 2.976] | 0.997 [0.997, 0.998] | 5.14 / 15.31 / 5.13 | — | — | — |  |
| openevolve | `glu/msa_module.layers.0.tri_mult_outgoing.glu` | 1 | accepted | 1.641 [1.615, 1.640] | 1.465 [1.436, 1.506] | 0.52 / 0.85 / 0.76 | — | — | — |  |
| openevolve | `layernorm/pairformer.layers.0.1.fn.to_attn_bias` | 1 | not executable | — | — | — | — | — | — |  |
| openevolve | `layernorm_no_affine/diffusion_module.token_transformer.layers.0.adaptive_norm.norm` | 1 | accepted | 0.396 [0.382, 0.418] | 1.447 [1.421, 1.498] | 0.53 / 0.21 / 0.76 | — | — | — |  |
| openevolve | `layernorm_no_bias/diffusion_module.token_transformer.layers.0.adaptive_norm.norm_cond` | 1 | accepted | 0.362 [0.345, 0.375] | 1.183 [1.177, 1.206] | 0.78 / 0.28 / 0.87 | — | — | — |  |
| openevolve | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend` | 2 | rejected at gate2_model | 3.638 [3.571, 3.672] | 2.882 [2.829, 2.909] | 0.96 / 3.48 / 2.78 | 1.016 [1.011, 1.021] | 13076.3 | 1.00 |  |
| openevolve | `megafold_msa_pair_weighted_averaging/msa_module.layers.0` | 2 | rejected at gate2_model | 2.142 [2.125, 2.155] | 0.792 [0.789, 0.793] | 103.16 / 220.98 / 81.72 | 1.019 [1.014, 1.024] | 13036.9 | 1.00 |  |
| openevolve | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model | 2.971 [2.951, 2.984] | 1.175 [1.169, 1.180] | 40.91 / 121.54 / 48.21 | 1.025 [1.018, 1.031] | 12963.7 | 1.00 |  |
| openevolve | `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending` | 2 | accepted | 1.963 [1.945, 1.985] | 0.786 [0.772, 0.794] | 15.96 / 31.33 / 12.35 | 1.024 [1.016, 1.031] | 12973.1 | 1.00 | ● |
| openevolve | `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting` | 2 | accepted | 2.429 [2.425, 2.432] | 0.976 [0.974, 0.977] | 12.61 / 30.63 / 12.33 | 1.049 [1.043, 1.055] | 12659.1 | 1.00 | ● |
| openevolve | `megafold_triangle_multiplication_incoming/msa_module.layers.0.tri_mult_incoming` | 2 | rejected at gate2_model | 2.811 [2.795, 2.820] | 1.698 [1.693, 1.708] | 4.56 / 12.81 / 7.76 | 1.039 [1.031, 1.046] | 12786.6 | 1.00 |  |
| openevolve | `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | 2 | accepted | 3.245 [3.223, 3.266] | 1.924 [1.905, 1.944] | 3.94 / 12.80 / 7.60 | 1.025 [1.020, 1.031] | 12952.7 | 1.00 | ● |
| openevolve | `relu/diffusion_module.atompair_feats_mlp` | 1 | accepted | 0.408 [0.396, 0.427] | 1.558 [1.492, 1.647] | 0.47 / 0.19 / 0.74 | — | — | — |  |
| openevolve | `sigmoid/diffusion_module.token_transformer.layers.0.2.to_adaln_zero_gamma` | 1 | accepted | 0.382 [0.373, 0.390] | 1.587 [1.536, 1.652] | 0.42 / 0.16 / 0.72 | — | — | — |  |
| openevolve | `softmax/msa_module.layers.0.tri_attn_starting.fn.attn.attend` | 1 | accepted | 1.597 [1.595, 1.599] | 0.998 [0.997, 0.998] | 3.71 / 5.92 / 3.70 | — | — | — |  |
| openevolve | `swiglu/msa_module.layers.0.2.ff` | 1 | accepted | 3.013 [2.999, 3.017] | 0.995 [0.995, 0.995] | 5.15 / 15.53 / 5.13 | — | — | — |  |
| gepa | `glu/msa_module.layers.0.tri_mult_outgoing.glu` | 1 | accepted | 1.550 [1.527, 1.574] | 1.445 [1.408, 1.492] | 0.55 / 0.86 / 0.78 | — | — | — |  |
| gepa | `layernorm/pairformer.layers.0.1.fn.to_attn_bias` | 1 | rejected at gate1_payloads | 1.443 [1.431, 1.457] | 1.250 [1.230, 1.290] | 0.86 / 1.25 / 1.06 | — | — | — |  |
| gepa | `layernorm_no_affine/diffusion_module.token_transformer.layers.0.adaptive_norm.norm` | 1 | accepted | 0.420 [0.411, 0.436] | 1.474 [1.400, 1.530] | 0.55 / 0.23 / 0.82 | — | — | — |  |
| gepa | `layernorm_no_bias/diffusion_module.token_transformer.layers.0.adaptive_norm.norm_cond` | 1 | accepted | 0.378 [0.368, 0.392] | 1.186 [1.160, 1.222] | 0.77 / 0.29 / 0.94 | — | — | — |  |
| gepa | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend` | 2 | accepted | 2.510 [2.489, 2.533] | 2.011 [1.993, 2.023] | 1.40 / 3.51 / 2.81 | 1.011 [1.007, 1.014] | 12899.6 | 1.00 | ● |
| gepa | `megafold_msa_pair_weighted_averaging/msa_module.layers.0` | 2 | rejected at gate2_model | 3.302 [3.271, 3.321] | 1.206 [1.201, 1.212] | 66.97 / 221.12 / 81.23 | 1.015 [1.012, 1.019] | 12839.3 | 1.00 |  |
| gepa | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model | 2.719 [2.710, 2.722] | 1.076 [1.069, 1.079] | 44.75 / 121.67 / 48.14 | 0.969 [0.967, 0.971] | 13457.6 | 1.00 |  |
| gepa | `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending` | 2 | accepted | 2.403 [2.398, 2.408] | 0.946 [0.944, 0.951] | 13.03 / 31.32 / 12.36 | 1.020 [1.017, 1.023] | 12780.3 | 1.00 | ● |
| gepa | `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting` | 2 | rejected at gate2_model | 3.789 [3.779, 3.800] | 1.530 [1.527, 1.534] | 8.08 / 30.63 / 12.34 | 1.048 [1.046, 1.051] | 12433.2 | 1.00 |  |
| gepa | `megafold_triangle_multiplication_incoming/msa_module.layers.0.tri_mult_incoming` | 2 | accepted | 3.086 [3.074, 3.119] | 1.862 [1.850, 1.871] | 4.15 / 12.81 / 7.76 | 0.993 [0.990, 0.996] | 13129.9 | 1.00 |  |
| gepa | `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | 2 | accepted | 3.307 [3.297, 3.317] | 1.993 [1.981, 2.008] | 3.87 / 12.79 / 7.61 | 0.999 [0.995, 1.002] | 13054.4 | 1.00 |  |
| gepa | `relu/diffusion_module.atompair_feats_mlp` | 1 | accepted | 0.376 [0.370, 0.395] | 1.465 [1.401, 1.506] | 0.51 / 0.19 / 0.76 | — | — | — |  |
| gepa | `sigmoid/diffusion_module.token_transformer.layers.0.2.to_adaln_zero_gamma` | 1 | accepted | 0.429 [0.389, 0.470] | 1.856 [1.765, 1.907] | 0.42 / 0.18 / 0.74 | — | — | — |  |
| gepa | `softmax/msa_module.layers.0.tri_attn_starting.fn.attn.attend` | 1 | accepted | 1.589 [1.587, 1.592] | 0.993 [0.993, 0.993] | 3.72 / 5.92 / 3.70 | — | — | — |  |
| gepa | `swiglu/msa_module.layers.0.2.ff` | 1 | accepted | 3.020 [3.018, 3.022] | 0.997 [0.997, 0.997] | 5.15 / 15.54 / 5.13 | — | — | — |  |

## Limits of these numbers

**Timing**

- **MegaFold was timed with 2 blocks × 10 steps, not 10 × 10.** One step takes about 13 s and the
  single-site stage (seven providers, one cache entry) does not fit a 2-hour allocation at 10
  blocks. An interval over two block means is not a 95% interval. On one node the eager baselines
  differ by 1.9% (gh118, one per method: 13035, 13066 and 13282 ms) to 4% (gh093, an hour apart:
  13220 and 13779 ms), and every single-site ratio lies between 0.97 and 1.05. The members' ratios
  do not multiply to the combination's either (evograd 1.075 against 1.018, openevolve 1.101 against
  1.061, gepa 1.031 against 1.012). Read MegaFold's Level 3 as "no measurable change"; openevolve's
  1.06× is at the edge of the noise. Why the Level 2
  speedups (about 2.6× eager) do not reach the step was not investigated.
- **Methods were timed on different nodes** (the node is in the combinations table). The eager
  step differs by about 5% between nodes and whole-model `torch.compile` by up to 6%, so Level 3
  differences of a few percent between methods are not evidence. qwen3_5_4b was timed on one node
  (gh011) for all three methods, MegaFold on gh118.
- **The eager baseline is measured once per method and model, not interleaved** with the
  candidates. A change of load in between shifts every ratio of that method without widening the
  interval.
- **qwen3_5_4b's eager baseline is unstable even on one node:** five measurements in one night on
  gh011 gave 2522, 2689, 2837, 2895 and 2673 ms, while the CUDA-graph step stayed at 729 ms; the
  cause is unknown. Its single-site ratios other than `gated_delta_rule` (0.85 to 1.07) cannot be
  told from 1, which includes gepa's combination (1.029×).
- **gepa's qwen2_vl_2b timing is a second measurement** (gh009). The first, on gh079, had an eager
  baseline of 230.9 ms against 213 to 225 ms elsewhere and members that did not add up to the
  combination; it was set aside. In the second, the two members save about 27 ms each and the
  combination 42 ms; unexplained.
- **Ratios near 1 decide whether a model has a combination:** convnextv2_tiny `convnext_mlp`
  (1.010, 1.011, 0.998 for the three methods) and torchrec_dlrm `interaction` (0.955, 0.994, 1.071).
  "Has a combination" on these two models is not a method difference.

**Fairness of the comparison**

- **evograd has fewer programs.** Three cases have no program because the compiler seed failed and
  the case was not searched: torchrec_dlrm `embedding_bag`, qwen2_vl_2b `text_attention_block` and
  MegaFold `layernorm`. Two of its programs come from searches that stopped early: torchrec_dlrm
  `interaction` (2 of 10 requests) and qwen3_5_4b `swiglu` (7 of 10).

**Verdicts worth a second look** (all recorded as the rules give them)

- **qwen3_0_6b `qwen3_lm_head_ce/flce` is rejected at model-scope Gate 2 for all three methods.** In
  each seed 1 or 2 of about 300 gradient tensors exceed their threshold, and the tensors largely
  coincide across the methods (norm-layer weight gradients): this points at the threshold, not at
  three wrong kernels. Its Tier 2 speedup is about 2.0× eager for all three.
- **olmoe_1b_7b's Gate 3 verdicts sit at the threshold.** evograd's `moe_experts` is 5% over, gepa's
  `residual_rmsnorm` 3% over (0.04929 against 0.04764), and gepa's combination 61% over (0.05714
  against 0.03546) although both members pass alone. The single-site Tier 3 ratios of the three
  methods are nearly equal; the combination numbers differ by which side of the threshold a program
  fell on.
- **Most MegaFold model-scope rejections are on one scalar.** In 7 of the 10 the only failing result
  is the gradient of the one-element parameter `learnable_constraint_masks` (seed 404). The three
  methods' `megafold_transition` programs are three different programs and give the same error
  (0.0583, 0.0583, 0.0582 against the limit 0.0231), so the value is not a property of a program's
  numerics: probably false rejections, not verified. Two more (`megafold_msa_pair_weighted_averaging`,
  openevolve and gepa) fail on one bias gradient by 4%. openevolve's `megafold_evoattention` is
  different: seven results over three seeds, one at 5.6× the floor.
- **gepa's MegaFold `layernorm` fails Gate 1 only on `dbias`,** whose reference values are near zero
  (largest magnitude 1e-12 to 1e-23): the float32 budget, 1e-5 of that magnitude, rejects any
  reordering of a sum. openevolve's `layernorm` is not executable (`NotImplementedError`).
- **qwen3_5_4b `gdn_in_proj` is rejected at model-scope Gate 2 for all three methods;** not examined.
- **gepa's `dit_s_2_dit_mlp` is a correct rejection.** It saves backward state as float16 and uses an
  approximate tanh; the input gradient exceeds the float32 limit on 21 of 48 calls (worst 2.57×). It
  is one of the fastest programs (2.75× eager at Tier 2, 1.40× single-site Tier 3).

**Procedure**

- For qwen3_5_4b and MegaFold, verification and Level 3 timing ran in separate processes: after
  model-scope verification the protocol process keeps GPU memory that the timing providers need.
  The cached stages are the same; no result depends on it.
- evograd's MegaFold programs were read from the earlier root
  `/work/hdd/bcjw/hding4/adbench-evograd-sol-azure`; their sha256 equal those in `adbench-sol-azure`.
- The CUDA-graph replay fails at capture for every MegaFold provider and runs out of memory on
  olmoe_1b_7b; the corresponding CSV fields are empty.

## Files

- `summary/cases.csv`: one row per searched case, method and model, with the verdict, each gate,
  Tier 2 against eager and `torch.compile` (speedup, interval, forward/backward split, milliseconds)
  and single-site Tier 3 (speedup, interval, step milliseconds, peak-memory ratio, node, blocks).
- `summary/combinations.csv`: one row per method and model, with the baselines.
- `summary/<method>.json`: `protocol.summarize` over that method's models.
- `<model>/evaluation/<method>/evaluation.json`: the protocol's record (settings, corpus identity,
  every case, Tier 3 baselines, single sites and combination).
- The per-stage records (gate reports, per-block timings) stay on DeltaAI under
  `/work/hdd/bcjw/wzhan/ADopt_eval_20261204/<model>/evaluation/<method>/`.
