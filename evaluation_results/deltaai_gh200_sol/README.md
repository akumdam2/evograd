# DeltaAI GH200 evaluation: four search methods, each with and without the compiler seed, on nine models

**Starting from the compiler seed helps KernelAgent on every count and leaves GEPA and Codex about
where they were; OpenEvolve alone stays ahead of its seeded version.** Each search method was run
without the seed (`openevolve`, `gepa`, `codex`, `kernelagent`) and with it (`adopt_openevolve`,
`adopt_gepa`, `adopt_codex`, `adopt_kernelagent`), and each pair is compared on the models both
have a record for (section "Seeded against unseeded search"):

- **KernelAgent** (8 shared models): the seed raises submission coverage from 48 to 67 of 69
  cases. The seeded combination is faster on four of the five models with an accepted combination
  in both settings. Qwen3.5-4B is the exception at 4.23× eager for plain KernelAgent and 1.96×
  for seeded KernelAgent.
- **Codex** (8 models) and **GEPA** (8 models): the pooled numbers of the seeded and unseeded runs
  are within a few percent (training step 1.30× against 1.25× for Codex, 1.30× against 1.22× for
  GEPA), with per-model differences in both directions; the two runs of a pair were timed on
  different nodes, so this is no evidence of a difference.
- **OpenEvolve** (9 models): 1.65× against 1.25×, decided by one case (qwen3_5_4b
  `gated_delta_rule`, 9.6× against 1.83×); without that model the pair is at 1.23× against 1.17×.

Seeded Codex has completed eight models and seeded KernelAgent has completed all nine.
On Qwen3.5-4B, seeded Codex's gated delta rule reaches 1.82× eager in single-site timing.
Its combination fails model Gate 2 and runs out of GPU memory during timing. Seeded
KernelAgent accepts all 14 submissions and reaches 1.96× eager. Plain KernelAgent's
accepted combination reaches 4.23× eager. On MegaFold, seeded KernelAgent accepts 12 of
14 submissions, and its combination reaches 1.08× eager but fails model Gate 2. Seeded
Codex's DiT-S/2 deployment reaches 1.60× eager and 1.41× whole-model `torch.compile`.

For the three methods evaluated first (`adopt_openevolve`, `openevolve`, `gepa`) nothing has changed: nearly
every submitted Level 1 program is accepted and about four in five Level 2 programs are; in the
training step they tie on dit_s_2 and llama_3_2_1b, GEPA is ahead on qwen3_0_6b and qwen2_vl_2b, and
OpenEvolve on olmoe_1b_7b and qwen3_5_4b. Against whole-model `torch.compile` most combinations of
all eight methods are slower; they come within 1% of it or beat it on dit_s_2 (every method that
has a combination there, `adopt_codex` well ahead), on olmoe_1b_7b for `openevolve`,
`codex`, `adopt_gepa` and `adopt_kernelagent`, on qwen3_5_4b for `adopt_openevolve` and `openevolve`, on
GEPA's torchrec_dlrm, and on MegaFold (where `torch.compile` itself is slower than eager).

This directory holds the summary tables below, every case's raw Tier 2 and Tier 3 measurements
(`summary/cases.csv`, and the "Per case" section), the combinations (`summary/combinations.csv`)
and the protocol's own record for each method and model
(`<model>/evaluation/<method>/evaluation.json`). Read "Limits of these numbers" before comparing
methods within a few percent.

**Pending:** seeded Codex and seeded GEPA on MegaFold (GEPA has a partial report).

**Pending in the summary tables.** Seeded GEPA on MegaFold has a partial record. The completed
unseeded KernelAgent record for Qwen3.5-4B is in this directory; unseeded KernelAgent on MegaFold completed with six accepted primitive submissions
and no qualifying deployment. For DLRM, the December 7 runner output reports terminal search
failures for both KernelAgent tasks (embedding bag and interaction), so coverage is 0 of 2 and
there is no training deployment. The runner recorded the outcome in `selection.json` on DeltaAI;
that file has not been imported into this directory.

Summary tables use the completed evaluation reports in this directory.

## What was evaluated

| method | search | evaluated by | models with a record here |
|---|---|---|---|
| `openevolve` | OpenEvolve from an empty skeleton | wzhan | 9 of 9 |
| `adopt_openevolve` | compiler seed, then OpenEvolve (ADopt-OpenEvolve) | wzhan | 9 of 9 |
| `gepa` | GEPA | wzhan | 9 of 9 |
| `adopt_gepa` | compiler seed, then GEPA | hding4 | 8 of 9 complete (MegaFold partial) |
| `codex` | Codex | hding4 | 9 of 9 |
| `adopt_codex` | compiler seed, then Codex | wzhan and hding4 | 8 of 9 (missing: megafold) |
| `kernelagent` | KernelAgent | hding4 | 8 of 9 (TorchRec DLRM: no submissions) |
| `adopt_kernelagent` | compiler seed, then KernelAgent | wzhan | 9 of 9 |

| model | L1 configurations | L2 configurations | searched cases | openevolve programs | adopt_openevolve programs | gepa programs | adopt_gepa programs | codex programs | adopt_codex programs | kernelagent programs | adopt_kernelagent programs | T3 blocks × steps | corpus |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| convnextv2_tiny | 3 | 2 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 10 × 10 | `d37b5d92f78d5dab` |
| dit_s_2 | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 3 | 10 × 10 | `c419dbd3ad643901` |
| torchrec_dlrm | 1 | 1 | 2 | 2 | 1 | 2 | 1 | 2 | 1 | no record | 1 | 10 × 10 | `209f439bcaeb6c76` |
| qwen3_0_6b | 4 | 4 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 6 | 8 | 10 × 10 | `97ecb5d09245717b` |
| llama_3_2_1b | 4 | 3 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 6 | 7 | 10 × 10 | `69a6b4291a0c24e7` |
| qwen2_vl_2b | 4 | 6 | 10 | 10 | 9 | 10 | 9 | 10 | 9 | 7 | 9 | 10 × 10 | `a164d24766cc5f53` |
| olmoe_1b_7b | 4 | 3 | 7 | 7 | 7 | 7 | 7 | 7 | 7 | 5 | 7 | 10 × 10 | `3b70d1027ccde41d` |
| qwen3_5_4b | 8 | 6 | 14 | 14 | 14 | 14 | 14 | 13 | 14 | 11 | 14 | 10 × 10 | `4f30edde55f86b9a` |
| megafold | 8 | 7 | 15 | 15 | 14 | 15 | partial | 15 | not finished | 6 | 14 | 2 × 10 | `02756ec482916d94` |
| **total** | **36** | **35** | **71** | **71** | **68** | **71** | **54** | **70** | **54** | **48** | **68** | | |

A configuration is one benchmark case of the model: a Level 1 case is a basic operator, a Level 2
case a composite site. All of them were searched; "programs" counts the cases for which the search
left a submission.

- **Search.** All searches are hding4's, with LLM `gpt-6.2-sol`.
  - Unseeded, under `/work/hdd/bcjw/hding4/adbench-sol-azure` (10 requests per case for `openevolve`, `gepa` and `adopt_openevolve`): `openevolve`
    is OpenEvolve alone (`frontend: null, seed: skeleton, prompt: statement`), `gepa` is GEPA,
    `codex` is Codex (53 of its 55 evaluated programs outside MegaFold have the sha256 of the submissions under this
    root). Plain KernelAgent reports name submissions under
    `/u/hding4/adbench-evograd-sol-azure/kernelagent`.
  - Seeded: `adopt_openevolve` is ADopt-OpenEvolve (`frontend: d`: the compiler-generated seed, then
    OpenEvolve), in the same root, where its runs are named `evograd`; earlier versions of this
    directory used that name too. `adopt_gepa`, `adopt_codex` and `adopt_kernelagent` are the
    `gepa`, `codex` and `kernelagent` runs under
    `/work/hdd/bcjw/hding4/adbench-sol-plugins-azure`, each started from the compiler seed in that
    root's `runs/seed`; the task packs are those of the first root.
- **Who evaluated.** wzhan evaluated `adopt_openevolve`, `openevolve`, `gepa`,
  `adopt_kernelagent`, and seven models for `adopt_codex`. hding4 evaluated the seeded Codex
  run on Qwen3.5-4B, as well as `codex`, `kernelagent`, and `adopt_gepa`.

## How it was measured

Protocol `evograd-evaluation-v6` at commit `8166185` (`adopt_codex` and `adopt_kernelagent`: `5929dd7`,
the same protocol code), settings as in `candidates/EVALUATION_SETTINGS.md`, one NVIDIA GH200 120GB
per evaluation (NCSA DeltaAI), 8 CPU threads, PyTorch 2.11.0+cu128, 2026-12-04 to 2026-12-07.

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

L1/L2 speedups are Tier 2 geomeans over accepted configurations; L3 is the training-step geomean of the accepted combinations (`protocol.summarize` over the models each method has a record for). A model without an accepted combination is not in the L3 geomean; it lowers the coverage. **The methods do not cover the same models** (the "models" column): compare rows with different model sets through the per-model tables below, not through these geomeans.

| agent | models | level | configurations | submitted | violation | executable | Gate 1 | accepted | coverage | × eager | × torch.compile |
|---|---|---|---|---|---|---|---|---|---|---|---|
| openevolve | 9 | L1 | 36 | 36 | 0 | 35 | 35 | **35** | 0.972 | 1.632 | 1.466 |
| openevolve | 9 | L2 | 35 | 35 | 0 | 35 | 35 | **29** | 0.829 | 2.139 | 1.645 |
| openevolve | 9 | L3 | 9 models | 8 with a combination | | | | **8** | 0.889 | 1.548 (training step) | 1.118 (training step, the same 8 models) |
| adopt_openevolve | 9 | L1 | 36 | 34 | 0 | 34 | 34 | **34** | 0.944 | 1.944 | 1.508 |
| adopt_openevolve | 9 | L2 | 35 | 34 | 0 | 34 | 34 | **28** | 0.800 | 1.638 | 1.252 |
| adopt_openevolve | 9 | L3 | 9 models | 7 with a combination | | | | **7** | 0.778 | 1.250 (training step) | 0.908 (training step, the same 7 models) |
| gepa | 9 | L1 | 36 | 36 | 0 | 36 | 35 | **35** | 0.972 | 1.745 | 1.544 |
| gepa | 9 | L2 | 35 | 35 | 0 | 34 | 34 | **27** | 0.771 | 1.852 | 1.475 |
| gepa | 9 | L3 | 9 models | 8 with a combination | | | | **7** | 0.778 | 1.190 (training step) | 0.874 (training step, the same 7 models) |
| adopt_gepa | 8 | L1 | 28 | 27 | 0 | 27 | 27 | **27** | 0.964 | 2.182 | 1.541 |
| adopt_gepa | 8 | L2 | 28 | 27 | 0 | 27 | 26 | **25** | 0.893 | 1.774 | 1.422 |
| adopt_gepa | 8 | L3 | 8 models | 8 with a combination | | | | **7** | 0.875 | 1.272 (training step) | 0.911 (training step, the same 7 models) |
| codex | 9 | L1 | 36 | 36 | 0 | 36 | 35 | **35** | 0.972 | 1.479 | 1.251 |
| codex | 9 | L2 | 35 | 34 | 0 | 34 | 33 | **26** | 0.743 | 1.759 | 1.387 |
| codex | 9 | L3 | 9 models | 5 with a combination | | | | **5** | 0.556 | 1.201 (training step) | 0.818 (training step, the same 4 models) |
| adopt_codex | 8 | L1 | 28 | 27 | 0 | 27 | 27 | **27** | 0.964 | 2.046 | 1.490 |
| adopt_codex | 8 | L2 | 28 | 27 | 0 | 27 | 27 | **24** | 0.857 | 1.660 | 1.369 |
| adopt_codex | 8 | L3 | 8 models | 6 with a combination | | | | **5** | 0.625 | 1.242 (training step) | 0.887 (training step, the same 5 models) |
| kernelagent | 8 | L1 | 35 | 30 | 0 | 30 | 30 | **30** | 0.857 | 1.526 | 1.169 |
| kernelagent | 8 | L2 | 34 | 18 | 0 | 18 | 18 | **17** | 0.500 | 0.972 | 0.868 |
| kernelagent | 8 | L3 | 8 models | 5 with a combination |  |  |  | **5** | 0.625 | 1.418 (training step) | 0.906 (training step, 4 models) |
| adopt_kernelagent | 9 | L1 | 36 | 34 | 0 | 34 | 34 | **34** | 0.944 | 1.515 | 1.181 |
| adopt_kernelagent | 9 | L2 | 35 | 34 | 0 | 34 | 34 | **32** | 0.914 | 1.614 | 1.196 |
| adopt_kernelagent | 9 | L3 | 9 models | 9 with a combination | | | | **8** | 0.889 | 1.269 (training step) | 0.910 (training step, the same 8 models) |

Peak-memory ratio of the accepted combinations against eager (geomean): openevolve 0.892, adopt_openevolve 0.986, gepa 0.948, adopt_gepa 0.974, codex 0.955, adopt_codex 0.965, kernelagent 0.931, adopt_kernelagent 0.975.

## Seeded against unseeded search

Each pair is one search method with and without the compiler seed, pooled over the models for which both have a record (`protocol.summarize` over those models only). The L3 geomean is over the models where both have an accepted combination.

| search | models | method | submitted | accepted | L1 accepted, × eager | L2 accepted, × eager | models with an accepted combination | L3 × eager, paired models |
|---|---|---|---|---|---|---|---|---|
| OpenEvolve | 9 | openevolve | 71 | 64 | 35, 1.632 | 29, 2.139 | 8 | 1.645 (7 models) |
| OpenEvolve | 9 | adopt_openevolve | 68 | 62 | 34, 1.944 | 28, 1.638 | 7 | 1.250 (7 models) |
| GEPA | 8 | gepa | 56 | 51 | 28, 1.894 | 23, 1.711 | 6 | 1.218 (5 models) |
| GEPA | 8 | adopt_gepa | 54 | 52 | 27, 2.182 | 25, 1.774 | 7 | 1.301 (5 models) |
| Codex | 8 | codex | 55 | 52 | 28, 1.576 | 24, 1.656 | 5 | 1.254 (4 models) |
| Codex | 8 | adopt_codex | 54 | 51 | 27, 2.046 | 24, 1.660 | 5 | 1.302 (4 models) |
| KernelAgent | 8 | kernelagent | 48 | 47 | 30, 1.526 | 17, 0.972 | 5 | 1.418 (5 models) |
| KernelAgent | 8 | adopt_kernelagent | 67 | 65 | 34, 1.515 | 31, 1.504 | 7 | 1.389 (5 models) |

Training-step speedup of the accepted combination against eager, per model ("none": no accepted combination; blank: no record):

| model | openevolve | adopt_openevolve | gepa | adopt_gepa | codex | adopt_codex | kernelagent | adopt_kernelagent |
|---|---|---|---|---|---|---|---|---|
| convnextv2_tiny | 1.011 | none | none | 1.033 | none | none | none | 1.151 |
| dit_s_2 | 1.149 | 1.144 | 1.136 | 1.148 | 1.139 | 1.605 | none | 1.124 |
| torchrec_dlrm | none | none | 1.071 | 1.008 | none | none |  | 1.008 |
| qwen3_0_6b | 1.430 | 1.494 | 1.776 | 1.446 | none | 1.028 | 1.070 | 1.260 |
| llama_3_2_1b | 1.228 | 1.212 | 1.204 | 1.213 | 1.198 | 1.195 | 1.092 | 1.223 |
| qwen2_vl_2b | 1.161 | 1.086 | 1.245 | none | 1.335 | 1.153 | 1.111 | 1.288 |
| olmoe_1b_7b | 1.364 | 1.137 | none | 1.396 | 1.358 | 1.300 | 1.042 | 1.329 |
| qwen3_5_4b | 9.616 | 1.834 | 1.029 | 1.836 | 1.010 | none | 4.235 | 1.959 |
| megafold | 1.061 | 1.018 | 1.012 |  | none |  | none | none |

## Per model and agent

| model | agent | L1 submitted | L1 accepted | L1 × eager / × compile | L2 submitted | L2 Gate 1 | L2 accepted | L2 × eager / × compile |
|---|---|---|---|---|---|---|---|---|
| convnextv2_tiny | openevolve | 3 | **3** | 0.882 / 1.315 | 2 | 2 | **2** | 0.804 / 1.066 |
| convnextv2_tiny | adopt_openevolve | 3 | **3** | 0.995 / 1.541 | 2 | 2 | **2** | 0.843 / 1.142 |
| convnextv2_tiny | gepa | 3 | **3** | 0.833 / 1.340 | 2 | 2 | **2** | 0.897 / 1.203 |
| convnextv2_tiny | adopt_gepa | 3 | **3** | 1.121 / 1.448 | 2 | 2 | **2** | 0.963 / 1.228 |
| convnextv2_tiny | codex | 3 | **3** | 1.038 / 1.291 | 2 | 2 | **2** | 0.932 / 1.170 |
| convnextv2_tiny | adopt_codex | 3 | **3** | 0.851 / 1.334 | 2 | 2 | **2** | 0.794 / 1.061 |
| convnextv2_tiny | kernelagent | 3 | **3** | 0.930 / 1.171 | 2 | 2 | **2** | 0.997 / 1.239 |
| convnextv2_tiny | adopt_kernelagent | 3 | **3** | 0.784 / 1.213 | 2 | 2 | **2** | 1.089 / 1.443 |
| dit_s_2 | openevolve | 0 | **0** | — / — | 3 | 3 | **3** | 1.740 / 1.166 |
| dit_s_2 | adopt_openevolve | 0 | **0** | — / — | 3 | 3 | **3** | 1.694 / 1.107 |
| dit_s_2 | gepa | 0 | **0** | — / — | 3 | 3 | **2** | 2.154 / 1.145 |
| dit_s_2 | adopt_gepa | 0 | **0** | — / — | 3 | 2 | **2** | 2.156 / 1.145 |
| dit_s_2 | codex | 0 | **0** | — / — | 3 | 3 | **3** | 1.466 / 0.975 |
| dit_s_2 | adopt_codex | 0 | **0** | — / — | 3 | 3 | **3** | 2.220 / 1.491 |
| dit_s_2 | kernelagent | 0 | **0** | — / — | 2 | 2 | **2** | 0.764 / 0.735 |
| dit_s_2 | adopt_kernelagent | 0 | **0** | — / — | 3 | 3 | **3** | 1.456 / 0.977 |
| torchrec_dlrm | openevolve | 1 | **1** | 0.832 / 2.247 | 1 | 1 | **1** | 3.526 / 3.764 |
| torchrec_dlrm | adopt_openevolve | 0 | **0** | — / — | 1 | 1 | **1** | 1.125 / 1.227 |
| torchrec_dlrm | gepa | 1 | **1** | 0.923 / 2.408 | 1 | 1 | **1** | 3.189 / 3.665 |
| torchrec_dlrm | adopt_gepa | 0 | **0** | — / — | 1 | 1 | **1** | 3.255 / 3.726 |
| torchrec_dlrm | codex | 1 | **1** | 1.065 / 2.271 | 1 | 1 | **1** | 3.120 / 3.497 |
| torchrec_dlrm | adopt_codex | 0 | **0** | — / — | 1 | 1 | **1** | 3.284 / 4.075 |
| torchrec_dlrm | kernelagent | no record | | | | | | |
| torchrec_dlrm | adopt_kernelagent | 0 | **0** | — / — | 1 | 1 | **1** | 3.052 / 3.006 |
| qwen3_0_6b | openevolve | 4 | **4** | 1.895 / 1.351 | 4 | 4 | **3** | 1.349 / 1.102 |
| qwen3_0_6b | adopt_openevolve | 4 | **4** | 1.923 / 1.409 | 4 | 4 | **3** | 1.788 / 1.413 |
| qwen3_0_6b | gepa | 4 | **4** | 1.843 / 1.371 | 4 | 4 | **3** | 1.654 / 1.331 |
| qwen3_0_6b | adopt_gepa | 4 | **4** | 2.019 / 1.474 | 4 | 4 | **3** | 1.684 / 1.321 |
| qwen3_0_6b | codex | 4 | **4** | 1.831 / 1.344 | 4 | 4 | **2** | 1.421 / 1.276 |
| qwen3_0_6b | adopt_codex | 4 | **4** | 2.075 / 1.476 | 4 | 4 | **2** | 1.202 / 1.150 |
| qwen3_0_6b | kernelagent | 3 | **3** | 1.785 / 1.216 | 3 | 3 | **2** | 1.359 / 1.284 |
| qwen3_0_6b | adopt_kernelagent | 4 | **4** | 1.605 / 1.160 | 4 | 4 | **4** | 1.515 / 1.090 |
| llama_3_2_1b | openevolve | 4 | **4** | 2.361 / 1.366 | 3 | 3 | **3** | 1.458 / 1.204 |
| llama_3_2_1b | adopt_openevolve | 4 | **4** | 2.381 / 1.387 | 3 | 3 | **3** | 1.484 / 1.230 |
| llama_3_2_1b | gepa | 4 | **4** | 2.568 / 1.394 | 3 | 3 | **3** | 1.351 / 1.111 |
| llama_3_2_1b | adopt_gepa | 4 | **4** | 2.465 / 1.475 | 3 | 3 | **3** | 1.477 / 1.238 |
| llama_3_2_1b | codex | 4 | **4** | 2.217 / 1.389 | 3 | 3 | **3** | 1.454 / 1.236 |
| llama_3_2_1b | adopt_codex | 4 | **4** | 2.395 / 1.384 | 3 | 3 | **3** | 1.375 / 1.146 |
| llama_3_2_1b | kernelagent | 4 | **4** | 1.815 / 1.138 | 2 | 2 | **2** | 0.644 / 0.584 |
| llama_3_2_1b | adopt_kernelagent | 4 | **4** | 2.344 / 1.344 | 3 | 3 | **3** | 1.323 / 1.100 |
| qwen2_vl_2b | openevolve | 4 | **4** | 0.763 / 1.606 | 6 | 6 | **6** | 1.163 / 1.266 |
| qwen2_vl_2b | adopt_openevolve | 4 | **4** | 0.901 / 1.666 | 5 | 5 | **5** | 1.293 / 1.297 |
| qwen2_vl_2b | gepa | 4 | **4** | 0.704 / 1.562 | 6 | 6 | **6** | 1.264 / 1.364 |
| qwen2_vl_2b | adopt_gepa | 4 | **4** | 0.982 / 1.588 | 5 | 5 | **5** | 1.361 / 1.383 |
| qwen2_vl_2b | codex | 4 | **4** | 0.902 / 1.517 | 6 | 6 | **6** | 1.118 / 1.171 |
| qwen2_vl_2b | adopt_codex | 4 | **4** | 0.812 / 1.551 | 5 | 5 | **5** | 1.286 / 1.334 |
| qwen2_vl_2b | kernelagent | 4 | **4** | 0.753 / 1.242 | 3 | 3 | **3** | 1.602 / 1.532 |
| qwen2_vl_2b | adopt_kernelagent | 4 | **4** | 0.763 / 1.574 | 5 | 5 | **5** | 1.153 / 1.227 |
| olmoe_1b_7b | openevolve | 4 | **4** | 2.082 / 1.189 | 3 | 3 | **3** | 1.565 / 1.100 |
| olmoe_1b_7b | adopt_openevolve | 4 | **4** | 2.228 / 1.277 | 3 | 3 | **2** | 1.603 / 1.121 |
| olmoe_1b_7b | gepa | 4 | **4** | 2.436 / 1.405 | 3 | 3 | **2** | 1.687 / 1.110 |
| olmoe_1b_7b | adopt_gepa | 4 | **4** | 2.269 / 1.332 | 3 | 3 | **3** | 1.661 / 1.179 |
| olmoe_1b_7b | codex | 4 | **4** | 2.144 / 1.273 | 3 | 3 | **3** | 1.592 / 1.160 |
| olmoe_1b_7b | adopt_codex | 4 | **4** | 2.416 / 1.347 | 3 | 3 | **3** | 1.543 / 1.065 |
| olmoe_1b_7b | kernelagent | 3 | **3** | 2.301 / 1.153 | 2 | 2 | **2** | 0.663 / 0.520 |
| olmoe_1b_7b | adopt_kernelagent | 4 | **4** | 2.392 / 1.324 | 3 | 3 | **3** | 1.603 / 1.091 |
| qwen3_5_4b | openevolve | 8 | **8** | 2.143 / 1.560 | 6 | 6 | **5** | 2.162 / 1.474 |
| qwen3_5_4b | adopt_openevolve | 8 | **8** | 2.497 / 1.770 | 6 | 6 | **5** | 1.684 / 1.121 |
| qwen3_5_4b | gepa | 8 | **8** | 2.222 / 1.537 | 6 | 5 | **4** | 1.551 / 1.083 |
| qwen3_5_4b | adopt_gepa | 8 | **8** | 2.404 / 1.667 | 6 | 6 | **6** | 1.663 / 1.141 |
| qwen3_5_4b | codex | 8 | **8** | 1.747 / 1.238 | 5 | 5 | **4** | 1.527 / 1.107 |
| qwen3_5_4b | adopt_codex | 8 | **8** | 2.198 / 1.561 | 6 | 6 | **5** | 1.576 / 1.084 |
| qwen3_5_4b | kernelagent | 7 | **7** | 1.776 / 1.232 | 4 | 4 | **4** | 1.303 / 0.928 |
| qwen3_5_4b | adopt_kernelagent | 8 | **8** | 1.761 / 1.267 | 6 | 6 | **6** | 1.572 / 1.120 |
| megafold | openevolve | 8 | **7** | 0.828 / 1.216 | 7 | 7 | **3** | 2.662 / 1.298 |
| megafold | adopt_openevolve | 7 | **7** | 0.904 / 1.312 | 7 | 7 | **4** | 2.565 / 1.369 |
| megafold | gepa | 8 | **7** | 0.839 / 1.227 | 7 | 7 | **4** | 2.801 / 1.630 |
| megafold | adopt_gepa | partial | | | | | | |
| megafold | codex | 8 | **7** | 0.878 / 1.095 | 7 | 7 | **2** | 2.044 / 0.993 |
| megafold | adopt_codex | not finished | | | | | | |
| megafold | kernelagent | 6 | **6** | 0.794 / 1.139 | 0 | 0 | **0** | — / — |
| megafold | adopt_kernelagent | 7 | **7** | 0.889 / 1.300 | 7 | 7 | **5** | 1.519 / 0.731 |

## Level 3: combinations

| model | agent | node | cases | Gate 2 model / Gate 3 | T3 × eager [95% CI] | peak memory ratio | eager step ms | combination step ms | whole-model compile × eager [95% CI] | combination × whole-model compile |
|---|---|---|---|---|---|---|---|---|---|---|
| convnextv2_tiny | openevolve | gh113 | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | passed / passed | 1.011 [1.005, 1.015] | 0.89 | 30.6 | 30.3 | 1.306 [1.298, 1.310] | 0.774 |
| convnextv2_tiny | adopt_openevolve | gh066 | — (none qualified) | — / — | — | — | 28.1 | — | 1.261 [1.249, 1.273] | — |
| convnextv2_tiny | gepa | gh152 | — (none qualified) | — / — | — | — | 29.3 | — | 1.219 [1.213, 1.235] | — |
| convnextv2_tiny | adopt_gepa | gh041 | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | passed / passed | 1.033 [1.024, 1.041] | 0.88 | 28.6 | 27.7 | 1.217 [1.207, 1.228] | 0.849 |
| convnextv2_tiny | codex | gh027 | — (none qualified) | — / — | — | — | 30.1 | — | 1.206 [1.200, 1.212] | — |
| convnextv2_tiny | adopt_codex | gh152 | — (none qualified) | — / — | — | — | 29.2 | — | 1.219 [1.215, 1.224] | — |
| convnextv2_tiny | kernelagent | gh027 | — (none qualified) | — / — | — | — | 29.7 | — | 1.159 [1.149, 1.172] | — |
| convnextv2_tiny | adopt_kernelagent | gh023 | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | passed / passed | 1.151 [1.080, 1.154] | 0.89 | 29.8 | 25.9 | 1.288 [1.283, 1.292] | 0.894 |
| dit_s_2 | openevolve | gh113 | `dit_s_2_dit_adaln_residual/blocks.residual`, `dit_s_2_dit_attention/blocks.attention`, `dit_s_2_dit_mlp/blocks.mlp` | passed / passed | 1.149 [1.147, 1.152] | 0.81 | 288.8 | 251.5 | 1.139 [1.137, 1.140] | 1.009 |
| dit_s_2 | adopt_openevolve | gh066 | `dit_s_2_dit_adaln_residual/blocks.residual`, `dit_s_2_dit_attention/blocks.attention`, `dit_s_2_dit_mlp/blocks.mlp` | passed / passed | 1.144 [1.142, 1.146] | 0.91 | 287.6 | 251.3 | 1.140 [1.138, 1.142] | 1.003 |
| dit_s_2 | gepa | gh027 | `dit_s_2_dit_adaln_residual/blocks.residual`, `dit_s_2_dit_attention/blocks.attention` | passed / passed | 1.136 [1.135, 1.137] | 0.91 | 289.3 | 254.6 | 1.137 [1.136, 1.137] | 0.999 |
| dit_s_2 | adopt_gepa | gh041 | `dit_s_2_dit_adaln_residual/blocks.residual`, `dit_s_2_dit_attention/blocks.attention` | passed / passed | 1.148 [1.146, 1.150] | 0.91 | 292.8 | 255.0 | 1.135 [1.133, 1.138] | 1.012 |
| dit_s_2 | codex | gh027 | `dit_s_2_dit_adaln_residual/blocks.residual`, `dit_s_2_dit_attention/blocks.attention` | passed / passed | 1.139 [1.137, 1.140] | 0.91 | 292.0 | 256.4 | 1.138 [1.137, 1.139] | 1.001 |
| dit_s_2 | adopt_codex | gh152 | `dit_s_2_dit_adaln_residual/blocks.residual`, `dit_s_2_dit_mlp/blocks.mlp` | passed / passed | 1.605 [1.603, 1.606] | 0.92 | 288.8 | 180.0 | 1.139 [1.137, 1.139] | 1.409 |
| dit_s_2 | kernelagent | gh027 | — (none qualified) | — / — | — | — | 292.0 | — | 1.137 [1.135, 1.140] | — |
| dit_s_2 | adopt_kernelagent | gh023 | `dit_s_2_dit_adaln_residual/blocks.residual`, `dit_s_2_dit_attention/blocks.attention`, `dit_s_2_dit_mlp/blocks.mlp` | passed / passed | 1.124 [1.123, 1.126] | 0.91 | 288.9 | 256.9 | 1.136 [1.133, 1.138] | 0.990 |
| torchrec_dlrm | openevolve | gh113 | — (none qualified) | — / — | — | — | 7.6 | — | 1.046 [1.035, 1.086] | — |
| torchrec_dlrm | adopt_openevolve | gh113 | — (none qualified) | — / — | — | — | 7.5 | — | 1.022 [1.011, 1.045] | — |
| torchrec_dlrm | gepa | gh027 | `torchrec_dlrm_dlrm_interaction/interaction` | passed / passed | 1.071 [1.052, 1.088] | 1.00 | 7.9 | 7.3 | 1.079 [1.061, 1.097] | 0.993 |
| torchrec_dlrm | adopt_gepa | gh041 | `torchrec_dlrm_dlrm_interaction/interaction` | passed / passed | 1.008 [1.003, 1.018] | 1.00 | 7.6 | 7.5 | 1.069 [1.063, 1.078] | 0.943 |
| torchrec_dlrm | codex | gh017 | — (none qualified) | — / — | — | — | 7.5 | — | 1.086 [1.080, 1.091] | — |
| torchrec_dlrm | adopt_codex | gh080 | — (none qualified) | — / — | — | — | 7.8 | — | 1.083 [1.069, 1.094] | — |
| torchrec_dlrm | adopt_kernelagent | gh080 | `torchrec_dlrm_dlrm_interaction/interaction` | passed / passed | 1.008 [1.000, 1.018] | 1.00 | 7.6 | 7.5 | 1.035 [1.025, 1.046] | 0.974 |
| qwen3_0_6b | openevolve | gh113 | `fused_add_rms_norm/residual_rmsnorm`, `qwen3_attention_block/attention_block`, `qwen3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.430 [1.419, 1.440] | 0.84 | 138.7 | 97.0 | 2.255 [2.229, 2.266] | 0.634 |
| qwen3_0_6b | adopt_openevolve | gh109 | `qwen3_attention_block/attention_block`, `qwen3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.494 [1.491, 1.499] | 0.85 | 132.0 | 88.3 | 2.097 [2.090, 2.104] | 0.712 |
| qwen3_0_6b | gepa | gh027 | `fused_add_rms_norm/residual_rmsnorm`, `qwen3_attention_block/attention_block`, `qwen3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.776 [1.773, 1.781] | 0.85 | 130.5 | 73.5 | 2.159 [2.153, 2.167] | 0.823 |
| qwen3_0_6b | adopt_gepa | gh041 | `fused_add_rms_norm/residual_rmsnorm`, `qwen3_attention_block/attention_block` | passed / passed | 1.446 [1.437, 1.456] | 0.88 | 127.4 | 88.1 | 2.073 [2.058, 2.092] | 0.698 |
| qwen3_0_6b | codex | gh152 | — (none qualified) | — / — | — | — | 144.5 | — | 2.101 [2.071, 2.137] | — |
| qwen3_0_6b | adopt_codex | gh152 | `fused_add_rms_norm/residual_rmsnorm` | passed / passed | 1.028 [1.022, 1.034] | 0.95 | 129.3 | 125.8 | 2.117 [2.105, 2.129] | 0.486 |
| qwen3_0_6b | kernelagent | gh152 | `qwen3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.070 [1.055, 1.093] | 0.96 | 144.1 | 134.7 | 2.112 [2.038, 2.185] | 0.507 |
| qwen3_0_6b | adopt_kernelagent | gh023 | `qwen3_attention_block/attention_block` | passed / passed | 1.260 [1.251, 1.264] | 0.93 | 129.4 | 102.7 | 2.007 [1.988, 2.030] | 0.628 |
| llama_3_2_1b | openevolve | gh113 | `llama3_attention_block/attention_block`, `llama3_residual_rmsnorm/residual_rmsnorm`, `llama3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.228 [1.224, 1.230] | 0.91 | 112.9 | 92.0 | 1.289 [1.286, 1.292] | 0.952 |
| llama_3_2_1b | adopt_openevolve | gh109 | `llama3_attention_block/attention_block`, `llama3_residual_rmsnorm/residual_rmsnorm`, `llama3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.212 [1.209, 1.215] | 0.91 | 111.8 | 92.3 | 1.281 [1.278, 1.285] | 0.946 |
| llama_3_2_1b | gepa | gh027 | `llama3_attention_block/attention_block`, `llama3_residual_rmsnorm/residual_rmsnorm`, `llama3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.204 [1.199, 1.208] | 0.90 | 113.2 | 94.0 | 1.272 [1.268, 1.276] | 0.946 |
| llama_3_2_1b | adopt_gepa | gh041 | `llama3_attention_block/attention_block`, `llama3_residual_rmsnorm/residual_rmsnorm`, `llama3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.213 [1.210, 1.216] | 0.91 | 113.8 | 93.8 | 1.277 [1.275, 1.283] | 0.949 |
| llama_3_2_1b | codex | gh027 | `llama3_attention_block/attention_block`, `llama3_residual_rmsnorm/residual_rmsnorm`, `llama3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.198 [1.196, 1.202] | 0.91 | 113.5 | 94.7 | 1.280 [1.278, 1.284] | 0.936 |
| llama_3_2_1b | adopt_codex | gh133 | `llama3_attention_block/attention_block`, `llama3_residual_rmsnorm/residual_rmsnorm` | passed / passed | 1.195 [1.191, 1.200] | 0.96 | 111.7 | 93.5 | 1.295 [1.291, 1.299] | 0.923 |
| llama_3_2_1b | kernelagent | gh027 | `llama3_residual_rmsnorm/residual_rmsnorm` | passed / passed | 1.092 [1.089, 1.094] | 0.95 | 113.5 | 103.9 | 1.281 [1.279, 1.283] | 0.852 |
| llama_3_2_1b | adopt_kernelagent | gh023 | `llama3_attention_block/attention_block`, `llama3_residual_rmsnorm/residual_rmsnorm`, `llama3_swiglu_mlp/swiglu_mlp` | passed / passed | 1.223 [1.215, 1.227] | 0.90 | 113.8 | 93.1 | 1.292 [1.284, 1.298] | 0.946 |
| qwen2_vl_2b | openevolve | gh152 | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn`, `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | passed / passed | 1.161 [1.151, 1.170] | 1.00 | 212.7 | 183.2 | 1.209 [1.198, 1.224] | 0.961 |
| qwen2_vl_2b | adopt_openevolve | gh109 | `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | passed / passed | 1.086 [1.075, 1.093] | 1.00 | 225.0 | 207.2 | 1.294 [1.288, 1.300] | 0.839 |
| qwen2_vl_2b | gepa | gh009 | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn`, `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | passed / passed | 1.245 [1.240, 1.250] | 1.00 | 215.2 | 172.9 | 1.300 [1.296, 1.303] | 0.958 |
| qwen2_vl_2b | adopt_gepa | gh041 | `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm`, `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | failed / passed | 1.138 [1.119, 1.147] | 1.00 | 199.7 | 175.4 | — | — |
| qwen2_vl_2b | codex | gh126 | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn`, `qwen2_vl_2b_text_mlp/model.language_model.layers.mlp`, `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm`, `qwen2_vl_2b_vision_attention/model.visual.blocks.attn`, `qwen2_vl_2b_vision_mlp/model.visual.blocks.mlp` | passed / passed | 1.335 [1.322, 1.369] | 1.00 | 215.9 | 161.8 | — | — |
| qwen2_vl_2b | adopt_codex | gh080 | `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm`, `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | passed / passed | 1.153 [1.142, 1.167] | 1.00 | 227.0 | 196.8 | 1.298 [1.286, 1.309] | 0.888 |
| qwen2_vl_2b | kernelagent | gh126 | `qwen2_vl_2b_text_mlp/model.language_model.layers.mlp`, `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm`, `qwen2_vl_2b_vision_mlp/model.visual.blocks.mlp` | passed / passed | 1.111 [1.099, 1.116] | 1.00 | 210.3 | 189.3 | — | — |
| qwen2_vl_2b | adopt_kernelagent | gh152 | `qwen2_vl_2b_text_mlp/model.language_model.layers.mlp`, `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm`, `qwen2_vl_2b_vision_attention/model.visual.blocks.attn`, `qwen2_vl_2b_vision_mlp/model.visual.blocks.mlp` | passed / passed | 1.288 [1.284, 1.290] | 1.00 | 230.6 | 179.1 | 1.357 [1.348, 1.359] | 0.949 |
| olmoe_1b_7b | openevolve | gh152 | `olmoe_attention_block/attention_block`, `olmoe_moe_experts/moe_experts`, `olmoe_residual_rmsnorm/residual_rmsnorm` | passed / passed | 1.364 [1.362, 1.400] | 1.00 | 260.2 | 190.8 | 1.330 [1.329, 1.366] | 1.025 |
| olmoe_1b_7b | adopt_openevolve | gh083 | `olmoe_attention_block/attention_block`, `olmoe_residual_rmsnorm/residual_rmsnorm` | passed / passed | 1.137 [1.135, 1.138] | 1.00 | 258.0 | 226.9 | 1.334 [1.332, 1.336] | 0.852 |
| olmoe_1b_7b | gepa | gh079 | `olmoe_attention_block/attention_block`, `olmoe_moe_experts/moe_experts` | passed / failed | 1.298 [1.256, 1.334] | 1.00 | 262.8 | 202.5 | 1.351 [1.335, 1.389] | 0.961 |
| olmoe_1b_7b | adopt_gepa | gh041 | `olmoe_attention_block/attention_block`, `olmoe_moe_experts/moe_experts`, `olmoe_residual_rmsnorm/residual_rmsnorm` | passed / passed | 1.396 [1.387, 1.425] | 1.00 | 263.0 | 188.4 | 1.344 [1.334, 1.373] | 1.039 |
| olmoe_1b_7b | codex | gh017 | `olmoe_attention_block/attention_block`, `olmoe_moe_experts/moe_experts`, `olmoe_residual_rmsnorm/residual_rmsnorm` | passed / passed | 1.358 [1.355, 1.399] | 1.00 | 260.6 | 191.9 | 1.333 [1.329, 1.373] | 1.019 |
| olmoe_1b_7b | adopt_codex | gh023 | `olmoe_attention_block/attention_block`, `olmoe_moe_experts/moe_experts`, `olmoe_residual_rmsnorm/residual_rmsnorm` | passed / passed | 1.300 [1.266, 1.310] | 1.00 | 259.9 | 199.8 | 1.328 [1.326, 1.332] | 0.979 |
| olmoe_1b_7b | kernelagent | gh017 | `olmoe_residual_rmsnorm/residual_rmsnorm` | passed / passed | 1.042 [1.039, 1.063] | 1.00 | 260.5 | 250.0 | 1.337 [1.331, 1.366] | 0.780 |
| olmoe_1b_7b | adopt_kernelagent | gh151 | `olmoe_attention_block/attention_block`, `olmoe_moe_experts/moe_experts`, `olmoe_residual_rmsnorm/residual_rmsnorm` | passed / passed | 1.329 [1.328, 1.330] | 1.00 | 254.7 | 191.6 | 1.341 [1.340, 1.342] | 0.991 |
| qwen3_5_4b | openevolve | gh011 | `qwen3_5_attention_block/attention_block`, `qwen3_5_gated_delta_rule/gated_delta_rule`, `qwen3_5_residual_rmsnorm/residual_rmsnorm` | passed / passed | 9.616 [9.371, 9.859] | 0.73 | 2894.6 | 301.0 | 2.013 [1.962, 2.062] | 4.777 |
| qwen3_5_4b | adopt_openevolve | gh011 | `qwen3_5_gated_delta_rule/gated_delta_rule` | passed / passed | 1.834 [1.820, 1.848] | 1.30 | 2522.5 | 1375.2 | 1.806 [1.799, 1.810] | 1.016 |
| qwen3_5_4b | gepa | gh011 | `qwen3_5_attention_block/attention_block` | passed / passed | 1.029 [1.024, 1.032] | 0.99 | 2672.7 | 2597.7 | 2.071 [1.929, 2.085] | 0.497 |
| qwen3_5_4b | adopt_gepa | gh006 | `qwen3_5_gated_delta_rule/gated_delta_rule` | passed / passed | 1.836 [1.766, 1.936] | 1.30 | 2895.5 | 1577.3 | 1.967 [1.917, 2.119] | 0.933 |
| qwen3_5_4b | codex | gh009 | `qwen3_5_gdn_norm_out/gdn_norm_out` | passed / passed | 1.010 [1.001, 1.016] | 0.96 | 2381.7 | 2358.3 | 2.149 [2.105, 2.162] | 0.470 |
| qwen3_5_4b | adopt_codex | gh009 | `qwen3_5_gated_delta_rule/gated_delta_rule`, `qwen3_5_gdn_norm_out/gdn_norm_out` | failed / passed | — (OOM) | — | 2593.4 | — | 1.991 [1.980, 2.024] | — |
| qwen3_5_4b | kernelagent | gh016 | `qwen3_5_gated_delta_rule/gated_delta_rule`, `qwen3_5_residual_rmsnorm/residual_rmsnorm`, `qwen3_5_swiglu_mlp/swiglu_mlp` | passed / passed | 4.235 [4.214, 4.313] | 0.77 | 2438.1 | 575.7 | 2.117 [2.104, 2.157] | 2.001 |
| qwen3_5_4b | adopt_kernelagent | gh052 | `qwen3_5_gated_delta_rule/gated_delta_rule`, `qwen3_5_gdn_in_proj/gdn_in_proj`, `qwen3_5_gdn_norm_out/gdn_norm_out`, `qwen3_5_residual_rmsnorm/residual_rmsnorm`, `qwen3_5_swiglu_mlp/swiglu_mlp` | passed / passed | 1.959 [1.928, 1.981] | 1.22 | 2693.8 | 1375.0 | 2.016 [1.999, 2.036] | 0.972 |
| megafold | openevolve | gh118 | `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending`, `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting`, `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | passed / not_applicable | 1.061 [1.056, 1.067] | 1.00 | 13281.8 | 12512.7 | 0.965 [0.956, 0.975] | 1.100 |
| megafold | adopt_openevolve | gh118 | `megafold_msa_pair_weighted_averaging/msa_module.layers.0`, `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending`, `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | passed / not_applicable | 1.018 [1.012, 1.024] | 1.00 | 13065.6 | 12836.2 | 0.979 [0.965, 0.993] | 1.039 |
| megafold | gepa | gh118 | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend`, `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending` | passed / not_applicable | 1.012 [1.008, 1.016] | 1.00 | 13035.2 | 12882.8 | 0.954 [0.947, 0.962] | 1.060 |
| megafold | codex | gh016 | — (none qualified) | — / — | — | — | 12695.3 | — | — (compile failed) | — |
| megafold | kernelagent | gh016 | — (none qualified) | — / — | — | — | 12989.9 | — | — (compile failed) | — |
| megafold | adopt_kernelagent | gh151 | `megafold_msa_pair_weighted_averaging/msa_module.layers.0`, `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting`, `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | failed / not_applicable | 1.077 [1.070, 1.084] | 1.00 | 13038.6 | 12110.7 | 0.964 [0.959, 0.968] | 1.117 |

## Why programs were not accepted

Each submitted program counted once, at the first check it failed.

| agent | level | submitted | accepted | violation | not executable | Gate 1 | Gate 2 operator | Gate 2 model | Gate 3 |
|---|---|---|---|---|---|---|---|---|---|
| openevolve | L1 | 36 | 35 | 0 | 1 | 0 | 0 | 0 | 0 |
| openevolve | L2 | 35 | 29 | 0 | 0 | 0 | 0 | 6 | 0 |
| adopt_openevolve | L1 | 34 | 34 | 0 | 0 | 0 | 0 | 0 | 0 |
| adopt_openevolve | L2 | 34 | 28 | 0 | 0 | 0 | 0 | 5 | 1 |
| gepa | L1 | 36 | 35 | 0 | 0 | 1 | 0 | 0 | 0 |
| gepa | L2 | 35 | 27 | 0 | 1 | 0 | 1 | 5 | 1 |
| adopt_gepa | L1 | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 0 |
| adopt_gepa | L2 | 27 | 25 | 0 | 0 | 1 | 0 | 1 | 0 |
| codex | L1 | 36 | 35 | 0 | 0 | 1 | 0 | 0 | 0 |
| codex | L2 | 34 | 26 | 0 | 0 | 1 | 0 | 7 | 0 |
| adopt_codex | L1 | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 0 |
| adopt_codex | L2 | 27 | 24 | 0 | 0 | 0 | 0 | 3 | 0 |
| kernelagent | L1 | 30 | 30 | 0 | 0 | 0 | 0 | 0 | 0 |
| kernelagent | L2 | 18 | 17 | 0 | 0 | 0 | 0 | 1 | 0 |
| adopt_kernelagent | L1 | 34 | 34 | 0 | 0 | 0 | 0 | 0 | 0 |
| adopt_kernelagent | L2 | 34 | 32 | 0 | 0 | 0 | 0 | 2 | 0 |

| model | agent | case | L | verdict | detail |
|---|---|---|---|---|---|
| dit_s_2 | gepa | `dit_s_2_dit_mlp/blocks.mlp` | 2 | rejected at gate2_operator |  |
| dit_s_2 | adopt_gepa | `dit_s_2_dit_mlp/blocks.mlp` | 2 | rejected at gate1_payloads |  |
| dit_s_2 | kernelagent | `dit_s_2_dit_adaln_residual/blocks.residual` | 2 | no submission |  |
| torchrec_dlrm | adopt_openevolve | `embedding_bag/tables` | 1 | no submission | compiler seed failed; the case was not searched |
| torchrec_dlrm | adopt_gepa | `embedding_bag/tables` | 1 | no submission |  |
| torchrec_dlrm | adopt_codex | `embedding_bag/tables` | 1 | no submission | compiler seed failed; the case was not searched |
| torchrec_dlrm | adopt_kernelagent | `embedding_bag/tables` | 1 | no submission | compiler seed failed; the case was not searched |
| qwen3_0_6b | openevolve | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model |  |
| qwen3_0_6b | adopt_openevolve | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model |  |
| qwen3_0_6b | gepa | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model |  |
| qwen3_0_6b | adopt_gepa | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model |  |
| qwen3_0_6b | codex | `qwen3_attention_block/attention_block` | 2 | rejected at gate2_model |  |
| qwen3_0_6b | codex | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model |  |
| qwen3_0_6b | adopt_codex | `qwen3_attention_block/attention_block` | 2 | rejected at gate2_model |  |
| qwen3_0_6b | adopt_codex | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model |  |
| qwen3_0_6b | kernelagent | `qwen3_attention_block/attention_block` | 2 | no submission |  |
| qwen3_0_6b | kernelagent | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model |  |
| qwen3_0_6b | kernelagent | `rope/rope` | 1 | no submission |  |
| llama_3_2_1b | kernelagent | `llama3_attention_block/attention_block` | 2 | no submission |  |
| qwen2_vl_2b | adopt_openevolve | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn` | 2 | no submission | compiler seed failed; the case was not searched |
| qwen2_vl_2b | adopt_gepa | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn` | 2 | no submission |  |
| qwen2_vl_2b | adopt_codex | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn` | 2 | no submission | compiler seed failed; the case was not searched |
| qwen2_vl_2b | kernelagent | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn` | 2 | no submission |  |
| qwen2_vl_2b | kernelagent | `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | 2 | no submission |  |
| qwen2_vl_2b | kernelagent | `qwen2_vl_2b_vision_residual_layernorm/model.visual.blocks.norm2` | 2 | no submission |  |
| qwen2_vl_2b | adopt_kernelagent | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn` | 2 | no submission | compiler seed failed; the case was not searched |
| olmoe_1b_7b | adopt_openevolve | `olmoe_moe_experts/moe_experts` | 2 | rejected at gate3 |  |
| olmoe_1b_7b | gepa | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | rejected at gate3 |  |
| olmoe_1b_7b | kernelagent | `olmoe_attention_block/attention_block` | 2 | no submission |  |
| qwen3_5_4b | openevolve | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model |  |
| qwen3_5_4b | adopt_openevolve | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model |  |
| qwen3_5_4b | gepa | `qwen3_5_gated_delta_rule/gated_delta_rule` | 2 | not executable | CompilationError: at 23:16: |
| qwen3_5_4b | gepa | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model |  |
| qwen3_5_4b | codex | `qwen3_5_gated_delta_rule/gated_delta_rule` | 2 | no submission |  |
| qwen3_5_4b | codex | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model |  |
| qwen3_5_4b | adopt_codex | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model |  |
| qwen3_5_4b | kernelagent | `partial_rope/partial_rope` | 1 | no submission | generation failed |
| qwen3_5_4b | kernelagent | `qwen3_5_attention_block/attention_block` | 2 | no submission | generation failed |
| qwen3_5_4b | kernelagent | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | no submission | generation failed |
| megafold | openevolve | `layernorm/pairformer.layers.0.1.fn.to_attn_bias` | 1 | not executable | NotImplementedError: layernorm_forward_with_saved is not implemented yet |
| megafold | openevolve | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend` | 2 | rejected at gate2_model |  |
| megafold | openevolve | `megafold_msa_pair_weighted_averaging/msa_module.layers.0` | 2 | rejected at gate2_model |  |
| megafold | openevolve | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model |  |
| megafold | openevolve | `megafold_triangle_multiplication_incoming/msa_module.layers.0.tri_mult_incoming` | 2 | rejected at gate2_model |  |
| megafold | adopt_openevolve | `layernorm/pairformer.layers.0.1.fn.to_attn_bias` | 1 | no submission | compiler seed failed; the case was not searched |
| megafold | adopt_openevolve | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model |  |
| megafold | adopt_openevolve | `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting` | 2 | rejected at gate2_model |  |
| megafold | adopt_openevolve | `megafold_triangle_multiplication_incoming/msa_module.layers.0.tri_mult_incoming` | 2 | rejected at gate2_model |  |
| megafold | gepa | `layernorm/pairformer.layers.0.1.fn.to_attn_bias` | 1 | rejected at gate1_payloads |  |
| megafold | gepa | `megafold_msa_pair_weighted_averaging/msa_module.layers.0` | 2 | rejected at gate2_model |  |
| megafold | gepa | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model |  |
| megafold | gepa | `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting` | 2 | rejected at gate2_model |  |
| megafold | codex | `layernorm/pairformer.layers.0.1.fn.to_attn_bias` | 1 | rejected at gate1_payloads |  |
| megafold | codex | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend` | 2 | rejected at gate1_payloads |  |
| megafold | codex | `megafold_msa_pair_weighted_averaging/msa_module.layers.0` | 2 | rejected at gate2_model |  |
| megafold | codex | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model |  |
| megafold | codex | `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting` | 2 | rejected at gate2_model |  |
| megafold | codex | `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | 2 | rejected at gate2_model |  |
| megafold | kernelagent | `layernorm/pairformer.layers.0.1.fn.to_attn_bias` | 1 | no submission | |
| megafold | kernelagent | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend` | 2 | no submission | |
| megafold | kernelagent | `megafold_msa_pair_weighted_averaging/msa_module.layers.0` | 2 | no submission | |
| megafold | kernelagent | `megafold_transition/msa_module.layers.0` | 2 | no submission | |
| megafold | kernelagent | `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending` | 2 | no submission | |
| megafold | kernelagent | `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting` | 2 | no submission | |
| megafold | kernelagent | `megafold_triangle_multiplication_incoming/msa_module.layers.0.tri_mult_incoming` | 2 | no submission | |
| megafold | kernelagent | `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | 2 | no submission | |
| megafold | kernelagent | `swiglu/msa_module.layers.0.2.ff` | 1 | no submission | |
| megafold | adopt_kernelagent | `layernorm/pairformer.layers.0.1.fn.to_attn_bias` | 1 | no submission | compiler seed failed; the case was not searched |
| megafold | adopt_kernelagent | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend` | 2 | rejected at gate2_model |  |
| megafold | adopt_kernelagent | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model |  |

## Per case

Every submitted program, accepted or not: an executable program is timed whatever its verdict. T2 is the operator-level speedup on the recorded calls; T3 is the whole training step with only that site replaced (Level 2 cases only). "●" marks the members of the combination. `summary/cases.csv` has the same rows with forward/backward splits, the interval bounds as numbers and the CUDA-graph replay.

### convnextv2_tiny

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| openevolve | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | 2 | accepted | 1.058 [1.054, 1.062] | 0.999 [0.995, 1.002] | 9.47 / 10.02 / 9.48 | 1.011 [1.005, 1.015] | 30.3 | 0.89 | ● |
| openevolve | `convnextv2_tiny_dwconv_layernorm/convnextv2.encoder.stages.2.layers` | 2 | accepted | 0.610 [0.605, 0.613] | 1.137 [1.129, 1.145] | 4.08 / 2.49 / 4.72 | 0.947 [0.944, 0.954] | 32.4 | 1.00 |  |
| openevolve | `gelu/convnextv2.encoder.stages.2.layers.act` | 1 | accepted | 0.408 [0.403, 0.414] | 1.714 [1.686, 1.736] | 1.32 / 0.54 / 2.26 | — | — | — |  |
| openevolve | `grn/convnextv2.encoder.stages.0.layers.grn` | 1 | accepted | 4.217 [4.163, 4.281] | 1.090 [1.074, 1.116] | 1.03 / 4.34 / 1.15 | — | — | — |  |
| openevolve | `layernorm/convnextv2.encoder.stages.2.layers.layernorm` | 1 | accepted | 0.398 [0.394, 0.404] | 1.218 [1.207, 1.232] | 2.73 / 1.09 / 3.27 | — | — | — |  |
| adopt_openevolve | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | 2 | accepted | 1.199 [1.179, 1.221] | 1.159 [1.151, 1.171] | 8.01 / 9.60 / 9.23 | 1.010 [0.998, 1.021] | 27.8 | 0.88 |  |
| adopt_openevolve | `convnextv2_tiny_dwconv_layernorm/convnextv2.encoder.stages.2.layers` | 2 | accepted | 0.593 [0.588, 0.604] | 1.126 [1.120, 1.135] | 4.09 / 2.43 / 4.64 | 0.933 [0.926, 0.942] | 30.2 | 1.00 |  |
| adopt_openevolve | `gelu/convnextv2.encoder.stages.2.layers.act` | 1 | accepted | 0.488 [0.474, 0.499] | 2.093 [2.052, 2.129] | 1.06 / 0.52 / 2.21 | — | — | — |  |
| adopt_openevolve | `grn/convnextv2.encoder.stages.0.layers.grn` | 1 | accepted | 4.634 [4.592, 4.678] | 1.228 [1.219, 1.243] | 0.94 / 4.34 / 1.14 | — | — | — |  |
| adopt_openevolve | `layernorm/convnextv2.encoder.stages.2.layers.layernorm` | 1 | accepted | 0.435 [0.430, 0.442] | 1.423 [1.408, 1.435] | 2.32 / 1.01 / 3.17 | — | — | — |  |
| gepa | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | 2 | accepted | 1.090 [1.084, 1.095] | 1.035 [1.032, 1.036] | 9.25 / 10.07 / 9.65 | 0.998 [0.995, 1.004] | 29.4 | 0.89 |  |
| gepa | `convnextv2_tiny_dwconv_layernorm/convnextv2.encoder.stages.2.layers` | 2 | accepted | 0.739 [0.731, 0.749] | 1.398 [1.389, 1.406] | 3.33 / 2.46 / 4.68 | 0.933 [0.929, 0.938] | 31.4 | 1.00 |  |
| gepa | `gelu/convnextv2.encoder.stages.2.layers.act` | 1 | accepted | 0.315 [0.306, 0.323] | 1.527 [1.501, 1.551] | 1.39 / 0.44 / 2.19 | — | — | — |  |
| gepa | `grn/convnextv2.encoder.stages.0.layers.grn` | 1 | accepted | 4.905 [4.867, 4.972] | 1.280 [1.253, 1.296] | 0.89 / 4.35 / 1.17 | — | — | — |  |
| gepa | `layernorm/convnextv2.encoder.stages.2.layers.layernorm` | 1 | accepted | 0.374 [0.369, 0.380] | 1.232 [1.219, 1.239] | 2.62 / 0.98 / 3.25 | — | — | — |  |
| adopt_gepa | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | 2 | accepted | 1.226 [1.198, 1.232] | 1.177 [1.164, 1.191] | 8.09 / 9.92 / 9.61 | 1.033 [1.024, 1.041] | 27.7 | 0.88 | ● |
| adopt_gepa | `convnextv2_tiny_dwconv_layernorm/convnextv2.encoder.stages.2.layers` | 2 | accepted | 0.756 [0.745, 0.764] | 1.282 [1.271, 1.292] | 3.66 / 2.76 / 4.78 | 0.898 [0.888, 0.904] | 31.9 | 1.00 |  |
| adopt_gepa | `gelu/convnextv2.encoder.stages.2.layers.act` | 1 | accepted | 0.684 [0.674, 0.696] | 1.984 [1.939, 2.034] | 1.22 / 0.84 / 2.43 | — | — | — |  |
| adopt_gepa | `grn/convnextv2.encoder.stages.0.layers.grn` | 1 | accepted | 3.998 [3.964, 4.018] | 1.086 [1.052, 1.108] | 1.09 / 4.36 / 1.20 | — | — | — |  |
| adopt_gepa | `layernorm/convnextv2.encoder.stages.2.layers.layernorm` | 1 | accepted | 0.516 [0.493, 0.523] | 1.409 [1.385, 1.430] | 2.44 / 1.26 / 3.46 | — | — | — |  |
| codex | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | 2 | accepted | 1.065 [1.058, 1.070] | 1.001 [0.996, 1.005] | 10.07 / 10.73 / 10.08 | 0.984 [0.980, 0.989] | 30.6 | 0.94 |  |
| codex | `convnextv2_tiny_dwconv_layernorm/convnextv2.encoder.stages.2.layers` | 2 | accepted | 0.816 [0.811, 0.821] | 1.368 [1.359, 1.371] | 3.65 / 2.98 / 5.00 | 0.937 [0.935, 0.941] | 32.2 | 1.00 |  |
| codex | `gelu/convnextv2.encoder.stages.2.layers.act` | 1 | accepted | 0.632 [0.622, 0.643] | 1.695 [1.678, 1.726] | 1.43 / 0.91 / 2.47 | — | — | — |  |
| codex | `grn/convnextv2.encoder.stages.0.layers.grn` | 1 | accepted | 3.539 [3.483, 3.581] | 0.999 [0.991, 1.020] | 1.23 / 4.34 / 1.24 | — | — | — |  |
| codex | `layernorm/convnextv2.encoder.stages.2.layers.layernorm` | 1 | accepted | 0.501 [0.495, 0.506] | 1.269 [1.253, 1.283] | 2.82 / 1.41 / 3.54 | — | — | — |  |
| adopt_codex | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | 2 | accepted | 1.040 [1.037, 1.044] | 0.994 [0.992, 0.997] | 9.70 / 10.09 / 9.60 | 0.991 [0.989, 0.995] | 29.4 | 0.88 |  |
| adopt_codex | `convnextv2_tiny_dwconv_layernorm/convnextv2.encoder.stages.2.layers` | 2 | accepted | 0.606 [0.601, 0.610] | 1.133 [1.124, 1.140] | 4.05 / 2.45 / 4.60 | 0.927 [0.926, 0.932] | 31.4 | 1.00 |  |
| adopt_codex | `gelu/convnextv2.encoder.stages.2.layers.act` | 1 | accepted | 0.368 [0.362, 0.376] | 1.674 [1.659, 1.694] | 1.35 / 0.50 / 2.27 | — | — | — |  |
| adopt_codex | `grn/convnextv2.encoder.stages.0.layers.grn` | 1 | accepted | 4.405 [4.374, 4.420] | 1.119 [1.112, 1.129] | 0.99 / 4.35 / 1.13 | — | — | — |  |
| adopt_codex | `layernorm/convnextv2.encoder.stages.2.layers.layernorm` | 1 | accepted | 0.380 [0.374, 0.384] | 1.268 [1.254, 1.277] | 2.56 / 0.97 / 3.24 | — | — | — |  |
| kernelagent | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | 2 | accepted | 1.139 [1.133, 1.143] | 1.075 [1.070, 1.077] | 9.35 / 10.65 / 10.05 | 0.964 [0.960, 0.967] | 30.9 | 0.94 |  |
| kernelagent | `convnextv2_tiny_dwconv_layernorm/convnextv2.encoder.stages.2.layers` | 2 | accepted | 0.872 [0.867, 0.879] | 1.428 [1.419, 1.436] | 3.52 / 3.07 / 5.10 | 0.932 [0.928, 0.936] | 31.9 | 1.01 |  |
| kernelagent | `gelu/convnextv2.encoder.stages.2.layers.act` | 1 | accepted | 0.525 [0.519, 0.529] | 1.431 [1.414, 1.445] | 1.79 / 0.94 / 2.57 | — | — | — |  |
| kernelagent | `grn/convnextv2.encoder.stages.0.layers.grn` | 1 | accepted | 3.583 [3.522, 3.613] | 1.012 [1.001, 1.018] | 1.21 / 4.34 / 1.25 | — | — | — |  |
| kernelagent | `layernorm/convnextv2.encoder.stages.2.layers.layernorm` | 1 | accepted | 0.428 [0.424, 0.430] | 1.109 [1.098, 1.116] | 3.31 / 1.42 / 3.66 | — | — | — |  |
| adopt_kernelagent | `convnextv2_tiny_convnext_mlp/convnextv2.encoder.stages.2.layers` | 2 | accepted | 1.956 [1.934, 2.092] | 1.865 [1.854, 1.876] | 5.12 / 10.02 / 9.39 | 1.151 [1.080, 1.154] | 25.9 | 0.89 | ● |
| adopt_kernelagent | `convnextv2_tiny_dwconv_layernorm/convnextv2.encoder.stages.2.layers` | 2 | accepted | 0.607 [0.559, 0.613] | 1.117 [1.110, 1.123] | 4.06 / 2.46 / 4.53 | 0.918 [0.868, 0.920] | 32.4 | 1.00 |  |
| adopt_kernelagent | `gelu/convnextv2.encoder.stages.2.layers.act` | 1 | accepted | 0.325 [0.292, 0.335] | 1.461 [1.321, 1.495] | 1.41 / 0.46 / 2.15 | — | — | — |  |
| adopt_kernelagent | `grn/convnextv2.encoder.stages.0.layers.grn` | 1 | accepted | 3.905 [3.130, 3.996] | 0.992 [0.694, 1.028] | 1.11 / 4.35 / 1.13 | — | — | — |  |
| adopt_kernelagent | `layernorm/convnextv2.encoder.stages.2.layers.layernorm` | 1 | accepted | 0.379 [0.350, 0.386] | 1.231 [1.220, 1.243] | 2.57 / 0.98 / 3.15 | — | — | — |  |

### dit_s_2

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| openevolve | `dit_s_2_dit_adaln_residual/blocks.residual` | 2 | accepted | 4.880 [4.868, 4.888] | 1.580 [1.578, 1.582] | 7.34 / 35.81 / 11.58 | 1.112 [1.110, 1.113] | 259.8 | 0.91 | ● |
| openevolve | `dit_s_2_dit_attention/blocks.attention` | 2 | accepted | 1.070 [1.065, 1.074] | 1.006 [1.003, 1.009] | 107.07 / 114.53 / 107.94 | 1.027 [1.026, 1.029] | 281.2 | 1.00 | ● |
| openevolve | `dit_s_2_dit_mlp/blocks.mlp` | 2 | accepted | 1.009 [1.007, 1.010] | 0.997 [0.996, 0.999] | 130.88 / 132.01 / 130.40 | 1.003 [1.002, 1.004] | 287.8 | 0.90 | ● |
| adopt_openevolve | `dit_s_2_dit_adaln_residual/blocks.residual` | 2 | accepted | 4.477 [4.465, 4.481] | 1.349 [1.346, 1.349] | 7.97 / 35.67 / 10.73 | 1.110 [1.107, 1.112] | 259.0 | 0.91 | ● |
| adopt_openevolve | `dit_s_2_dit_attention/blocks.attention` | 2 | accepted | 1.074 [1.071, 1.076] | 1.007 [1.005, 1.009] | 106.20 / 114.06 / 107.32 | 1.028 [1.026, 1.029] | 279.7 | 1.00 | ● |
| adopt_openevolve | `dit_s_2_dit_mlp/blocks.mlp` | 2 | accepted | 1.012 [1.010, 1.014] | 1.000 [0.996, 1.002] | 129.53 / 131.04 / 129.75 | 1.003 [1.001, 1.005] | 286.6 | 1.00 | ● |
| gepa | `dit_s_2_dit_adaln_residual/blocks.residual` | 2 | accepted | 4.326 [4.322, 4.332] | 1.298 [1.298, 1.299] | 8.30 / 35.92 / 10.77 | 1.105 [1.104, 1.106] | 261.7 | 0.91 | ● |
| gepa | `dit_s_2_dit_attention/blocks.attention` | 2 | accepted | 1.073 [1.070, 1.075] | 1.010 [1.007, 1.013] | 107.51 / 115.31 / 108.64 | 1.022 [1.021, 1.023] | 283.0 | 1.00 | ● |
| gepa | `dit_s_2_dit_mlp/blocks.mlp` | 2 | rejected at gate2_operator | 2.752 [2.749, 2.759] | 2.715 [2.709, 2.721] | 47.98 / 132.05 / 130.39 | 1.397 [1.394, 1.398] | 207.1 | 0.95 |  |
| adopt_gepa | `dit_s_2_dit_adaln_residual/blocks.residual` | 2 | accepted | 4.260 [4.254, 4.266] | 1.278 [1.277, 1.279] | 8.43 / 35.93 / 10.76 | 1.105 [1.103, 1.107] | 264.9 | 0.91 | ● |
| adopt_gepa | `dit_s_2_dit_attention/blocks.attention` | 2 | accepted | 1.091 [1.087, 1.094] | 1.027 [1.022, 1.029] | 106.50 / 116.17 / 109.67 | 1.032 [1.030, 1.034] | 283.6 | 1.00 | ● |
| adopt_gepa | `dit_s_2_dit_mlp/blocks.mlp` | 2 | rejected at gate1_payloads | 2.900 [2.895, 2.943] | 2.873 [2.868, 2.885] | 46.02 / 133.46 / 132.29 | 1.407 [1.406, 1.411] | 208.0 | 0.91 |  |
| codex | `dit_s_2_dit_adaln_residual/blocks.residual` | 2 | accepted | 3.946 [3.935, 3.958] | 1.253 [1.248, 1.258] | 9.12 / 35.99 / 11.55 | 1.110 [1.109, 1.111] | 263.1 | 0.91 | ● |
| codex | `dit_s_2_dit_attention/blocks.attention` | 2 | accepted | 1.062 [1.060, 1.065] | 1.000 [0.997, 1.002] | 109.11 / 115.85 / 109.15 | 1.025 [1.024, 1.026] | 284.9 | 1.00 | ● |
| codex | `dit_s_2_dit_mlp/blocks.mlp` | 2 | accepted | 0.751 [0.750, 0.753] | 0.739 [0.738, 0.740] | 177.45 / 133.30 / 131.70 | 0.876 [0.875, 0.876] | 333.4 | 1.00 |  |
| adopt_codex | `dit_s_2_dit_adaln_residual/blocks.residual` | 2 | accepted | 4.372 [4.369, 4.376] | 1.419 [1.418, 1.420] | 8.17 / 35.70 / 11.59 | 1.110 [1.109, 1.111] | 260.2 | 0.91 | ● |
| adopt_codex | `dit_s_2_dit_attention/blocks.attention` | 2 | accepted | 0.938 [0.936, 0.940] | 0.883 [0.880, 0.884] | 122.28 / 114.66 / 108.01 | 0.971 [0.971, 0.972] | 297.4 | 1.00 |  |
| adopt_codex | `dit_s_2_dit_mlp/blocks.mlp` | 2 | accepted | 2.669 [2.667, 2.678] | 2.644 [2.632, 2.652] | 49.43 / 131.95 / 130.51 | 1.396 [1.394, 1.397] | 206.9 | 1.01 | ● |
| kernelagent | `dit_s_2_dit_attention/blocks.attention` | 2 | accepted | 0.734 [0.733, 0.737] | 0.689 [0.688, 0.693] | 157.72 / 115.79 / 108.75 | 0.871 [0.870, 0.873] | 335.2 | 1.00 |  |
| kernelagent | `dit_s_2_dit_mlp/blocks.mlp` | 2 | accepted | 0.794 [0.792, 0.797] | 0.784 [0.782, 0.787] | 168.03 / 133.45 / 131.75 | 0.890 [0.889, 0.892] | 328.0 | 1.00 |  |
| adopt_kernelagent | `dit_s_2_dit_adaln_residual/blocks.residual` | 2 | accepted | 2.877 [2.872, 2.882] | 0.936 [0.935, 0.947] | 12.49 / 35.92 / 11.60 | 1.093 [1.092, 1.095] | 264.3 | 0.91 | ● |
| adopt_kernelagent | `dit_s_2_dit_attention/blocks.attention` | 2 | accepted | 1.061 [1.056, 1.066] | 0.999 [0.994, 1.004] | 108.18 / 114.80 / 108.06 | 1.027 [1.025, 1.028] | 281.4 | 1.00 | ● |
| adopt_kernelagent | `dit_s_2_dit_mlp/blocks.mlp` | 2 | accepted | 1.010 [1.005, 1.014] | 0.998 [0.993, 1.003] | 130.39 / 131.70 / 130.06 | 1.002 [1.000, 1.004] | 288.3 | 1.00 | ● |

### torchrec_dlrm

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| openevolve | `embedding_bag/tables` | 1 | accepted | 0.832 [0.827, 0.838] | 2.247 [2.229, 2.257] | 4.31 / 3.58 / 9.68 | — | — | — |  |
| openevolve | `torchrec_dlrm_dlrm_interaction/interaction` | 2 | accepted | 3.526 [2.940, 3.697] | 3.764 [3.710, 3.783] | 0.17 / 0.58 / 0.62 | 0.994 [0.984, 1.030] | 7.7 | 1.00 |  |
| adopt_openevolve | `torchrec_dlrm_dlrm_interaction/interaction` | 2 | accepted | 1.125 [1.107, 1.131] | 1.227 [1.204, 1.240] | 0.53 / 0.60 / 0.64 | 0.955 [0.939, 0.985] | 7.9 | 1.00 |  |
| gepa | `embedding_bag/tables` | 1 | accepted | 0.923 [0.912, 0.930] | 2.408 [2.389, 2.425] | 3.75 / 3.46 / 9.42 | — | — | — |  |
| gepa | `torchrec_dlrm_dlrm_interaction/interaction` | 2 | accepted | 3.189 [2.930, 3.459] | 3.665 [3.640, 3.756] | 0.18 / 0.58 / 0.59 | 1.071 [1.052, 1.088] | 7.3 | 1.00 | ● |
| adopt_gepa | `torchrec_dlrm_dlrm_interaction/interaction` | 2 | accepted | 3.255 [3.020, 3.514] | 3.726 [3.464, 3.980] | 0.19 / 0.62 / 0.62 | 1.008 [1.003, 1.018] | 7.5 | 1.00 | ● |
| codex | `embedding_bag/tables` | 1 | accepted | 1.065 [1.058, 1.072] | 2.271 [2.259, 2.285] | 4.57 / 4.87 / 10.64 | — | — | — |  |
| codex | `torchrec_dlrm_dlrm_interaction/interaction` | 2 | accepted | 3.120 [2.733, 3.438] | 3.497 [3.454, 3.584] | 0.20 / 0.63 / 0.65 | 1.000 [0.991, 1.008] | 7.5 | 1.00 |  |
| adopt_codex | `torchrec_dlrm_dlrm_interaction/interaction` | 2 | accepted | 3.284 [3.110, 3.620] | 4.075 [4.056, 4.072] | 0.19 / 0.63 / 0.62 | 1.001 [0.978, 1.015] | 7.8 | 1.00 |  |
| adopt_kernelagent | `torchrec_dlrm_dlrm_interaction/interaction` | 2 | accepted | 3.052 [3.021, 3.111] | 3.006 [2.893, 3.157] | 0.19 / 0.57 / 0.61 | 1.008 [1.000, 1.018] | 7.5 | 1.00 | ● |

### qwen3_0_6b

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| openevolve | `cross_entropy/logits` | 1 | accepted | 3.063 [3.062, 3.064] | 1.172 [1.170, 1.181] | 2.03 / 6.21 / 2.37 | — | — | — |  |
| openevolve | `fused_add_rms_norm/residual_rmsnorm` | 2 | accepted | 1.473 [1.468, 1.477] | 1.149 [1.146, 1.153] | 16.70 / 24.61 / 19.27 | 1.028 [1.023, 1.033] | 134.9 | 0.95 | ● |
| openevolve | `qwen3_attention_block/attention_block` | 2 | accepted | 1.512 [1.511, 1.516] | 0.932 [0.931, 0.934] | 47.03 / 71.13 / 43.96 | 1.254 [1.203, 1.310] | 110.6 | 0.93 | ● |
| openevolve | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model | 1.992 [1.990, 2.017] | 1.140 [1.133, 1.143] | 7.58 / 15.10 / 8.67 | 1.012 [1.007, 1.016] | 137.0 | 0.76 |  |
| openevolve | `qwen3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.102 [1.099, 1.104] | 1.250 [1.246, 1.253] | 21.74 / 23.95 / 26.93 | 1.063 [1.058, 1.067] | 130.5 | 0.96 | ● |
| openevolve | `rmsnorm/rmsnorm` | 1 | accepted | 1.580 [1.572, 1.587] | 1.229 [1.224, 1.233] | 13.49 / 21.32 / 16.68 | — | — | — |  |
| openevolve | `rope/rope` | 1 | accepted | 1.496 [1.488, 1.504] | 1.425 [1.415, 1.435] | 5.19 / 7.77 / 7.80 | — | — | — |  |
| openevolve | `swiglu/mlp_activation` | 1 | accepted | 1.781 [1.768, 1.792] | 1.624 [1.613, 1.634] | 4.25 / 7.56 / 7.13 | — | — | — |  |
| adopt_openevolve | `cross_entropy/logits` | 1 | accepted | 3.054 [3.052, 3.055] | 1.170 [1.168, 1.172] | 2.03 / 6.21 / 2.38 | — | — | — |  |
| adopt_openevolve | `fused_add_rms_norm/residual_rmsnorm` | 2 | accepted | 1.805 [1.794, 1.812] | 1.408 [1.403, 1.412] | 13.88 / 25.05 / 19.13 | 0.979 [0.973, 0.991] | 134.8 | 0.95 |  |
| adopt_openevolve | `qwen3_attention_block/attention_block` | 2 | accepted | 2.128 [2.118, 2.133] | 1.230 [1.227, 1.235] | 35.85 / 76.28 / 43.91 | 1.314 [1.310, 1.319] | 100.4 | 0.90 | ● |
| adopt_openevolve | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model | 1.993 [1.980, 2.008] | 1.159 [1.138, 1.175] | 7.57 / 15.08 / 8.74 | 0.943 [0.940, 0.947] | 139.9 | 0.76 |  |
| adopt_openevolve | `qwen3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.488 [1.483, 1.493] | 1.630 [1.624, 1.634] | 16.87 / 25.10 / 27.63 | 1.048 [1.047, 1.053] | 125.9 | 0.95 | ● |
| adopt_openevolve | `rmsnorm/rmsnorm` | 1 | accepted | 1.927 [1.919, 1.934] | 1.448 [1.442, 1.452] | 12.34 / 23.79 / 17.52 | — | — | — |  |
| adopt_openevolve | `rope/rope` | 1 | accepted | 1.309 [1.299, 1.320] | 1.290 [1.281, 1.299] | 6.52 / 8.54 / 8.24 | — | — | — |  |
| adopt_openevolve | `swiglu/mlp_activation` | 1 | accepted | 1.774 [1.762, 1.784] | 1.803 [1.790, 1.818] | 4.28 / 7.59 / 7.71 | — | — | — |  |
| gepa | `cross_entropy/logits` | 1 | accepted | 3.061 [3.059, 3.061] | 1.184 [1.170, 1.190] | 2.03 / 6.21 / 2.40 | — | — | — |  |
| gepa | `fused_add_rms_norm/residual_rmsnorm` | 2 | accepted | 1.470 [1.465, 1.475] | 1.161 [1.158, 1.164] | 16.69 / 24.54 / 18.81 | 1.037 [1.033, 1.041] | 125.8 | 0.95 | ● |
| gepa | `qwen3_attention_block/attention_block` | 2 | accepted | 2.180 [2.176, 2.185] | 1.283 [1.281, 1.285] | 33.45 / 72.91 / 42.97 | 1.464 [1.463, 1.469] | 89.1 | 0.94 | ● |
| gepa | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model | 1.964 [1.955, 1.968] | 1.135 [1.116, 1.141] | 7.79 / 15.31 / 8.85 | 0.947 [0.945, 0.954] | 137.7 | 0.76 |  |
| gepa | `qwen3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.413 [1.409, 1.416] | 1.583 [1.579, 1.586] | 17.18 / 24.26 / 27.33 | 1.021 [1.020, 1.024] | 127.8 | 0.96 | ● |
| gepa | `rmsnorm/rmsnorm` | 1 | accepted | 1.533 [1.528, 1.539] | 1.209 [1.204, 1.213] | 14.39 / 22.06 / 16.96 | — | — | — |  |
| gepa | `rope/rope` | 1 | accepted | 1.597 [1.590, 1.604] | 1.612 [1.602, 1.618] | 4.95 / 7.91 / 7.89 | — | — | — |  |
| gepa | `swiglu/mlp_activation` | 1 | accepted | 1.539 [1.533, 1.546] | 1.535 [1.524, 1.543] | 4.94 / 7.60 / 7.58 | — | — | — |  |
| adopt_gepa | `cross_entropy/logits` | 1 | accepted | 3.053 [3.052, 3.054] | 1.188 [1.181, 1.193] | 2.03 / 6.21 / 2.41 | — | — | — |  |
| adopt_gepa | `fused_add_rms_norm/residual_rmsnorm` | 2 | accepted | 1.936 [1.916, 1.952] | 1.455 [1.446, 1.464] | 14.20 / 27.49 / 21.06 | 1.080 [1.062, 1.091] | 118.0 | 0.95 | ● |
| adopt_gepa | `qwen3_attention_block/attention_block` | 2 | accepted | 1.847 [1.841, 1.857] | 1.070 [1.064, 1.074] | 39.75 / 73.42 / 43.47 | 1.288 [1.283, 1.301] | 99.0 | 0.93 | ● |
| adopt_gepa | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model | 1.910 [1.878, 1.930] | 1.115 [1.103, 1.127] | 8.02 / 15.31 / 8.95 | 0.982 [0.971, 0.990] | 129.7 | 0.70 |  |
| adopt_gepa | `qwen3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.334 [1.328, 1.340] | 1.482 [1.474, 1.486] | 18.36 / 24.50 / 27.37 | 0.998 [0.995, 1.006] | 127.7 | 0.96 |  |
| adopt_gepa | `rmsnorm/rmsnorm` | 1 | accepted | 2.063 [2.054, 2.073] | 1.475 [1.468, 1.480] | 12.58 / 25.95 / 18.91 | — | — | — |  |
| adopt_gepa | `rope/rope` | 1 | accepted | 1.532 [1.522, 1.540] | 1.439 [1.431, 1.452] | 6.15 / 9.43 / 8.88 | — | — | — |  |
| adopt_gepa | `swiglu/mlp_activation` | 1 | accepted | 1.721 [1.709, 1.737] | 1.873 [1.851, 1.889] | 4.44 / 7.64 / 8.34 | — | — | — |  |
| codex | `cross_entropy/logits` | 1 | accepted | 3.053 [3.052, 3.055] | 1.175 [1.161, 1.221] | 2.03 / 6.21 / 2.39 | — | — | — |  |
| codex | `fused_add_rms_norm/residual_rmsnorm` | 2 | accepted | 1.680 [1.650, 1.753] | 1.228 [1.161, 1.267] | 17.67 / 29.68 / 21.92 | 1.004 [0.980, 1.030] | 144.0 | 0.95 |  |
| codex | `qwen3_attention_block/attention_block` | 2 | rejected at gate2_model | 1.738 [1.686, 1.779] | 1.001 [0.975, 1.014] | 49.69 / 86.36 / 49.83 | 1.233 [1.200, 1.262] | 117.2 | 0.93 |  |
| codex | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model | 1.994 [1.969, 2.014] | 1.165 [1.150, 1.164] | 7.65 / 15.25 / 8.74 | 1.018 [1.010, 1.040] | 142.0 | 0.76 |  |
| codex | `qwen3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.202 [1.120, 1.239] | 1.326 [1.280, 1.444] | 23.95 / 28.79 / 31.23 | 0.983 [0.950, 0.993] | 147.1 | 0.98 |  |
| codex | `rmsnorm/rmsnorm` | 1 | accepted | 1.791 [1.724, 1.833] | 1.235 [1.196, 1.309] | 16.03 / 28.70 / 20.71 | — | — | — |  |
| codex | `rope/rope` | 1 | accepted | 1.683 [1.663, 1.768] | 1.598 [1.486, 1.654] | 6.17 / 10.38 / 9.54 | — | — | — |  |
| codex | `swiglu/mlp_activation` | 1 | accepted | 1.222 [1.178, 1.312] | 1.405 [1.316, 1.480] | 6.23 / 7.61 / 8.70 | — | — | — |  |
| adopt_codex | `cross_entropy/logits` | 1 | accepted | 2.613 [2.589, 2.622] | 1.003 [0.999, 1.005] | 2.38 / 6.21 / 2.39 | — | — | — |  |
| adopt_codex | `fused_add_rms_norm/residual_rmsnorm` | 2 | accepted | 1.443 [1.437, 1.449] | 1.168 [1.163, 1.171] | 16.26 / 23.47 / 18.30 | 1.028 [1.022, 1.034] | 125.8 | 0.95 | ● |
| adopt_codex | `qwen3_attention_block/attention_block` | 2 | rejected at gate2_model | 2.121 [2.117, 2.125] | 1.270 [1.267, 1.272] | 33.36 / 70.73 / 42.18 | 1.415 [1.407, 1.422] | 91.4 | 0.94 |  |
| adopt_codex | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model | 1.997 [1.983, 2.009] | 1.156 [1.154, 1.162] | 7.61 / 15.20 / 8.87 | 0.971 [0.966, 0.976] | 133.2 | 0.76 |  |
| adopt_codex | `qwen3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.001 [0.999, 1.004] | 1.133 [1.130, 1.135] | 23.51 / 23.55 / 27.11 | 1.000 [0.994, 1.006] | 129.3 | 0.96 |  |
| adopt_codex | `rmsnorm/rmsnorm` | 1 | accepted | 1.579 [1.573, 1.584] | 1.223 [1.216, 1.226] | 13.06 / 20.63 / 15.93 | — | — | — |  |
| adopt_codex | `rope/rope` | 1 | accepted | 2.054 [2.041, 2.068] | 1.910 [1.896, 1.923] | 3.85 / 7.90 / 7.64 | — | — | — |  |
| adopt_codex | `swiglu/mlp_activation` | 1 | accepted | 2.189 [2.173, 2.199] | 2.025 [2.011, 2.042] | 3.47 / 7.59 / 6.91 | — | — | — |  |
| kernelagent | `cross_entropy/logits` | 1 | accepted | 3.048 [3.046, 3.050] | 1.172 [1.161, 1.186] | 2.04 / 6.21 / 2.39 | — | — | — |  |
| kernelagent | `fused_add_rms_norm/residual_rmsnorm` | 2 | accepted | 1.359 [1.312, 1.417] | 1.052 [0.989, 1.092] | 22.25 / 30.24 / 23.96 | 0.963 [0.947, 0.987] | 149.6 | 0.95 |  |
| kernelagent | `qwen3_lm_head_ce/flce` | 2 | rejected at gate2_model | 0.309 [0.307, 0.310] | 0.175 [0.174, 0.177] | 49.37 / 15.24 / 8.73 | 0.813 [0.800, 0.835] | 177.3 | 0.76 |  |
| kernelagent | `qwen3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.358 [1.347, 1.443] | 1.566 [1.555, 1.628] | 21.16 / 28.74 / 32.87 | 1.070 [1.055, 1.093] | 134.7 | 0.96 | ● |
| kernelagent | `rmsnorm/rmsnorm` | 1 | accepted | 1.589 [1.534, 1.637] | 1.164 [1.131, 1.227] | 17.88 / 28.41 / 21.15 | — | — | — |  |
| kernelagent | `swiglu/mlp_activation` | 1 | accepted | 1.174 [1.147, 1.252] | 1.318 [1.205, 1.430] | 6.48 / 7.61 / 9.07 | — | — | — |  |
| adopt_kernelagent | `cross_entropy/logits` | 1 | accepted | 1.668 [1.668, 1.668] | 0.640 [0.635, 0.645] | 3.72 / 6.21 / 2.39 | — | — | — |  |
| adopt_kernelagent | `fused_add_rms_norm/residual_rmsnorm` | 2 | accepted | 1.521 [1.516, 1.525] | 1.188 [1.184, 1.191] | 15.71 / 23.90 / 18.70 | 0.966 [0.959, 0.969] | 133.9 | 0.95 |  |
| adopt_kernelagent | `qwen3_attention_block/attention_block` | 2 | accepted | 1.823 [1.819, 1.826] | 1.043 [1.040, 1.045] | 40.47 / 73.76 / 42.03 | 1.260 [1.251, 1.264] | 102.7 | 0.93 | ● |
| adopt_kernelagent | `qwen3_lm_head_ce/flce` | 2 | accepted | 1.803 [1.798, 1.811] | 0.992 [0.992, 0.997] | 8.54 / 15.40 / 8.48 | 1.005 [0.998, 1.007] | 128.8 | 0.76 |  |
| adopt_kernelagent | `qwen3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.055 [1.052, 1.057] | 1.150 [1.147, 1.152] | 22.61 / 23.85 / 25.81 | 0.898 [0.893, 0.901] | 144.0 | 0.96 |  |
| adopt_kernelagent | `rmsnorm/rmsnorm` | 1 | accepted | 1.676 [1.667, 1.682] | 1.248 [1.243, 1.252] | 13.19 / 22.10 / 16.57 | — | — | — |  |
| adopt_kernelagent | `rope/rope` | 1 | accepted | 1.519 [1.511, 1.528] | 1.538 [1.530, 1.545] | 5.10 / 7.75 / 7.76 | — | — | — |  |
| adopt_kernelagent | `swiglu/mlp_activation` | 1 | accepted | 1.564 [1.552, 1.575] | 1.475 [1.466, 1.486] | 4.82 / 7.55 / 7.20 | — | — | — |  |

### llama_3_2_1b

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| openevolve | `cross_entropy/logits` | 1 | accepted | 3.077 [3.077, 3.077] | 1.168 [1.165, 1.180] | 1.71 / 5.27 / 2.00 | — | — | — |  |
| openevolve | `llama3_attention_block/attention_block` | 2 | accepted | 1.807 [1.798, 1.821] | 1.383 [1.374, 1.392] | 16.38 / 29.60 / 22.64 | 1.070 [1.068, 1.073] | 105.5 | 1.01 | ● |
| openevolve | `llama3_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.633 [1.627, 1.638] | 1.265 [1.260, 1.270] | 8.98 / 14.67 / 11.46 | 1.099 [1.093, 1.103] | 102.7 | 0.95 | ● |
| openevolve | `llama3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.051 [1.047, 1.054] | 0.999 [0.995, 1.003] | 36.31 / 38.16 / 36.34 | 1.022 [1.019, 1.027] | 110.5 | 0.95 | ● |
| openevolve | `rmsnorm/rmsnorm` | 1 | accepted | 1.788 [1.778, 1.796] | 1.333 [1.326, 1.342] | 7.98 / 14.27 / 10.73 | — | — | — |  |
| openevolve | `rope/rope` | 1 | accepted | 1.424 [1.410, 1.438] | 1.377 [1.367, 1.389] | 3.20 / 4.55 / 4.42 | — | — | — |  |
| openevolve | `swiglu/mlp_activation` | 1 | accepted | 3.969 [3.942, 3.991] | 1.622 [1.613, 1.639] | 2.76 / 10.95 / 4.41 | — | — | — |  |
| adopt_openevolve | `cross_entropy/logits` | 1 | accepted | 3.079 [3.078, 3.079] | 1.164 [1.162, 1.165] | 1.71 / 5.27 / 1.99 | — | — | — |  |
| adopt_openevolve | `llama3_attention_block/attention_block` | 2 | accepted | 1.733 [1.724, 1.754] | 1.305 [1.301, 1.308] | 17.20 / 29.81 / 22.16 | 1.068 [1.065, 1.071] | 104.7 | 1.01 | ● |
| adopt_openevolve | `llama3_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.807 [1.800, 1.814] | 1.442 [1.435, 1.450] | 8.13 / 14.69 / 11.70 | 1.118 [1.116, 1.121] | 100.0 | 0.95 | ● |
| adopt_openevolve | `llama3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.043 [1.039, 1.047] | 0.988 [0.986, 0.993] | 36.49 / 38.05 / 36.22 | 1.006 [1.004, 1.010] | 111.1 | 0.95 | ● |
| adopt_openevolve | `rmsnorm/rmsnorm` | 1 | accepted | 1.735 [1.728, 1.743] | 1.304 [1.296, 1.313] | 8.24 / 14.30 / 10.80 | — | — | — |  |
| adopt_openevolve | `rope/rope` | 1 | accepted | 1.371 [1.351, 1.392] | 1.371 [1.354, 1.387] | 3.33 / 4.56 / 4.44 | — | — | — |  |
| adopt_openevolve | `swiglu/mlp_activation` | 1 | accepted | 4.390 [4.342, 4.397] | 1.777 [1.755, 1.794] | 2.49 / 10.93 / 4.56 | — | — | — |  |
| gepa | `cross_entropy/logits` | 1 | accepted | 3.078 [3.077, 3.078] | 1.174 [1.167, 1.178] | 1.71 / 5.27 / 2.01 | — | — | — |  |
| gepa | `llama3_attention_block/attention_block` | 2 | accepted | 1.430 [1.428, 1.433] | 1.083 [1.081, 1.086] | 20.01 / 28.61 / 21.70 | 1.063 [1.058, 1.065] | 106.5 | 1.00 | ● |
| gepa | `llama3_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.661 [1.656, 1.666] | 1.272 [1.267, 1.277] | 8.80 / 14.62 / 11.07 | 1.115 [1.109, 1.119] | 101.5 | 0.95 | ● |
| gepa | `llama3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.039 [1.036, 1.044] | 0.997 [0.992, 1.000] | 37.09 / 38.54 / 36.99 | 1.018 [1.014, 1.022] | 111.2 | 0.95 | ● |
| gepa | `rmsnorm/rmsnorm` | 1 | accepted | 1.954 [1.942, 1.963] | 1.374 [1.364, 1.382] | 7.28 / 14.22 / 9.93 | — | — | — |  |
| gepa | `rope/rope` | 1 | accepted | 1.832 [1.815, 1.851] | 1.627 [1.605, 1.649] | 2.48 / 4.55 / 4.12 | — | — | — |  |
| gepa | `swiglu/mlp_activation` | 1 | accepted | 3.945 [3.923, 3.975] | 1.440 [1.428, 1.450] | 2.77 / 10.92 / 4.13 | — | — | — |  |
| adopt_gepa | `cross_entropy/logits` | 1 | accepted | 3.069 [3.068, 3.069] | 1.182 [1.179, 1.183] | 1.72 / 5.27 / 2.03 | — | — | — |  |
| adopt_gepa | `llama3_attention_block/attention_block` | 2 | accepted | 1.894 [1.886, 1.909] | 1.400 [1.391, 1.412] | 15.74 / 29.80 / 22.04 | 1.064 [1.061, 1.068] | 107.0 | 1.01 | ● |
| adopt_gepa | `llama3_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.614 [1.607, 1.621] | 1.352 [1.341, 1.356] | 9.70 / 15.65 / 13.16 | 1.110 [1.106, 1.114] | 102.6 | 0.95 | ● |
| adopt_gepa | `llama3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.053 [1.046, 1.058] | 1.002 [0.996, 1.008] | 36.97 / 38.95 / 37.23 | 1.015 [1.012, 1.018] | 112.1 | 0.95 | ● |
| adopt_gepa | `rmsnorm/rmsnorm` | 1 | accepted | 1.738 [1.727, 1.745] | 1.387 [1.377, 1.395] | 8.78 / 15.26 / 12.47 | — | — | — |  |
| adopt_gepa | `rope/rope` | 1 | accepted | 1.681 [1.663, 1.699] | 1.591 [1.563, 1.622] | 3.14 / 5.28 / 5.01 | — | — | — |  |
| adopt_gepa | `swiglu/mlp_activation` | 1 | accepted | 4.118 [4.079, 4.167] | 1.817 [1.786, 1.838] | 2.66 / 10.93 / 4.85 | — | — | — |  |
| codex | `cross_entropy/logits` | 1 | accepted | 2.962 [2.961, 2.962] | 1.137 [1.128, 1.196] | 1.78 / 5.27 / 2.02 | — | — | — |  |
| codex | `llama3_attention_block/attention_block` | 2 | accepted | 1.843 [1.839, 1.860] | 1.403 [1.400, 1.411] | 16.96 / 31.25 / 23.91 | 1.050 [1.048, 1.053] | 108.1 | 1.01 | ● |
| codex | `llama3_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.582 [1.573, 1.589] | 1.347 [1.342, 1.354] | 9.91 / 15.68 / 13.51 | 1.108 [1.104, 1.113] | 102.5 | 0.95 | ● |
| codex | `llama3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.055 [1.052, 1.057] | 1.000 [0.996, 1.003] | 36.71 / 38.73 / 36.80 | 1.019 [1.015, 1.022] | 111.4 | 0.95 | ● |
| codex | `rmsnorm/rmsnorm` | 1 | accepted | 1.657 [1.650, 1.668] | 1.404 [1.399, 1.415] | 9.15 / 15.16 / 13.10 | — | — | — |  |
| codex | `rope/rope` | 1 | accepted | 1.447 [1.434, 1.463] | 1.480 [1.468, 1.493] | 3.54 / 5.12 / 5.21 | — | — | — |  |
| codex | `swiglu/mlp_activation` | 1 | accepted | 3.401 [3.383, 3.423] | 1.574 [1.562, 1.588] | 3.22 / 10.94 / 5.09 | — | — | — |  |
| adopt_codex | `cross_entropy/logits` | 1 | accepted | 3.065 [3.064, 3.066] | 1.159 [1.155, 1.177] | 1.72 / 5.27 / 1.99 | — | — | — |  |
| adopt_codex | `llama3_attention_block/attention_block` | 2 | accepted | 1.804 [1.734, 1.808] | 1.390 [1.337, 1.393] | 16.31 / 29.41 / 22.70 | 1.067 [1.063, 1.073] | 104.7 | 1.01 | ● |
| adopt_codex | `llama3_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.621 [1.614, 1.625] | 1.289 [1.256, 1.346] | 8.98 / 14.55 / 11.56 | 1.104 [1.094, 1.111] | 101.2 | 0.95 | ● |
| adopt_codex | `llama3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 0.888 [0.887, 0.895] | 0.840 [0.838, 0.844] | 41.92 / 37.24 / 35.29 | 0.963 [0.961, 0.966] | 116.0 | 0.95 |  |
| adopt_codex | `rmsnorm/rmsnorm` | 1 | accepted | 1.818 [1.812, 1.851] | 1.339 [1.277, 1.374] | 7.79 / 14.16 / 10.71 | — | — | — |  |
| adopt_codex | `rope/rope` | 1 | accepted | 1.531 [1.391, 1.611] | 1.551 [1.532, 1.685] | 2.93 / 4.48 / 4.52 | — | — | — |  |
| adopt_codex | `swiglu/mlp_activation` | 1 | accepted | 3.856 [3.534, 3.891] | 1.526 [1.518, 1.655] | 2.83 / 10.92 / 4.37 | — | — | — |  |
| kernelagent | `cross_entropy/logits` | 1 | accepted | 3.034 [3.032, 3.036] | 1.166 [1.156, 1.185] | 1.74 / 5.27 / 2.02 | — | — | — |  |
| kernelagent | `llama3_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.491 [1.485, 1.497] | 1.285 [1.282, 1.292] | 10.91 / 16.26 / 14.15 | 1.092 [1.089, 1.094] | 103.9 | 0.95 | ● |
| kernelagent | `llama3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 0.278 [0.277, 0.278] | 0.265 [0.264, 0.266] | 138.67 / 38.55 / 36.71 | 0.530 [0.529, 0.531] | 214.2 | 0.95 |  |
| kernelagent | `rmsnorm/rmsnorm` | 1 | accepted | 1.348 [1.343, 1.353] | 1.140 [1.136, 1.144] | 11.60 / 15.63 / 13.32 | — | — | — |  |
| kernelagent | `rope/rope` | 1 | accepted | 1.080 [1.073, 1.090] | 1.106 [1.097, 1.117] | 4.88 / 5.27 / 5.41 | — | — | — |  |
| kernelagent | `swiglu/mlp_activation` | 1 | accepted | 2.456 [2.445, 2.468] | 1.142 [1.134, 1.149] | 4.45 / 10.93 / 5.15 | — | — | — |  |
| adopt_kernelagent | `cross_entropy/logits` | 1 | accepted | 3.070 [3.069, 3.072] | 1.180 [1.174, 1.239] | 1.72 / 5.27 / 2.02 | — | — | — |  |
| adopt_kernelagent | `llama3_attention_block/attention_block` | 2 | accepted | 1.379 [1.377, 1.381] | 1.057 [1.055, 1.059] | 21.24 / 29.28 / 22.34 | 1.058 [1.052, 1.062] | 107.6 | 1.00 | ● |
| adopt_kernelagent | `llama3_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.589 [1.585, 1.595] | 1.262 [1.257, 1.265] | 9.11 / 14.48 / 11.52 | 1.100 [1.094, 1.104] | 103.4 | 0.95 | ● |
| adopt_kernelagent | `llama3_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.057 [1.053, 1.061] | 0.998 [0.994, 1.002] | 36.29 / 38.34 / 36.30 | 1.015 [1.007, 1.018] | 112.1 | 0.95 | ● |
| adopt_kernelagent | `rmsnorm/rmsnorm` | 1 | accepted | 1.850 [1.844, 1.856] | 1.346 [1.339, 1.350] | 7.66 / 14.17 / 10.50 | — | — | — |  |
| adopt_kernelagent | `rope/rope` | 1 | accepted | 1.513 [1.500, 1.523] | 1.480 [1.471, 1.490] | 2.97 / 4.49 / 4.41 | — | — | — |  |
| adopt_kernelagent | `swiglu/mlp_activation` | 1 | accepted | 3.514 [3.492, 3.534] | 1.389 [1.379, 1.398] | 3.11 / 10.92 / 4.34 | — | — | — |  |

### qwen2_vl_2b

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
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
| adopt_openevolve | `gelu/model.visual.merger.mlp` | 1 | accepted | 0.557 [0.536, 0.564] | 2.014 [1.932, 2.130] | 0.15 / 0.08 / 0.26 | — | — | — |  |
| adopt_openevolve | `layernorm/model.visual.blocks.norm1` | 1 | accepted | 0.444 [0.441, 0.446] | 1.376 [1.370, 1.381] | 15.81 / 7.02 / 21.69 | — | — | — |  |
| adopt_openevolve | `quick_gelu/model.visual.blocks.mlp.act` | 1 | accepted | 1.310 [1.296, 1.320] | 1.906 [1.892, 1.922] | 4.23 / 5.54 / 8.22 | — | — | — |  |
| adopt_openevolve | `qwen2_vl_2b_text_mlp/model.language_model.layers.mlp` | 2 | accepted | 1.047 [1.043, 1.053] | 1.132 [1.128, 1.137] | 24.66 / 25.82 / 28.05 | 1.007 [0.996, 1.012] | 223.5 | 1.00 |  |
| adopt_openevolve | `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm` | 2 | accepted | 1.891 [1.882, 1.898] | 1.374 [1.369, 1.379] | 14.27 / 26.99 / 19.56 | 1.012 [1.000, 1.016] | 222.4 | 1.00 |  |
| adopt_openevolve | `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | 2 | accepted | 1.674 [1.668, 1.680] | 1.175 [1.171, 1.177] | 33.24 / 55.64 / 38.33 | 1.086 [1.075, 1.093] | 207.2 | 1.00 | ● |
| adopt_openevolve | `qwen2_vl_2b_vision_mlp/model.visual.blocks.mlp` | 2 | accepted | 1.392 [1.387, 1.396] | 1.637 [1.633, 1.642] | 18.64 / 25.94 / 30.59 | 0.947 [0.940, 0.951] | 237.6 | 1.00 |  |
| adopt_openevolve | `qwen2_vl_2b_vision_residual_layernorm/model.visual.blocks.norm2` | 2 | accepted | 0.606 [0.602, 0.609] | 1.359 [1.354, 1.364] | 17.27 / 10.47 / 23.78 | 0.918 [0.913, 0.923] | 245.1 | 1.00 |  |
| adopt_openevolve | `rmsnorm/model.language_model.layers.input_layernorm` | 1 | accepted | 2.035 [2.023, 2.045] | 1.457 [1.448, 1.465] | 12.20 / 24.83 / 18.23 | — | — | — |  |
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
| adopt_gepa | `gelu/model.visual.merger.mlp` | 1 | accepted | 0.693 [0.615, 0.726] | 1.760 [1.716, 1.915] | 0.16 / 0.11 / 0.26 | — | — | — |  |
| adopt_gepa | `layernorm/model.visual.blocks.norm1` | 1 | accepted | 0.538 [0.535, 0.541] | 1.423 [1.416, 1.430] | 15.58 / 8.38 / 22.45 | — | — | — |  |
| adopt_gepa | `quick_gelu/model.visual.blocks.mlp.act` | 1 | accepted | 1.295 [1.281, 1.308] | 1.736 [1.715, 1.754] | 4.70 / 6.09 / 8.30 | — | — | — |  |
| adopt_gepa | `qwen2_vl_2b_text_mlp/model.language_model.layers.mlp` | 2 | accepted | 1.564 [1.555, 1.575] | 1.700 [1.690, 1.707] | 16.50 / 25.80 / 28.72 | 1.000 [0.993, 1.008] | 199.6 | 1.00 |  |
| adopt_gepa | `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm` | 2 | accepted | 1.787 [1.777, 1.794] | 1.425 [1.419, 1.430] | 14.28 / 25.51 / 20.60 | 1.014 [1.002, 1.021] | 197.0 | 1.00 | ● |
| adopt_gepa | `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | 2 | accepted | 1.835 [1.825, 1.843] | 1.324 [1.319, 1.328] | 28.69 / 52.65 / 37.57 | 1.106 [1.101, 1.115] | 180.6 | 1.00 | ● |
| adopt_gepa | `qwen2_vl_2b_vision_mlp/model.visual.blocks.mlp` | 2 | accepted | 1.017 [1.014, 1.021] | 1.166 [1.162, 1.171] | 25.78 / 26.23 / 30.10 | 0.943 [0.939, 0.950] | 211.8 | 1.00 |  |
| adopt_gepa | `qwen2_vl_2b_vision_residual_layernorm/model.visual.blocks.norm2` | 2 | accepted | 0.665 [0.662, 0.668] | 1.413 [1.377, 1.443] | 17.09 / 11.36 / 24.27 | 0.921 [0.915, 0.930] | 216.7 | 1.00 |  |
| adopt_gepa | `rmsnorm/model.language_model.layers.input_layernorm` | 1 | accepted | 1.929 [1.918, 1.940] | 1.461 [1.455, 1.495] | 12.59 / 24.29 / 18.91 | — | — | — |  |
| codex | `gelu/model.visual.merger.mlp` | 1 | accepted | 0.612 [0.570, 0.673] | 1.716 [1.651, 1.763] | 0.18 / 0.11 / 0.27 | — | — | — |  |
| codex | `layernorm/model.visual.blocks.norm1` | 1 | accepted | 0.513 [0.511, 0.515] | 1.359 [1.356, 1.365] | 16.56 / 8.50 / 22.77 | — | — | — |  |
| codex | `quick_gelu/model.visual.blocks.mlp.act` | 1 | accepted | 1.277 [1.267, 1.287] | 1.791 [1.775, 1.803] | 4.76 / 6.08 / 8.45 | — | — | — |  |
| codex | `qwen2_vl_2b_text_attention_block/model.language_model.layers.self_attn` | 2 | accepted | 1.395 [1.393, 1.398] | 1.076 [1.073, 1.077] | 44.54 / 62.13 / 47.98 | 1.078 [1.075, 1.105] | 200.3 | 1.00 | ● |
| codex | `qwen2_vl_2b_text_mlp/model.language_model.layers.mlp` | 2 | accepted | 1.002 [1.000, 1.005] | 1.099 [1.097, 1.102] | 25.43 / 25.49 / 28.09 | 1.010 [1.003, 1.035] | 213.7 | 1.00 | ● |
| codex | `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm` | 2 | accepted | 1.526 [1.520, 1.533] | 1.247 [1.242, 1.252] | 16.02 / 24.43 / 20.49 | 1.080 [1.077, 1.110] | 199.9 | 1.00 | ● |
| codex | `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | 2 | accepted | 1.472 [1.469, 1.474] | 1.091 [1.090, 1.093] | 34.81 / 51.23 / 37.85 | 1.103 [1.098, 1.131] | 195.7 | 1.00 | ● |
| codex | `qwen2_vl_2b_vision_mlp/model.visual.blocks.mlp` | 2 | accepted | 0.996 [0.994, 0.998] | 1.170 [1.168, 1.172] | 25.56 / 25.46 / 30.04 | 1.050 [1.045, 1.080] | 205.7 | 1.00 | ● |
| codex | `qwen2_vl_2b_vision_residual_layernorm/model.visual.blocks.norm2` | 2 | accepted | 0.623 [0.621, 0.625] | 1.371 [1.366, 1.374] | 17.75 / 11.06 / 24.39 | 0.978 [0.976, 1.003] | 220.7 | 1.00 |  |
| codex | `rmsnorm/model.language_model.layers.input_layernorm` | 1 | accepted | 1.647 [1.640, 1.657] | 1.268 [1.263, 1.274] | 14.23 / 23.45 / 18.24 | — | — | — |  |
| adopt_codex | `gelu/model.visual.merger.mlp` | 1 | accepted | 0.522 [0.504, 0.518] | 1.872 [1.818, 1.996] | 0.16 / 0.08 / 0.26 | — | — | — |  |
| adopt_codex | `layernorm/model.visual.blocks.norm1` | 1 | accepted | 0.451 [0.448, 0.453] | 1.436 [1.431, 1.442] | 14.88 / 6.71 / 21.88 | — | — | — |  |
| adopt_codex | `quick_gelu/model.visual.blocks.mlp.act` | 1 | accepted | 1.126 [1.118, 1.133] | 1.747 [1.737, 1.761] | 4.45 / 5.01 / 7.85 | — | — | — |  |
| adopt_codex | `qwen2_vl_2b_text_mlp/model.language_model.layers.mlp` | 2 | accepted | 1.089 [1.084, 1.097] | 1.164 [1.159, 1.167] | 23.89 / 26.01 / 27.51 | 0.996 [0.987, 1.004] | 227.9 | 1.00 |  |
| adopt_codex | `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm` | 2 | accepted | 1.557 [1.551, 1.563] | 1.205 [1.201, 1.216] | 16.09 / 25.06 / 19.19 | 1.031 [1.022, 1.038] | 220.2 | 1.00 | ● |
| adopt_codex | `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | 2 | accepted | 1.579 [1.570, 1.585] | 1.129 [1.126, 1.132] | 33.38 / 52.70 / 38.15 | 1.048 [1.038, 1.059] | 216.6 | 1.00 | ● |
| adopt_codex | `qwen2_vl_2b_vision_mlp/model.visual.blocks.mlp` | 2 | accepted | 1.949 [1.941, 1.957] | 2.328 [2.322, 2.336] | 12.94 / 25.21 / 29.60 | 0.991 [0.981, 0.999] | 229.2 | 1.00 |  |
| adopt_codex | `qwen2_vl_2b_vision_residual_layernorm/model.visual.blocks.norm2` | 2 | accepted | 0.548 [0.545, 0.550] | 1.354 [1.350, 1.359] | 17.25 / 9.46 / 23.08 | 0.922 [0.914, 0.963] | 246.2 | 1.00 |  |
| adopt_codex | `rmsnorm/model.language_model.layers.input_layernorm` | 1 | accepted | 1.641 [1.634, 1.646] | 1.233 [1.230, 1.239] | 14.25 / 23.38 / 17.43 | — | — | — |  |
| kernelagent | `gelu/model.visual.merger.mlp` | 1 | accepted | 0.539 [0.532, 0.546] | 1.506 [1.334, 1.558] | 0.20 / 0.11 / 0.28 | — | — | — |  |
| kernelagent | `layernorm/model.visual.blocks.norm1` | 1 | accepted | 0.438 [0.437, 0.440] | 1.143 [1.139, 1.146] | 19.51 / 8.56 / 22.26 | — | — | — |  |
| kernelagent | `quick_gelu/model.visual.blocks.mlp.act` | 1 | accepted | 0.893 [0.887, 0.898] | 1.229 [1.220, 1.235] | 6.91 / 6.17 / 8.48 | — | — | — |  |
| kernelagent | `qwen2_vl_2b_text_mlp/model.language_model.layers.mlp` | 2 | accepted | 1.878 [1.872, 1.884] | 2.083 [2.079, 2.087] | 13.50 / 25.35 / 28.16 | 1.082 [1.076, 1.086] | 194.4 | 1.00 | ● |
| kernelagent | `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm` | 2 | accepted | 1.412 [1.407, 1.417] | 1.129 [1.126, 1.133] | 17.79 / 25.13 / 20.38 | 1.024 [1.016, 1.032] | 205.3 | 1.00 | ● |
| kernelagent | `qwen2_vl_2b_vision_mlp/model.visual.blocks.mlp` | 2 | accepted | 1.757 [1.753, 1.762] | 2.075 [2.069, 2.083] | 14.70 / 25.83 / 30.27 | 1.042 [1.030, 1.049] | 201.8 | 1.00 | ● |
| kernelagent | `rmsnorm/model.language_model.layers.input_layernorm` | 1 | accepted | 1.525 [1.520, 1.530] | 1.126 [1.123, 1.130] | 15.91 / 24.26 / 18.05 | — | — | — |  |
| adopt_kernelagent | `gelu/model.visual.merger.mlp` | 1 | accepted | 0.383 [0.345, 0.403] | 1.576 [1.549, 1.631] | 0.15 / 0.06 / 0.27 | — | — | — |  |
| adopt_kernelagent | `layernorm/model.visual.blocks.norm1` | 1 | accepted | 0.392 [0.390, 0.394] | 1.319 [1.315, 1.323] | 15.76 / 6.18 / 20.46 | — | — | — |  |
| adopt_kernelagent | `quick_gelu/model.visual.blocks.mlp.act` | 1 | accepted | 1.198 [1.191, 1.210] | 2.014 [1.997, 2.033] | 3.83 / 4.58 / 7.60 | — | — | — |  |
| adopt_kernelagent | `qwen2_vl_2b_text_mlp/model.language_model.layers.mlp` | 2 | accepted | 1.273 [1.269, 1.275] | 1.415 [1.412, 1.419] | 19.29 / 24.54 / 27.46 | 1.092 [1.067, 1.094] | 211.2 | 1.00 | ● |
| adopt_kernelagent | `qwen2_vl_2b_text_residual_rmsnorm/model.language_model.layers.post_attention_layernorm` | 2 | accepted | 1.519 [1.514, 1.523] | 1.229 [1.226, 1.232] | 15.14 / 23.00 / 18.33 | 1.036 [1.022, 1.041] | 222.6 | 1.00 | ● |
| adopt_kernelagent | `qwen2_vl_2b_vision_attention/model.visual.blocks.attn` | 2 | accepted | 1.510 [1.508, 1.512] | 1.109 [1.108, 1.111] | 33.63 / 50.79 / 37.00 | 1.200 [1.196, 1.208] | 192.1 | 1.00 | ● |
| adopt_kernelagent | `qwen2_vl_2b_vision_mlp/model.visual.blocks.mlp` | 2 | accepted | 0.944 [0.942, 0.946] | 1.146 [1.144, 1.147] | 26.01 / 24.56 / 29.02 | 1.012 [1.006, 1.015] | 227.8 | 1.00 | ● |
| adopt_kernelagent | `qwen2_vl_2b_vision_residual_layernorm/model.visual.blocks.norm2` | 2 | accepted | 0.565 [0.563, 0.567] | 1.391 [1.388, 1.395] | 16.22 / 9.17 / 22.56 | 0.954 [0.949, 0.957] | 241.6 | 1.00 |  |
| adopt_kernelagent | `rmsnorm/model.language_model.layers.input_layernorm` | 1 | accepted | 1.880 [1.874, 1.886] | 1.467 [1.462, 1.473] | 11.73 / 22.07 / 17.41 | — | — | — |  |

### olmoe_1b_7b

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
| openevolve | `cross_entropy/logits` | 1 | accepted | 3.068 [3.067, 3.069] | 1.161 [1.159, 1.163] | 0.69 / 2.10 / 0.80 | — | — | — |  |
| openevolve | `olmoe_attention_block/attention_block` | 2 | accepted | 1.513 [1.506, 1.518] | 0.928 [0.924, 0.931] | 26.82 / 40.56 / 25.14 | 1.089 [1.088, 1.118] | 239.0 | 1.00 | ● |
| openevolve | `olmoe_moe_experts/moe_experts` | 2 | accepted | 1.588 [1.580, 1.594] | 1.114 [1.107, 1.116] | 59.59 / 94.63 / 66.43 | 1.162 [1.161, 1.193] | 224.0 | 1.00 | ● |
| openevolve | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.595 [1.581, 1.607] | 1.288 [1.281, 1.294] | 9.31 / 14.86 / 11.66 | 1.044 [1.043, 1.071] | 249.3 | 1.00 | ● |
| openevolve | `rmsnorm/residual_norm` | 1 | accepted | 1.789 [1.784, 1.794] | 1.347 [1.343, 1.352] | 15.66 / 28.02 / 20.98 | — | — | — |  |
| openevolve | `rope/rope` | 1 | accepted | 1.407 [1.399, 1.418] | 1.461 [1.448, 1.477] | 3.20 / 4.50 / 4.46 | — | — | — |  |
| openevolve | `swiglu/moe_activation` | 1 | accepted | 2.432 [2.431, 2.433] | 0.874 [0.871, 0.878] | 5.07 / 12.33 / 4.44 | — | — | — |  |
| adopt_openevolve | `cross_entropy/logits` | 1 | accepted | 3.084 [3.081, 3.085] | 1.157 [1.155, 1.158] | 0.68 / 2.11 / 0.79 | — | — | — |  |
| adopt_openevolve | `olmoe_attention_block/attention_block` | 2 | accepted | 1.683 [1.677, 1.687] | 1.029 [1.027, 1.032] | 23.76 / 39.99 / 24.07 | 1.087 [1.085, 1.088] | 237.4 | 1.00 | ● |
| adopt_openevolve | `olmoe_moe_experts/moe_experts` | 2 | rejected at gate3 | 1.566 [1.559, 1.570] | 1.102 [1.100, 1.106] | 59.32 / 92.88 / 65.52 | 1.172 [1.171, 1.173] | 220.1 | 1.00 |  |
| adopt_openevolve | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.526 [1.520, 1.531] | 1.221 [1.216, 1.226] | 9.63 / 14.69 / 11.47 | 1.047 [1.046, 1.049] | 246.4 | 1.00 | ● |
| adopt_openevolve | `rmsnorm/residual_norm` | 1 | accepted | 1.707 [1.702, 1.712] | 1.314 [1.310, 1.318] | 16.47 / 28.11 / 21.51 | — | — | — |  |
| adopt_openevolve | `rope/rope` | 1 | accepted | 1.254 [1.246, 1.261] | 1.276 [1.261, 1.291] | 3.61 / 4.53 / 4.56 | — | — | — |  |
| adopt_openevolve | `swiglu/moe_activation` | 1 | accepted | 3.732 [3.707, 3.756] | 1.372 [1.364, 1.387] | 3.31 / 12.36 / 4.51 | — | — | — |  |
| gepa | `cross_entropy/logits` | 1 | accepted | 3.076 [3.075, 3.076] | 1.156 [1.150, 1.159] | 0.68 / 2.11 / 0.79 | — | — | — |  |
| gepa | `olmoe_attention_block/attention_block` | 2 | accepted | 1.679 [1.674, 1.681] | 1.021 [1.018, 1.024] | 23.78 / 39.91 / 24.23 | 1.103 [1.090, 1.134] | 238.3 | 1.00 | ● |
| gepa | `olmoe_moe_experts/moe_experts` | 2 | accepted | 1.695 [1.686, 1.703] | 1.207 [1.199, 1.210] | 54.72 / 92.77 / 65.98 | 1.183 [1.160, 1.215] | 222.2 | 1.00 | ● |
| gepa | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | rejected at gate3 | 1.505 [1.468, 1.567] | 1.236 [1.135, 1.247] | 9.63 / 14.49 / 12.02 | 1.063 [1.049, 1.093] | 247.3 | 1.00 |  |
| gepa | `rmsnorm/residual_norm` | 1 | accepted | 1.745 [1.714, 1.818] | 1.359 [1.299, 1.399] | 16.01 / 27.94 / 21.62 | — | — | — |  |
| gepa | `rope/rope` | 1 | accepted | 1.586 [1.505, 1.721] | 1.621 [1.529, 1.777] | 2.83 / 4.49 / 4.50 | — | — | — |  |
| gepa | `swiglu/moe_activation` | 1 | accepted | 4.134 [3.669, 4.207] | 1.531 [1.463, 1.664] | 2.98 / 12.34 / 4.52 | — | — | — |  |
| adopt_gepa | `cross_entropy/logits` | 1 | accepted | 3.079 [3.078, 3.080] | 1.170 [1.166, 1.175] | 0.69 / 2.11 / 0.80 | — | — | — |  |
| adopt_gepa | `olmoe_attention_block/attention_block` | 2 | accepted | 1.717 [1.705, 1.728] | 1.032 [1.025, 1.037] | 24.95 / 42.84 / 25.59 | 1.096 [1.090, 1.120] | 239.9 | 1.00 | ● |
| adopt_gepa | `olmoe_moe_experts/moe_experts` | 2 | accepted | 1.708 [1.703, 1.716] | 1.199 [1.197, 1.205] | 55.77 / 95.24 / 66.88 | 1.185 [1.157, 1.209] | 221.8 | 1.00 | ● |
| adopt_gepa | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.563 [1.548, 1.573] | 1.325 [1.318, 1.334] | 10.27 / 16.06 / 13.65 | 1.052 [1.045, 1.074] | 250.0 | 1.00 | ● |
| adopt_gepa | `rmsnorm/residual_norm` | 1 | accepted | 1.724 [1.716, 1.739] | 1.422 [1.417, 1.428] | 17.62 / 30.37 / 24.84 | — | — | — |  |
| adopt_gepa | `rope/rope` | 1 | accepted | 1.509 [1.497, 1.520] | 1.438 [1.425, 1.449] | 3.56 / 5.38 / 5.14 | — | — | — |  |
| adopt_gepa | `swiglu/moe_activation` | 1 | accepted | 3.308 [3.288, 3.322] | 1.315 [1.308, 1.326] | 3.74 / 12.37 / 4.93 | — | — | — |  |
| codex | `cross_entropy/logits` | 1 | accepted | 3.079 [3.078, 3.080] | 1.171 [1.169, 1.173] | 0.68 / 2.11 / 0.80 | — | — | — |  |
| codex | `olmoe_attention_block/attention_block` | 2 | accepted | 1.606 [1.599, 1.610] | 0.989 [0.985, 0.993] | 25.21 / 40.47 / 25.10 | 1.086 [1.083, 1.117] | 240.0 | 1.00 | ● |
| codex | `olmoe_moe_experts/moe_experts` | 2 | accepted | 1.569 [1.562, 1.572] | 1.097 [1.094, 1.099] | 60.78 / 95.37 / 66.80 | 1.096 [1.092, 1.130] | 237.8 | 1.00 | ● |
| codex | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.601 [1.596, 1.612] | 1.439 [1.430, 1.446] | 9.06 / 14.50 / 12.92 | 1.041 [1.014, 1.072] | 250.3 | 1.00 | ● |
| codex | `rmsnorm/residual_norm` | 1 | accepted | 1.761 [1.758, 1.769] | 1.469 [1.461, 1.473] | 15.71 / 27.66 / 23.38 | — | — | — |  |
| codex | `rope/rope` | 1 | accepted | 1.605 [1.588, 1.621] | 1.671 [1.654, 1.691] | 2.97 / 4.77 / 4.88 | — | — | — |  |
| codex | `swiglu/moe_activation` | 1 | accepted | 2.430 [2.429, 2.431] | 0.913 [0.908, 0.917] | 5.07 / 12.32 / 4.63 | — | — | — |  |
| adopt_codex | `cross_entropy/logits` | 1 | accepted | 3.072 [3.071, 3.073] | 1.163 [1.158, 1.169] | 0.69 / 2.11 / 0.80 | — | — | — |  |
| adopt_codex | `olmoe_attention_block/attention_block` | 2 | accepted | 1.581 [1.575, 1.590] | 0.948 [0.943, 0.954] | 25.63 / 40.53 / 24.13 | 1.088 [1.086, 1.091] | 238.9 | 1.00 | ● |
| adopt_codex | `olmoe_moe_experts/moe_experts` | 2 | accepted | 1.418 [1.411, 1.426] | 0.994 [0.988, 1.002] | 66.64 / 94.47 / 66.39 | 1.122 [1.116, 1.127] | 231.7 | 1.00 | ● |
| adopt_codex | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.639 [1.633, 1.645] | 1.280 [1.274, 1.311] | 8.94 / 14.64 / 11.42 | 1.042 [1.038, 1.046] | 249.3 | 1.00 | ● |
| adopt_codex | `rmsnorm/residual_norm` | 1 | accepted | 1.867 [1.844, 1.888] | 1.362 [1.355, 1.367] | 14.98 / 27.97 / 20.27 | — | — | — |  |
| adopt_codex | `rope/rope` | 1 | accepted | 1.812 [1.791, 1.839] | 1.827 [1.799, 1.926] | 2.48 / 4.48 / 4.39 | — | — | — |  |
| adopt_codex | `swiglu/moe_activation` | 1 | accepted | 3.281 [3.278, 3.284] | 1.137 [1.129, 1.190] | 3.76 / 12.33 / 4.27 | — | — | — |  |
| kernelagent | `cross_entropy/logits` | 1 | accepted | 3.021 [3.015, 3.027] | 1.150 [1.148, 1.151] | 0.70 / 2.11 / 0.80 | — | — | — |  |
| kernelagent | `olmoe_moe_experts/moe_experts` | 2 | accepted | 0.308 [0.307, 0.309] | 0.216 [0.215, 0.217] | 309.38 / 95.28 / 67.04 | 0.537 [0.534, 0.553] | 485.0 | 1.00 |  |
| kernelagent | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.429 [1.424, 1.435] | 1.251 [1.246, 1.256] | 10.62 / 15.18 / 13.32 | 1.042 [1.039, 1.063] | 250.0 | 1.00 | ● |
| kernelagent | `rmsnorm/residual_norm` | 1 | accepted | 1.360 [1.357, 1.366] | 1.145 [1.142, 1.148] | 20.93 / 28.46 / 24.15 | — | — | — |  |
| kernelagent | `swiglu/moe_activation` | 1 | accepted | 2.967 [2.955, 2.983] | 1.164 [1.156, 1.169] | 4.16 / 12.35 / 4.85 | — | — | — |  |
| adopt_kernelagent | `cross_entropy/logits` | 1 | accepted | 3.088 [3.086, 3.090] | 1.152 [1.150, 1.154] | 0.68 / 2.11 / 0.79 | — | — | — |  |
| adopt_kernelagent | `olmoe_attention_block/attention_block` | 2 | accepted | 1.774 [1.767, 1.778] | 1.039 [1.037, 1.042] | 22.66 / 40.20 / 23.36 | 1.086 [1.086, 1.087] | 234.5 | 1.00 | ● |
| adopt_kernelagent | `olmoe_moe_experts/moe_experts` | 2 | accepted | 1.433 [1.430, 1.436] | 1.001 [0.999, 1.004] | 61.64 / 88.34 / 61.81 | 1.133 [1.132, 1.134] | 224.8 | 1.00 | ● |
| adopt_kernelagent | `olmoe_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.619 [1.615, 1.625] | 1.249 [1.244, 1.254] | 9.07 / 14.68 / 11.22 | 1.044 [1.043, 1.045] | 244.0 | 1.00 | ● |
| adopt_kernelagent | `rmsnorm/residual_norm` | 1 | accepted | 1.908 [1.903, 1.913] | 1.389 [1.385, 1.394] | 14.69 / 28.03 / 20.30 | — | — | — |  |
| adopt_kernelagent | `rope/rope` | 1 | accepted | 1.495 [1.488, 1.505] | 1.493 [1.485, 1.505] | 3.01 / 4.50 / 4.43 | — | — | — |  |
| adopt_kernelagent | `swiglu/moe_activation` | 1 | accepted | 3.717 [3.693, 3.741] | 1.285 [1.278, 1.294] | 3.32 / 12.34 / 4.24 | — | — | — |  |

### qwen3_5_4b

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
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
| adopt_openevolve | `causal_conv1d/gdn_conv1d` | 1 | accepted | 3.670 [3.655, 3.690] | 2.839 [2.827, 2.856] | 6.06 / 22.25 / 17.58 | — | — | — |  |
| adopt_openevolve | `cross_entropy/logits` | 1 | accepted | 3.060 [3.059, 3.061] | 1.189 [1.183, 1.203] | 1.66 / 5.09 / 1.98 | — | — | — |  |
| adopt_openevolve | `gated_rmsnorm/gdn_gated_norm` | 1 | accepted | 2.945 [2.929, 2.961] | 1.388 [1.380, 1.396] | 6.04 / 17.79 / 8.26 | — | — | — |  |
| adopt_openevolve | `gdn_gating/gdn_gating` | 1 | accepted | 1.253 [1.235, 1.263] | 1.558 [1.537, 1.576] | 6.58 / 8.24 / 10.19 | — | — | — |  |
| adopt_openevolve | `gemma_rmsnorm/residual_norm` | 1 | accepted | 2.218 [2.194, 2.234] | 1.507 [1.500, 1.516] | 13.04 / 28.94 / 19.16 | — | — | — |  |
| adopt_openevolve | `l2norm/gdn_qk_l2norm` | 1 | accepted | 1.471 [1.461, 1.479] | 1.641 [1.627, 1.648] | 7.53 / 11.08 / 12.17 | — | — | — |  |
| adopt_openevolve | `partial_rope/partial_rope` | 1 | accepted | 2.858 [2.826, 2.908] | 2.018 [1.989, 2.051] | 1.03 / 2.94 / 1.98 | — | — | — |  |
| adopt_openevolve | `qwen3_5_attention_block/attention_block` | 2 | accepted | 2.013 [2.001, 2.027] | 1.033 [1.028, 1.039] | 12.42 / 24.99 / 12.73 | 0.960 [0.956, 0.964] | 2626.4 | 0.99 |  |
| adopt_openevolve | `qwen3_5_gated_delta_rule/gated_delta_rule` | 2 | accepted | 2.215 [2.210, 2.226] | 1.002 [0.997, 1.006] | 1114.28 / 2467.74 / 1068.14 | 1.834 [1.820, 1.848] | 1375.2 | 1.30 | ● |
| adopt_openevolve | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model | 1.449 [1.444, 1.454] | 1.222 [1.219, 1.225] | 31.21 / 45.22 / 38.15 | 0.849 [0.844, 0.854] | 2972.8 | 0.99 |  |
| adopt_openevolve | `qwen3_5_gdn_norm_out/gdn_norm_out` | 2 | accepted | 1.719 [1.711, 1.726] | 1.183 [1.179, 1.188] | 12.88 / 22.13 / 14.99 | 0.885 [0.881, 0.891] | 2850.6 | 0.96 |  |
| adopt_openevolve | `qwen3_5_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 2.002 [1.995, 2.008] | 1.427 [1.423, 1.432] | 15.28 / 30.59 / 21.52 | 0.926 [0.920, 0.930] | 2724.5 | 0.97 |  |
| adopt_openevolve | `qwen3_5_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.024 [1.019, 1.027] | 0.984 [0.982, 0.989] | 52.99 / 54.25 / 52.21 | 0.919 [0.916, 0.928] | 2745.3 | 1.01 |  |
| adopt_openevolve | `swiglu/mlp_activation` | 1 | accepted | 2.833 [2.811, 2.861] | 1.920 [1.907, 1.933] | 4.53 / 12.83 / 8.48 | — | — | — |  |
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
| adopt_gepa | `causal_conv1d/gdn_conv1d` | 1 | accepted | 3.230 [3.069, 3.271] | 2.510 [2.482, 2.576] | 6.91 / 22.33 / 17.61 | — | — | — |  |
| adopt_gepa | `cross_entropy/logits` | 1 | accepted | 2.781 [2.778, 2.784] | 1.078 [1.070, 1.081] | 1.83 / 5.09 / 1.97 | — | — | — |  |
| adopt_gepa | `gated_rmsnorm/gdn_gated_norm` | 1 | accepted | 2.459 [2.443, 2.482] | 1.378 [1.305, 1.452] | 7.21 / 17.73 / 9.85 | — | — | — |  |
| adopt_gepa | `gdn_gating/gdn_gating` | 1 | accepted | 1.321 [1.284, 1.351] | 1.486 [1.405, 1.505] | 7.05 / 9.32 / 10.79 | — | — | — |  |
| adopt_gepa | `gemma_rmsnorm/residual_norm` | 1 | accepted | 2.344 [2.271, 2.432] | 1.504 [1.456, 1.566] | 13.61 / 31.92 / 20.10 | — | — | — |  |
| adopt_gepa | `l2norm/gdn_qk_l2norm` | 1 | accepted | 1.743 [1.683, 1.788] | 1.642 [1.611, 1.761] | 7.95 / 13.86 / 13.24 | — | — | — |  |
| adopt_gepa | `partial_rope/partial_rope` | 1 | accepted | 2.972 [2.905, 3.035] | 1.949 [1.629, 2.258] | 1.15 / 3.43 / 2.27 | — | — | — |  |
| adopt_gepa | `qwen3_5_attention_block/attention_block` | 2 | accepted | 1.850 [1.720, 1.897] | 1.005 [0.955, 1.087] | 14.27 / 26.39 / 14.38 | 0.957 [0.927, 0.968] | 3025.1 | 0.99 |  |
| adopt_gepa | `qwen3_5_gated_delta_rule/gated_delta_rule` | 2 | accepted | 2.103 [2.085, 2.132] | 1.005 [0.990, 1.021] | 1217.68 / 2561.13 / 1250.13 | 1.836 [1.766, 1.936] | 1577.3 | 1.30 | ● |
| adopt_gepa | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | accepted | 1.651 [1.605, 1.730] | 1.362 [1.284, 1.436] | 32.08 / 52.98 / 44.39 | 1.009 [0.973, 1.044] | 2870.2 | 0.99 |  |
| adopt_gepa | `qwen3_5_gdn_norm_out/gdn_norm_out` | 2 | accepted | 1.664 [1.596, 1.768] | 1.168 [1.115, 1.216] | 14.62 / 24.33 / 17.00 | 0.935 [0.904, 0.951] | 3097.1 | 0.96 |  |
| adopt_gepa | `qwen3_5_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 2.203 [2.159, 2.287] | 1.444 [1.394, 1.501] | 17.00 / 37.44 / 24.15 | 0.967 [0.934, 0.988] | 2994.2 | 0.97 |  |
| adopt_gepa | `qwen3_5_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.045 [1.042, 1.053] | 0.999 [0.996, 1.003] | 52.57 / 54.96 / 52.91 | 1.002 [0.977, 1.030] | 2889.2 | 0.98 |  |
| adopt_gepa | `swiglu/mlp_activation` | 1 | accepted | 2.538 [2.448, 2.579] | 1.818 [1.761, 1.918] | 5.05 / 12.81 / 9.15 | — | — | — |  |
| codex | `causal_conv1d/gdn_conv1d` | 1 | accepted | 1.043 [1.043, 1.044] | 0.818 [0.817, 0.835] | 21.39 / 22.32 / 17.50 | — | — | — |  |
| codex | `cross_entropy/logits` | 1 | accepted | 2.899 [2.898, 2.900] | 1.111 [1.098, 1.116] | 1.75 / 5.08 / 1.95 | — | — | — |  |
| codex | `gated_rmsnorm/gdn_gated_norm` | 1 | accepted | 2.559 [2.499, 2.640] | 1.456 [1.376, 1.503] | 6.95 / 17.79 / 9.28 | — | — | — |  |
| codex | `gdn_gating/gdn_gating` | 1 | accepted | 1.076 [1.040, 1.170] | 1.296 [1.193, 1.369] | 7.88 / 8.48 / 10.36 | — | — | — |  |
| codex | `gemma_rmsnorm/residual_norm` | 1 | accepted | 1.662 [1.601, 1.724] | 1.160 [1.130, 1.203] | 18.37 / 30.52 / 20.36 | — | — | — |  |
| codex | `l2norm/gdn_qk_l2norm` | 1 | accepted | 1.355 [1.312, 1.385] | 1.339 [1.258, 1.366] | 10.15 / 13.75 / 13.45 | — | — | — |  |
| codex | `partial_rope/partial_rope` | 1 | accepted | 2.070 [1.889, 2.111] | 1.416 [1.395, 1.432] | 1.52 / 3.16 / 2.29 | — | — | — |  |
| codex | `qwen3_5_attention_block/attention_block` | 2 | accepted | 1.830 [1.817, 1.846] | 1.030 [1.016, 1.038] | 14.16 / 25.91 / 14.18 | 1.003 [0.989, 1.009] | 2373.7 | 0.99 |  |
| codex | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model | 1.361 [1.354, 1.366] | 1.194 [1.187, 1.203] | 35.25 / 47.98 / 40.62 | 1.012 [0.992, 1.020] | 2352.3 | 0.99 |  |
| codex | `qwen3_5_gdn_norm_out/gdn_norm_out` | 2 | accepted | 1.717 [1.589, 1.760] | 1.244 [1.210, 1.347] | 12.94 / 22.21 / 16.16 | 1.010 [1.001, 1.016] | 2358.3 | 0.96 | ● |
| codex | `qwen3_5_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.648 [1.604, 1.673] | 1.167 [1.131, 1.234] | 19.34 / 31.87 / 22.78 | 1.006 [0.967, 1.015] | 2367.9 | 0.97 |  |
| codex | `qwen3_5_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.051 [1.049, 1.054] | 1.003 [1.000, 1.008] | 51.02 / 53.62 / 51.28 | 0.908 [0.889, 0.913] | 2622.1 | 0.98 |  |
| codex | `swiglu/mlp_activation` | 1 | accepted | 2.356 [2.245, 2.377] | 1.648 [1.562, 1.757] | 5.44 / 12.82 / 9.08 | — | — | — |  |
| adopt_codex | `causal_conv1d/gdn_conv1d` | 1 | accepted | 3.035 [3.028, 3.038] | 2.396 [2.388, 2.400] | 7.31 / 22.19 / 17.54 | — | — | — |  |
| adopt_codex | `cross_entropy/logits` | 1 | accepted | 3.050 [3.050, 3.050] | 1.185 [1.179, 1.215] | 1.67 / 5.08 / 1.98 | — | — | — |  |
| adopt_codex | `gated_rmsnorm/gdn_gated_norm` | 1 | accepted | 2.597 [2.587, 2.609] | 1.393 [1.389, 1.401] | 6.87 / 17.84 / 9.49 | — | — | — |  |
| adopt_codex | `gdn_gating/gdn_gating` | 1 | accepted | 1.148 [1.143, 1.155] | 1.350 [1.342, 1.356] | 7.81 / 8.96 / 10.63 | — | — | — |  |
| adopt_codex | `gemma_rmsnorm/residual_norm` | 1 | accepted | 2.176 [2.166, 2.183] | 1.484 [1.478, 1.490] | 13.98 / 30.42 / 20.76 | — | — | — |  |
| adopt_codex | `l2norm/gdn_qk_l2norm` | 1 | accepted | 1.640 [1.628, 1.649] | 1.632 [1.622, 1.640] | 8.13 / 13.33 / 13.34 | — | — | — |  |
| adopt_codex | `partial_rope/partial_rope` | 1 | accepted | 2.362 [2.315, 2.412] | 1.587 [1.569, 1.618] | 1.39 / 3.28 / 2.25 | — | — | — |  |
| adopt_codex | `qwen3_5_attention_block/attention_block` | 2 | accepted | 1.924 [1.913, 1.933] | 1.056 [1.051, 1.061] | 13.15 / 25.30 / 14.00 | 0.926 [0.917, 0.940] | 2801.8 | 0.99 |  |
| adopt_codex | `qwen3_5_gated_delta_rule/gated_delta_rule` | 2 | accepted | 2.053 [2.044, 2.076] | 0.982 [0.971, 0.991] | 1254.36 / 2574.66 / 1163.58 | 1.820 [1.804, 1.839] | 1424.8 | 1.30 | ● |
| adopt_codex | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | rejected at gate2_model | 1.395 [1.370, 1.409] | 1.181 [1.176, 1.195] | 36.04 / 50.29 / 41.56 | 0.983 [0.925, 1.008] | 2638.5 | 1.00 |  |
| adopt_codex | `qwen3_5_gdn_norm_out/gdn_norm_out` | 2 | accepted | 1.595 [1.582, 1.604] | 1.194 [1.176, 1.222] | 13.97 / 22.28 / 17.90 | 1.023 [1.015, 1.029] | 2534.1 | 0.96 | ● |
| adopt_codex | `qwen3_5_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.696 [1.686, 1.705] | 1.208 [1.196, 1.220] | 19.91 / 33.77 / 24.72 | 0.994 [0.988, 0.998] | 2609.3 | 0.97 |  |
| adopt_codex | `qwen3_5_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.046 [1.044, 1.049] | 1.000 [0.998, 1.003] | 52.09 / 54.51 / 52.04 | 0.989 [0.978, 1.004] | 2622.3 | 0.98 |  |
| adopt_codex | `swiglu/mlp_activation` | 1 | accepted | 2.139 [2.105, 2.152] | 1.588 [1.574, 1.613] | 6.00 / 12.83 / 9.38 | — | — | — |  |
| kernelagent | `causal_conv1d/gdn_conv1d` | 1 | accepted | 1.801 [1.800, 1.802] | 1.424 [1.423, 1.425] | 12.36 / 22.25 / 17.59 | — | — | — |  |
| kernelagent | `cross_entropy/logits` | 1 | accepted | 2.837 [2.835, 2.850] | 1.093 [1.080, 1.101] | 1.79 / 5.08 / 1.96 | — | — | — |  |
| kernelagent | `gated_rmsnorm/gdn_gated_norm` | 1 | accepted | 2.369 [2.350, 2.384] | 1.271 [1.264, 1.278] | 7.47 / 17.69 / 9.52 | — | — | — |  |
| kernelagent | `gdn_gating/gdn_gating` | 1 | accepted | 1.155 [1.149, 1.163] | 1.300 [1.292, 1.308] | 8.15 / 9.41 / 10.83 | — | — | — |  |
| kernelagent | `gemma_rmsnorm/residual_norm` | 1 | accepted | 1.652 [1.641, 1.657] | 1.016 [1.010, 1.021] | 19.85 / 32.79 / 19.90 | — | — | — |  |
| kernelagent | `l2norm/gdn_qk_l2norm` | 1 | accepted | 1.369 [1.359, 1.377] | 1.244 [1.238, 1.250] | 10.39 / 14.23 / 12.82 | — | — | — |  |
| kernelagent | `qwen3_5_gated_delta_rule/gated_delta_rule` | 2 | accepted | 8.616 [8.595, 8.639] | 4.058 [4.048, 4.068] | 285.69 / 2461.49 / 1161.05 | 4.689 [4.660, 4.775] | 520.0 | 0.81 | ● |
| kernelagent | `qwen3_5_gdn_norm_out/gdn_norm_out` | 2 | accepted | 1.220 [1.216, 1.225] | 0.853 [0.851, 0.856] | 18.99 / 23.17 / 16.23 | 1.005 [0.999, 1.024] | 2426.5 | 0.96 |  |
| kernelagent | `qwen3_5_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.795 [1.787, 1.803] | 1.183 [1.176, 1.187] | 19.84 / 35.62 / 23.40 | 1.029 [1.023, 1.048] | 2370.5 | 0.97 | ● |
| kernelagent | `qwen3_5_swiglu_mlp/swiglu_mlp` | 2 | accepted | 0.380 [0.380, 0.381] | 0.364 [0.363, 0.364] | 140.41 / 53.41 / 51.26 | 1.034 [1.021, 1.054] | 2358.6 | 0.98 | ● |
| kernelagent | `swiglu/mlp_activation` | 1 | accepted | 1.711 [1.700, 1.720] | 1.199 [1.192, 1.203] | 7.48 / 12.80 / 8.85 | — | — | — |  |
| adopt_kernelagent | `causal_conv1d/gdn_conv1d` | 1 | accepted | 1.270 [1.269, 1.270] | 0.997 [0.997, 0.997] | 17.55 / 22.29 / 17.57 | — | — | — |  |
| adopt_kernelagent | `cross_entropy/logits` | 1 | accepted | 3.061 [3.061, 3.063] | 1.179 [1.175, 1.182] | 1.66 / 5.08 / 1.96 | — | — | — |  |
| adopt_kernelagent | `gated_rmsnorm/gdn_gated_norm` | 1 | accepted | 2.829 [2.809, 2.850] | 1.365 [1.357, 1.376] | 6.28 / 17.76 / 8.53 | — | — | — |  |
| adopt_kernelagent | `gdn_gating/gdn_gating` | 1 | accepted | 1.115 [1.107, 1.122] | 1.377 [1.370, 1.386] | 7.04 / 7.85 / 9.77 | — | — | — |  |
| adopt_kernelagent | `gemma_rmsnorm/residual_norm` | 1 | accepted | 1.676 [1.666, 1.687] | 1.201 [1.198, 1.206] | 17.02 / 28.52 / 19.21 | — | — | — |  |
| adopt_kernelagent | `l2norm/gdn_qk_l2norm` | 1 | accepted | 1.191 [1.182, 1.199] | 1.334 [1.317, 1.358] | 9.48 / 11.29 / 13.34 | — | — | — |  |
| adopt_kernelagent | `partial_rope/partial_rope` | 1 | accepted | 1.389 [1.370, 1.406] | 1.017 [1.000, 1.029] | 2.06 / 2.86 / 2.14 | — | — | — |  |
| adopt_kernelagent | `qwen3_5_attention_block/attention_block` | 2 | accepted | 1.922 [1.897, 1.943] | 1.029 [1.019, 1.036] | 12.87 / 24.74 / 13.43 | 0.950 [0.934, 0.959] | 2835.0 | 0.99 |  |
| adopt_kernelagent | `qwen3_5_gated_delta_rule/gated_delta_rule` | 2 | accepted | 2.078 [2.068, 2.086] | 0.994 [0.991, 1.008] | 1142.81 / 2374.95 / 1080.90 | 2.094 [2.052, 2.134] | 1286.6 | 1.30 | ● |
| adopt_kernelagent | `qwen3_5_gdn_in_proj/gdn_in_proj` | 2 | accepted | 1.199 [1.192, 1.205] | 1.027 [1.020, 1.033] | 37.84 / 45.37 / 39.03 | 1.058 [1.023, 1.074] | 2545.7 | 1.00 | ● |
| adopt_kernelagent | `qwen3_5_gdn_norm_out/gdn_norm_out` | 2 | accepted | 1.629 [1.623, 1.644] | 1.166 [1.160, 1.170] | 13.63 / 22.21 / 15.69 | 1.042 [1.035, 1.048] | 2584.8 | 0.96 | ● |
| adopt_kernelagent | `qwen3_5_residual_rmsnorm/residual_rmsnorm` | 2 | accepted | 1.895 [1.728, 2.143] | 1.431 [1.428, 1.436] | 16.41 / 31.09 / 22.33 | 1.037 [1.029, 1.049] | 2597.3 | 0.97 | ● |
| adopt_kernelagent | `qwen3_5_swiglu_mlp/swiglu_mlp` | 2 | accepted | 1.050 [1.048, 1.052] | 1.007 [1.005, 1.009] | 51.18 / 53.76 / 51.57 | 1.048 [1.038, 1.057] | 2571.0 | 0.98 | ● |
| adopt_kernelagent | `swiglu/mlp_activation` | 1 | accepted | 2.782 [2.761, 2.795] | 1.933 [1.922, 2.107] | 4.61 / 12.82 / 8.96 | — | — | — |  |

### megafold

| agent | case | L | verdict | T2 × eager [95% CI] | T2 × compile [95% CI] | T2 candidate / eager / compile ms | T3 single site × eager [95% CI] | T3 step ms | T3 memory ratio | in combination |
|---|---|---|---|---|---|---|---|---|---|---|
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
| adopt_openevolve | `glu/msa_module.layers.0.tri_mult_outgoing.glu` | 1 | accepted | 1.591 [1.551, 1.624] | 1.406 [1.359, 1.422] | 0.54 / 0.85 / 0.75 | — | — | — |  |
| adopt_openevolve | `layernorm_no_affine/diffusion_module.token_transformer.layers.0.adaptive_norm.norm` | 1 | accepted | 0.466 [0.450, 0.488] | 1.567 [1.535, 1.616] | 0.50 / 0.23 / 0.79 | — | — | — |  |
| adopt_openevolve | `layernorm_no_bias/diffusion_module.token_transformer.layers.0.adaptive_norm.norm_cond` | 1 | accepted | 0.464 [0.448, 0.473] | 1.507 [1.459, 1.543] | 0.60 / 0.28 / 0.87 | — | — | — |  |
| adopt_openevolve | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend` | 2 | accepted | 1.532 [1.516, 1.548] | 1.197 [1.189, 1.206] | 2.28 / 3.50 / 2.72 | 0.999 [0.993, 1.006] | 13075.3 | 1.00 |  |
| adopt_openevolve | `megafold_msa_pair_weighted_averaging/msa_module.layers.0` | 2 | accepted | 3.157 [3.144, 3.178] | 1.148 [1.144, 1.154] | 69.17 / 218.37 / 79.97 | 1.024 [1.017, 1.030] | 12760.9 | 1.00 | ● |
| adopt_openevolve | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model | 3.078 [3.074, 3.083] | 1.205 [1.200, 1.209] | 39.24 / 120.78 / 47.32 | 1.016 [1.004, 1.027] | 12866.1 | 1.00 |  |
| adopt_openevolve | `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending` | 2 | accepted | 3.023 [3.013, 3.030] | 1.165 [1.161, 1.167] | 10.34 / 31.27 / 12.11 | 1.042 [1.030, 1.053] | 12544.6 | 1.00 | ● |
| adopt_openevolve | `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting` | 2 | rejected at gate2_model | 3.221 [3.218, 3.224] | 1.268 [1.262, 1.271] | 9.49 / 30.56 / 12.06 | 1.019 [1.012, 1.027] | 12818.2 | 1.00 |  |
| adopt_openevolve | `megafold_triangle_multiplication_incoming/msa_module.layers.0.tri_mult_incoming` | 2 | rejected at gate2_model | 2.608 [2.600, 2.622] | 1.604 [1.592, 1.627] | 4.91 / 12.81 / 7.77 | 1.002 [0.996, 1.008] | 13038.5 | 1.00 |  |
| adopt_openevolve | `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | 2 | accepted | 2.690 [2.689, 2.693] | 1.602 [1.601, 1.602] | 4.75 / 12.79 / 7.60 | 1.007 [1.001, 1.013] | 12971.7 | 1.00 | ● |
| adopt_openevolve | `relu/diffusion_module.atompair_feats_mlp` | 1 | accepted | 0.419 [0.401, 0.431] | 1.579 [1.531, 1.618] | 0.46 / 0.19 / 0.76 | — | — | — |  |
| adopt_openevolve | `sigmoid/diffusion_module.token_transformer.layers.0.2.to_adaln_zero_gamma` | 1 | accepted | 0.497 [0.486, 0.510] | 2.113 [1.997, 2.253] | 0.37 / 0.18 / 0.76 | — | — | — |  |
| adopt_openevolve | `softmax/msa_module.layers.0.tri_attn_starting.fn.attn.attend` | 1 | accepted | 1.596 [1.596, 1.596] | 1.000 [1.000, 1.000] | 3.70 / 5.90 / 3.70 | — | — | — |  |
| adopt_openevolve | `swiglu/msa_module.layers.0.2.ff` | 1 | accepted | 2.975 [2.974, 2.976] | 0.997 [0.997, 0.998] | 5.14 / 15.31 / 5.13 | — | — | — |  |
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
| codex | `glu/msa_module.layers.0.tri_mult_outgoing.glu` | 1 | accepted | 0.813 [0.811, 0.815] | 0.797 [0.783, 0.811] | 1.05 / 0.86 / 0.84 | — | — | — |  |
| codex | `layernorm/pairformer.layers.0.1.fn.to_attn_bias` | 1 | rejected at gate1_payloads | 1.452 [1.428, 1.479] | 1.413 [1.393, 1.445] | 0.86 / 1.26 / 1.23 | — | — | — |  |
| codex | `layernorm_no_affine/diffusion_module.token_transformer.layers.0.adaptive_norm.norm` | 1 | accepted | 0.552 [0.547, 0.567] | 1.402 [1.379, 1.439] | 0.63 / 0.35 / 0.85 | — | — | — |  |
| codex | `layernorm_no_bias/diffusion_module.token_transformer.layers.0.adaptive_norm.norm_cond` | 1 | accepted | 0.500 [0.493, 0.509] | 1.244 [1.214, 1.264] | 0.81 / 0.40 / 0.97 | — | — | — |  |
| codex | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend` | 2 | rejected at gate1_payloads | 2.471 [2.434, 2.502] | 1.927 [1.917, 1.948] | 1.49 / 3.69 / 2.86 | 0.940 [0.935, 0.946] | 13503.2 | 1.00 |  |
| codex | `megafold_msa_pair_weighted_averaging/msa_module.layers.0` | 2 | rejected at gate2_model | 1.129 [1.124, 1.138] | 0.412 [0.410, 0.414] | 193.73 / 218.63 / 79.57 | 0.953 [0.942, 0.963] | 13326.4 | 1.00 |  |
| codex | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model | 2.166 [2.159, 2.172] | 0.849 [0.848, 0.850] | 56.00 / 121.30 / 47.91 | 0.964 [0.960, 0.969] | 13164.8 | 1.00 |  |
| codex | `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending` | 2 | accepted | 1.456 [1.454, 1.457] | 0.568 [0.567, 0.571] | 21.46 / 31.25 / 12.24 | 0.926 [0.913, 0.939] | 13714.5 | 1.00 |  |
| codex | `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting` | 2 | rejected at gate2_model | 0.259 [0.259, 0.260] | 0.101 [0.101, 0.102] | 117.92 / 30.60 / 11.94 | 0.854 [0.845, 0.862] | 14872.4 | 1.00 |  |
| codex | `megafold_triangle_multiplication_incoming/msa_module.layers.0.tri_mult_incoming` | 2 | accepted | 2.868 [2.854, 2.878] | 1.738 [1.721, 1.745] | 4.47 / 12.82 / 7.73 | 0.944 [0.934, 0.954] | 13447.8 | 1.00 |  |
| codex | `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | 2 | rejected at gate2_model | 2.851 [2.831, 2.861] | 1.695 [1.683, 1.702] | 4.50 / 12.82 / 7.61 | 0.978 [0.973, 0.984] | 12978.1 | 1.00 |  |
| codex | `relu/diffusion_module.atompair_feats_mlp` | 1 | accepted | 0.662 [0.656, 0.672] | 1.730 [1.713, 1.748] | 0.45 / 0.30 / 0.82 | — | — | — |  |
| codex | `sigmoid/diffusion_module.token_transformer.layers.0.2.to_adaln_zero_gamma` | 1 | accepted | 0.565 [0.554, 0.587] | 1.522 [1.451, 1.574] | 0.54 / 0.31 / 0.81 | — | — | — |  |
| codex | `softmax/msa_module.layers.0.tri_attn_starting.fn.attn.attend` | 1 | accepted | 1.588 [1.587, 1.590] | 0.994 [0.994, 0.994] | 3.72 / 5.91 / 3.70 | — | — | — |  |
| codex | `swiglu/msa_module.layers.0.2.ff` | 1 | accepted | 1.433 [1.432, 1.438] | 0.478 [0.478, 0.478] | 10.76 / 15.41 / 5.13 | — | — | — |  |
| kernelagent | `glu/msa_module.layers.0.tri_mult_outgoing.glu` | 1 | accepted | 1.410 [1.407, 1.411] | 1.355 [1.318, 1.363] | 0.61 / 0.85 / 0.82 | — | — | — | |
| kernelagent | `layernorm_no_affine/diffusion_module.token_transformer.layers.0.adaptive_norm.norm` | 1 | accepted | 0.462 [0.455, 0.467] | 1.147 [1.121, 1.179] | 0.73 / 0.34 / 0.86 | — | — | — | |
| kernelagent | `layernorm_no_bias/diffusion_module.token_transformer.layers.0.adaptive_norm.norm_cond` | 1 | accepted | 0.444 [0.433, 0.449] | 1.093 [1.079, 1.110] | 0.90 / 0.40 / 0.96 | — | — | — | |
| kernelagent | `relu/diffusion_module.atompair_feats_mlp` | 1 | accepted | 0.493 [0.481, 0.502] | 1.298 [1.258, 1.347] | 0.64 / 0.31 / 0.83 | — | — | — | |
| kernelagent | `sigmoid/diffusion_module.token_transformer.layers.0.2.to_adaln_zero_gamma` | 1 | accepted | 0.523 [0.505, 0.556] | 1.437 [1.426, 1.467] | 0.62 / 0.32 / 0.86 | — | — | — | |
| kernelagent | `softmax/msa_module.layers.0.tri_attn_starting.fn.attn.attend` | 1 | accepted | 1.546 [1.544, 1.547] | 0.968 [0.967, 0.968] | 3.82 / 5.91 / 3.70 | — | — | — | |
| adopt_kernelagent | `glu/msa_module.layers.0.tri_mult_outgoing.glu` | 1 | accepted | 1.419 [1.404, 1.433] | 1.222 [1.209, 1.240] | 0.60 / 0.85 / 0.78 | — | — | — |  |
| adopt_kernelagent | `layernorm_no_affine/diffusion_module.token_transformer.layers.0.adaptive_norm.norm` | 1 | accepted | 0.445 [0.441, 0.454] | 1.547 [1.515, 1.575] | 0.50 / 0.22 / 0.78 | — | — | — |  |
| adopt_kernelagent | `layernorm_no_bias/diffusion_module.token_transformer.layers.0.adaptive_norm.norm_cond` | 1 | accepted | 0.447 [0.439, 0.456] | 1.446 [1.418, 1.465] | 0.64 / 0.28 / 0.91 | — | — | — |  |
| adopt_kernelagent | `megafold_evoattention/diffusion_module.token_transformer.layers.0.fn.attn.attend` | 2 | rejected at gate2_model | 3.416 [3.403, 3.456] | 2.687 [2.671, 2.707] | 1.03 / 3.53 / 2.76 | 0.991 [0.988, 0.994] | 13159.4 | 1.00 |  |
| adopt_kernelagent | `megafold_msa_pair_weighted_averaging/msa_module.layers.0` | 2 | accepted | 2.739 [2.729, 2.750] | 1.006 [1.003, 1.009] | 79.52 / 217.84 / 79.96 | 1.020 [1.016, 1.023] | 12788.0 | 1.00 | ● |
| adopt_kernelagent | `megafold_transition/msa_module.layers.0` | 2 | rejected at gate2_model | 2.719 [2.713, 2.725] | 1.039 [1.033, 1.044] | 44.38 / 120.66 / 47.09 | 1.006 [1.003, 1.010] | 12956.7 | 1.00 |  |
| adopt_kernelagent | `megafold_triangle_attention_ending/msa_module.layers.0.tri_attn_ending` | 2 | accepted | 0.085 [0.085, 0.085] | 0.033 [0.033, 0.033] | 369.71 / 31.29 / 12.07 | 0.674 [0.669, 0.679] | 19348.4 | 1.00 |  |
| adopt_kernelagent | `megafold_triangle_attention_starting/msa_module.layers.0.tri_attn_starting` | 2 | accepted | 2.553 [2.544, 2.560] | 1.004 [1.002, 1.006] | 12.01 / 30.65 / 12.01 | 1.039 [1.035, 1.042] | 12554.6 | 1.00 | ● |
| adopt_kernelagent | `megafold_triangle_multiplication_incoming/msa_module.layers.0.tri_mult_incoming` | 2 | accepted | 2.751 [2.731, 2.766] | 1.672 [1.662, 1.683] | 4.67 / 12.84 / 7.77 | 1.008 [0.999, 1.017] | 12937.6 | 1.00 |  |
| adopt_kernelagent | `megafold_triangle_multiplication_outgoing/msa_module.layers.0.tri_mult_outgoing` | 2 | accepted | 2.746 [2.730, 2.761] | 1.665 [1.645, 1.675] | 4.66 / 12.81 / 7.61 | 1.012 [1.009, 1.014] | 12890.2 | 1.00 | ● |
| adopt_kernelagent | `relu/diffusion_module.atompair_feats_mlp` | 1 | accepted | 0.488 [0.482, 0.498] | 1.924 [1.835, 1.992] | 0.40 / 0.20 / 0.77 | — | — | — |  |
| adopt_kernelagent | `sigmoid/diffusion_module.token_transformer.layers.0.2.to_adaln_zero_gamma` | 1 | accepted | 0.461 [0.443, 0.471] | 1.969 [1.879, 2.056] | 0.42 / 0.19 / 0.72 | — | — | — |  |
| adopt_kernelagent | `softmax/msa_module.layers.0.tri_attn_starting.fn.attn.attend` | 1 | accepted | 1.597 [1.597, 1.598] | 1.001 [1.000, 1.001] | 3.70 / 5.91 / 3.70 | — | — | — |  |
| adopt_kernelagent | `swiglu/msa_module.layers.0.2.ff` | 1 | accepted | 2.956 [2.955, 2.964] | 1.000 [1.000, 1.000] | 5.13 / 15.17 / 5.13 | — | — | — |  |

## Limits of these numbers

**Coverage**

- **Seeded Codex covers eight models and seeded KernelAgent covers all nine.** MegaFold is still pending for seeded Codex.
- **Three methods were evaluated by hding4** (`codex`, `kernelagent`, `adopt_gepa`), in separate
  runs on other nodes, and are tabulated from his records without re-running anything. Codex
  completed all nine models. The Codex and plain KernelAgent MegaFold runs selected no
  deployment, and whole-model `torch.compile` failed in both. The seeded GEPA MegaFold record is partial and is
  excluded from the pooled results. Three combinations on qwen2_vl_2b have no measurement against
  whole-model `torch.compile`.
- **The pooled rows of different methods cover different models.** Only the paired table in
  "Seeded against unseeded search" and the per-model tables compare like with like.

**Timing**

- **MegaFold was timed with 2 blocks × 10 steps, not 10 × 10.** One step takes about 13 s and the
  single-site stage (seven providers, one cache entry) does not fit a 2-hour allocation at 10
  blocks. An interval over two block means is not a 95% interval. On one node the eager baselines
  differ by 1.9% (gh118, one per method: 13035, 13066 and 13282 ms) to 4% (gh093, an hour apart:
  13220 and 13779 ms), and every single-site ratio lies between 0.97 and 1.05. The members' ratios
  do not multiply to the combination's either (adopt_openevolve 1.075 against 1.018, openevolve 1.101 against
  1.061, gepa 1.031 against 1.012). Read MegaFold's Level 3 as "no measurable change"; openevolve's
  1.06× is at the edge of the noise. Why the Level 2
  speedups (about 2.6× eager) do not reach the step was not investigated.
- **Methods were timed on different nodes** (the node is in the combinations table). The eager
  step differs by about 5% between nodes and whole-model `torch.compile` by up to 6%, so Level 3
  differences of a few percent between methods are not evidence. This holds for the seeded/unseeded
  pairs too: the two runs of a pair are on different nodes and up to two days apart. qwen3_5_4b was
  timed on one node (gh011) for `adopt_openevolve`, `openevolve` and `gepa` and on gh052 for
  `adopt_kernelagent`, MegaFold on gh118 for those three and on gh151 for `adopt_kernelagent`.
- **`adopt_kernelagent`'s qwen3_5_4b combination is slower than its best member alone.** The five
  members together give 1.959× eager [1.928, 1.981]; `gated_delta_rule` deployed alone gives 2.094×
  [2.052, 2.134] on the same node and baseline (the other four members are at 1.04× to 1.06×
  alone). The rule deploys every accepted program whose single-site interval is above 1, so the
  combination is what is reported; why the members do not add up was not investigated.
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
  (1.010, 1.011, 0.998 for `adopt_openevolve`, `openevolve`, `gepa`; 1.033 for `adopt_gepa`) and
  torchrec_dlrm `interaction` (0.955, 0.994, 1.071; 1.008 for `adopt_gepa` and `adopt_kernelagent`,
  1.000 for `codex` and `adopt_codex`). "Has a combination" on these two models is not a method
  difference, with one exception: `adopt_kernelagent`'s `convnext_mlp` at 1.151 [1.080, 1.154].

**Fairness of the comparison**

- **The seeded methods have fewer programs.** Three cases have no program because the compiler seed
  failed and the case was not searched: torchrec_dlrm `embedding_bag` (the seed could not be
  assembled: no granted primitive runs `aten._embedding_bag`), qwen2_vl_2b `text_attention_block`
  (the seed passed its self-check on 5 of 6 payloads) and MegaFold `layernorm` (0 of 6). This holds
  for `adopt_openevolve`, `adopt_gepa`, `adopt_codex` and `adopt_kernelagent` alike. Two of adopt_openevolve's
  programs come from searches that stopped early: torchrec_dlrm `interaction` (2 of 10 requests)
  and qwen3_5_4b `swiglu` (7 of 10).
- **Unseeded KernelAgent leaves cases without a program** (21 of 69 across its eight completed reports); a case without a program counts against coverage, not against the speedups.

**Verdicts worth a second look** (all recorded as the rules give them)

- **qwen3_0_6b `qwen3_lm_head_ce/flce` is rejected at model-scope Gate 2 for seven of the eight
  methods;** only `adopt_kernelagent`'s program is accepted (1.80× eager at Tier 2, against about
  2.0× for the rejected ones). For `adopt_openevolve`, `openevolve` and `gepa`, in each seed 1 or 2 of about
  300 gradient tensors exceed their threshold, and the tensors largely coincide across the methods
  (norm-layer weight gradients): this points at the threshold, not at wrong kernels. The other
  rejections were not examined, nor what `adopt_kernelagent`'s program does differently.
- **`adopt_codex`'s `dit_s_2_dit_mlp` is accepted and carries its 1.60× on dit_s_2** (2.67× eager at
  Tier 2, 1.396× single-site Tier 3). It uses the ingredients of the two rejected programs of the
  same speed, `gepa`'s (operator Gate 2) and `adopt_gepa`'s (Gate 1): an approximate tanh
  (`tanh.approx.f32`) and operands and saved state packed as float16. It adds a second float16
  term that holds the rounding remainder (for inputs, activations and gradients), and passes
  Gate 1, both Gate 2 scopes and Gate 3. The other five methods' `dit_mlp` programs are at 0.75× to
  1.01× eager at Tier 2.
- **qwen3_0_6b `attention_block` is rejected at model-scope Gate 2 for `codex` and `adopt_codex`;**
  not examined.
- **olmoe_1b_7b's Gate 3 verdicts sit at the threshold.** adopt_openevolve's `moe_experts` is 5% over, gepa's
  `residual_rmsnorm` 3% over (0.04929 against 0.04764), and gepa's combination 61% over (0.05714
  against 0.03546) although both members pass alone. The single-site Tier 3 ratios of `adopt_openevolve`,
  `openevolve` and `gepa` are nearly equal; the combination numbers differ by which side of the threshold a program
  fell on.
- **Most MegaFold model-scope rejections are on one scalar.** In 7 of the 10 the only failing result
  is the gradient of the one-element parameter `learnable_constraint_masks` (seed 404). The
  `megafold_transition` programs of `adopt_openevolve`, `openevolve` and `gepa` are three different programs and give the same error
  (0.0583, 0.0583, 0.0582 against the limit 0.0231), so the value is not a property of a program's
  numerics: probably false rejections, not verified. Two more (`megafold_msa_pair_weighted_averaging`,
  openevolve and gepa) fail on one bias gradient by 4%. openevolve's `megafold_evoattention` is
  different: seven results over three seeds, one at 5.6× the floor.
- **`adopt_kernelagent`'s MegaFold combination is rejected on the same scalar.** Its three members
  each pass model-scope Gate 2 alone; together they fail on one result of 15,200, the gradient of
  `learnable_constraint_masks` on one sample (0.0706 against the limit 0.0080). The combination was
  still timed (1.077× eager [1.070, 1.084]) and is listed, but it is not an accepted result. Its
  `megafold_transition` fails on that scalar too, with the value the other methods' programs give
  (0.0583 against 0.0231). Its `megafold_evoattention` fails on gradients of
  `input_embedder.atompair_feats_mlp` weights on three of four samples (up to 5.6× the limit).
- **`adopt_kernelagent`'s accepted `megafold_triangle_attention_ending` is much slower than
  native:** 0.085× eager at Tier 2 and 0.67× in the training step (19.3 s against 13.0 s). It passes
  every check, so it counts as accepted and lowers the Level 2 geomean; the combination rule leaves
  it out.
- **gepa's MegaFold `layernorm` fails Gate 1 only on `dbias`,** whose reference values are near zero
  (largest magnitude 1e-12 to 1e-23): the float32 budget, 1e-5 of that magnitude, rejects any
  reordering of a sum. openevolve's `layernorm` is not executable (`NotImplementedError`).
- **qwen3_5_4b `gdn_in_proj` is rejected at model-scope Gate 2 for `adopt_openevolve`, `openevolve`, `gepa`
  and `codex`, and passes for `adopt_gepa` and `adopt_kernelagent`;** not examined.
- **gepa's `dit_s_2_dit_mlp` is a correct rejection.** It saves backward state as float16 and uses an
  approximate tanh; the input gradient exceeds the float32 limit on 21 of 48 calls (worst 2.57×). It
  is one of the fastest programs (2.75× eager at Tier 2, 1.40× single-site Tier 3).

**Procedure**

- For qwen3_5_4b and MegaFold, verification and Level 3 timing ran in separate processes: after
  model-scope verification the protocol process keeps GPU memory that the timing providers need.
  The cached stages are the same; no result depends on it.
- For `adopt_codex` and `adopt_kernelagent`, a case whose seed failed has no final record in the
  search root; the evaluation reads the root through a view that adds a `seed_failed` record with
  no submission for it. The search root itself is unchanged.
- adopt_openevolve's MegaFold programs were read from the earlier root
  `/work/hdd/bcjw/hding4/adbench-evograd-sol-azure`; their sha256 equal those in `adbench-sol-azure`.
- The CUDA-graph replay fails at capture for every MegaFold provider and runs out of memory on
  olmoe_1b_7b; the corresponding CSV fields are empty.

## Files

- `summary/cases.csv`: one row per searched or reused case, method and model, with the verdict, each gate,
  Tier 2 against eager and `torch.compile` (speedup, interval, forward/backward split, milliseconds)
  and single-site Tier 3 (speedup, interval, step milliseconds, peak-memory ratio, node, blocks).
- `summary/combinations.csv`: one row per method and model, with the baselines.
- `summary/<method>.json`: `protocol.summarize` over that method's models.
- `<model>/evaluation/<method>/evaluation.json`: the protocol's record (settings, corpus identity,
  every case, Tier 3 baselines, single sites and combination).
- The per-stage records (gate reports, per-block timings) stay on DeltaAI under
  `/work/hdd/bcjw/wzhan/ADopt_eval_20261204/<model>/evaluation/<method>/` for `adopt_openevolve`
  (directory `evograd` there), `openevolve` and `gepa`, and under
  `/work/hdd/bcjw/wzhan/ADopt_eval_plugins_20261206/<model>/evaluation/{codex,kernelagent}/` for
  `adopt_codex` and `adopt_kernelagent`.
