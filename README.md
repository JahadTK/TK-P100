# Qwen4-35B-A3B on 3x Tesla P100

Qwen4-35B-A3B (35B, 3B active, plus a 20B n-gram embedding) on three Tesla P100s. This branch is upstream
[Scream-P100](https://github.com/Megla123/Scream-P100)'s Qwen4 port (its 8-heads-per-KV P100 attention, native Q6_K
experts, sub-chunk prompt kernels) with a **three-card split** of our own: 32 value heads dealt 11 / 11 / 10, all 16
query heads scored on every card over its own K/V positions (no zero-padded heads), the FF in 64-value units
(192 / 192 / 128), and the down experts in 32-value blocks on three cards (Q5_K as Q5_1, exact; Q6_K as Q8_0).
Every expert stays in VRAM. Drafting uses a Qwen4 draft vocabulary
(`engine/data/draft_vocab_sl_qwen4.bin`: the sl vocabulary plus the 685 tokens that cover 99.5% of Qwen4's own
output; 3.35% of its tokens could never be drafted before). This version adds the changes listed below.

![Qwen4-35B-A3B on 3x Tesla P100](docs/images/qwen4-3x.png)

## Results

3x Tesla P100-PCIE-16GB (PCIe 3.0 x16 / x16 / x8), Core i9-7900X, 92 GB DDR4, UD-Q4_K_XL, tokens/s.

| | fresh | code edits | doc edits | 39K read | first token | write after read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| this fork, 3 cards | **159.8** | **336.9** | **357.4** | **2176** | 17.9 s | **149.2** |
| this fork, 2 cards | 149.3 | 308.1 | 333.4 | 1897 | 20.5 s | 129.1 |
| upstream's build, 2 cards | 124.6 | 227.5 | 244.8 | 1780 | 21.8 s | 120.4 |

## Against upstream's q4e engine

Upstream's own Qwen4 engine, q4e (Megla123/Scream-P100 `engine-q4e`, commit `fa7d3db`, built with its `build.sh` and
run with its release profiles), measured in the same window on the same server and settings as this fork (stock
clocks, 175 W, `bench.py`, two interleaved passes; its one-chat profile against this fork with `--batch 1`, so each runs
one conversation in its fastest mode):

| 2 cards, one conversation, tokens/s | fresh | code edits | doc edits | 39K read | write after read |
| --- | ---: | ---: | ---: | ---: | ---: |
| upstream's q4e, one-chat profile (`--batch 1`) | **158.3** | **321.1** | **339.2** | **2123** | 129.0 |
| upstream's q4e, four-chat profile (`--batch 4`) | 158.1 | 321.1 | 339.4 | 1982 | 129.0 |
| this fork, 2 cards | 149.2 | 307.4 | 332.2 | 1880 | **130.4** |

On two cards q4e is the faster engine for one conversation: 6% on fresh text, 2-4% on edits and 11% on long reads; this
fork is level writing after the long read. q4e holds 74 GiB of system RAM against this fork's 33 GiB, loads in 180-190 s
against about 100 s, and runs on two cards only. On three cards (above) this fork reaches 159.5 fresh, 337 / 357 on edits and 2179 on the long read, ahead of q4e's two-card figures on every test (fresh, both edits, the long read and writing after it).

## What changed in this version

| tokens/s | previous version | this version | change |
| --- | ---: | ---: | ---: |
| fresh text | 153.0 | **159.8** | +4% |
| code edits | 318.5 | **336.9** | +6% |
| doc edits | 337.9 | **357.4** | +6% |
| write after the 39K read | 142.7 | **149.2** | +5% |
| 2 streams, story (total) | 175.6 | **169.5** | -3% |
| 2 streams, code (total) | 196.8 | **224.5** | +14% |
| 4 streams, story (total) | 211.8 | **214.5** | +1% |
| 4 streams, code (total) | 240.3 | **248.5** | +3% |

Prompt reads are within run-to-run noise of the previous version; the gains are in writing. With several conversations at once, one figure is below the previous version: story writing at 2 streams (169.5 against 175.6, −3.5%); every other is at or above it.

New in this version (each off unless its switch is set; answers bit-identical to the previous version):

| switch | what it does |
| --- | --- |
| `FNX_SH_IN=2`, `FNX_SH_IN_MAX_T=4` | the shared expert runs inside the routed expert launches (no second stream, no fork and join) for windows of up to 4 rows |
| `FNX_SFX=1` | lookup drafts from a hashed 3-gram index of the current conversation (only that conversation; adapted from P100 Laboratory, MIT) |
| `FNX_Q8S_SEG_TWO=1` | attention's q/k/v for wide windows in two launches |
| `FNX_PF_GDN_SPLIT=1`, `FNX_PF_JOBV=8` | prompt reads: the GDN recurrence on twice the blocks; Q5_K gate/up experts on the two-buffer kernel |
| `FNX_BATCH_DRAFT=1` | several conversations: every lane's draft steps in one window |
| `FNX_BATCH_MIN_P=0.7`, `FNX_BATCH_MIN_P_LANES=1` | one conversation on the batch path: its draft chain ends after an unsure draft, as single-conversation drafting does |
| `FNX_ADMIT_SJF=1` (optional) | several prompts arriving together: the shortest is read first (time to first token in a burst −24%) |

The model file is Unsloth's UD-Q4_K_XL with Qwen's 7 Dec MTP (draft) layer: the same answers, longer drafts that stand.

The decode kernels from the previous version (all exact: same arithmetic in the same order):

| switch | what it does |
| --- | --- |
| `FNX_HC_UP8=1` | the hc read's up part on 8 lanes a column instead of 16, so every block runs both of its column shares at once |
| `FNX_ROWS_XS=1` | the expert row kernels stage the job's activation rows in shared memory once a block instead of every lane reading them through L1 |
| `FNX_ROWS_SWIGLU=1` | SwiGLU folded into the down rows (a launch less a layer) |
| `FNX_ROUTE_SPLIT=4` | expert jobs of at most 4 rows, so the row kernels fill every SM |
| `FNX_RR_RQ1=1` | the router on one row a warp pair |
| `FNX_FOLD=15` | with every expert in VRAM, the row kernels' f16 rows come from the router's blocks (a launch less a layer) |
| `FNX_RING_GRID=16` | three cards: the ring sums on 16 blocks |

![Several conversations at once](docs/images/qwen4-3x-streams.png)

Several conversations at once (`--batch 4`, 262K context, our own client, distinct prompts per stream; totals in
tokens/s):

| | story 1 / 2 / 4 streams | code 1 / 2 / 4 streams | 2K / 8K read |
| --- | ---: | ---: | ---: |
| this fork, 3 cards | 127.5 / 169.5 / 214.5 | 184.0 / 224.5 / 248.5 | 1572 / 2204 |
| this fork, 2 cards | 121.5 / 161.0 / 192.5 | 179.5 / 209.5 / 236.5 | 1560 / 1930 |
| upstream's build, 2 cards | 106.2 / 136.1 / 148.6 | 140.3 / 163.1 / 184.3 | 1484 / 1810 |

## Run details

| | |
| --- | --- |
| Drafting | the GGUF's NextN layer (`--mtp nextn`), up to 4 drafts, n-gram lookup 15; drafts accepted: 63% on fresh text, 95% on edits, 63% writing after the long read |
| Context, K/V cache | 768K, int8 |
| Experts in VRAM | all of them |
| VRAM used a card after the set | 15879 / 15879 / 12977 MiB |
| System RAM (engine) | 34.9 GiB loaded, 36.1 GiB after the set |
| Load time | 141 s from a SATA SSD, 96 s from NVMe |
| Sampling | greedy (temperature 0); answers identical across every pass |

An earlier build gave different greedy answers in 2 of about 14 three-card runs. This build gave identical answers in
every pass here and in about 110 answer sets of a soak test, so that is no longer seen.

## Settings

Upstream's Qwen4 profile (`profile/qwen4-35b-q4_k_xl-768k.template.json`, which `setup.sh` writes) with the Qwen4
draft vocabulary and this version's switches, on three cards:

```sh
FNX_ARENA=1 \
FNX_CKPTS=12 \
FNX_CKPT_EVERY=16384 \
FNX_CLOCK_K=3 \
FNX_COPY_BLOCKS=16 \
FNX_COPY_THREADS=256 \
FNX_DMA_SPLIT=2 \
FNX_DRAFT_CALL_MS=1.5 \
FNX_DRAFT_MIN_P=0.7 \
FNX_DRAFT_ROW_MS=10 \
FNX_EXPERT_PROFILE=engine/data/expert-routes-q35.bin \
FNX_EXPERT_RAM_GIB=0 \
FNX_FOLD=15 \
FNX_HC1=3 \
FNX_MTP_NORM_STREAMS=1 \
FNX_NUMA_RING=0 \
FNX_P100_ATTN_DEC=1 \
FNX_P100_DMA=1 \
FNX_PF_ATTN_DEC=0 \
FNX_PF_CONV=3 \
FNX_PF_F16ACC=1 \
FNX_PF_GDN_CHUNK=0 \
FNX_PF_JOBV=8 \
FNX_PF_LEND=0 \
FNX_PF_MOE_Q8=0 \
FNX_PF_PASS=4 \
FNX_PF_PREP=1 \
FNX_PF_SP=1 \
FNX_PF_STAGE_ALL=0 \
FNX_PF_STAGE_MIB=1024 \
FNX_PF_STAGE_ROWS=256 \
FNX_PF_STAGE_USED=768 \
FNX_PF_TAIL_MIB=4096 \
FNX_PREFETCH=0 \
FNX_PREFETCH_MIN_T=2 \
FNX_PREFETCH_WANT=2 \
FNX_PROF=0 \
FNX_QSA_SEL=1 \
FNX_QSA_STAGE=1 \
FNX_QSA_TILE=1 \
FNX_READ_WINDOWS=144 \
FNX_ROUND_MS=27 \
FNX_ROUTE_PRIOR=0 \
FNX_ROWS_BT=128 \
FNX_ROWS_G1=4 \
FNX_SH_IN=2 \
FNX_HC_UP8=1 \
FNX_ROWS_XS=1 \
FNX_ROWS_SWIGLU=1 \
FNX_ROUTE_SPLIT=4 \
FNX_RR_RQ1=1 \
FNX_SH_IN_MAX_T=4 \
FNX_PF_GDN_SPLIT=1 \
FNX_SFX=1 \
FNX_Q8S_SEG_TWO=1 \
FNX_BATCH_DRAFT=1 \
FNX_BATCH_MIN_P=0.7 \
FNX_BATCH_MIN_P_LANES=1 \
FNX_RING_GRID=16 \
CUDA_VISIBLE_DEVICES=0,1,2 \
build/split/strata-split-3 \
  --serve \
  --native <models>/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --mtp nextn \
  --draft-vocab engine/data/draft_vocab_sl_qwen4.bin \
  --max-context 786432 \
  --spec 4 \
  --lookup 15 \
  --conversation-cache-mib 4000 \
  --batch 1
```

## Building

As upstream's guide describes (CUDA 12 for `sm_60`, a llama.cpp checkout for ggml), or with upstream's
`setup.sh --model qwen4_35b`, then:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSCREAM_ENGINE_DIR="$PWD/engine" \
  -DCMAKE_CUDA_ARCHITECTURES=60 -DSTRATA_SPLIT_ARCH=60 -DSCREAM_MODEL=q35 -DSTRATA_SPLIT_CARDS="2;3" \
  -DSTRATA_SPLIT_PF_JOB=96 -DSTRATA_GGML_DIR=<llama.cpp checkout>
cmake --build build --target strata-split-3
```

## How it was measured

Upstream's `bench.py` (fresh text, code and doc edits of a repeated file, a 38.8K-token read and the answer after it),
one slot, greedy, on one server for every column, so upstream's build and this fork see the same hardware. Clocks are
the P100's stock boost (1328 MHz), the power limit 175 W, nothing else running, the model loaded from disk. This
fork's single-conversation figures are the mean of three clean passes (7-8 Dec 2026, within 1% of each other) and
its several-stream figures the mean of two (8 Dec); upstream's are one pass on 4 Dec. "Previous version" is this
branch's release of 4 Dec, on the same server and settings. Several-stream totals come from our own client (`--batch 4`, distinct prompts per stream); upstream's
several-stream row was measured earlier with the clocks capped at 1227 MHz.

## The branches

| branch | model | cards |
| --- | --- | --- |
| [`qwen38fn-3x`](../../tree/qwen38fn-3x) | Qwen3.8 Flash-Next UD-Q4_K_XL | 3 |
| [`qwen38fn-2x`](../../tree/qwen38fn-2x) | Qwen3.8 Flash-Next UD-Q4_K_XL | 2 |
| [`qwen4-3x`](../../tree/qwen4-3x) | Qwen4-35B-A3B UD-Q4_K_XL | 3 |
| [`qwen4-2x`](../../tree/qwen4-2x) | Qwen4-35B-A3B UD-Q4_K_XL | 2 |

Upstream's own README, with the full guide to the engine, is [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).
This fork follows upstream (Megla123/Scream-P100) and keeps its licence.
