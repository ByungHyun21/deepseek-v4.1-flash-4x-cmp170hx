# DeepSeek-V4.1-Flash on four CMP 170HX cards

<!-- sonde-llm:card:start variant=base -->

![Recipe card: deepseek-v4.1-flash-4x-cmp170hx, measured 2026-12-28](docs/img/recipe-card-e04da85d.png)

<!-- sonde-llm:card:end -->

Serving configuration, vLLM image overlay, launch scripts, and benchmarks for DeepSeek-V4.1-Flash-1214 on four NVIDIA CMP 170HX cards.

**Goal.** Run up to sixteen concurrent coding agents on four CMP 170HX cards and 64 GB of host RAM, balancing quality, speed, and concurrency.

- **Model** ([Sources and licences](THIRD_PARTY.md))
  - [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`232.7 GiB` VRAM + `203 GB` official MXFP8 Engram tables on NVMe)
    - [FITQ 2.0 3.25 bpw Healed](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) routed experts across all 40 layers (`L00–L39`, adaptive 3.0–3.5 bpw)
    - Official attention, shared experts, head, DSpark drafter, and Engram tables
  - Paired with the checkpoint’s own DSpark drafter
- **Engine** ([Dockerfile](Dockerfile) · [Patch series](docs/PATCHES.md))
  - [vllm/vllm-openai:v0.34.0](https://hub.docker.com/r/vllm/vllm-openai/tags?name=v0.34.0) (`TP=4`) extended with our pinned GHCR overlay:
    - Custom SM80 kernels: zero-spill FITQ 2.0 decode/prefill on a balanced capmap, CuTe DSL sparse MLA decode and overlapped mHC, 1-launch BF16 `wo_a`, zero-rearm `.cg` `dense_mxfp8`, zero-`gpu_memset` L20 candidate top-k, 256/256 bit-exact inline FP8 indexer ALU, and 0-spill CUDA Split-V sampled top-p
    - PCIe Gen3 collectives and host IO: cut-through Block-16 INT8 true-ring all-reduce (`M=16..256`), BAR1 P2P IPC all-gather (`<=256 KiB`), `L1→L14` CUDA-graph chained parallel `row_store_v3` Engram prefetch (`lookahead=2`, Rank-0 `L1` scale warm), and `c1–c16` wide FULL CUDA graphs to `786,432` tokens
  - [Launcher](scripts/serve.sh): NUMA-bound TP workers inside a 52 GiB container cap
- **Window and KV pool** ([Boot audit][boot-audit] · [Gate report][gate-txt])
  - **786,432** tokens per request (`768K`, input plus output)
  - **16** concurrent slots (`c1–c16` wide FULL decode graphs across the full window)
  - **4,994,466** GPU FP8 MLA KV tokens (`6.35×` window, `+3.5%` vs prior `10-split`) plus **4.71M** host-RAM L2 and **~43.5M** NVMe L3 KV tiers
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - DSpark speculative decoding (up to 5 drafts, calibrated verification width)
  - Prefix caching with host-RAM and NVMe KV tiers, fair prefill
  - On-demand CPU-offloaded vision, reasoning and tool calls, plus optional per-request `-ablit` rank-1 LoRA

## Numbers

Measured on 2026-12-28 UTC at `225 W`/card (`T=1.0, top_p=0.95`, thinking off) on FITQ 2.0 `3.25 bpw` Wave 8 (`sha256:9d1b1915`, optional rank-1 `-ablit` LoRA mounted alongside unmodified base). [Qualify receipt][qualify-json] · [Gate report][gate-txt] · [768K check][ctx768k] · [Notes][notes]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode) and a **ceiling** (`65K` cached-code prompts, where speculative acceptance peaks).

<p align="center">
  <img src="docs/img/decode.svg?v=27021b96" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg?v=42b5a0ad" alt="Prefill and decode by context depth: appended prefill tok/s (top) and single-stream decode tok/s (bottom) from 4K to 752K tokens" width="49%" />
</p>

<!-- sonde-llm:numbers:start variant=base receipt=bench/results/2026-12-28-dsv41-1214-fitq2-w8/qualify.json -->

Measured 2026-12-28 with sonde-llm 0.1.2 in qualify mode on `ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:9d1b1915f240147b5e195f8bd1ab744017971f24ad16b964bad13f5808321ba7`, variant `base`, receipt sha256 `eafb134f`.

| KL report | Reference | Mean KL (nats) | Top-1 agreement | Status |
| --- | --- | ---: | ---: | --- |
| kl | deepseek-ai/DeepSeek-V4.1-Flash-1214 (1214-official-mxfp4-ref) | 0.0252 | 94.84 % | measured, not judged |

<details>
<summary>Fresh prompts and cached code full table (2026-12-28 UTC)</summary>

| Cell | Requests | Decode p50 (tok/s) | Decode p10 (tok/s) | Decode aggregate (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Floor · 1 stream | 12 | 226.1 | 178.2 | 226.0 | 200.6 | 0.58 / 0.61 | 12.1 |
| Floor · 4 streams | 40 | 116.0 | 93.5 | 454.8 | 409.3 | 0.68 / 1.69 | 18.4 |
| Floor · 8 streams | 40 | 78.3 | 60.7 | 630.7 | 560.9 | 0.68 / 3.11 | 23.6 |
| Floor · 16 streams | 40 | 50.0 | 41.1 | 787.7 | 687.6 | 0.71 / 5.67 | 33.6 |
| Floor (deep · 128K) · 1 stream | 8 | 195.8 | 185.4 | 202.8 | 175.8 | 0.78 / 0.82 | 12.5 |
| Floor + long context · 16 streams | 42 | 47.2 | 38.4 | 741.0 | 634.7 | 1.04 / 5.68 | 37.3 |
| Ceiling · 1 stream | 1 | 346.1 | 346.1 | 346.1 | 319.6 | 0.49 / 0.49 | 12.7 |
| Ceiling · 16 streams | 16 | 85.5 | 83.7 | 1,374.7 | 1,254.5 | 1.85 / 3.29 | 29.1 |

Decode p50 and p10 are per-stream rates (tokens after the first over first-to-last frame time). Decode aggregate sums concurrent stream rates while all streams decode together. Burst is total generated tokens over cell wall time, including prefill and queueing. TTFT is time to the first output frame; request time is TTFT p50 plus median generated tokens over decode p50. Early stops are answers that ended before max tokens.

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-28 UTC)</summary>

| Depth | Prompt tokens | TTFT p50 (s) | Prefill (tok/s) | Decode p50 (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| 4K | 4,146 | 0.71 | 5,806.2 | 214.6 |
| 8K | 8,245 | 0.74 | 5,622.6 | 193.0 |
| 16K | 16,409 | 1.23 | 6,676.1 | 164.0 |
| 32K | 32,770 | 2.13 | 7,694.9 | 202.2 |
| 64K | 65,571 | 4.01 | 8,171.2 | 197.7 |
| 128K | 131,022 | 7.86 | 8,332.6 | 195.0 |
| 256K | 262,006 | 19.3 | 6,797.3 | 161.1 |
| 512K | 523,804 | 33.1 | 7,924.3 | 157.6 |
| 752K | 769,078 | 34.2 | 7,176.6 | 138.2 |

</details>

<!-- sonde-llm:numbers:end -->

### Quality against official

End-to-end live-server `sonde-llm kl` against official `deepseek-ai/DeepSeek-V4.1-Flash-1214` on chat-templated `sampled/v2` (`3,752` completion tokens across 7 domains including 6K–7.4K sparse attention and tool calls, top-20, FP8 KV; [sampled/v2 report][kl-v2-json] · [raw frozen report][kl-json]), paired with weight-only `fitq eval` ([HF quant card](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw)):

![Teacher-forced KL divergence of served FITQ 2.0 3.25 bpw Wave 8 against official DeepSeek-V4.1-Flash-1214 on chat-templated sampled/v2: 0.0087 nats mean KL, 96.70% top-1 agreement, 1/2,546 high-confidence flips, -0.45% ΔPPL](docs/img/kl.png?v=96c74541)

| Measurement (served `FITQ 2.0 3.25 bpw` 40L + Wave 8) | Forward KL | Top-1 | Code KL / Top-1 | HC flips (`p ≥ 0.90`) |
| --- | ---: | ---: | ---: | ---: |
| **Live TP=4 vLLM (`sampled/v2`, 3,752 chat tokens, FP8 KV)** | **0.0087** | **96.70%** | **0.0015 / 99.22%** | **1 / 2,546** |
| Weight-only (`fitq eval`, 90.1K fixed A8 tokens, BF16 KV) | `0.0090` | `97.30%` | `0.0026 / 98.92%` | `5 / 58,768` |

<details>
<summary>Cross-checkpoint comparison on legacy raw frozen corpus (1,648 BOS-less tokens, FP8 KV)</summary>

| Checkpoint (live TP=4 vLLM, identical raw corpus) | Forward KL | Top-1 | Code KL / Top-1 | GPU KV pool |
| --- | ---: | ---: | ---: | ---: |
| **Served (`FITQ 2.0 3.25 bpw` 40L + Wave 8)** | **0.0252** | **94.84%** | **0.0123 / 97.46%** | **4.99M** |
| Wave 16 (`10-split`, prior public) | 0.0244 | 94.72% | 0.0140 / 96.91% | 4.82M |
| Optional `-ablit` (`NEAR-AI r=1 wo_b`) | 0.0287 | 94.36% | 0.0131 / 97.28% | 4.84M |

Raw-corpus totals include a `0.61` nat `pos 1..5` startup spike shared by all runs because the model sets `add_bos_token: false` (`pos 51+` steady-state KL is `0.0086`, matching `sampled/v2`).

</details>

- **Live serving fidelity (`FITQ 2.0 3.25 bpw` Healed):** on chat-templated `sampled/v2`, live TP=4 vLLM (`0.0087` nats, `0.0010` tools, `0.0013` structured, `0.0015` code, `0.0029` at 6K–7.4K sparse attention, `1 / 2,546` high-confidence flips) matches weight-only `fitq eval` (`0.0090`); the legacy raw-corpus `0.0252` reflected a BOS-less `pos 1..5` startup spike (`0.61` nats) and still trims GPU weights `5.7 GiB` while growing GPU KV **+3.5%** (`4.82M → 4.99M`) over `10-split`.
- **Terminal-Bench 4.1 (served `1214` `10-split`):** **54.0%** (`34 / 63` CPU tasks; `51.5%` / `34 / 66` full-suite lower bound; `55.7%` excluding 2 agent timeouts) vs DeepSeek’s `61.1%` 10-repeat reference over a 10h 18m soak (`1.226B` prompt tokens, `98.61%` cache hit, `0` errors; [Summary][tb41]). Earlier Terminal-Bench 4.0 scored **44.4%** CPU (`42.4%` full) vs `42.3%` official ([Summary][tb4]).

### Serving checks and probes

- **Long context and vision** ([Gate report][gate-txt] · [768K check][ctx768k]): **741.0 tok/s** across 16 streams with one at 380K (`1.04 s` TTFT); peak VRAM at `761K` was `291.6 / 304.0 GB` (`0 / 22,654` rank-vote mismatches); **1.05 s** TTFT on a 65-screenshot history with CPU vision offload.
- **Host-RAM KV tier** ([KV notes][kv-notes] · [Evidence][evidence]): **1.51 s** to restore a 300K prefix from host RAM (`60–78 s` cold); 12× 250K sessions at `c8` hit **100%** cache on turns 2–3 (`12.6 s` vs `97.6 s`).
- **Verification gate** ([Gate report][gate-txt]): **88 / 88** strict checks passed (`0` fail, `0` warn, `0` Xids, `0` volatile ECC; `8/8` identical `c8` numerics streams at `0.000000` KL vs Wave 6).

## Quick start

Requires x86-64 Linux, Docker with the NVIDIA Container Toolkit, four memory-unlocked CMP 170HX cards (`3 × 80 GiB` + `1 × 64 GiB`, or `4 × 80 GiB`) with BAR1 P2P access, 64 GB host RAM, and 700 GB free NVMe.

```sh
docker pull ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:9d1b1915f240147b5e195f8bd1ab744017971f24ad16b964bad13f5808321ba7
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 8108c1f477ea07125394e8be834696f6f9b13cfe
hf download AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw
# Launch with scripts/serve.sh using the flags in config/served.json (see docs/REPRODUCING.md)
```

For rebuilding from source or mounting the optional MIT-licensed rank-1 `-ablit` LoRA ([NEAR-AI adapter](https://huggingface.co/NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1), `0.83 MB`, `wo_b`), see [docs/REPRODUCING.md](docs/REPRODUCING.md) and [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

**Agent clients must send each assistant turn’s `reasoning_content` back alongside its content and tool calls.** The server keeps `drop_thinking=false` by default to retain prior reasoning turns.

## Changes, configs, and patches applied

Recent milestones, newest first ([Dockerfile](Dockerfile) · [patches](docs/PATCHES.md) · [switches](docs/CONFIGURATION.md) · [full history](docs/HISTORY.md)):

- **FITQ 2.0 3.25 bpw Wave 8 (`sha256:9d1b1915`, 2026-12-28)** ([Qualify][qualify-json] · [KL][kl-json] · [Image](bench/results/2026-12-28-dsv41-1214-fitq2-w8/publish.json))
  - Adds 0-spill/0-stack SM80 CUDA C++ Split-V sampled top-p radix sampler (native `int64`+`int32` mapping), 256/256 bit-exact inline BF16 `e4m3fn` ALU on paged MQA and block-split indexer, zero-rearm `.cg` flag on `dense_mxfp8` SwiGLU (`bar5` at `M=48`), `L1→L14` CUDA-graph Engram prefetch chain, and Rank-0 `L1` Engram scale pre-warm
  - **88/88** PASS, **4.994M** GPU KV (`+601`), KL **0.0087** `sampled/v2` (`0.0252` raw frozen, `+0.0000` vs Wave 6, `8/8` identical `c8` numerics), `floor@c4` **18.44 ms** (`-5.9%`), `floor@c8` **630.7** (`+7.1%`), `floor@c16` **787.7** (`+5.1%`), `floor-long@c16` **741.0** (`+4.9%`), `ceiling@c1` **346.1** (`+6.1%`), `ceiling@c16` **1,374.7** (`+1.3%`)
- **FITQ 2.0 3.25 bpw Wave 6 (`sha256:ba81f6da`, 2026-12-27)** ([Receipt](bench/results/2026-12-27-dsv41-1214-fitq2-w6/qualify.json)): moves all 40 routed expert layers to FITQ 2.0 `3.25 bpw` Healed with zero-spill SM80 `fitq2_w9` kernels, deduplicated `w13_suh`, balanced `layers_384=19` capmap (`4.99M` KV, `+3.5%`), zero-`gpu_memset` L20 candidate top-k v2, and in-place BF16 `inv_rope`
- **Wave 16 (`sha256:1104601a`, 2026-12-24)** ([Receipt](bench/results/2026-12-24-dsv41-1214-wave16/qualify.json)): 1-launch SM80 BF16 `wo_a`, MXFP4 `PAIRED_GU KS=4`, FITQ 1.0 `PairedGU Split-K=2`, CuTe `sparse_mla` `L2::128B`, `dense_mxfp8` `bar5` M-split, and INT8 true-ring V5a (`M=16..256`)
- **Earlier 1214 & 1017 waves (2026-10-19 – 2026-12-23):** Waves 6B–10A (BAR1 P2P IPC AllGather V2, CuTe DSL sparse MLA + mHC, cut-through INT8 AR) and earlier milestones archived in [docs/HISTORY.md](docs/HISTORY.md) and [bench/results](bench/results)

## Progression across served configurations

![DeepSeek serving history from November 16 to December 28, with decode at 1, 4, 8 and 16 streams, time to first token, prefill, GPU KV capacity and KL](docs/img/release-history.svg?v=8a1bfbec)

Hollow points are legacy cached-code summaries; solid points (Dec 7–28) are fresh-prompt qualifications (`T=1.0, top_p=0.95` from Dec 27 onward). [Wide PNG](docs/img/release-history-wide.png?v=b25a92a2) · [Wide SVG](docs/img/release-history-wide.svg?v=46ffa0a7) · [Chart inputs](bench/history-chart.json) · [Serving history](docs/HISTORY.md)

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1214-fitq2-w8**<br>`26-12-28` | 226.0 (226.1) | 454.8 (116.0) | 630.7 (78.3) | 787.7 (50.0) | 0.58<br>0.71 | 7.30k | 4.99M | `eafb134f` | FITQ 2.0 3.25 bpw 40L Wave 8: CUDA Split-V top-p, bit-exact indexer FP8 ALU, Dense .cg flag, Engram L1->L14 chain |
| **1214-fitq2-w6**<br>`26-12-27` | 228.7 (234.8) | 448.6 (111.8) | 589.0 (74.5) | 749.2 (47.0) | 0.54<br>0.79 | 7.27k | 4.99M | `c4c1a292` | 1214 FITQ 2.0 3.25bpw Healed Option A Wave 6 + ctx768k (100% FITQ 2.0 L00-L39 experts, W9b --use_fast_math 0-spill mB7 decode, native int32 topk_ids, 0-gpu_memset L20 TopK v2, in-place BF16 inv_rope, balanced capmap 4.99M GPU KV, T=1.0 p=0.95) |
| *Workload changed between the rows above and below (floor\_deep, generator, request.temperature, request.top\_p): not comparable* |  |  |  |  |  |  |  |  |  |
| **1214-wave16**<br>`26-12-24` | 232.0 (223.1) | 518.2 (134.9) | 697.4 (91.6) | 878.5 (54.5) | 0.52<br>0.78 | 7.46k | 4.82M | `a92d6da8` | 1214 10-split Wave 16 + ctx768k (1-launch SM80 CUDA wo_a BF16 grouped GEMM, MXFP4 W13 PAIRED_GU KS=4 I=640/384, true-ring INT8 V5a M=16..256, FITQ PairedGU Split-K=2 + fused route/rot1024, CuTe sparse MLA L2::128B, dense MXFP8 bar5 M=48, 4.82M GPU KV) |
| **1214-wave10a**<br>`26-12-23` | 238.1 (238.2) | 483.4 (126.6) | 641.5 (84.2) | 834.9 (53.0) | 0.51<br>0.74 | 7.36k | 4.82M | `1ee00f00` | 1214 10-split Wave 10A + ctx768k (100% bit-exact BAR1 P2P IPC AllGather V2 <=256 KiB + CuTe DSL sparse MLA decode + overlapped CuTe DSL mHC + 4x-sharded TC Markov + Engram lookahead=2 + dense MXFP8 SwiGLU M<=32, 4.82M GPU KV) |
| **1214-wave9c**<br>`26-12-23` | 244.4 (255.1) | 470.6 (118.4) | 629.8 (78.7) | 824.7 (51.1) | 0.54<br>1.02 | 7.32k | 4.82M | `ca3cd715` | 1214 10-split Wave 9C + ctx768k (CuTe DSL sparse MLA decode + overlapped CuTe DSL mHC stream + 4x-sharded TC Markov + cross-chunk Engram lookahead=2 + dense MXFP8 SwiGLU M<=32, 4.82M GPU KV) |

<details>
<summary>Earlier releases (10)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1214-wave8d**<br>`26-12-21` | 212.1 (222.3) | 455.4 (117.0) | 608.0 (76.1) | 784.6 (46.9) | 0.54<br>0.86 | 6.71k | 4.84M | `c72f3e55` | 1214 10-split Wave 8D + ctx768k (0-spill bit-exact sparse decode v3 partial+single-pass, Engram row_store_v2 parallel pread + L14 decode deferral, mxfp4-v2-r4 PAIRED_GU KS=1/TW=1, zero-KV-loss straggler capmap, hoisted MQA K-reuse, L20 SM-weighted TP4 sharding, 4.84M GPU KV) |
| **1214-wave7b**<br>`26-12-21` | 214.5 (211.0) | 453.0 (116.3) | 619.0 (76.3) | 773.4 (50.9) | 0.52<br>0.88 | 6.53k | 4.84M | `c7ca7058` | 1214 10-split Wave 7B + ctx768k (cut-through kTrueRing INT8 Block-16 all-reduce at M=20..48, zero-sync SM80 radix prefill top-k, 4.84M GPU KV) |
| **1214-wave6b**<br>`26-12-21` | 204.9 (202.7) | 443.9 (115.8) | 595.8 (76.8) | 753.2 (47.3) | 0.60<br>0.90 | 6.53k | 4.84M | `ef98d35d` | 1214 10-split Wave 6B + ctx768k (1M compact u64 cand reader, K-reuse MQA, hoisted predecode, RETAIN_COMPRESSED_KV 38->4 gathers, packed u8[264] Engram FP8 AG, 4.84M GPU KV) |
| **1214-wave5f**<br>`26-12-20` | 209.9 (194.0) | 442.0 (108.8) | 579.1 (74.0) | 739.4 (47.4) | 0.59<br>0.79 | 5.89k | 4.84M | `8f932b73` | 1214 10-split Wave 5f + ctx768k (SM80 sparse prefill v2, exact-FP32 MXFP8 prefill dequant, zero-sync BF16-radix sampled top-p, 0-spill FITQ k128, CUDA split-list Marlin prefill, embed dedup, M48 ksplit_nobarrier, static multi-CTA topk_u64, 4.84M GPU KV) |
| *Workload changed between the rows above and below (floor\_long.context\_tokens, prefill.depths): not comparable* |  |  |  |  |  |  |  |  |  |
| **1214-wave3d**<br>`26-12-20` | 217.1 (224.6) | 432.4 (111.5) | 587.3 (73.6) | 733.2 (47.8) | 0.56<br>0.87 | 5.65k | 4.83M | `9efddaa8` | 1214 10-split Wave 3d + ctx768k (one-pass CUDA K-gather, Split-K Ozaki-3 hc_prenorm_gemm, 1-AG static-buf Engram WKV, zero-sync Triton greedy direct, 768K c16 wide graphs) |
| **1214-wave2**<br>`26-12-20` | 197.1 (195.5) | 431.5 (110.2) | 572.1 (72.3) | 734.0 (44.8) | 0.58<br>0.79 | 5.31k | 4.84M | `9c407328` | 1214 10-split Wave 2 (c16 wide FULL graphs, fitq-shared-prep, INT8 prefill DMA, indexer_tp_shard_min_rows=1024, balanced 126-SM capmap, KV NaN guard) |
| **1214-wave1**<br>`26-12-17` | 214.3 (227.6) | 431.0 (106.9) | 526.7 (68.1) | 701.8 (43.0) | 0.59<br>0.67 | 4.40k | — | `3de15414` | 1214 10-split + fused H8 + Deepinfer-SM80 (det_align_v2, moe_prefill_split, vision offload, expandable_after_kv) |
| **d64421d48b7a**<br>`26-12-15` | 211.4 (210.6) | 430.1 (107.8) | 567.4 (71.0) | 660.3 (42.2) | 0.57<br>0.91 | 4.57k | 4.53M | `0211480e` | — |
| **8302d53c02f9**<br>`26-12-15` | 213.4 (225.2) | 421.0 (108.2) | 539.4 (70.0) | 692.6 (43.6) | 0.74<br>0.95 | 4.47k | 4.59M | `7b372b5c` | — |
| **thin-4dd8318ce0e3**<br>`26-12-15` | 206.7 (226.2) | 401.9 (102.9) | 527.2 (67.2) | 634.0 (40.6) | 0.71<br>1.03 | 4.37k | 3.17M | `d6abfeb7` | — |

</details>

Release is the release label, else the image tag, above the date measured (UTC). Floor columns hold the floor cell's decode aggregate with its per-stream decode p50 in parentheses (tok/s); TTFT is the p50 at each concurrency its header lists, in seconds. Prefill is the mean appended prefill rate over the ramp steps on a cached prefix (tok/s), or the mean cold prefill rate, marked cold, without them. KV pool is the served pool in tokens. Receipt is the first eight hex digits of the receipt file's hash.
A workload-changed row, or the summary of the earlier releases when it names one, separates receipts that measured different workloads (the named components differ): numbers above it do not compare with numbers below.

<!-- sonde-llm:progression:end -->

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Four NVIDIA CMP 170HX (GA100), memory-unlocked (`3 × 80 GiB` + `1 × 64 GiB` = `304 GiB` HBM2e, 108/126 SMs, driver 615.71.09)</li><li>PCIe Gen3 x16 per card, <strong>PCIe P2P enabled</strong> via BAR1 P2P driver, `225 W` cap (`170tune`: `1,865–2,237 GB/s` HBM2e)</li></ul> |
| Host and memory | <ul><li>AMD EPYC 7371 (16 cores, 4 NUMA dies, one TP worker per die), `64 GB` DDR4-2667</li><li>Two Samsung 970 EVO Plus 2 TB NVMe drives in RAID0 (`6.5 GB/s`, model shards and `203 GB` Engram tables; <a href="docs/CONFIGURATION.md#host-and-os-tuning">host tuning</a>)</li></ul> |

## Method, caveats and repository map

- **Method:** `## Numbers` comes from one 2026-12-28 UTC `sonde-llm` qualify run (`T=1.0, top_p=0.95`) on `sha256:9d1b1915`, feeding the card, charts, and progression row ([Notes][notes] · [Benchmark archive](bench/results))
- **Prefill ramp and fresh prompts:** from 8K onward each ramp step appends to the cached prefix of the step before; fresh-prompt cells use a new prefix per request
- **Run-to-run variation:** greedy decode does not repeat bit-for-bit across runs (`±2.1–2.6%` c4/c8 step spread); daily qualifications mount the optional `-ablit` adapter alongside the base model ([Reproducing](docs/REPRODUCING.md))
- **Repository map**
  - **Config and launch:** [Serving config](config/served.json) · [Launcher](scripts/serve.sh) · [Switches](docs/CONFIGURATION.md) · [Gotchas](docs/GOTCHAS.md)
  - **Build and benchmarks:** [Build guide](docs/REPRODUCING.md) · [Patches](docs/PATCHES.md) · [History](docs/HISTORY.md) · [Benchmark archive](bench/results) · [Third-party licences](THIRD_PARTY.md)

Original recipe work uses the [MIT licence](LICENSE). Third-party code and model assets carry their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md) and [NOTICE](NOTICE) (including `vllm-exl3` under AGPL-3.0-only and A4NX kernels under Apache-2.0).

[notes]: bench/results/2026-12-15-dsv41-1214/NOTES.md
[qualify-json]: bench/results/2026-12-28-dsv41-1214-fitq2-w8/qualify.json
[gate-txt]: bench/results/2026-12-28-dsv41-1214-fitq2-w8/gate.json
[kl-json]: bench/results/2026-12-28-dsv41-1214-fitq2-w8/kl.json
[kl-v2-json]: bench/results/2026-12-28-dsv41-1214-fitq2-w8/kl-sampled-v2.json
[ctx768k]: bench/results/2026-12-20-dsv41-1214-wave3d/ctx768k-results.json
[boot-audit]: bench/results/2026-12-15-dsv41-1214-10split-fused/boot-audit.json
[kv-notes]: bench/results/2026-12-05-dram-l2/NOTES.md
[evidence]: bench/results/2026-12-05-dram-l2/evidence.json
[tb41]: bench/results/2026-12-16-terminal-bench-4-1/summary.json
[tb4]: bench/results/2026-12-04-terminal-bench-4/summary.json
