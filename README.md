# DeepSeek-V4.1-Flash on four CMP 170HX cards

<!-- sonde-llm:card:start variant=base -->

![Recipe card: deepseek-v4.1-flash-4x-cmp170hx, measured 2026-12-27](docs/img/recipe-card-945053eb.png)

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
    - Custom SM80 kernels: zero-spill FITQ 2.0 decode/prefill on a balanced capmap, CuTe DSL sparse MLA decode and overlapped mHC, 1-launch BF16 `wo_a`, fused `dense_mxfp8`, and zero-`gpu_memset` L20 candidate top-k
    - PCIe Gen3 collectives and host IO: cut-through Block-16 INT8 true-ring all-reduce (`M=16..256`), BAR1 P2P IPC all-gather (`<=256 KiB`), parallel `row_store_v2` Engram prefetch (`lookahead=2`), and `c1–c16` wide FULL CUDA graphs to `786,432` tokens
  - [Launcher](scripts/serve.sh): NUMA-bound TP workers inside a 52 GiB container cap
- **Window and KV pool** ([Boot audit][boot-audit] · [Gate report][gate-txt])
  - **786,432** tokens per request (`768K`, input plus output)
  - **16** concurrent slots (`c1–c16` wide FULL decode graphs across the full window)
  - **4,993,865** GPU FP8 MLA KV tokens (`6.35×` window, `+3.5%` vs prior `10-split`) plus **4.71M** host-RAM L2 and **~43.5M** NVMe L3 KV tiers
- **Enabled features** ([All switches](docs/CONFIGURATION.md))
  - DSpark speculative decoding (up to 5 drafts, calibrated verification width)
  - Prefix caching with host-RAM and NVMe KV tiers, fair prefill
  - On-demand CPU-offloaded vision, reasoning and tool calls, plus optional per-request `-ablit` rank-1 LoRA

## Numbers

Measured on 2026-12-27 UTC at `225 W`/card (`T=1.0, top_p=0.95`, thinking off) on FITQ 2.0 `3.25 bpw` Wave 6 (`sha256:ba81f6da`, optional rank-1 `-ablit` LoRA mounted alongside unmodified base). [Qualify receipt][qualify-json] · [Gate report][gate-txt] · [768K check][ctx768k] · [Notes][notes]

Benchmarks bracket coding-agent throughput between a **floor** (uncached writing and reasoning prompts with mixed prefill and decode) and a **ceiling** (`65K` cached-code prompts, where speculative acceptance peaks).

<p align="center">
  <img src="docs/img/decode.svg?v=bcc1824f" alt="Decode throughput: aggregate output tok/s at 1, 4, 8 and 16 streams for floor, floor + long context, and cached code" width="49%" />
  <img src="docs/img/prefill.svg?v=7572dfaf" alt="Prefill and decode by context depth: appended prefill tok/s (top) and single-stream decode tok/s (bottom) from 4K to 752K tokens" width="49%" />
</p>

<!-- sonde-llm:numbers:start variant=base receipt=bench/results/2026-12-27-dsv41-1214-fitq2-w6/qualify.json -->

Measured 2026-12-27 with sonde-llm 0.1.0 in qualify mode on `ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:ba81f6da7da79d7e458f4db42a165f0b48195f39a68f8b17dfafdcc3fbbdba91`, variant `base`, receipt sha256 `c4c1a292`.

| KL report | Reference | Mean KL (nats) | Top-1 agreement | Status |
| --- | --- | ---: | ---: | --- |
| official | deepseek-ai/DeepSeek-V4.1-Flash-1214 (1214-official-mxfp4-ref) | 0.0252 | 94.84 % | measured, not judged |

<details>
<summary>Fresh prompts and cached code full table (2026-12-27 UTC)</summary>

| Cell | Requests | Decode p50 (tok/s) | Decode p10 (tok/s) | Decode aggregate (tok/s) | Burst (tok/s) | TTFT p50 / p99 (s) | Step p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Floor · 1 stream | 12 | 234.8 | 180.5 | 228.7 | 204.5 | 0.54 / 0.58 | 12.3 |
| Floor · 4 streams | 40 | 111.8 | 86.8 | 448.6 | 402.9 | 0.68 / 1.81 | 19.6 |
| Floor · 8 streams | 40 | 74.5 | 61.5 | 589.0 | 519.5 | 0.70 / 3.47 | 24.5 |
| Floor · 16 streams | 40 | 47.0 | 37.7 | 749.2 | 652.4 | 0.79 / 6.10 | 35.0 |
| Floor (deep · 128K) · 1 stream | 8 | 192.5 | 182.8 | 194.0 | 169.6 | 0.76 / 0.81 | 12.9 |
| Floor + long context · 16 streams | 42 | 44.8 | 38.7 | 706.5 | 615.4 | 0.75 / 5.31 | 39.6 |
| Ceiling · 1 stream | 1 | 326.3 | 326.3 | 326.3 | 301.5 | 0.52 / 0.52 | 12.9 |
| Ceiling · 16 streams | 16 | 84.6 | 82.9 | 1,356.5 | 1,247.9 | 1.74 / 3.04 | 29.3 |

</details>

<details>
<summary>Prefill and decode at depth full table (2026-12-27 UTC)</summary>

| Depth | Prompt tokens | TTFT p50 (s) | Prefill (tok/s) | Decode p50 (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| 4K | 4,086 | 0.68 | 6,006.1 | 164.4 |
| 8K | 8,159 | 0.77 | 5,424.8 | 177.6 |
| 16K | 16,269 | 1.23 | 6,667.2 | 268.8 |
| 32K | 32,423 | 2.10 | 7,685.0 | 200.3 |
| 64K | 64,902 | 3.88 | 8,386.6 | 178.2 |
| 128K | 129,673 | 7.94 | 8,156.6 | 159.0 |
| 256K | 259,268 | 19.1 | 6,788.2 | 154.9 |
| 512K | 518,313 | 32.8 | 7,896.4 | 141.2 |
| 752K | 760,902 | 33.7 | 7,190.2 | 155.1 |

</details>

<!-- sonde-llm:numbers:end -->

### Quality against official

End-to-end live-server `sonde-llm kl` against official `deepseek-ai/DeepSeek-V4.1-Flash-1214` (1,648 positions, top-20, FP8 KV; [KL report][kl-json]), paired with weight-only `fitq eval` ([HF quant card](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw)):

![Teacher-forced KL divergence of served FITQ 2.0 3.25 bpw Wave 6 against official DeepSeek-V4.1-Flash-1214: 0.0252 nats mean KL, 94.84% top-1 agreement, 0/1,001 high-confidence flips, +1.28% ΔPPL](docs/img/kl.png?v=2c12f707)

| Checkpoint | Harness / KV | Forward KL | Top-1 | Code KL / Top-1 | GPU KV pool |
| --- | --- | ---: | ---: | ---: | ---: |
| **Served (`FITQ 2.0 3.25 bpw` 40L + Wave 6)** | **Live vLLM `sonde-llm kl` (FP8 KV)** | **0.0252** | **94.84%** | **0.0123 / 97.46%** | **4.99M** |
| Wave 16 (`10-split`, prior public) | Live vLLM `sonde-llm kl` (FP8 KV) | 0.0244 | 94.72% | 0.0140 / 96.91% | 4.82M |
| Optional `-ablit` (`NEAR-AI r=1 wo_b`) | Live vLLM `sonde-llm kl` (FP8 KV) | 0.0287 | 94.36% | 0.0131 / 97.28% | 4.84M |
| *Weight-only:* `FITQ 2.0 3.25 bpw` 40L | `fitq eval` 90.1K A8 (BF16 KV) | `0.0090` | `97.30%` | `0.0026 / 98.92%` | 4.99M |

- **Why FITQ 2.0 3.25 bpw Healed:** lowers weight-only KL (`0.0090` vs `0.0097`), live code KL (`0.0123` vs `0.0140`), and max KL (`1.2422` vs `2.2643`) with `0 / 1,001` high-confidence flips and `WITHIN_FLOOR` `c8` numerics (`98.51%` top-1), trims GPU weights `5.7 GiB`, and grows GPU KV **+3.5%** (`4.82M → 4.99M`).
- **Terminal-Bench 4.1 (served `1214` `10-split`):** **54.0%** (`34 / 63` CPU tasks; `51.5%` / `34 / 66` full-suite lower bound; `55.7%` excluding 2 agent timeouts) vs DeepSeek’s `61.1%` 10-repeat reference over a 10h 18m soak (`1.226B` prompt tokens, `98.61%` cache hit, `0` errors; [Summary][tb41]). Earlier Terminal-Bench 4.0 scored **44.4%** CPU (`42.4%` full) vs `42.3%` official ([Summary][tb4]).

### Serving checks and probes

- **Long context and vision** ([Gate report][gate-txt] · [768K check][ctx768k]): **706.5 tok/s** across 16 streams with one at 380K (`0.75 s` TTFT); peak VRAM at `761K` was `291.6 / 304.0 GB` (`0 / 24,749` rank-vote mismatches); **1.13 s** TTFT on a 65-screenshot history with CPU vision offload.
- **Host-RAM KV tier** ([KV notes][kv-notes] · [Evidence][evidence]): **1.51 s** to restore a 300K prefix from host RAM (`60–78 s` cold); 12× 250K sessions at `c8` hit **100%** cache on turns 2–3 (`12.6 s` vs `97.6 s`).
- **Verification gate** ([Gate report][gate-txt]): **87 / 87** strict checks passed (`0` fail, `0` warn, `0 MiB` swap growth, `0` Xids, `0` volatile ECC).

## Quick start

Requires x86-64 Linux, Docker with the NVIDIA Container Toolkit, four memory-unlocked CMP 170HX cards (`3 × 80 GiB` + `1 × 64 GiB`, or `4 × 80 GiB`) with BAR1 P2P access, 64 GB host RAM, and 700 GB free NVMe.

```sh
docker pull ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:ba81f6da7da79d7e458f4db42a165f0b48195f39a68f8b17dfafdcc3fbbdba91
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 8108c1f477ea07125394e8be834696f6f9b13cfe
hf download AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw
# Launch with scripts/serve.sh using the flags in config/served.json (see docs/REPRODUCING.md)
```

For rebuilding from source or mounting the optional MIT-licensed rank-1 `-ablit` LoRA ([NEAR-AI adapter](https://huggingface.co/NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1), `0.83 MB`, `wo_b`), see [docs/REPRODUCING.md](docs/REPRODUCING.md) and [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

**Agent clients must send each assistant turn’s `reasoning_content` back alongside its content and tool calls.** The server keeps `drop_thinking=false` by default to retain prior reasoning turns.

## Changes, configs, and patches applied

Recent milestones, newest first ([Dockerfile](Dockerfile) · [patches](docs/PATCHES.md) · [switches](docs/CONFIGURATION.md) · [full history](docs/HISTORY.md)):

- **FITQ 2.0 3.25 bpw Wave 6 (`sha256:ba81f6da`, 2026-12-27)** ([Qualify][qualify-json] · [KL][kl-json] · [Image](bench/results/2026-12-27-dsv41-1214-fitq2-w6/publish.json))
  - Moves all 40 routed expert layers to FITQ 2.0 `3.25 bpw` Healed with zero-spill SM80 `fitq2_w9` kernels, deduplicated `w13_suh`, balanced `layers_384=19` capmap, zero-`gpu_memset` L20 candidate top-k v2, and in-place BF16 `inv_rope`
  - **87/87** PASS, **4.99M** GPU KV (`+3.5%`), KL **0.0252** (`code` `0.0123`, max `1.2422`, `0/1,001` hc-flips), `floor@c16` **749.2**, `ceiling@c16` **1,356.5**, `prefill@64k` **8,387** (`T=1.0, p=0.95`)
- **Wave 16 (`sha256:1104601a`, 2026-12-24)** ([Receipt](bench/results/2026-12-24-dsv41-1214-wave16/qualify.json)): 1-launch SM80 BF16 `wo_a`, MXFP4 `PAIRED_GU KS=4`, FITQ 1.0 `PairedGU Split-K=2`, CuTe `sparse_mla` `L2::128B`, `dense_mxfp8` `bar5` M-split, and INT8 true-ring V5a (`M=16..256`)
- **Waves 6B–10A (2026-12-21 – 2026-12-23):** BAR1 P2P IPC AllGather V2 ([Wave 10A](bench/results/2026-12-23-dsv41-1214-wave10a/qualify.json)), CuTe DSL sparse MLA + overlapped mHC ([Wave 9C](bench/results/2026-12-23-dsv41-1214-wave9c/qualify.json)), `row_store_v2` Engram + L14 deferral ([Wave 8D](bench/results/2026-12-21-dsv41-1214-wave8d/qualify.json)), cut-through INT8 AR ([Wave 7B](bench/results/2026-12-21-dsv41-1214-wave7b/qualify.json)), and retained compressed KV ([Wave 6B](bench/results/2026-12-21-dsv41-1214-wave6b/qualify.json))
- **Earlier 1214 & 1017 waves (2026-10-19 – 2026-12-20):** archived in [docs/HISTORY.md](docs/HISTORY.md) and [bench/results](bench/results)

## Progression across served configurations

![DeepSeek serving history from November 16 to December 27, with decode at 1, 4, 8 and 16 streams, time to first token, prefill, GPU KV capacity and KL](docs/img/release-history.svg?v=25e6274b)

Hollow points are legacy cached-code summaries; solid points (Dec 7–27) are fresh-prompt qualifications (`T=1.0, top_p=0.95` from Dec 27 onward). [Wide PNG](docs/img/release-history-wide.png) · [Wide SVG](docs/img/release-history-wide.svg) · [Chart inputs](bench/history-chart.json) · [Serving history](docs/HISTORY.md)

<!-- sonde-llm:progression:start variant=base -->

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1214-fitq2-w6**<br>`26-12-27` | 228.7 (234.8) | 448.6 (111.8) | 589.0 (74.5) | 749.2 (47.0) | 0.54<br>0.79 | 7.27k | 4.99M | `c4c1a292` | FITQ 2.0 3.25 bpw 40L Wave 6 + `ctx768k`, `fitq2_w9` kernels, L20 TopK v2, `T=1.0 p=0.95` |
| *Workload changed between the rows above and below (floor\_deep, generator, request.temperature, request.top\_p): not comparable* |  |  |  |  |  |  |  |  |  |
| **1214-wave16**<br>`26-12-24` | 232.0 (223.1) | 518.2 (134.9) | 697.4 (91.6) | 878.5 (54.5) | 0.52<br>0.78 | 7.46k | 4.82M | `a92d6da8` | `10-split` Wave 16: 1-launch BF16 `wo_a`, MXFP4 `KS=4`, INT8 AR V5a, FITQ `Split-K=2` |
| **1214-wave10a**<br>`26-12-23` | 238.1 (238.2) | 483.4 (126.6) | 641.5 (84.2) | 834.9 (53.0) | 0.51<br>0.74 | 7.36k | 4.82M | `1ee00f00` | `10-split` Wave 10A: bit-exact BAR1 P2P IPC AllGather V2 (`<=256 KiB`) |
| **1214-wave9c**<br>`26-12-23` | 244.4 (255.1) | 470.6 (118.4) | 629.8 (78.7) | 824.7 (51.1) | 0.54<br>1.02 | 7.32k | 4.82M | `ca3cd715` | `10-split` Wave 9C: CuTe DSL sparse MLA + overlapped mHC + Engram `lookahead=2` |
| **1214-wave8d**<br>`26-12-21` | 212.1 (222.3) | 455.4 (117.0) | 608.0 (76.1) | 784.6 (46.9) | 0.54<br>0.86 | 6.71k | 4.84M | `c72f3e55` | `10-split` Wave 8D: sparse decode v3, `row_store_v2` + L14 deferral, MQA K-reuse |

<details>
<summary>Earlier releases (9)</summary>

| Release | Floor c1 (tok/s) | Floor c4 (tok/s) | Floor c8 (tok/s) | Floor c16 (tok/s) | TTFT (s)<br>c1<br>c16 | Prefill | KV pool | Receipt | Description |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **1214-wave7b**<br>`26-12-21` | 214.5 (211.0) | 453.0 (116.3) | 619.0 (76.3) | 773.4 (50.9) | 0.52<br>0.88 | 6.53k | 4.84M | `c7ca7058` | Cut-through INT8 Block-16 AR (`M=20..48`), radix prefill top-k |
| **1214-wave6b**<br>`26-12-21` | 204.9 (202.7) | 443.9 (115.8) | 595.8 (76.8) | 753.2 (47.3) | 0.60<br>0.90 | 6.53k | 4.84M | `ef98d35d` | Retained compressed KV (`38 -> 4`), 1M `u64` cand reader, FP8 Engram AG |
| **1214-wave5f**<br>`26-12-20` | 209.9 (194.0) | 442.0 (108.8) | 579.1 (74.0) | 739.4 (47.4) | 0.59<br>0.79 | 5.89k | 4.84M | `8f932b73` | Sparse prefill v2, exact-FP32 MXFP8 prefill dequant, BF16-radix top-p |
| *Workload changed between the rows above and below (floor\_long.context\_tokens, prefill.depths): not comparable* |  |  |  |  |  |  |  |  |  |
| **1214-wave3d**<br>`26-12-20` | 217.1 (224.6) | 432.4 (111.5) | 587.3 (73.6) | 733.2 (47.8) | 0.56<br>0.87 | 5.65k | 4.83M | `9efddaa8` | One-pass K-gather, Ozaki-3 `hc_prenorm`, `768K` `c16` wide graphs |
| **1214-wave2**<br>`26-12-20` | 197.1 (195.5) | 431.5 (110.2) | 572.1 (72.3) | 734.0 (44.8) | 0.58<br>0.79 | 5.31k | 4.84M | `9c407328` | `c16` wide FULL graphs, INT8 prefill DMA, balanced 126-SM capmap |
| **1214-wave1**<br>`26-12-17` | 214.3 (227.6) | 431.0 (106.9) | 526.7 (68.1) | 701.8 (43.0) | 0.59<br>0.67 | 4.40k | — | `3de15414` | `10-split` + fused H8 + Deepinfer-SM80 + vision offload |
| **d64421d48b7a**<br>`26-12-15` | 211.4 (210.6) | 430.1 (107.8) | 567.4 (71.0) | 660.3 (42.2) | 0.57<br>0.91 | 4.57k | 4.53M | `0211480e` | — |
| **8302d53c02f9**<br>`26-12-15` | 213.4 (225.2) | 421.0 (108.2) | 539.4 (70.0) | 692.6 (43.6) | 0.74<br>0.95 | 4.47k | 4.59M | `7b372b5c` | — |
| **thin-4dd8318ce0e3**<br>`26-12-15` | 206.7 (226.2) | 401.9 (102.9) | 527.2 (67.2) | 634.0 (40.6) | 0.71<br>1.03 | 4.37k | 3.17M | `d6abfeb7` | — |

</details>

Floor columns show aggregate decode (per-stream p50 in parentheses); TTFT is p50 in seconds; Prefill is mean appended rate; Receipt is the first eight hex digits of the receipt hash.

<!-- sonde-llm:progression:end -->

## Hardware

| Part | Details |
| --- | --- |
| GPUs | <ul><li>Four NVIDIA CMP 170HX (GA100), memory-unlocked (`3 × 80 GiB` + `1 × 64 GiB` = `304 GiB` HBM2e, 108/126 SMs, driver 615.71.09)</li><li>PCIe Gen3 x16 per card, <strong>PCIe P2P enabled</strong> via BAR1 P2P driver, `225 W` cap (`170tune`: `1,865–2,237 GB/s` HBM2e)</li></ul> |
| Host and memory | <ul><li>AMD EPYC 7371 (16 cores, 4 NUMA dies, one TP worker per die), `64 GB` DDR4-2667</li><li>Two Samsung 970 EVO Plus 2 TB NVMe drives in RAID0 (`6.5 GB/s`, model shards and `203 GB` Engram tables; <a href="docs/CONFIGURATION.md#host-and-os-tuning">host tuning</a>)</li></ul> |

## Method, caveats and repository map

- **Method:** `## Numbers` comes from one 2026-12-27 UTC `sonde-llm` qualify run (`T=1.0, top_p=0.95`) on `sha256:ba81f6da`, feeding the card, charts, and progression row ([Notes][notes] · [Benchmark archive](bench/results))
- **Prefill ramp and fresh prompts:** from 8K onward each ramp step appends to the cached prefix of the step before; fresh-prompt cells use a new prefix per request
- **Run-to-run variation:** greedy decode does not repeat bit-for-bit across runs (`±2.1–2.6%` c4/c8 step spread); daily qualifications mount the optional `-ablit` adapter alongside the base model ([Reproducing](docs/REPRODUCING.md))
- **Repository map**
  - **Config and launch:** [Serving config](config/served.json) · [Launcher](scripts/serve.sh) · [Switches](docs/CONFIGURATION.md) · [Gotchas](docs/GOTCHAS.md)
  - **Build and benchmarks:** [Build guide](docs/REPRODUCING.md) · [Patches](docs/PATCHES.md) · [History](docs/HISTORY.md) · [Benchmark archive](bench/results) · [Third-party licences](THIRD_PARTY.md)

Original recipe work uses the [MIT licence](LICENSE). Third-party code and model assets carry their respective licences in [THIRD_PARTY.md](THIRD_PARTY.md) and [NOTICE](NOTICE) (including `vllm-exl3` under AGPL-3.0-only and A4NX kernels under Apache-2.0).

[notes]: bench/results/2026-12-15-dsv41-1214/NOTES.md
[qualify-json]: bench/results/2026-12-27-dsv41-1214-fitq2-w6/qualify.json
[gate-txt]: bench/results/2026-12-27-dsv41-1214-fitq2-w6/gate.json
[kl-json]: bench/results/2026-12-27-dsv41-1214-fitq2-w6/kl.json
[ctx768k]: bench/results/2026-12-20-dsv41-1214-wave3d/ctx768k-results.json
[boot-audit]: bench/results/2026-12-15-dsv41-1214-10split-fused/boot-audit.json
[kv-notes]: bench/results/2026-12-05-dram-l2/NOTES.md
[evidence]: bench/results/2026-12-05-dram-l2/evidence.json
[tb41]: bench/results/2026-12-16-terminal-bench-4-1/summary.json
[tb4]: bench/results/2026-12-04-terminal-bench-4/summary.json
