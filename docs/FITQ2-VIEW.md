# Assembling the FITQ 2.0 `3.25 bpw` Wave 10 model view

The FITQ 2.0 Option A images (Wave 10 `ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:77914f2e…`,
and the 2026-12-29 AB1 image `sha256:aecfc583…`, which carries the same loader markers
`_FITQ2_MARKER`, `FITQ2_WORDS_TO_CODE_ID` and `fitq2_expert_layers` in `/opt/a4nx-tp4/a4nx_tp4_hook.py`)
loads one directory at `/model-view`. That directory is a hybrid: the 40 routed expert
layers come from `AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`, everything else
(attention, shared experts, lm_head, vision, DSpark drafter) from the official
`deepseek-ai/DeepSeek-V4.1-Flash-1214`. The Engram shards stay outside the view and are
mounted at `/official`.

`scripts/assemble_fitq2_view.py` builds that view. It is plain Python 3 (no numpy/torch).

## Why a converter is needed

The HF repository stores FITQ 2.0's own layout. Nothing in the image reads it: the loader
consumes the EXL3-style container that the TP4 hook (`/opt/a4nx-tp4/a4nx_tp4_hook.py`,
`detect_codebook` and the FITQ2 branch at lines ~455–500) checks per expert linear.

| HF repository (`fitq_manifest.json` records) | Container in the view |
| --- | --- |
| `layers.L.ffn.experts.M.gate_up.streams` `U32 [320, 288, W]`, `…down.streams` `U32 [144, 320, W]` | `…experts.M.w1.trellis` / `w3.trellis` `I16 [320, 144, 2W]` (gate/up tiles split), `w2.trellis` `I16 [144, 320, 2W]` |
| `s_row` `F32 [n]`, `out_signs` `U32 [n/32]`, record `unit` | `wN.svh` `F32 [n]` = `unit * s_row * out_signs`. The Wave 10 FITQ 2.0 kernels scale the decoded `q - centre` by `svh` only, so the record's `unit` must travel in `svh`; without it the layer output is ~`1/(u_gate u_up u_down)` (≈275× for layer 0) too large and the kernels' SwiGLU clamp at 10 saturates every expert |
| `LL.in.ffn.experts.gate_up.signs` (per layer), `LL.in.ffn.experts.M.down.signs` (per expert), `U32 [k/32]` | `w1/w3.suh` `F16 [5120]`, `w2.suh` `F16 [2304]` = `±1` from the sign bits |
| per-tensor code `fq1p5…fq4` | `wN.a4nx` `I32 []` = `0x46495432` ("FIT2", `exl3._FITQ2_MARKER` 1179210802 in the Wave 10 image); the image's hook maps `2W` → code id (24/28/32/40/48/56/64 int16 words, `FITQ2_WORDS_TO_CODE_ID`) |

The container math matches `fitq/FORMAT.md` and the kernel source shipped in the image
(`/opt/a4nx-src/vendor/csrc/moe_prefill.cu`): the spec unrotates with
`U = blockdiag(H/√b)·diag(s_in)` and `W = diag(s_out)·H·W̃·H·diag(s_in)` scaled by `s_row`;
the kernel computes `x * suh` then a normalised H128, and on the output side H128 then `* svh`.
So `suh` is the raw `±1` sign vector (no `1/√128` folded in) and `svh` carries `s_row`
together with the output sign.

## Usage

```sh
# 1. experts: FITQ 2.0 shards -> one fitq2-LNN.safetensors per layer (about 204 GiB, ~10 s per layer)
python3 scripts/assemble_fitq2_view.py experts \
  --fitq2-dir /data/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw --out-dir /data/deepseek/model-view

# 2. official: non-routed tensors from the official checkpoint + index/config/tokenizer
python3 scripts/assemble_fitq2_view.py official \
  --official-dir /data/deepseek/DeepSeek-V4.1-Flash-1214 --out-dir /data/deepseek/model-view

# (optional) show what phase 2 will link/extract/skip, needs only the official index file
python3 scripts/assemble_fitq2_view.py plan --official-index model.safetensors.index.json
```

Phase 1 can be re-run for a subset (`--layers 3,4`); the index merges. Only shards 4–55 of
the HF repository are needed (routed experts and their sign tables); the dense, drafter,
vision and Engram shards of that repository are not used.

The view is a second copy of the 204 GiB of experts. When the official checkpoint leaves
no room for both on one volume, convert in place:

```sh
python3 scripts/assemble_fitq2_view.py experts --free-shards --resume \
  --fitq2-dir /data/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw --out-dir /data/deepseek/model-view
```

Each `model-000NN-of-00065.safetensors` (NN 4–55) is unlinked as soon as every layer with a
tensor in it has been converted — after that layer's own checks passed and after the index
and report were written, so a killed run resumes with the layers that are still missing and
never loses track of a deleted shard. Peak use is the source plus the first five layer
outputs (about 18 GiB), since the first shard becomes free after layer 4. The HF layout is
layer-major (52 shards for 40 layers, 1–3 shards per layer, no shard spans more than two
layers), so the peak never approaches both copies. The small files (index, manifest, config)
are kept. Sign tables are read per layer for this reason; rebuilding from the HF layout
after an in-place conversion means downloading the 52 shards again.

The view's `quantization_config` (in `config.json` and `quantization_config.json`) lists the
40 layers in `fitq2_expert_layers`, the key the Wave 10 image's `exl3.py` reads before it
allocates parameters: FITQ 2.0 layers keep an FP32 `svh` and bypass the uniform-rate and
`K_words % 8` rules of the older A4NX / FITQ 1.0 path (which cannot represent the `fq1p75`
code, 28 words).

**Do not bind the repository's thin-layer copies over the Wave 10 image.** The plan's
`bind_inputs` still list the December 2–23 sources under `docker/`; 25 of them differ from the
files baked into the image (`exl3.py`, `a4nx_tp4_hook.py`, the `_a4nx_tp4_*` kernels and the
dispatch table among them). Binding them downgrades the loader to the pre-FITQ-2.0 code, which
rejects the mixed-rate experts (`EXL3 trellis K_words not multiple of 8`). `serve.py` therefore
runs with those binds removed from `config/served.json`; the 52 identical ones are kept.
Repeat the comparison for every new image before launching (`docker run --rm --entrypoint
sha256sum <image> <bound paths>` against the repository copies): after the AB1 merge three
more binds differ from the image (`dsv41_indexer_sparse.py`, `deepseek_v41/compressor.py`,
`v1/core/sched/utils.py`) and are dropped as well, leaving 49.
Phase 2 hard-links the six official shards that hold no main routed experts or Engram
tensors (`model-00001/00002/00043–00046`), extracts the non-routed tensors of the 40 mixed
shards (`model-00003…00042`) into `official-*.safetensors`, skips the two Engram shards
(`00047`, `00048`), and writes `model.safetensors.index.json`, `config.json` with the `exl3`
`quantization_config` (`scope: dsv41_main_routed_experts_only`, no `source_expert_layers`,
`mtp_experts: source`, `non_routed_quantization: deepseek_v4_fp8`), the same block as
`quantization_config.json`, and the tokenizer files.

Then point the launch plan at it: `MODEL_ROOT=<view>`, `OFFICIAL_ROOT=<official 1214 dir>`,
and on four equal 80 GiB cards unset `VLLM_EXL3_MOE_TP_SMALL_CARD` and set
`VLLM_MXFP4_MOE_CAPMAP=0` (see [REPRODUCING.md](REPRODUCING.md)).

## Keeping some expert layers native (hybrid view)

Phase 2 takes the FITQ 2.0 layer set from `fitq2-experts.index.json`, whatever it is. Layers
missing from it keep their official MXFP4 routed experts, which the image loads through
Marlin: `/opt/dsv41/tools/patch_vllm_a4nx.py` routes every layer listed in
`quantization_config.source_expert_layers` to `Mxfp4Config().get_quant_method()` and only
the rest go through the FITQ 2.0 hook. The view lists the two sets in
`fitq2_expert_layers` / `source_expert_layers`, the index metadata in `mxfp4_layers` /
`a4nx_layers`. The official checkpoint is one routed layer per shard (`model-00003…00042`),
so a native layer is a whole-shard hard link and costs no extraction.

```sh
# existing all-FITQ view as the source of the FITQ layers; L00-L06 become native MXFP4
mkdir -p /data/deepseek/model-view-w6n7
for L in $(seq 7 39); do ln /data/deepseek/model-view/fitq2-L$(printf %02d $L).safetensors /data/deepseek/model-view-w6n7/; done
# fitq2-experts.index.json / .report.json filtered to layers 7..39 (phase A output of that view)
python3 scripts/assemble_fitq2_view.py official --official-dir /data/deepseek/DeepSeek-V4.1-Flash-1214 \
  --out-dir /data/deepseek/model-view-w6n7 --native-layers 0,1,2,3,4,5,6 --reuse-from /data/deepseek/model-view
```

`--reuse-from` hard-links the `official-*.safetensors` of an earlier all-FITQ view for every
shard without a native layer (same keep set, byte-identical). `serve.py` accepts a view that
matches any `config/*-model/shards.json`; add one for the new view.

Two things are needed to serve a hybrid on the AB1 image. `serve.py` forces
`VLLM_MXFP4_MOE_CAPMAP=0` on four equal cards (stock uniform TP4), and the image's
`dsv41_mxfp4_v2_runtime.finish_capmapped_load` prints `layer._mxfp4_tp_shard`, which only
the capmap path sets — every native layer dies at load with `AttributeError`. The plan binds
`docker/front-tail/piecewise/dsv41_mxfp4_v2_runtime.py` over it (that print reads the
attribute with a default; nothing else changes).

Measured on 4 × 80 GiB CMP 170HX (2026-12-30, base-only profile): seven native layers load
on all four ranks (`MXFP4_V2_LAYER L0…L6 shard=None`), weights grow 5.5 GiB per card and the
GPU KV pool halves, 7,900,073 → 4,100,563 tok. It did not change the Korean failures that
motivated it (see [REENCODE-KO.md](REENCODE-KO.md)), so the all-FITQ view stays the default.

## Checks performed by the converter

- Every `streams` tensor is `U32` with the expected tile grid, and its `W` matches the
  manifest's `code` and the hook's word table.
- `w1 + w3` tiles reassemble to the original `gate_up.streams` bytes, `w2` equals
  `down.streams`; the per-layer SHA-256 of the streams equals that of the written trellis.
- Sign tables: unused high bits are zero; `suh` holds only `+1.0/−1.0`; gate and up share one
  `suh` per layer (the hook deduplicates and asserts this).
- `svh` is recomputed from `s_row` and `out_signs` for sampled experts of every converted layer.

## Validation on 4 × 80 GiB CMP 170HX (2026-12-28)

`sonde-llm` is the author's in-house tool and needs a separately served reference, so the
live-KL table cannot be reproduced here. What was checked instead:

- **Container vs reference decoder.** Layer 0, TP rank-0 slice, driven through the image's
  own hook (`a4nx_tp4_hook.build` + `_launch`, `fitq2_w9_g5_d4_p6`) and compared with the
  partial SwiGLU expert computed from `Morrowmake/fitq`'s CPU decoder (original basis):
  cosine `0.9999`, norm ratio `1.000`, on the decode (8 rows) and prefill (128 rows) paths.
  Before `unit` was folded into `svh` the same check gave cosine `0.89` and ratio `≈275`,
  and the served model emitted random tokens — this is the test that pins the convention.
- **Decoded weights vs the official MXFP4 experts** (`layers.0.ffn.experts.0`, `fitq`
  reader): correlation `0.59` gate/up and `0.61` down (layer 0 is `fq1p5`/`fq1p75`), `0.00`
  for the crossed gate/up assignment — the fused `gate_up` rows are gate first.
- **Served model** (Wave 10 image `77914f2e…`, base-only profile, 1,048,576 ctx, GPU KV
  7,647,333 tok): deterministic at `T=0`; 24/24 known-answer probe with thinking off;
  coherent code/math/English. Short Korean prompts with thinking off get confused replies
  (the model says it does not understand "김치"); with thinking on the Korean is fine.
- **Throughput** (`bench_pp_tg.py`, thinking on, 225 W): prefill 2,728 / 4,012 / 6,466 tok/s
  at 1K / 8K / 33K; decode 351 (code) / 248 (prose) tok/s. One card sits at Gen2 x16.

The checkpoint's `3.25 bpw` is an average over adaptive per-tensor codes (`fq1p5…fq4`);
layer 0 averages 1.64 bpw. Quality is the author's `fitq eval` result (pooled KL `0.0090`).
The allocation is depth-graded — layer averages 1.64 / 1.93 / 1.98 / 2.35 / 2.38 / 2.51 /
2.84 bpw for L00–L06, 3.3–3.6 for L09–L35, 3.12 / 3.20 for L36–L37 — and up to three codes
per layer, so a "3.4 bpw" layer still holds hundreds of experts at 3.0. The bundled
calibration corpus is 0.66 % Korean characters; what that leaves out, and how to re-encode
for Korean, is in [REENCODE-KO.md](REENCODE-KO.md).
