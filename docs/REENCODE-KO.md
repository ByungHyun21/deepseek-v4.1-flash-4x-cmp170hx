# Re-encoding the routed experts for Korean (`fitq convert --personalize`)

The served FITQ 2.0 `3.25 bpw` experts come from `AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`,
quantized with `Morrowmake/fitq`'s bundled calibration corpus. Coding is fine on it; Korean
loanwords are not. On 2026-12-30 the same request run against the EXL3 2.9 bpw experts and the
official weights succeeded, so the bit rate is not the cause — the calibration is.

## What was measured (4 × 80 GiB CMP 170HX, 2026-12-30, thinking on, `reasoning_effort: max`)

| Request | FITQ 2.0 `3.25` (served) | official weights |
| --- | --- | --- |
| "복셀로 간단한 지형을 표현하는 파이썬 함수" | ASCII square, 6,715 reasoning tokens | voxel terrain (user's standing test) |
| Define 복셀 / 리깅 / 쿼터니언 / 텍셀 | correct after 2,357 / 2,071 / 1,153 / 412 reasoning tokens | immediate |

The knowledge is there but weakly connected: the model reaches `voxel` only after long
deliberation, and in a build task picks `박스` or `복소수` instead. Outputs also carry Korean
typos (`표혀하고`, `만치`, `픙셀`).

Why the calibration is the cause:

- The bundled corpus (`fitq/text/default_calib.jsonl.gz`, 3,211 documents) is 73 % English,
  4.2 % Korean documents, **0.66 % Korean characters**; the author's held-out set has no
  Korean at all, so the published KL `0.0090` cannot see this.
- The allocation is depth-graded (L00 `1.64` bpw … L06 `2.84`, then 3.3–3.6) and mixes up to
  three codes per layer; experts that Korean text exercises were never activated while
  sensitivity was measured, so they were rated insensitive and got the low codes. English
  survives on redundancy, a rare Korean sub-word combination does not.
- Raising the starved layers to full precision does not help: a hybrid view with L00–L06
  native MXFP4 ([FITQ2-VIEW.md](FITQ2-VIEW.md)) scored 0 / 3 on the terrain request with
  longer reasoning, and `텍셀` ran to the 6,000-token cap without an answer. The Korean
  pathways are spread across layers and experts, not concentrated in the first seven.

So the fix is to let Korean text take part in the sensitivity measurement and give the
solver a little more budget to spend there, not to raise bits by hand.

## Data

`scripts/build_ko_calib.py` builds two disjoint files from public Hugging Face datasets
(downloaded with `hf download`; see the script header for the shards):

| Source | License | Used for | Rows |
| --- | --- | --- | --- |
| `KOREAson/YiSang-STEM_Code-Unfiltered` | Apache-2.0 | Korean STEM / coding Q&A; the English Qwen-style `<think>` block is dropped | 600 calib, 48 eval |
| `MyeongHo0621/korean-quality-cleaned` | CC-BY-NC-SA-4.0 (non-commercial) | Korean instruction following | 400 calib, 32 eval |
| `HAERAE-HUB/KOREAN-WEBTEXT` | not stated (CC100 / OSCAR derived) | technical Korean prose; eval rows are the ones densest in loanwords | 500 calib, 32 eval |
| `gyung/toolllama-korean-function-calling` | Apache-2.0 | Korean function-calling traces, re-split from ChatML into `messages` (English system prompt and tool output, Korean task and answer; capped so they do not dilute the Korean share) | 300 calib, 16 eval |
| oracle | — | the five requests above with a reference answer | 5 eval |

```sh
uv venv ~/deepseek/w6/ko-venv && uv pip install --python ~/deepseek/w6/ko-venv/bin/python pyarrow pandas
~/deepseek/w6/ko-venv/bin/python scripts/build_ko_calib.py \
  --data-dir ~/deepseek/w6/ko-data --out-dir ~/deepseek/w6/ko-calib
```

`ko_calib.jsonl` (about 1.8k rows, ~7M characters) goes to `--personalize`; `ko_eval.jsonl`
(133 rows) goes to `fitq eval`. The split is by content hash over the non-system turns: no
evaluated conversation was calibrated on. Do not put the oracle prompts into the calibration
file. The downloads (`ko-data/`, 1.4 GiB) are not part of the backup; the two JSONL files are.

## How `--personalize` allocates (`fitq/budget/modes.py`)

- The sensitivity stage runs twice: once on the general corpus (bundled 7 domains, 512 rows ×
  2,048 tokens) and once on the personal file. Per expert, the two Fisher scores are combined
  as `(1 - γ) · F_gen + γ · F_pers` with **γ = 0.85** by default (`--personal-layer-weight`),
  the personal side being empirical-Bayes-shrunk so rarely-routed experts are not over-read.
  That objective decides the bits; the general corpus no longer dominates.
- **Reserve Floor.** Before solving, the general-only allocation is computed at a floor
  bitrate `B_floor` and every expert must keep at least that width. `B_floor` is bisected in
  `[target - 0.5, target]` for the highest value that fits; the solver accepts at most a 15 %
  worse general-objective distortion. The run summary reports `reserve_floor_bpw` and
  `reserve_bpw = target - B_floor` (the budget left to the personal objective). If `B_floor`
  reaches the target itself there was nothing to redistribute and the result equals the
  general allocation.
- **Reliability.** γ is scaled down only below 32 rows or 32,768 scored tokens; this file is
  far above both, so γ = 0.85 in full.
- Rounding (LDLQ `H_in` / `H_out`) also sees the personal rows (`DEFAULT_PERSONAL_HESSIAN_BLEND_FRAC = 0.25`).

This is why the target is `3.35`, not `3.25`. At `3.25` the floor can only stay at today's
general allocation if nothing moves, so the solver has to lower `B_floor` to make room — the
code, math and English experts end up at a lower-than-3.25 allocation. At `3.35` the floor
lands near `3.25`: today's allocation is kept whole and the extra `0.1` bpw is what the Korean
objective spends. Check `reserve_floor_bpw ≈ 3.25` in the summary; a floor much below that
means the budget was too tight.

## Prerequisites

| Need | This host |
| --- | --- |
| Fast scratch for `<out>.work` | fitq's sizing matrix: 250–600 GiB for a 200B+ MoE → **after the 4 TB M.2** (120 GiB free today) |
| Host RAM | 128–256 GiB recommended → the planned 128 GiB; `--max-ram`, fewer `--calib-rows` if short |
| GPU | 4 × 80 GiB; the server is down for the run |
| Toolchain | `nvcc` 13.4 present; `pip install -e ".[cuda]"` from the fitq checkout (first run JIT-compiles the encoder, ~1 min) |

Time: `fitq plan <official 1214> --time-probe` gives the ETA on this machine (a 1–2 min GPU
probe). The published `3.25` took about 40 GPU-hours on the author's hardware; expect the
same order, so plan a day or two without the server.

## Conversion

```sh
# 0. sizes, VRAM and host-table footprint on CPU; then the live ETA
fitq plan /data/deepseek/DeepSeek-V4.1-Flash-1214 --bpw 3.35
fitq plan /data/deepseek/DeepSeek-V4.1-Flash-1214 --bpw 3.35 --time-probe

# 1. re-encode: bundled 7-domain corpus stays (coding is kept); Korean sessions steer the
#    extra 0.1 bpw toward the experts they exercise, bounded by the Reserve Floor
fitq convert /data/deepseek/DeepSeek-V4.1-Flash-1214 /data/deepseek/DeepSeek-V4.1-Flash-1214-FITQ-3.35ko \
  --bpw 3.35 --personalize ~/deepseek/w6/ko-calib/ko_calib.jsonl --table fq2 --heal --eval -y

# 2. where did the bits go: per-expert codes vs the 3.25 checkpoint's fitq_manifest.json
fitq eval /data/deepseek/DeepSeek-V4.1-Flash-1214 /data/deepseek/DeepSeek-V4.1-Flash-1214-FITQ-3.35ko \
  --suite default_eval=default --suite ko=~/deepseek/w6/ko-calib/ko_eval.jsonl --out-dir /data/deepseek/eval-3.35ko
```

`--bpw 3.35` keeps the size close to today's: experts 204 → 210 GiB, +1.6 GiB per card, GPU KV
pool about 7.0M tokens instead of 7.9M (measured: the pool is what is left after the weights,
about 550k tokens per GiB per card). `--bpw 3.25` would keep the pool exactly and move bits
from general to Korean instead of adding any. Either way the decision is made on the eval
report: code / math / structured KL within noise of the current checkpoint, `ko` KL lower,
`eval-compare` for the paired test. If `ko` does not improve, the Korean problem is not in
the routed experts and this line stops there.

Optional floor: there is no `--min-bpw`; the way to pin codes is `--width-map
qf-widthmap/1 JSON` (per tensor or per group, `fitq/convert/widthmap.py`). Run the sensitivity
stage first (it writes `work/auto_width_map.json`), raise every expert below `fq2p5` to
`fq2p5`, and convert with `--width-map` + `--allow-split-groups`. Budget mode skips the
sensitivity stage, so a width map built from the *old* checkpoint only changes rounding, not
the allocation — it does not fix the measurement.

## Serving the new checkpoint

As for the `3.25`: `assemble_fitq2_view.py experts` (in place with `--free-shards --resume`
when disk is short), then `official`, a `config/<name>-model/shards.json` inventory, and
`MODEL_ROOT` in `scripts/host.env`. Then the standing test on the served model (terrain
request three times, the four definitions) and `bench_pp_tg.py` against the `3.25` numbers.
Roll back by pointing `MODEL_ROOT` at the `3.25` view again.

## Open

- How many of the personal rows the sensitivity stage samples, and at what token length, is
  not documented; the stage's `rows` / `scored_tokens` summary and `fitq_stats.json` of the
  result show how far the allocation moved and where.
- `fitq eval` runs stateless layers without a KV cache and tops out around 32–64K context;
  long-context quality is checked on the served model.
