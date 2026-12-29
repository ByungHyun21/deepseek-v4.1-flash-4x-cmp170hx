# Serve the 1214 FITQ 2.0 `3.25 bpw` Option A Wave 10 model

## Host prerequisites

- Use Linux x86-64, Docker with the NVIDIA Container Toolkit, and four memory-unlocked CMP 170HX cards (`3 × 80 GiB` + `1 × 64 GiB`, or `4 × 80 GiB`). Published measurements used the mixed-capacity host (`304 GiB` total HBM2e).
- Enable the CMP mailbox unlock and BAR1 peer access. Verify read/write P2P across all six GPU pairs with `nvidia-smi topo -p2p r` and `nvidia-smi topo -p2p w` (required for the true-ring all-reduce and BAR1 P2P IPC AllGather). The reference host runs four Gen3 ×16 links, tested per-card `170tune` settings, and a `225 W` power limit per card. [Hardware details](../README.md#hardware) · [cmpunlocker](https://github.com/amoghmunikote/cmpunlocker) · [170tune](https://github.com/cachenetics/170tune).
- Use local NVMe for model storage and Engram reads. Allow at least `700 GB` free on one filesystem for downloads and assembled weights (the two official Engram shards account for `203 GB`), plus space for the Docker image and optional `74 GiB` NVMe L3 KV tier. Install Python 3.10+ and `huggingface_hub`.

## 1. Pull the qualified FITQ 2.0 Wave 10 image

The published Linux amd64 GHCR image contains the complete FITQ 2.0 Option A Wave 10 runtime (vLLM 0.34.0 + SM80 Wave 1–16 kernels, FITQ 2.0 zero-spill `fitq2_w9` decode + all-7 `p6` prefill, shared 0-VRAM in-place packed CuTe mHC, `D=512` `2×256` split sparse prefill V3, zero-`gpu_memset` L20 candidate top-k v2, in-place BF16 `inv_rope`, CuTe DSL `4.8.0`, 1-launch SM80 CUDA `wo_a`, zero-fence BAR1 P2P IPC AllGather V3 `<=512 KiB`, chunked true-ring INT8 V6 `M=16..1024`, 0-spill CUDA Split-V sampled top-p, bit-exact inline FP8 indexer ALU, and `dsv41_ablit_r7` LoRA plugins):

```sh
docker pull ghcr.io/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx@sha256:77914f2e2f1d2fdaf0e1906a8e696067663d3d4fdcfd80ee84234dffa51c73f3
```

## 2. Download the 1214 FITQ 2.0 model inputs

The current served checkpoint combines two MIT-licensed Hugging Face repositories:

1. **Official `1214` checkpoint:** [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) — supplies non-routed weights (attention, shared experts, lm_head, DSpark drafter) and the two `203 GB` official MXFP8 Engram shards.
2. **FITQ 2.0 `3.25 bpw` Healed routed experts:** [AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) — supplies FITQ 2.0 `3.25 bpw` healed (`rot_in=1024`) routed experts for all 40 layers (`L00–L39`).
3. **Optional `-ablit` rank-1 LoRA:** [NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1](https://huggingface.co/NEAR-AI/DeepSeek-V4.1-Flash-1214-cyber-abliterated-lora-v1/tree/9947707210a139c610e923229c65fadac5a1698f) (`0.83 MB`, MIT) if you want the per-request `deepseek-v4.1-flash-1214-ablit` and `-ablit-fast` aliases alongside the unmodified base model.

[Checkpoint revisions and licences](../THIRD_PARTY.md) · [Exported Wave 10 launch plan](../config/served.json).

## 3. Configure and launch

[config/served.json](../config/served.json) exports the complete FITQ 2.0 Wave 10 environment (`242` env vars), container options (`52 GiB` memory cap, `12 GiB` `/dev/shm` for the `8 GiB` host-RAM KV tier, host networking, `CAP_SYS_NICE`, unlimited memlock), and vLLM CLI flags (`786,432`-token API budget via `DSV41_API_MAX_TOKENS=786432`, `16` concurrent slots, `fp8_ds_mla` KV cache).

- Mount the assembled all-40L FITQ 2.0 view at `/model-view`, the official `1214` directory (containing the Engram shards) at `/official`, and (optionally) the `NEAR-AI` adapter at `/lora/deepseek-v4.1-flash-1214-ablit`.
  - The view is built from the two checkpoints with [`scripts/assemble_fitq2_view.py`](../scripts/assemble_fitq2_view.py); the container it writes and the checks it runs are described in [FITQ2-VIEW.md](FITQ2-VIEW.md).
- Bind each TP worker to its local NUMA node (`--numa-bind-nodes ...`), pin `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and set `VLLM_EXL3_MOE_TP_SMALL_CARD` to the `nvidia-smi` serial of your `64 GiB` card (or unset it and set `VLLM_MXFP4_MOE_CAPMAP=0` on four equal `80 GiB` cards).
- Check health on loopback after boot with `curl -fsS http://127.0.0.1:8001/health` and `curl -fsS http://127.0.0.1:8001/v1/models`.

## Scope of the checked-in `Dockerfile` and legacy `1017` helper scripts

Be explicit about what the checked-in build/assembly scripts target today:

- **`Dockerfile` and `scripts/publish-image.sh`** reproduce the **December 2–11 `vLLM 0.34.0` + SM80 base image** (`1017` A4NX + bounded 48-row indexer + serving profile). Subsequent Wave 1–16 and FITQ 2.0 Option A Wave 10 kernels were layered as thin release images directly onto that qualified base and published to GHCR by digest (`sha256:77914f2e…`).
- **`scripts/prepare-model.sh` (`assemble_front_tail.py`) and `scripts/serve.py` (`config/front-tail-model/shards.json`)** still target the earlier December 2 `1017` `24 MXFP4 + 16 A4NX` shard inventory; for the current `1214` FITQ 2.0 Option A Wave 10 stack, pull the digest-pinned GHCR image above and use the settings exported in [config/served.json](../config/served.json).

For the historical December 2–11 source-build instructions:

```sh
docker build --platform linux/amd64 --build-arg MAX_JOBS=2 -t deepseek-cmp170hx:local .
```

`PROFILE_BASE` can still be passed to `docker build` to rebuild only the final profile stage on CPU against a published digest. [Dockerfile](../Dockerfile) · [Patch series](../docs/PATCHES.md).
