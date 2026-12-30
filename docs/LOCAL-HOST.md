# Local host notes (2026-12-30)

Bring-up record for the FITQ 2.0 `3.25 bpw` AB1 server on 4 × CMP 170HX 80 GiB
(EPYC 7452, 107 GB RAM, 250 W per card, PCIe Gen4 x16). Launch tree: this worktree.

## Layout on this host

- View: `~/deepseek/models/DeepSeek-V4.1-Flash-1214-W6-view` (86 files, 221.66 GiB: 40
  `fitq2-LNN.safetensors`, 6 hard-linked and 40 extracted official shards), built by
  `scripts/assemble_fitq2_view.py` (see [FITQ2-VIEW.md](FITQ2-VIEW.md)); official `1214`
  checkpoint with the Engram shards: `~/deepseek/models/DeepSeek-V4.1-Flash-1214`;
  caches: `~/deepseek/w6-cache`.
- The view was converted in place (`experts --free-shards --resume`): the 52 FITQ 2.0 source
  shards are unlinked as their layers are converted, so only the small files of
  `~/deepseek/models/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw` remain. Rebuilding means
  downloading them again (`hf download … --revision 22e72506`, 204 GiB).
- `scripts/host.env` is host-local and untracked (`MODEL_ROOT`, `OFFICIAL_ROOT`,
  `CACHE_ROOT`, `ADAPTER_ROOT`, `HOST_RAM_CAP_GIB`, `SERVE_IMAGE`, `PORT`). `PORT=18084`;
  `SERVE_IMAGE` is the AB1 image `sha256:aecfc583…`; the base-only profile (empty
  `ADAPTER_ROOT`) drops the `-fast` alias and the LoRA flags.
- After phase `official`, write the launcher's inventory:
  `python3 scripts/make_w6_shards.py --model-root <view-dir>` (`config/w6-model/shards.json`,
  which `scripts/serve.py` validates when present).
- Service: `systemctl --user start|stop|restart|status dsv41-w6` — runs
  `scripts/serve.py --check` then `--run` (foreground `docker run --rm`), linger is on, so it
  survives SSH sessions and reboots; enabled (`default.target.wants`) so it comes up at boot
  after polling for 4 GPUs, 12 P2P cells, the docker daemon, and an idle MoNaiZi. Logs:
  `journalctl --user -u dsv41-w6 -f`.
- MoNaiZi shares the port and the cards; it runs as a **system** unit with `Restart=always`
  (`monaizi.service`), so switching engines is `sudo systemctl stop monaizi.service` and then
  `systemctl --user start dsv41-w6` (about 8 minutes to health), and back with the reverse.

## Plan fixes that were needed to boot

- `config/served.json` = the upstream export (AB1 after merging upstream/main 2026-12-29) with
  `--served-model-name local deepseek-v4.1-flash-1214 deepseek-v4.1-flash-1214-fast`,
  `--host 0.0.0.0`, and **without the file binds whose `docker/` sources differ from the baked
  image** (25 from Wave 10, 3 more for AB1: `dsv41_indexer_sparse.py`,
  `deepseek_v41/compressor.py`, `v1/core/sched/utils.py`). They would replace the image's
  FITQ 2.0 loader and AB1 scheduler with the December copies. 49 binds are kept.
- `scripts/serve.py`: binds without a `mode` are read-only; optional W6 inventory; plan image.
- `docker/front-tail/{c16/dflash/speculator.py,long-decode/model_runner.py}` synced to the
  digests pinned in the plan (`validate_plan` refuses to start otherwise).
- The plan enables the 8 GiB host-RAM KV tier only (`--kv-offloading-size 8`); no NVMe L3 tier
  is configured, so nothing large is written under `CACHE_ROOT`.

## Disk (2026-12-30, after the in-place conversion)

936 GB volume: official 476 GB, view 222 GiB, AB1 image 37 GB, about 120 GB free. The EXL3
2.9bpw weights and the two Morrowmake images were removed (both on DATA1).
