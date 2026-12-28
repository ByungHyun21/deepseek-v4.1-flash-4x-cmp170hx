# W6 local host notes (2026-12-28)

Bring-up record for the FITQ 2.0 `3.25 bpw` Wave 10 server on 4 × CMP 170HX 80 GiB
(EPYC 7452, 107 GB RAM, 225 W per card, one card at Gen2 x16). Launch tree: this worktree.

## Layout on this host

- View: `~/deepseek/models/DeepSeek-V4.1-Flash-1214-W6-view` (built by
  `scripts/assemble_fitq2_view.py`, see [FITQ2-VIEW.md](FITQ2-VIEW.md)); official `1214`
  checkpoint (Engram shards included): `~/deepseek/models/DeepSeek-V4.1-Flash-1214`;
  caches: `~/deepseek/w6-cache`.
- `scripts/host.env` is host-local and untracked (`MODEL_ROOT`, `OFFICIAL_ROOT`,
  `CACHE_ROOT`, `ADAPTER_ROOT`, `HOST_RAM_CAP_GIB`, `SERVE_IMAGE`, `PORT`). `PORT=18084`
  shares the port the Qwen lane used; the base-only profile (empty `ADAPTER_ROOT`) drops the
  `-fast` alias and the LoRA flags.
- After phase `official`, write the launcher's inventory:
  `python3 scripts/make_w6_shards.py --model-root <view-dir>` (`config/w6-model/shards.json`,
  which `scripts/serve.py` validates when present).
- Service: `systemctl --user start|stop|restart|status dsv41-w6` — runs
  `scripts/serve.py --check` then `--run` (foreground `docker run --rm`), linger is on, so it
  survives SSH sessions and reboots. Logs: `journalctl --user -u dsv41-w6 -f`.

## Plan fixes that were needed to boot

- `config/served.json` = the upstream Wave 10 export with `--served-model-name local
  deepseek-v4.1-flash-1214 deepseek-v4.1-flash-1214-fast`, and **without the 25
  `bind_inputs` whose `docker/` sources are older than the baked image** (they replaced the
  image's FITQ 2.0 `exl3.py`/`a4nx_tp4_hook.py` with the December-12 FITQ 1.0 loader).
- `scripts/serve.py`: binds without a `mode` are read-only; optional W6 inventory; plan image.
- `docker/front-tail/{c16/dflash/speculator.py,long-decode/model_runner.py}` synced to the
  digests pinned in the plan (`validate_plan` refuses to start otherwise).
