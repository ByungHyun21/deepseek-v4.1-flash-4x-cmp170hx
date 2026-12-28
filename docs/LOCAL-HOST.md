# W6 local host notes (2026-12-28)

- After phase `official`, generate the launcher's view inventory:
  `python3 scripts/make_w6_shards.py --model-root <view-dir>` (writes
  `config/w6-model/shards.json`, which `scripts/serve.py` validates when present).
- `scripts/host.env` is host-local (`MODEL_ROOT`, `OFFICIAL_ROOT`, `CACHE_ROOT`,
  `ADAPTER_ROOT`, `HOST_RAM_CAP_GIB`, `SERVE_IMAGE`, `PORT`). Keep `PORT=18084`
  and pass `--host 0.0.0.0` for LAN clients. The base-only profile removes the
  `-fast` fly-name alias and removes LoRA flags when `ADAPTER_ROOT` is empty.
