#!/usr/bin/env python3
"""Assemble the W6 model view (adrienbrault `deepseek-v4.1-flash-4x-cmp170hx`,
FITQ 2.0 Option A Wave 6 image) for DeepSeek-V4.1-Flash-1214 from two checkpoints:

  * official `deepseek-ai/DeepSeek-V4.1-Flash-1214`  (attention, shared experts,
    lm_head, vision, DSpark drafter; the two Engram shards stay outside the view
    and are served from `/official`)
  * `AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw` routed experts (L00-L39)

The image's loader does not read the FITQ 2.0 HF layout (`streams`/`s_row`/
`out_signs` + layer sign tables).  It consumes the EXL3-style container that the
TP4 hook (`/opt/a4nx-tp4/a4nx_tp4_hook.py`) checks per expert linear:

    w1|w2|w3.trellis  I16 [k/16, n/16, 2W]   FITQ 2.0 `streams` reinterpreted
                                             (W = U32 words per 16x16 tile)
    w1|w2|w3.suh      F16 [k]                input sign vector (bit 1 = -1), pure +-1
    w1|w2|w3.svh      F32 [n]                unit * s_row * out_signs (the kernel applies no unit itself)
    w1|w2|w3.a4nx     I32 []                 marker 0x46495432 ("FIT2", == exl3._FITQ2_MARKER 1179210802)

Math check (FORMAT.md `U = blockdiag(H/ sqrt(b)) diag(s_in)`, `W = diag(s_out) H W~ H diag(s_in)`
scaled by `s_row`; kernel `moe_prefill.cu`: `x * suh` then normalised H128; output H128 then `* svh`).

Two phases, run in order:

  experts   --fitq2-dir DIR --out-dir VIEW [--layers 0,1,2] [--limit N]
            [--free-shards] [--resume]                      (one shard per layer)
  official  --official-dir DIR --out-dir VIEW [--native-layers 0,1,2] [--reuse-from VIEW]
  plan      --official-index FILE   (no files needed; prints the phase-B plan)

Routed experts of the layers missing from the FITQ 2.0 index stay in the view as
native MXFP4 from the official checkpoint (`source_expert_layers`): the image's
loader routes them through Marlin (`/opt/dsv41/tools/patch_vllm_a4nx.py`) and
only the listed layers go through the FITQ 2.0 hook.

The view is a second full copy of the routed experts (about 204 GiB). When the
official checkpoint leaves no room for both, `experts --free-shards --resume`
converts in place: every FITQ 2.0 shard is unlinked as soon as all of its layers
are converted, and a rerun continues with the layers that are still missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

INDEX = "model.safetensors.index.json"
HIDDEN = 5120            # k of gate/up (full), n of down (full)
INTER = 2304             # n of gate (and of up), k of down (full)
GATE_UP = 2 * INTER      # fused gate_up rows in the FITQ export
FITQ2_MARKER = 0x46495432  # "FIT2" as int32 == 1179210802 == exl3._FITQ2_MARKER in the Wave 10 image
# FITQ 2.0 code -> U32 words per 16x16 tile (hook: int16 words 24/28/32/40/48/56/64)
CODE_W = {"fq1p5": 12, "fq1p75": 14, "fq2": 16, "fq2p5": 20, "fq3": 24, "fq3p5": 28, "fq4": 32}
WORDS_TO_CODE = {2 * w: c for c, w in CODE_W.items()}
F16_POS, F16_NEG = 0x3C, 0xBC  # high byte of +1.0 / -1.0 in little-endian float16
CHUNK = 64 << 20

ROUTED_RE = re.compile(r"layers\.(\d+)\.ffn\.experts\.")
ENGRAM_RE = re.compile(r"layers\.(1|14)\.engram\.")
TABLE_RE = re.compile(r"L(\d+)\.in\.ffn\.experts\.")
SHARD_RE = re.compile(r"model-(\d{5})-of-(\d{5})\.safetensors")
EXPERT_SHARDS = (4, 55)  # model-000NN-of-00065.safetensors of the FITQ repo that hold routed experts


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        if not 0 < length <= 200_000_000:
            raise ValueError(f"{path.name}: invalid header length {length}")
        header = json.loads(f.read(length))
    return header, 8 + length


def read_tensor(f, header: dict, start: int, name: str) -> bytes:
    a, b = header[name]["data_offsets"]
    f.seek(start + a)
    data = f.read(b - a)
    if len(data) != b - a:
        raise EOFError(f"{name}: truncated")
    return data


def sign_words(raw: bytes, needed: int) -> tuple[int, ...]:
    words = struct.unpack(f"<{len(raw) // 4}I", raw)
    if len(words) * 32 < needed:
        raise ValueError(f"sign table too short for {needed}")
    return words


def suh_f16(sign_raw: bytes, k: int) -> bytes:
    """+-1 float16 vector from a packed sign table (bit 1 = -1, LSB-first)."""
    words = sign_words(sign_raw, k)
    out = bytearray(2 * k)
    out[1::2] = bytes([F16_POS]) * k
    for i in range(k):
        if (words[i >> 5] >> (i & 31)) & 1:
            out[2 * i + 1] = F16_NEG
    return bytes(out)


def svh_f32(s_row: bytes, sign_raw: bytes, offset: int, n: int, unit: float) -> bytes:
    """unit * s_row[offset:offset+n], sign bit flipped where the out_signs bit is 1.

    The FITQ 2.0 kernels decode a tile to `q - centre` and scale the output by svh only; the
    record's `unit` (w_tilde = (q - centre) * unit * s_row) has to travel in svh. Verified
    against the reference decoder: cosine 0.9999 with unit, ~1/(u_gu^2 u_dn) without.
    """
    words = sign_words(sign_raw, offset + n)
    out = bytearray(s_row[4 * offset:4 * (offset + n)])
    if len(out) != 4 * n:
        raise ValueError("s_row too short")
    for i in range(offset, offset + n):
        if (words[i >> 5] >> (i & 31)) & 1:
            out[4 * (i - offset) + 3] ^= 0x80
    return struct.pack(f"<{n}f", *(v * unit for v in struct.unpack(f"<{n}f", out)))


def split_gate_up(raw: bytes, w_bytes: int) -> tuple[bytes, bytes]:
    """streams [320, 288, W] -> (gate tiles[:, :144, :], up tiles[:, 144:, :])."""
    stride = 288 * w_bytes
    half = 144 * w_bytes
    gate, up = bytearray(), bytearray()
    for i in range(HIDDEN // 16):
        row = raw[i * stride:(i + 1) * stride]
        gate += row[:half]
        up += row[half:]
    return bytes(gate), bytes(up)


def write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]], metadata: dict) -> None:
    """tensors in given order; header padded to 8 bytes.

    Written to `<path>.partial` and renamed into place, so a run that dies mid-layer
    (full disk, kill) never leaves a truncated shard under the final name, and a
    layer can be converted again without deleting its output first."""
    header, offset = {}, 0
    for name, dtype, shape, data in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    header["__metadata__"] = {"format": "pt", **metadata}
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as out:
        out.write(struct.pack("<Q", len(raw)) + raw)
        for _, _, _, data in tensors:
            out.write(data)
    os.replace(partial, path)
    return offset


# --------------------------------------------------------------------------- phase A

class SignTables:
    """Layer sign tables, read on demand from the FITQ 2.0 shards.

    With `--free-shards` a shard disappears once its layers are converted, so
    the tables of later layers cannot be collected up front."""

    def __init__(self, fitq2: Path, weight_map: dict, manifest_n: dict[str, int]):
        self.fitq2, self.weight_map, self.manifest_n = fitq2, weight_map, manifest_n
        self.headers: dict[str, tuple[dict, int]] = {}
        self.tables: dict[str, bytes] = {}

    def __getitem__(self, name: str) -> bytes:
        if name not in self.tables:
            shard = self.weight_map[name]
            path = self.fitq2 / shard
            if shard not in self.headers:
                if not path.is_file():
                    raise FileNotFoundError(f"sign table shard missing: {path}")
                self.headers[shard] = read_header(path)
            header, start = self.headers[shard]
            with path.open("rb") as f:
                raw = read_tensor(f, header, start, name)
            n = self.manifest_n.get(name)
            if n is not None:  # unused high bits must be zero (FORMAT.md `signs`)
                words = sign_words(raw, n)
                used = n - 32 * (len(words) - 1)
                if used <= 0 or used > 32 or words[-1] >> used:
                    raise ValueError(f"{name}: bad trailing bits for n={n}")
            self.tables[name] = raw
        return self.tables[name]


def free_shards(fitq2: Path, weight_map: dict, converted: set[int], sources: "Sources") -> list[str]:
    """Unlink the FITQ 2.0 shards in which every tensor belongs to a converted layer.

    A shard holding anything but routed-expert tensors is never freed, and
    neither are files outside `EXPERT_SHARDS` (index, manifest, config). The
    reader's handle is closed first: an unlinked file that is still open keeps
    its blocks until the process exits, which would defeat the whole point."""
    by_shard: dict[str, set[int]] = defaultdict(set)
    for name, shard in weight_map.items():
        m = SHARD_RE.fullmatch(shard)
        routed = ROUTED_RE.match(name) or TABLE_RE.match(name)
        if m and EXPERT_SHARDS[0] <= int(m.group(1)) <= EXPERT_SHARDS[1]:
            by_shard[shard].add(int(routed.group(1)) if routed else -1)
    freed = []
    for shard, layers in sorted(by_shard.items()):
        path = fitq2 / shard
        if path.is_file() and -1 not in layers and layers <= converted:
            sources.release(shard)
            path.unlink()
            freed.append(shard)
    return freed


class Sources:
    """Lazy readers over the FITQ 2.0 shards, keyed by shard file name.

    The export packs tensors by kind, so one expert's six parts can straddle
    shard boundaries; everything is looked up through the index."""

    def __init__(self, root: Path):
        self.root, self.open = root, {}

    def get(self, shard: str, name: str) -> tuple[bytes, dict]:
        if shard not in self.open:
            path = self.root / shard
            if not path.is_file():
                raise FileNotFoundError(path)
            header, start = read_header(path)
            self.open[shard] = (path.open("rb"), header, start)
        f, header, start = self.open[shard]
        return read_tensor(f, header, start, name), header[name]

    def close(self) -> None:
        for f, _, _ in self.open.values():
            f.close()
        self.open.clear()

    def release(self, shard: str) -> None:
        """Drop the handle of a shard that is about to be unlinked."""
        if shard in self.open:
            self.open.pop(shard)[0].close()


def convert_layer(layer: int, weight_map: dict, sources: Sources, tables: dict[str, bytes],
                  manifest_codes: dict, manifest_units: dict, out_dir: Path) -> dict:
    """One output shard per layer: 384 experts x (w1, w2, w3) x (trellis, suh, svh, a4nx)."""
    tensors, h_in, h_out = [], hashlib.sha256(), hashlib.sha256()
    bpw_sum, code_hist = 0.0, defaultdict(int)
    marker = struct.pack("<i", FITQ2_MARKER)
    gate_suh = suh_f16(tables[f"L{layer}.in.ffn.experts.gate_up.signs"], HIDDEN)
    for expert in range(384):
        p = f"layers.{layer}.ffn.experts.{expert}"
        part = {}
        for key in ("gate_up.streams", "gate_up.s_row", "gate_up.out_signs",
                    "down.streams", "down.s_row", "down.out_signs"):
            shard = weight_map.get(f"{p}.{key}")
            if shard is None:
                raise FileNotFoundError(f"{p}.{key}: not in the FITQ 2.0 index")
            part[key] = sources.get(shard, f"{p}.{key}")
        gu, m_gu = part["gate_up.streams"]
        dn, m_dn = part["down.streams"]
        gu_row, dn_row = part["gate_up.s_row"][0], part["down.s_row"][0]
        gu_sg, dn_sg = part["gate_up.out_signs"][0], part["down.out_signs"][0]
        if m_gu["dtype"] != "U32" or m_dn["dtype"] != "U32":
            raise ValueError("streams dtype is not U32")
        w_gu, w_dn = m_gu["shape"], m_dn["shape"]
        if w_gu[:2] != [HIDDEN // 16, GATE_UP // 16] or w_dn[:2] != [INTER // 16, HIDDEN // 16]:
            raise ValueError(f"unexpected tile grid gu={w_gu} dn={w_dn}")
        Wg, Wd = w_gu[2], w_dn[2]
        if 2 * Wg not in WORDS_TO_CODE or 2 * Wd not in WORDS_TO_CODE:
            raise ValueError(f"L{layer} e{expert}: words {Wg}/{Wd} not in hook table")
        want = (CODE_W[manifest_codes[f"{p}.gate_up"]], CODE_W[manifest_codes[f"{p}.down"]])
        if want != (Wg, Wd):
            raise ValueError(f"L{layer} e{expert}: manifest code {want} vs streams {(Wg, Wd)}")
        gate_t, up_t = split_gate_up(gu, Wg * 4)
        down_suh = suh_f16(tables[f"L{layer}.in.ffn.experts.{expert}.down.signs"], INTER)
        # Independent reassembly of the split gate/up tiles must give back `gu`.
        stride, half = 288 * Wg * 4, 144 * Wg * 4
        rebuilt = b"".join(gate_t[i * half:(i + 1) * half] + up_t[i * half:(i + 1) * half] for i in range(HIDDEN // 16))
        if rebuilt != gu:
            raise ValueError(f"L{layer} e{expert}: gate/up split does not reassemble")
        for data in (gu, dn):
            h_in.update(data)
        for data in (rebuilt, dn):
            h_out.update(data)
        two_wg, two_wd = 2 * Wg, 2 * Wd
        tensors += [
            (f"{p}.w1.a4nx", "I32", [], marker),
            (f"{p}.w1.suh", "F16", [HIDDEN], gate_suh),
            (f"{p}.w1.svh", "F32", [INTER], svh_f32(gu_row, gu_sg, 0, INTER, manifest_units[f"{p}.gate_up"])),
            (f"{p}.w1.trellis", "I16", [HIDDEN // 16, INTER // 16, two_wg], gate_t),
            (f"{p}.w2.a4nx", "I32", [], marker),
            (f"{p}.w2.suh", "F16", [INTER], down_suh),
            (f"{p}.w2.svh", "F32", [HIDDEN], svh_f32(dn_row, dn_sg, 0, HIDDEN, manifest_units[f"{p}.down"])),
            (f"{p}.w2.trellis", "I16", [INTER // 16, HIDDEN // 16, two_wd], dn),
            (f"{p}.w3.a4nx", "I32", [], marker),
            (f"{p}.w3.suh", "F16", [HIDDEN], gate_suh),
            (f"{p}.w3.svh", "F32", [INTER], svh_f32(gu_row, gu_sg, INTER, INTER, manifest_units[f"{p}.gate_up"])),
            (f"{p}.w3.trellis", "I16", [HIDDEN // 16, INTER // 16, two_wg], up_t),
        ]
        bpw_sum += (len(gate_t) + len(up_t) + len(dn)) * 8 / (3 * INTER * HIDDEN)
        code_hist[WORDS_TO_CODE[two_wg]] += 1
        code_hist[WORDS_TO_CODE[two_wd]] += 1
    if h_in.hexdigest() != h_out.hexdigest():
        raise ValueError(f"L{layer}: trellis bytes differ from streams")
    tensors.sort(key=lambda t: t[0])
    out_name = f"fitq2-L{layer:02d}.safetensors"
    payload = write_safetensors(out_dir / out_name, tensors,
                                {"format_src": "fitq-2.0", "container": "fitq2-option-a", "layer": str(layer)})  # safetensors: string values only
    return {"shard": out_name, "layer": layer, "experts": 384, "payload": payload,
            "sha256_streams": h_in.hexdigest(), "mean_bpw": round(bpw_sum / 384, 3), "codes": dict(code_hist)}


def phase_experts(args) -> None:
    fitq2 = Path(args.fitq2_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    weight_map = json.loads((fitq2 / INDEX).read_text())["weight_map"]
    manifest = json.loads((fitq2 / "fitq_manifest.json").read_text())
    manifest_codes = {k: v["code"] for k, v in manifest["tensors"].items() if v.get("kind") == "packed"}
    manifest_units = {k: v["unit"] for k, v in manifest["tensors"].items() if v.get("kind") == "packed"}
    manifest_n = {k: v["n"] for k, v in manifest["tensors"].items() if v.get("kind") == "signs"}
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(40))
    if args.limit:
        layers = layers[:args.limit]
    tables = SignTables(fitq2, weight_map, manifest_n)
    sources = Sources(fitq2)
    # Partial runs (--layers) merge into an existing index/report so phases can be resumed.
    prev_index = out / "fitq2-experts.index.json"
    prev_report = out / "fitq2-experts.report.json"
    weight_out = json.loads(prev_index.read_text())["weight_map"] if prev_index.is_file() else {}
    report = json.loads(prev_report.read_text())["shards"] if prev_report.is_file() else []
    converted = {r["layer"]: r for r in report}
    pending = [layer for layer in layers
               if not (args.resume and layer in converted and (out / converted[layer]["shard"]).is_file())]
    report = [r for r in report if r["layer"] not in pending]
    t0 = time.time()

    def write_state() -> None:
        report.sort(key=lambda r: r["layer"])
        (out / "fitq2-experts.index.json").write_text(json.dumps({"weight_map": weight_out}, indent=0) + "\n")
        (out / "fitq2-experts.report.json").write_text(json.dumps(
            {"source": str(fitq2), "shards": report, "tensors": len(weight_out)}, indent=1) + "\n")

    try:
        for n, layer in enumerate(layers, 1):
            t = time.time()
            if layer not in pending:
                log(f"[{n}/{len(layers)}] L{layer:02d}: already converted, skipping")
                continue
            r = convert_layer(layer, weight_map, sources, tables, manifest_codes, manifest_units, out)
            for name in read_header(out / r["shard"])[0]:
                if name != "__metadata__":
                    weight_out[name] = r["shard"]
            report.append(r)
            log(f"[{n}/{len(layers)}] {r['shard']}: {r['payload'] / 2**30:.2f} GiB "
                f"{r['mean_bpw']} bpw {r['codes']} {time.time() - t:.0f}s")
            if args.free_shards:
                # Persist before the unlink: a crash never leaves a deleted shard unaccounted for.
                write_state()
                for shard in free_shards(fitq2, weight_map, {r["layer"] for r in report}, sources):
                    log(f"freed {shard}")
    finally:
        sources.close()
    write_state()
    log(f"done: {len(layers)} layers, {len(weight_out)} tensors in index, {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- phase B

def layer_of_routed(name: str) -> int | None:
    m = ROUTED_RE.match(name)
    return int(m[1]) if m and int(m[1]) < 40 else None


def extract(src_path: Path, header: dict, start: int, keys: list[str], dest: Path) -> int:
    keys = sorted(keys, key=lambda k: header[k]["data_offsets"])
    target, offset, ranges = {}, 0, []
    for key in keys:
        v = header[key]
        a, b = v["data_offsets"]
        length = b - a
        target[key] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [offset, offset + length]}
        offset += length
        if ranges and ranges[-1][1] == a:
            ranges[-1][1] = b
        else:
            ranges.append([a, b])
    if "__metadata__" in header:
        target["__metadata__"] = header["__metadata__"]
    raw = json.dumps(target, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with src_path.open("rb") as src, dest.open("xb") as out:
        out.write(struct.pack("<Q", len(raw)) + raw)
        for a, b in ranges:
            src.seek(start + a)
            remaining = b - a
            while remaining:
                block = src.read(min(CHUNK, remaining))
                if not block:
                    raise EOFError(f"{src_path.name}: truncated")
                out.write(block)
                remaining -= len(block)
    return offset


def exl3_block(native: list[int], tags: dict[str, str], fitq2_layers: list[int]) -> dict:
    return {
        "a4nx_layers": tags,
        # Read by the Wave 10 image's loader before parameter allocation: FITQ 2.0 layers
        # keep an FP32 svh and skip the uniform-rate/K%8 rules of the A4NX/FITQ 1.0 path.
        "fitq2_expert_layers": fitq2_layers,
        "bits": 4,
        "codebook": "mul1",
        "mtp_expert_dtype": "fp4",
        "mtp_experts": "source",
        "mtp_experts_start_layer": 40,
        "non_routed_quantization": {
            "activation_scheme": "dynamic",
            "expert_dtype": "fp4",
            "quant_method": "deepseek_v4_fp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [32, 32],
        },
        "quant_method": "exl3",
        "scope": "dsv41_main_routed_experts_only",
        "source_expert_layers": native,
    }


def phase_official(args) -> None:
    official, out = Path(args.official_dir), Path(args.out_dir)
    expert_index = json.loads((out / "fitq2-experts.index.json").read_text())["weight_map"]
    fitq2_layers = sorted({int(re.match(r"layers\.(\d+)\.", k)[1]) for k in expert_index})
    native = sorted(set(range(40)) - set(fitq2_layers))
    if args.native_layers is not None:
        want = sorted(int(x) for x in args.native_layers.split(","))
        if want != native:
            raise ValueError(f"--native-layers {want} but the FITQ 2.0 index leaves {native}")
    missing = sorted(s for s in set(expert_index.values()) if not (out / s).is_file())
    if missing:
        raise FileNotFoundError(f"phase A shards missing from the view: {missing[:3]}")
    reuse = Path(args.reuse_from) if args.reuse_from else None
    weights = json.loads((official / INDEX).read_text())["weight_map"]
    grouped: dict[str, list[str]] = defaultdict(list)
    for k, name in weights.items():
        if not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", name):
            raise ValueError(f"unexpected official shard name {name}")
        grouped[name].append(k)

    def native_expert_layer(k: str) -> int | None:
        lid = layer_of_routed(k)
        return lid if lid in native else None

    output, payload, linked, extracted = dict(expert_index), 0, [], []
    native_payload, native_seen = 0, set()
    for name in sorted(grouped):
        keys = grouped[name]
        header, start = read_header(official / name)
        if set(header) - {"__metadata__"} != set(keys):
            raise ValueError(f"{name}: index/header mismatch")
        keep = [k for k in keys if (layer_of_routed(k) is None and not ENGRAM_RE.match(k))
                or native_expert_layer(k) is not None]
        dropped = len(keys) - len(keep)
        dest = out / ("official-" + name)
        if not keep:
            log(f"skip {name}: {dropped} tensors (engram / quantized experts only)")
            continue
        if (reuse is not None and (reuse / dest.name).is_file()
                and not any(native_expert_layer(k) is not None for k in keys)):
            # Same keep set as the earlier view, so its extraction is byte-identical.
            os.link(reuse / dest.name, dest)
            payload += dest.stat().st_size - read_header(dest)[1]
            linked.append(name)
        elif not dropped:
            os.link(official / name, dest)
            payload += (official / name).stat().st_size - start
            linked.append(name)
        else:
            payload += extract(official / name, header, start, keep, dest)
            extracted.append((name, dropped))
        for k in keep:
            output[k] = dest.name
            lid = native_expert_layer(k)
            if lid is not None:
                native_seen.add(lid)
                a, b = header[k]["data_offsets"]
                native_payload += b - a
        log(f"{dest.name}: {len(keep)} kept, {dropped} dropped")
    if native_seen != set(native):
        raise ValueError(f"official checkpoint has no routed experts for layers {sorted(set(native) - native_seen)}")
    tags = {str(i): "fitq2" for i in fitq2_layers}
    metadata = {
        "total_size": payload,
        "dsv41_hybrid": f"fitq2-1214: {len(fitq2_layers)} FITQ2 + {len(native)} native MXFP4 + official FP8/MTP",
        "mxfp4_layers": native,
        "a4nx_layers": fitq2_layers,
    }
    (out / INDEX).write_text(json.dumps({"metadata": metadata, "weight_map": output}, indent=1) + "\n")
    block = exl3_block(native, tags, fitq2_layers)
    config = json.loads((official / "config.json").read_text())
    config["quantization_config"] = block
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "quantization_config.json").write_text(json.dumps(block, indent=2) + "\n")
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if (official / name).is_file():
            os.link(official / name, out / name)
    if (official / "LICENSE").is_file():
        os.link(official / "LICENSE", out / "LICENSE")
    log(f"view complete: {len(output)} tensors -> {len(set(output.values()))} files; "
        f"linked {len(linked)} shards, extracted {len(extracted)} mixed shards; "
        f"FITQ 2.0 layers {len(fitq2_layers)}, native MXFP4 layers {native} ({native_payload / 2**30:.1f} GiB)")


def phase_plan(args) -> None:
    weights = json.loads(Path(args.official_index).read_text())["weight_map"]
    grouped: dict[str, list[str]] = defaultdict(list)
    for k, name in weights.items():
        grouped[name].append(k)
    for name in sorted(grouped):
        keys = grouped[name]
        keep = [k for k in keys if layer_of_routed(k) is None and not ENGRAM_RE.match(k)]
        kind = "SKIP (engram only)" if not keep else ("LINK whole" if len(keep) == len(keys) else "EXTRACT")
        print(f"{name}: {len(keys):5d} tensors, keep {len(keep):5d}, drop {len(keys) - len(keep):5d} -> {kind}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="phase", required=True)
    e = sub.add_parser("experts")
    e.add_argument("--fitq2-dir", required=True)
    e.add_argument("--out-dir", required=True)
    e.add_argument("--layers", default="", help="comma list of layer ids (default: all 40)")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--free-shards", action="store_true",
                   help="unlink each FITQ 2.0 shard once every layer in it is converted")
    e.add_argument("--resume", action="store_true",
                   help="skip layers whose output shard and index entries already exist")
    e.set_defaults(fn=phase_experts)
    o = sub.add_parser("official")
    o.add_argument("--official-dir", required=True)
    o.add_argument("--out-dir", required=True)
    o.add_argument("--native-layers", default=None,
                   help="comma list of layer ids that must stay native MXFP4 (default: whatever the "
                        "FITQ 2.0 index leaves out; given, it has to match that set)")
    o.add_argument("--reuse-from", default=None,
                   help="earlier view whose official-*.safetensors are hardlinked instead of extracted again")
    o.set_defaults(fn=phase_official)
    pl = sub.add_parser("plan")
    pl.add_argument("--official-index", required=True)
    pl.set_defaults(fn=phase_plan)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
