#!/usr/bin/env python3
"""Write config/w6-model/shards.json for a completed FITQ2 W6 model view."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-root', required=True)
    ap.add_argument('--out', default=str(ROOT / 'config/w6-model/shards.json'))
    args = ap.parse_args()
    model = Path(args.model_root)
    index = json.loads((model / 'model.safetensors.index.json').read_text())
    names = sorted(set(index['weight_map'].values()))
    rows = []
    for name in names:
        p = model / name
        if not p.is_file():
            raise SystemExit(f'missing model view shard: {p}')
        rows.append({'path': name, 'bytes': p.stat().st_size})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1) + '\n')
    print(f'wrote {out}: {len(rows)} files, {sum(r["bytes"] for r in rows) / 2**30:.2f} GiB')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
