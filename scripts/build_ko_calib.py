#!/usr/bin/env python3
"""Build the Korean personalization set for `fitq convert --personalize`, plus a disjoint held-out eval set.

Sources (Hugging Face; see docs/REENCODE-KO.md):

  KOREAson/YiSang-STEM_Code-Unfiltered      query / responses   Korean STEM and coding Q&A. The responses carry an
                                                                  English Qwen-style <think> block; only the Korean answer is kept.
  MyeongHo0621/korean-quality-cleaned        messages            Korean instruction data (CC-BY-NC-SA-4.0).
  HAERAE-HUB/KOREAN-WEBTEXT                  text                Korean web text; only rows that read as technical prose.
  gyung/toolllama-korean-function-calling    ChatML text         Korean function-calling traces, re-split into messages.
  --sessions / --sessions-eval                                    `fitq collect` output from this host's omp / Pi
                                                                  sessions (redacted; the eval file is its chronological hold-out).
                                                                  Only conversations with Korean user or assistant turns are kept.

Rows use the keys fitq auto-detects: {"messages": [...]} for chat and {"text": ...} for prose. The eval set is drawn
first from disjoint rows (so no evaluated document was calibrated on), then the calibration set. The Korean
loanword oracle prompts that failed on the first FITQ 2.0 checkpoint are eval rows with a reference answer.

  build_ko_calib.py --data-dir ~/deepseek/w6/ko-data --out-dir ~/deepseek/w6/ko-calib
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

THINK_END = re.compile(r"<\s*\u200b?\s*/\s*think\s*>", re.IGNORECASE)
HANGUL = re.compile(r"[\uac00-\ud7a3]")
LETTER = re.compile(r"\w", re.UNICODE)
CHATML = re.compile(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>", re.DOTALL)
TECH = re.compile(r"코드|프로그램|개발|게임|그래픽|데이터베이스|서버|API|알고리즘|컴파일|라이브러리|네트워크|소프트웨어"
                  r"|하드웨어|인공지능|머신러닝|모델링|렌더링|엔진|스크립트|함수|변수|프레임워크|오픈소스|리눅스")
# Korean transliterations of the kind the first checkpoint could not map back to their origin.
LOANWORD = re.compile(r"복셀|텍셀|쿼터니언|리깅|레이캐스팅|래스터라이징|셰이더|메시|텍스처|래스터|쿼리|스키마|쿠키|캐싱|스레드"
                      r"|소켓|파이프라인|콜백|튜플|딕셔너리|불리언|포인터|힙|큐|배치|텐서|임베딩|토큰|프롬프트")

ORACLE = [
    {"role": "user", "content": "복셀로 간단한 지형을 표현하는 파이썬 함수를 만들어줘. 3줄로 설명도 곁들여줘."},
    {"role": "user", "content": "'복셀'은(는) 무엇을 뜻하는 용어인가요? 원어와 함께 한 문장으로 답하세요."},
    {"role": "user", "content": "'리깅'은(는) 무엇을 뜻하는 용어인가요? 원어와 함께 한 문장으로 답하세요."},
    {"role": "user", "content": "'쿼터니언'은(는) 무엇을 뜻하는 용어인가요? 원어와 함께 한 문장으로 답하세요."},
    {"role": "user", "content": "'텍셀'은(는) 무엇을 뜻하는 용어인가요? 원어와 함께 한 문장으로 답하세요."},
]
ORACLE_ANSWERS = [
    '```python\nimport random\n\ndef voxel_terrain(width=16, depth=16, height=8, seed=1):\n    """복셀(voxel) 격자로 표현한 간단한 지형: 각 (x, y) 열의 높이를 반환한다."""\n    rng = random.Random(seed)\n    heightmap = [[0] * depth for _ in range(width)]\n    for x in range(width):\n        for y in range(depth):\n            h = 3 + 2 * rng.random() + x // 4 + (y % 5 == 0)  # 완만한 경사와 계단\n            heightmap[x][y] = int(min(height, h))\n    return heightmap\n\nterrain = voxel_terrain()\nfor x in range(len(terrain)):\n    print("".join(str(h) for h in terrain[x]))\n```\n'
    "1. 지형은 3차원 격자 위의 작은 정육면체, 즉 복셀 단위로 표현되며 각 열의 높이가 지형의 굴곡을 만듭니다.\n"
    "2. `heightmap[x][y]`는 (x, y) 위치의 복셀 높이로, 난수와 위치 항을 더해 완만한 경사와 계단을 만듭니다.\n"
    "3. 반환된 2차원 리스트를 출력하면 높이 값들이 지형도처럼 나타나며, 이를 3D로 확장하면 복셀 큐브를 쌓은 지형이 됩니다.",
    "'복셀'은 그래픽스·게임 개발에서 3D 픽셀(volumetric pixel)을 뜻하는 영어 원어 'voxel'의 한국어 표기입니다.",
    "'리깅'은 영어 원어 'rigging'의 음차로, 3D 그래픽스·게임에서 캐릭터나 사물에 뼈대를 심어 움직임·애니메이션을 가능하게 하는 작업을 뜻합니다.",
    "'쿼터니언'은 영어 원어 'quaternion'의 음차로, 하나의 스칼라부와 세 개의 벡터부로 이루어져 곱셈이 가환되지 않는 사원수(四元數)를 뜻하며 3차원 회전 표현에 쓰이는 수학 용어입니다.",
    "'텍셀'은 그래픽스에서 텍스처를 이루는 최소 단위를 뜻하는 용어이며, 원어는 영어 'texel'입니다.",
]


def hangul_ratio(text: str) -> float:
    letters = LETTER.findall(text)
    return len(HANGUL.findall(text)) / len(letters) if letters else 0.0


def read_parquet(path: Path):
    import pyarrow.parquet as pq  # optional dependency: only needed to read the downloaded shards
    return pq.read_table(path).to_pylist()


def load_yisang(data_dir: Path):
    rows = []
    for shard in sorted((data_dir / "yisang" / "data").glob("*.parquet")):
        for r in read_parquet(shard):
            q, resp = (r.get("query") or "").strip(), r.get("responses") or ""
            answer = THINK_END.split(resp)[-1].strip() if THINK_END.search(resp) else ""
            if not q or not answer or not 150 <= len(answer) <= 6000:
                continue
            if hangul_ratio(q) < 0.5 or hangul_ratio(answer) < 0.25:
                continue
            rows.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]})
    return rows


def load_kqc(data_dir: Path):
    doc = json.loads((data_dir / "kqc" / "korean_quality_dataset_clean.json").read_text())
    rows = []
    for r in doc if isinstance(doc, list) else doc.get("data", []):
        msgs = [m for m in r.get("messages", []) if m.get("role") in ("system", "user", "assistant") and m.get("content")]
        while msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()
        if len(msgs) >= 2 and msgs[0]["role"] != "assistant":
            rows.append({"messages": msgs})
    return rows


def load_webtext(data_dir: Path):
    rows = []
    for shard in sorted((data_dir / "webtext" / "data").glob("*.parquet")):
        for r in read_parquet(shard):
            text = (r.get("text") or "").strip()
            if not 1000 <= len(text) <= 8000 or hangul_ratio(text) < 0.5:
                continue
            hits = {m.group(0) for m in TECH.finditer(text)}
            if len(hits) >= 3:
                rows.append({"text": text, "_loanwords": len({m.group(0) for m in LOANWORD.finditer(text)})})
    return rows


def load_sessions(path: Path):
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        msgs = [m for m in r.get("messages", []) if m.get("role") in ("system", "user", "assistant", "tool")
                and (m.get("content") or m.get("tool_calls"))]
        while msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()
        body = " ".join(m.get("content") or "" for m in msgs if m["role"] in ("user", "assistant"))
        if len(msgs) >= 2 and hangul_ratio(body) >= 0.1:
            row = {"messages": msgs}
            for key in ("tools", "category"):
                if r.get(key):
                    row[key] = r[key]
            rows.append(row)
    return rows


def load_toolllama(data_dir: Path):
    rows = []
    for line in (data_dir / "toolllama" / "data" / "train.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        msgs = []
        for role, content in CHATML.findall(doc.get("text", "")):
            role = role if role in ("system", "user", "assistant") else "tool"
            content = content.strip()
            if content and (not msgs or msgs[-1]["content"] != content):
                msgs.append({"role": role, "content": content})
        while msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()
        body = " ".join(m["content"] for m in msgs if m["role"] in ("user", "assistant"))
        if len(msgs) >= 2 and hangul_ratio(body) >= 0.2 and sum(len(m["content"]) for m in msgs) <= 12000:
            rows.append({"messages": msgs})
    return rows


def fingerprint(row: dict) -> str:
    # System prompts (the tool-calling traces share one of a few long ones) say nothing about the
    # task itself, so only the user, assistant and tool turns identify a conversation.
    parts = [m.get("content") or json.dumps(m.get("tool_calls"), ensure_ascii=False)
             for m in row["messages"] if m["role"] != "system"] if "messages" in row else [row["text"]]
    return hashlib.sha256(re.sub(r"\s+", "", "".join(parts).lower())[:4000].encode()).hexdigest()


def take(pool: list[dict], n: int, rng: random.Random, used: set[str]) -> list[dict]:
    out = []
    rng.shuffle(pool)
    for row in pool:
        fp = fingerprint(row)
        if fp in used:
            continue
        used.add(fp)
        row = {k: v for k, v in row.items() if not k.startswith("_")}
        out.append(row)
        if len(out) >= n:
            break
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--eval", default="yisang=48,kqc=32,webtext=32,toolllama=16", help="per-source eval rows")
    p.add_argument("--calib", default="yisang=600,kqc=400,webtext=500,toolllama=300", help="per-source calibration rows")
    p.add_argument("--sessions", default=None, help="fitq collect output (calibration sessions) from this host")
    p.add_argument("--sessions-eval", default=None, help="fitq collect --eval-out hold-out (evaluation sessions)")
    a = p.parse_args()

    def quota(s: str) -> dict[str, int]:
        return {k: int(v) for k, v in (item.split("=") for item in s.split(","))}

    rng = random.Random(a.seed)
    sources = {"yisang": load_yisang, "kqc": load_kqc, "webtext": load_webtext, "toolllama": load_toolllama}
    pools = {}
    for name, load in sources.items():
        pools[name] = load(Path(a.data_dir))
        print(f"{name}: {len(pools[name])} usable rows", file=sys.stderr)
    eval_q, calib_q = quota(a.eval), quota(a.calib)
    if a.sessions:
        pools["sessions"] = load_sessions(Path(a.sessions))
        print(f"sessions: {len(pools['sessions'])} usable rows", file=sys.stderr)
        calib_q.setdefault("sessions", 1000)  # every Korean session; the eval rows come from the hold-out file
        hold = load_sessions(Path(a.sessions_eval)) if a.sessions_eval else []
        # The hold-out is fitq's own chronological split: it never shares a session with the calibration file.
        eval_sessions, used_sessions = [], set()
        for row in hold:
            fp = fingerprint(row)
            if fp not in used_sessions:
                used_sessions.add(fp)
                eval_sessions.append(row)
    else:
        eval_sessions = []

    used: set[str] = set()
    eval_rows, calib_rows = [], []
    eval_rows += eval_sessions
    used.update(fingerprint(r) for r in eval_sessions)
    for name, n in eval_q.items():
        pool = pools[name]
        if name == "webtext":  # the eval prose is where the loanwords live: most transliterations first
            pool = sorted(pool, key=lambda r: -r["_loanwords"])
        eval_rows += take(pool, n, rng, used)
    for name, n in calib_q.items():
        calib_rows += take(pools[name], n, rng, used)

    for q, ans in zip(ORACLE, ORACLE_ANSWERS):
        eval_rows.append({"messages": [q, {"role": "assistant", "content": ans}]})

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("ko_eval.jsonl", eval_rows), ("ko_calib.jsonl", calib_rows)):
        with (out / fname).open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    for fname, rows in (("ko_eval.jsonl", eval_rows), ("ko_calib.jsonl", calib_rows)):
        chat = sum("messages" in r for r in rows)
        chars = sum(len(m["content"]) for r in rows if "messages" in r for m in r["messages"]) + \
            sum(len(r["text"]) for r in rows if "text" in r)
        hangul = hangul_ratio("".join(m["content"] for r in rows if "messages" in r for m in r["messages"]) +
                              "".join(r["text"] for r in rows if "text" in r))
        loan = sum(len(LOANWORD.findall(" ".join(m["content"] for m in r.get("messages", [])) + r.get("text", "")))
                   for r in rows)
        print(f"{fname}: {len(rows)} rows ({chat} chat, {len(rows) - chat} prose), {chars / 1e6:.1f}M chars, "
              f"hangul {hangul:.2f}, loanword hits {loan}")


if __name__ == "__main__":
    main()
