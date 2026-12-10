#!/usr/bin/env python3
"""把 4 个 benchmark 转成 verl 的验证集 parquet（训练中的 test 用）。

  eterna100_v1   data/eterna100/eterna100_v1.jsonl   100 题，12–400 nt
  eterna100_v2   data/eterna100/eterna100_v2.jsonl   100 题，12–400 nt
  taneda27       data/taneda/taneda27.jsonl           27 题，54–382 nt（taneda29 多出的 2 题里有 1 题 451 nt，
                                                       超出训练的 400 nt 窗口，所以用 27 版）
  archiveii      data/archiveii/archiveii1144.jsonl  1144 题，28–234 nt

格式和训练集完全一样（同一个系统提示、同一个 user 模板、同样的 tools_kwargs），只是 data_source 不同：
verl 验证时按 data_source 分别报指标，例如 val-core/test/eterna100_v1/reward/mean@1。

用法:
  python make_test_parquet.py            → agentic_rl/data/verl_test/<名字>.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import pandas as pd                    # noqa: E402

import rna_tools as T                  # noqa: E402
from make_verl_parquet import TOOL_NAMES   # noqa: E402

SETS = {
    "eterna100_v1": "data/eterna100/eterna100_v1.jsonl",
    "eterna100_v2": "data/eterna100/eterna100_v2.jsonl",
    "taneda27": "data/taneda/taneda27.jsonl",
    "archiveii": "data/archiveii/archiveii1144.jsonl",
}


def balanced(t: str) -> bool:
    d = 0
    for c in t:
        d += (c == "(") - (c == ")")
        if d < 0 or c not in "().":
            return False
    return d == 0


def to_row(r: dict, name: str) -> dict:
    t = r["target_structure"]
    user = (f"<struct> {T.spaced(t)} </struct>\n"
            f"length {len(t)}, {t.count('(')} base pairs.")
    tools_kwargs = {n: {"create_kwargs": {"target": t}} for n in TOOL_NAMES}
    return {
        "data_source": f"test/{name}",
        "prompt": [{"role": "system", "content": T.SYSTEM_TEXT},
                   {"role": "user", "content": user}],
        "ability": "rna_design",
        "reward_model": {"style": "rule", "ground_truth": t},
        "agent_name": "tool_agent",
        "extra_info": {
            "index": int(r["id"]), "need_tools_kwargs": True, "tools_kwargs": tools_kwargs,
            "length": len(t), "n_pairs": t.count("("), "benchmark": name, "name": str(r.get("name", "")),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data/verl_test"))
    ap.add_argument("--max-struct-len", type=int, default=400, help="和训练集的窗口一致")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, path in SETS.items():
        rows = [json.loads(line) for line in open(os.path.join(ROOT, path)) if line.strip()]
        keep = [r for r in rows if len(r["target_structure"]) <= a.max_struct_len]
        assert len(keep) == len(rows), f"{name}: {len(rows) - len(keep)} 题超过 {a.max_struct_len} nt"
        bad = [r["id"] for r in rows if not balanced(r["target_structure"])]
        assert not bad, f"{name}: 括号不配对 {bad[:5]}"
        df = pd.DataFrame([to_row(r, name) for r in keep])
        df.to_parquet(os.path.join(a.out, f"{name}.parquet"))
        L = [len(r["target_structure"]) for r in keep]
        print(f"{name:13s} {len(keep):5d} 题 | 长度 {min(L)}–{max(L)}，中位 {sorted(L)[len(L) // 2]}")
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
