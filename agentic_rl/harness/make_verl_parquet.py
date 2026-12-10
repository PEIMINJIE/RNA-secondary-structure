#!/usr/bin/env python3
"""把 Rfam 靶标池转成 verl 要的 parquet。

每行：
  prompt           [system, user]。system = rna_tools.SYSTEM_TEXT；
                   user = `<struct> 空格分隔的点括号 </struct>` + 长度/配对数。
                   ⚠️ 工具声明**不写进 prompt**，由 verl 在 rollout 时按
                   tool_config.yaml 用模板的 `tools=` 注入（和原实现一致：
                   工具按模板原生方式传，不自己拼）。
  reward_model     {style: rule, ground_truth: 靶标串} —— reward.py 读 ground_truth。
  extra_info       含 tools_kwargs：每个工具的 create_kwargs 都带上本条的靶标，
                   verl 用它调 tool.create(create_kwargs=...)。
  agent_name       tool_agent  → 走 ToolAgentLoop（多轮 + 工具）。

用法:
  python -I make_verl_parquet.py --pool ../data/rl_pool_rfam --out ../data/verl_rfam \
      --max-struct-len 400
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import pandas as pd               # noqa: E402

import rna_tools as T             # noqa: E402

TOOL_NAMES = ("pair_table", "energy_of", "energy_breakdown", "fold", "ensemble", "mutate", "seed")


def to_row(r: dict, data_source: str) -> dict:
    t = r["target_structure"]
    user = (f"<struct> {T.spaced(t)} </struct>\n"
            f"length {len(t)}, {t.count('(')} base pairs.")
    # 每个工具都要能拿到靶标：fold 要算 bpd / SOLVED，ensemble 要算 p(target|seq)，
    # energy_of 的 structure 缺省也是靶标。
    tools_kwargs = {name: {"create_kwargs": {"target": t}} for name in TOOL_NAMES}
    return {
        "data_source": data_source,
        "prompt": [{"role": "system", "content": T.SYSTEM_TEXT},
                   {"role": "user", "content": user}],
        "ability": "rna_design",
        "reward_model": {"style": "rule", "ground_truth": t},
        "agent_name": "tool_agent",
        "extra_info": {
            "index": r["id"], "need_tools_kwargs": True, "tools_kwargs": tools_kwargs,
            "length": r["length"], "n_pairs": r["n_pairs"],
            "rfam_acc": r["rfam_acc"], "rfam_id": r["rfam_id"],
            "oracle_e_mfe": r["oracle_e_mfe"],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=os.path.join(ROOT, "data/rl_pool_rfam"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data/verl_rfam"))
    ap.add_argument("--min-len", type=int, default=30)
    ap.add_argument("--max-struct-len", type=int, default=400,
                    help="🚨 必须和训练命令的 max_response_length 配套改，见 README")
    ap.add_argument("--data-source", default="rna_design/rfam")
    ap.add_argument("--limit-train", type=int, default=0, help="只取前 N 条（冒烟用），0 = 全部")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    for split in ("train", "dev"):
        rows = [json.loads(line) for line in open(os.path.join(a.pool, f"{split}.jsonl")) if line.strip()]
        n0 = len(rows)
        rows = [r for r in rows if a.min_len <= r["length"] <= a.max_struct_len]
        if split == "train" and a.limit_train:
            rows = rows[:a.limit_train]
        df = pd.DataFrame([to_row(r, a.data_source) for r in rows])
        name = "train.parquet" if split == "train" else "val.parquet"
        df.to_parquet(os.path.join(a.out, name))
        L = [r["length"] for r in rows]
        print(f"{name}: {len(rows):,} 条（窗口 {a.min_len}–{a.max_struct_len} 过滤掉 {n0-len(rows):,}）"
              + (f" | 长度 min {min(L)} 中位 {sorted(L)[len(L)//2]} max {max(L)}" if L else ""))
    print(f"→ {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
