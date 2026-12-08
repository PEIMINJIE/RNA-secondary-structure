#!/usr/bin/env python3
"""把 RL 训练池切成 SFT 部分（默认 1/5）和 RL 部分（剩下 4/5）。

- 输入：data/verl_rfam/{train,val}.parquet（train_rfam_2b.sh 默认用的那份），不改动原文件。
- 按靶标长度分层抽样（每 50 nt 一档），保证两边长度分布一致。随机种子固定，可复现。
- 输出：
    data/verl_rfam_sft/train.parquet   ← 给教师模型生成 SFT 轨迹用
    data/verl_rfam_rl/train.parquet    ← RL 用（与 SFT 部分不重叠）
    data/verl_rfam_rl/val.parquet      ← 原样复制原 val
    data/verl_rfam_{sft,rl}/split_manifest.json  ← 各自包含的 index 列表与统计

用法:
  python -I agentic_rl/sft_gen/split_sft_rl.py [--frac 0.2] [--seed 0]
  然后 RL 侧: DATA=agentic_rl/data/verl_rfam_rl bash agentic_rl/train_rfam_2b.sh
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(PKG, "data/verl_rfam"))
    ap.add_argument("--sft-out", default=os.path.join(PKG, "data/verl_rfam_sft"))
    ap.add_argument("--rl-out", default=os.path.join(PKG, "data/verl_rfam_rl"))
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bin", type=int, default=50, help="分层抽样的长度档宽（nt）")
    a = ap.parse_args()

    df = pd.read_parquet(os.path.join(a.src, "train.parquet"))
    L = df["reward_model"].map(lambda r: len(r["ground_truth"])).to_numpy()
    idx = df["extra_info"].map(lambda e: e["index"]).to_numpy()
    assert len(set(idx)) == len(idx), "extra_info.index 不唯一，无法可靠切分"

    rng = np.random.default_rng(a.seed)
    bins = L // a.bin
    sft_mask = np.zeros(len(df), dtype=bool)
    for b in np.unique(bins):
        rows = np.flatnonzero(bins == b)
        k = int(round(len(rows) * a.frac))
        sft_mask[rng.choice(rows, size=k, replace=False)] = True

    sft, rl = df[sft_mask].reset_index(drop=True), df[~sft_mask].reset_index(drop=True)
    assert not (set(sft["extra_info"].map(lambda e: e["index"]))
                & set(rl["extra_info"].map(lambda e: e["index"])))

    for out, part in ((a.sft_out, sft), (a.rl_out, rl)):
        os.makedirs(out, exist_ok=True)
        part.to_parquet(os.path.join(out, "train.parquet"))
        pl = part["reward_model"].map(lambda r: len(r["ground_truth"]))
        man = {"src": os.path.relpath(a.src, PKG), "frac_sft": a.frac, "seed": a.seed,
               "n": len(part), "n_src": len(df),
               "len_min": int(pl.min()), "len_median": int(pl.median()), "len_max": int(pl.max()),
               "index": sorted(part["extra_info"].map(lambda e: e["index"]).tolist())}
        with open(os.path.join(out, "split_manifest.json"), "w") as fh:
            json.dump(man, fh, indent=1)
        print(f"{os.path.relpath(out, PKG)}: {len(part):,} 条 | 长度 min {man['len_min']} "
              f"中位 {man['len_median']} max {man['len_max']}")
    shutil.copy(os.path.join(a.src, "val.parquet"), os.path.join(a.rl_out, "val.parquet"))
    print(f"val.parquet 原样复制到 {os.path.relpath(a.rl_out, PKG)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
