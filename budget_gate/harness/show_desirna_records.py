#!/usr/bin/env python3
"""把 DesiRNA 的生成记录按人读的格式打出来（冒烟测试 / 排障用）。

写成独立脚本而不是 sbatch --wrap 里的 heredoc：f-string 里不能有反斜杠，
在 --wrap 的双层引号里转义 json 取值几乎必错（已经错过一次，作业 53321422）。
"""
from __future__ import annotations

import glob
import json
import os
import sys

KEYS = ("rc", "stop_reason", "wall_sec", "budget_fired_at", "post_gate_folds",
        "fold_budget_shared", "fold_budget_used", "n_counting_processes",
        "desirna_dir", "desirna_exchange", "steps_requested")


def main(argv: list[str]) -> int:
    pats = argv or ["results/desirna_fix_probe/p9out_smoke/*.jsonl"]
    files: list[str] = []
    for p in pats:
        files += sorted(glob.glob(p))
    if not files:
        print(f"没有匹配的文件: {pats}")
        return 1
    for f in files:
        print("=" * 78)
        print(os.path.basename(f))
        print("=" * 78)
        n_seq = n_tot = 0
        for line in open(f):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception as e:
                print(f"  ⚠️ 坏行: {e}")
                continue
            n_tot += 1
            seq = r.get("designed_sequence")
            n_seq += bool(seq)
            print(f"  id={r.get('id'):>4}  L={r.get('length'):>4}  "
                  f"设计={'有' if seq else '*** None ***'}")
            print("        " + "  ".join(
                f"{k}={r.get(k)}" for k in KEYS if r.get(k) is not None))
        print(f"  --> 有设计 {n_seq}/{n_tot}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
