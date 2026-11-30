#!/usr/bin/env python3
"""DesiRNA 某个变体的成本字段画像（baseline_fix_spec #9 的验收证据）。

为什么要单独一个脚本
-------------------------------------------------------------------------------
`desirna_variants.py` 的「超 B」列只数**有多少条超了**，不报**超了多少**。
这对 `_gate2` 会严重误导：它 800/800 条都"超 B"，但超的是 **1 次折叠**
（闸在第 B+1 次折叠上响）。把 "800/800 超预算" 和原始状态的
"800/800 超预算、最大 14.9×" 并排放进表里，读者会以为闸没用。

所以这里报三件事：
  1. 超额的**幅度**（used/B 的分位数），不只是条数
  2. `stop_reason` 分布 —— 闸响（fold_budget / rc=7）vs 步数耗尽
  3. 闸响之后还折了多少次（`post_gate_folds`）—— 闸的"刹车距离"

用法: python3 -I harness/desirna_cost_profile.py <变体后缀> [benchmark ...]
      python3 -I harness/desirna_cost_profile.py _gate2 taneda29 v1
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import sys
from collections import Counter

ROOT = "/path/to/RNA"
CV2 = os.path.join(ROOT, "results", "campaignV2")
COST_KEYS = ("budget_fired_at", "fold_budget_shared", "fold_budget_used")
BUDGET = int(os.environ.get("RNA_BUDGET", "10000"))


def load(bench: str, suffix: str):
    d = os.path.join(CV2, f"desirna_{bench}_B{BUDGET}{suffix}")
    rows, nbad = [], 0
    for f in sorted(glob.glob(os.path.join(d, "*chunk*.jsonl"))):
        if f.endswith(".verified.jsonl"):
            continue
        for line in open(f):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                nbad += 1
    return d, rows, nbad


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    suffix = argv[0] if argv[0] != "原始" else ""
    benches = argv[1:] or ["taneda29", "v1", "v2", "archiveii"]
    for bench in benches:
        d, rows, nbad = load(bench, suffix)
        if not rows:
            continue
        print("=" * 76)
        print(f"{os.path.relpath(d, ROOT)}   {len(rows)} 条记录"
              + (f"   ⚠️ 坏行 {nbad}" if nbad else ""))
        print("=" * 76)
        print("  stop_reason:", dict(Counter(r.get("stop_reason") for r in rows)))
        print("  rc         :", dict(Counter(r.get("rc") for r in rows)))
        print("  config     :", dict(Counter(r.get("desirna_config") for r in rows)))
        print("  patches    :", dict(Counter(
            tuple(r.get("desirna_patches") or []) for r in rows)))
        for k in COST_KEYS + ("post_gate_folds",):
            v = [r[k] for r in rows if r.get(k) is not None]
            if not v:
                print(f"  {k:<20} 无")
                continue
            print(f"  {k:<20} n={len(v):<5} 中位 {statistics.median(v):>9,.0f}"
                  f"  min {min(v):>8,}  max {max(v):>8,}")
        # 超额**幅度**：这才是闸有没有用的判据
        used, src = [], Counter()
        for r in rows:
            for k in COST_KEYS:
                if r.get(k) is not None:
                    used.append((r[k], r.get("budget") or BUDGET))
                    src[k] += 1
                    break
        if used:
            rat = [u / b for u, b in used]
            over = [x for x in rat if x > 1.0]
            print(f"\n  成本字段来源: {dict(src)}")
            print(f"  used/B  中位 {statistics.median(rat):.3f}x  "
                  f"p90 {q(rat, .9):.3f}x  max {max(rat):.3f}x")
            print(f"  > 1.00x 的条数 {len(over)}/{len(rat)}"
                  + (f"，但其中 > 1.01x 的只有 "
                     f"{sum(1 for x in over if x > 1.01)} 条" if over else ""))
            print("  ↑ 「超 B 的条数」和「超了多少」是两件事：闸在第 B+1 次折叠上响，"
                  "所以 1.000x 的条也会被计成'超'。")

        # --- 到底是什么停下了这次运行 -----------------------------------------
        # 我先前把验收判据写成"每条记录都必须有 budget_fired_at"，**太严了**：
        # DesiRNA 带 `-r 1`，解出第一个解就停，所以一条"没花满预算"的记录可能是
        # 解出了（好事），也可能是 `-s` 先用完（坏事 —— 那就不是同预算对照）。
        # 这两种必须分开数，否则 `_e10` 的 373 条"没响闸"会被误判成设计失败。
        fired = solved = starved = 0
        for r in rows:
            if r.get("budget_fired_at"):
                fired += 1
            elif r.get("designed_sequence"):
                solved += 1           # 有设计且没撞预算 → 解出就停
            else:
                starved += 1          # 既没撞预算也没出设计 → 可疑
        print(f"\n  停止原因分解: 撞预算 {fired}  解出就停 {solved}  "
              f"**既没撞预算也没设计 {starved}**")
        if starved:
            print("  ⚠️ 最后那一类是 `-s` 先用完的嫌疑 —— 它让这一列**不是同预算对照**。"
                  "\n     这正是 _fix12 废掉的原因（它 1,264 条全在这一类）。")
        else:
            print("  ✅ 没有 `-s` 先用完的记录 → 这一列是同预算对照")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
