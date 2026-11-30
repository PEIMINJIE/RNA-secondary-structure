#!/usr/bin/env python3
"""DesiRNA 的 solved@(B, τ) 曲线，按 `-e` 分列（baseline_fix_spec #18 + #20）。

为什么要单独一张表
-------------------------------------------------------------------------------
`desirna_variants.py` 一次只读一个预算（`RNA_BUDGET`），答的是"同一个 B 下谁好"。
但 spec #18 要的是**曲线**：

  > **主列**：预算受限，B ∈ {10², 10³, 10⁴, 10⁵} 扫描画曲线。
  > **参考列**：按各原文配置跑满。没有参考列就分不清「方法差」和「被我们饿死」

而 DesiRNA 这里有个**结构性**的事实，只有画成曲线才看得见：

  `-e 100`（上游默认）在 B=10⁴ 下 464/464 条全靠预算闸掐停，
  「解出就停」**一次都没发生** → 它的解出判定粒度 **> 10⁴ 次折叠**
  → 在任何 B < 10⁴ 的预算上它都只能得 ~0 分。
  这**不是搜索能力差**，是它在预算用完之前来不及检查自己是否已经解出。

不写出来的话，曲线左端的 0 分会被读成"DesiRNA 弱"，而真实原因是计费粒度。

口径
-------------------------------------------------------------------------------
解出 = `*.verified.jsonl` 的 `mfe_hit` / `umfe_hit`（权威判据 harness/verify.py）。
每个 seed 单独算，再跨 seed 报均值 ± SD。Rfam-Taneda 分母剔 p>1 的 id 16/23。
成本列报**实际花掉的折叠**中位（字段优先级 budget_fired_at > fold_budget_shared），
以及「解出就停」的条数占比 —— 后者就是粒度够不够的直接证据。

用法: python3 -I harness/desirna_budget_curve.py [benchmark ...]
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import sys
from collections import defaultdict

ROOT = "/path/to/RNA"
CV2 = os.path.join(ROOT, "results", "campaignV2")
TANEDA_EXCLUDE = {16, 23}
COST_KEYS = ("budget_fired_at", "fold_budget_shared", "fold_budget_used")

# 列 = (-e 的值, 目录后缀)。-e 100 是上游默认 ⇒ 主列。
COLS = [(100, "_e100"), (10, "_e10"), (1, "_e1")]
BUDGETS = [100, 1000, 10000, 100000]


def load(bench: str, budget: int, suffix: str):
    d = os.path.join(CV2, f"desirna_{bench}_B{budget}{suffix}")
    if not os.path.isdir(d):
        return None
    mfe: dict[int, set] = defaultdict(set)
    umfe: dict[int, set] = defaultdict(set)
    ids: dict[int, set] = defaultdict(set)
    for f in sorted(glob.glob(os.path.join(d, "*.verified.jsonl"))):
        for line in open(f):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            ids[r["seed"]].add(r["id"])
            if r.get("mfe_hit"):
                mfe[r["seed"]].add(r["id"])
            if r.get("umfe_hit"):
                umfe[r["seed"]].add(r["id"])
    cost, fired, solved_stop, starved = [], 0, 0, 0
    for f in sorted(glob.glob(os.path.join(d, "*chunk*.jsonl"))):
        if f.endswith(".verified.jsonl"):
            continue
        for line in open(f):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            for k in COST_KEYS:
                if r.get(k) is not None:
                    cost.append(r[k])
                    break
            if r.get("budget_fired_at"):
                fired += 1
            elif r.get("designed_sequence"):
                solved_stop += 1
            else:
                starved += 1
    if not ids:
        return None
    return {"mfe": mfe, "umfe": umfe, "ids": ids, "cost": cost,
            "fired": fired, "solved_stop": solved_stop, "starved": starved}


def agg(sets, ids, keep):
    seeds = sorted(ids)
    vals = [len((sets.get(s) or set()) & keep) if keep is not None
            else len(sets.get(s) or set()) for s in seeds]
    if not vals:
        return None
    return (statistics.mean(vals),
            statistics.stdev(vals) if len(vals) > 1 else 0.0, len(vals))


def main(argv: list[str]) -> int:
    benches = argv or ["taneda29", "v1", "v2", "archiveii"]
    for bench in benches:
        printed = False
        for budget in BUDGETS:
            rows = [(e, suf, load(bench, budget, suf)) for e, suf in COLS]
            rows = [(e, s, v) for e, s, v in rows if v]
            if not rows:
                continue
            if not printed:
                print("=" * 94)
                print(f"benchmark = {bench}    （solved@(B, τ=MFE)，均值 ± SD 跨 seed）")
                print("=" * 94)
                print(f"  {'B':>8} {'-e':>5} {'MFE':>13} {'uMFE':>13} {'seed':>5} "
                      f"{'折叠中位':>9} {'解出就停':>9} {'撞预算':>8} {'饿死':>6}")
                print("  " + "-" * 88)
                printed = True
            for e, suf, v in rows:
                allids = set()
                for s in v["ids"].values():
                    allids |= s
                keep = (allids - TANEDA_EXCLUDE) if bench == "taneda29" else None
                m = agg(v["mfe"], v["ids"], keep)
                u = agg(v["umfe"], v["ids"], keep)
                n = v["fired"] + v["solved_stop"] + v["starved"]
                med = f"{statistics.median(v['cost']):,.0f}" if v["cost"] else "—"
                ss = f"{v['solved_stop']}/{n}"
                fr = f"{v['fired']}/{n}"
                print(f"  {budget:>8,} {e:>5} "
                      f"{m[0]:>6.1f}±{m[1]:<5.1f} {u[0]:>6.1f}±{u[1]:<5.1f} "
                      f"{m[2]:>5} {med:>9} {ss:>9} {fr:>8} {v['starved']:>6}"
                      + ("  ⚠️ 有饿死记录，这一格不是同预算对照" if v["starved"] else ""))
            print()
        if printed:
            print("  读法：「解出就停」= 在预算用完之前发现自己已经解出并退出的条数。")
            print("        这个数是 0 说明该配置的**解出判定粒度 > B**，于是它在这个预算上")
            print("        只能靠闸掐停，拿到的分数与搜索能力无关。")
            print("        「饿死」= 既没撞预算也没出设计 → `-s` 先用完 → 该格不可用。")
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
