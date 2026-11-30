#!/usr/bin/env python3
"""RNAinverse 的折叠数到底由什么决定（baseline_fix_spec #13 的一个副产品）。

起因
-------------------------------------------------------------------------------
两次用垫片跑同一个 seed、同一个预算、同一道题，C 层真计数**不一样**：

    id   4 题试点(53323639)   10 题(53328355)
     1        4,088               2,811
     8        1,190               1,343
    13        3,323               4,537
    25        2,254               2,792

seq0 不可能不同：`solve_one` 每题都用 `random.Random(seed)` 现开一个 RNG，
所以初始序列对 (题, seed, init) 是定的。差别只能来自**重启轮数**，而重启循环的
退出判据是（run_rnainverse.py:111）：

    if used() >= budget: break        # used() = max(counted(), estimated())
                                      # estimated() = 墙钟 ÷ 按题长标定的单次成本

→ 墙钟进了预算判据，所以**机器快慢决定了做多少次重启**，也就决定了最终折叠数。
这不是噪声，是口径问题：同一道题在不同节点上花掉的折叠数能差 1.45 倍。

这个脚本把它钉死：报每题的 restarts、真计数、真计数/restarts。
如果 真计数/restarts 在同一题上两次运行相近，而 restarts 不同，
那就证实了「变的是轮数，不是每轮的成本」。
"""
from __future__ import annotations

import json
import statistics
import sys


def main(argv: list[str]) -> int:
    if not argv:
        print("用法: rnainverse_repro_check.py <jsonl>")
        return 2
    rows = []
    for p in argv:
        rows += [json.loads(l) for l in open(p) if l.strip()]
    rows.sort(key=lambda r: r.get("length") or 0)

    print(f"{'id':>4} {'L':>5} {'restarts':>8} {'真计数':>9} {'estim':>8} "
          f"{'wall_s':>8} {'真/轮':>8} {'estim/轮':>9}")
    per = []
    for r in rows:
        cl = r.get("fold_counts_c_layer") or {}
        t = cl.get("fold", 0) + cl.get("pf_fold", 0)
        rs = r.get("steps_done") or r.get("restarts") or 0   # campaign 把 restarts 存成 steps_done
        est = r.get("fold_calls_estimated") or 0
        tp = (t / rs) if rs else 0
        if rs:
            per.append(tp)
        print(f"{r['id']:>4} {r['length']:>5} {rs:>8} {t:>9,} {est:>8,} "
              f"{str(r.get('wall_sec')):>8} {tp:>8,.0f} "
              f"{(est / rs if rs else 0):>9,.0f}")
    if per:
        print(f"\n真计数/轮：中位 {statistics.median(per):,.0f}  "
              f"min {min(per):,.0f}  max {max(per):,.0f}  n={len(per)}")
    print("\n一次 inverse_pf_fold 调用的次数（inverse_fold + inverse_pf_fold）"
          "应当等于 restarts —— 不等就说明垫片的增量窗口圈错了：")
    for r in rows:
        cl = r.get("fold_counts_c_layer") or {}
        ninv = cl.get("inverse_fold", 0) + cl.get("inverse_pf_fold", 0)
        rs = r.get("steps_done") or r.get("restarts")
        flag = "" if ninv == rs else "   ⚠️ 不等"
        print(f"  id={r['id']:>4}  inverse 调用 {ninv:>4}  restarts {str(rs):>4}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
