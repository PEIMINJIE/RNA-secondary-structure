#!/usr/bin/env python3
"""RNAinverse 的四个折叠口径并排对照（baseline_fix_spec #13 + #21）。

四个量，**不是同一个量的四种精度**
-------------------------------------------------------------------------------
| 量 | 来源 | 性质 |
|---|---|---|
| `fold.c层真计数` | LD_PRELOAD 垫片数 `fold`+`pf_fold` | **真值** |
| `counted` | Python 可见的折叠（我们自己发起的判定折叠） | 真下界 |
| `estimated` | 墙钟 ÷ 按题长标定的单次成本 | **时间折算的估计** |
| `used` | `max(counted, estimated)`（run_rnainverse.py:108） | **不是下界** |

`used` 不是下界这件事要紧：旧表那一列用的就是它，而估计值偏大时它会**超过**真值
（实测最小 0.95×）。所以不能说「旧表是下界、真值只会更大」。

和 spec §A-3 #21 的关系
-------------------------------------------------------------------------------
#21 立的规矩是「计数折算 vs 时间折算差 > 2 倍 → 该方法计费模型有问题，不得进表」，
当时记的是 NEMO 0.4×、SAMFEO 0.7×、SamplingDesign 1.1×、DesiRNA 1.9×，
而 RNAinverse 因为拿不到真计数一直没法算。这张表就是补上那一格 ——
而且用的是**实测真值**，不是另一个估计。
"""
from __future__ import annotations

import json
import statistics
import sys


def main(argv: list[str]) -> int:
    if not argv:
        print("用法: rnainverse_counting_table.py <jsonl> [<jsonl> ...]")
        return 2
    rows = []
    for p in argv:
        rows += [json.loads(l) for l in open(p) if l.strip()]
    rows.sort(key=lambda r: r.get("length") or 0)

    print(f"{'id':>4} {'L':>5} {'真计数':>8} {'counted':>8} {'estim':>8} "
          f"{'used':>8} {'真/used':>8} {'真/estim':>9} {'inv调用':>7}  counting")
    r_used, r_est = [], []
    for r in rows:
        cl = r.get("fold_counts_c_layer") or {}
        true = cl.get("fold", 0) + cl.get("pf_fold", 0)
        cnt = r.get("fold_calls_counted")
        est = r.get("fold_calls_estimated")
        used = r.get("fold_calls_used_maxrule")
        ninv = cl.get("inverse_fold", 0) + cl.get("inverse_pf_fold", 0)
        mu = (true / used) if (true and used) else None
        me = (true / est) if (true and est) else None
        if mu:
            r_used.append(mu)
        if me:
            r_est.append(me)
        print(f"{r['id']:>4} {r['length']:>5} {true:>8,} {str(cnt):>8} "
              f"{str(est):>8} {str(used):>8} "
              f"{(f'{mu:.2f}x' if mu else '-'):>8} "
              f"{(f'{me:.2f}x' if me else '-'):>9} {ninv:>7}  {r.get('counting')}")

    def summ(name, xs):
        if not xs:
            print(f"\n{name}: 无数据")
            return
        print(f"\n{name}: 中位 {statistics.median(xs):.2f}x  "
              f"min {min(xs):.2f}x  max {max(xs):.2f}x  n={len(xs)}")
        bad = [x for x in xs if x > 2 or x < 0.5]
        print(f"   超出 #21 的 2 倍阈值（含 <0.5×）的题数: {len(bad)}/{len(xs)}"
              + (f"  {[round(x,2) for x in bad[:8]]}" if bad else "  ✅ 无"))

    summ("真计数 / used（旧表那一列）", r_used)
    summ("真计数 / estimated（纯时间折算）", r_est)

    # pf_fold 是否被数到 —— 垫片的已知限制检查
    tot_pf = sum((r.get("fold_counts_c_layer") or {}).get("pf_fold", 0) for r in rows)
    tot_mfe = sum((r.get("fold_counts_c_layer") or {}).get("fold", 0) for r in rows)
    print(f"\n垫片分项合计: fold={tot_mfe:,}  pf_fold={tot_pf:,}")
    if tot_pf == 0:
        print("   ⚠️ pf_fold 为 0，而跑的是 --mode pf（inverse_pf_fold）。")
        print("      两种可能：① 2.8 的 inverse_pf_fold 走 vrna_pf 而不是旧式 pf_fold")
        print("      → 垫片漏计，要改接 vrna_pf；② 它内部确实只调 fold()。")
        print("      判别办法：看 fold 的量级是否和 estimated 同阶 —— 同阶说明没漏。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
