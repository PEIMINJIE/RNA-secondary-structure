#!/usr/bin/env python3
"""把 SamplingDesign 的 B=0 左端点（作业 53310751）和 campaign 的 4 步跑对账。

为什么要对账
-------------------------------------------------------------------------------
#8 测到首次命中都在第 0 步的 x*（初始化的 argmax，一次梯度都没走）。于是必须回答：
**campaign 报出来的 17.6/29 里，有多少是初始化给的、有多少是梯度给的？**

campaign 的记录（results/campaignV2/samplingdesign_taneda29_B10000/*.jsonl）里有
  counting: "structural_steps_x_samplesize"
  steps_requested: 4   steps_done: 4
  fold_counts.pf: 10000   fold_budget_used: 10000
也就是它把预算折成了 steps = B / sample_size = 10000 / 2500 = 4 步。

#6 实测的真值是 **2,501 次/步**（2500 条样本 + 1 条 x*），所以这个记账公式
每步漏算 1 次 x* 折叠：4 步真实 10,004 次，记成 10,000 次，低报 0.04%。
可忽略，但要如实写出来 —— 它意味着 campaign 的 SamplingDesign 跑比名义预算
多花了 4 次折叠。

对比口径
-------------------------------------------------------------------------------
B=0 试点：1 步（只到第 0 步的 x*），seed=1，单线程
campaign：4 步，16 个 seed，32 线程

初始化（init=targeted, eps=0.75）只依赖 RNG，不依赖线程数，所以**同一个 seed 下
两边的第 0 步 x* 应当是同一条序列**。脚本会直接验证这一点 —— 如果对不上，
后面所有「梯度贡献了多少」的话都不能说。
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import sys

ROOT = "/path/to/RNA"
CAMP = os.path.join(ROOT, "results", "campaignV2", "samplingdesign_taneda29_B10000")
B0 = os.path.join(ROOT, "results", "sd_firsthit", "b0_init_taneda29.json")
# 16 个 seed 的配对跑（作业 53319761），和 campaign 用的是同一套 seed 0–15
B0_SEEDS = os.path.join(ROOT, "results", "sd_firsthit",
                        "b0_init_taneda29_seed*.json")

# verify.py 查出的 p>1 题号（MAXLOOP=30 之外的靶标，任何序列都不可能以它为 MFE）
EXCLUDE = {16, 23}


def load_campaign():
    """-> {seed: {id: mfe_hit}}, 以及记账字段的一致性检查。"""
    per_seed: dict[int, dict[int, bool]] = {}
    acct = []
    for vf in sorted(glob.glob(os.path.join(CAMP, "seed*_chunk0.verified.jsonl"))):
        gf = vf.replace(".verified.jsonl", ".jsonl")
        gen = {r["id"]: r for r in (json.loads(l) for l in open(gf) if l.strip())}
        for line in open(vf):
            if not line.strip():
                continue
            r = json.loads(line)
            per_seed.setdefault(r["seed"], {})[r["id"]] = bool(r["mfe_hit"])
            g = gen.get(r["id"], {})
            acct.append({"seed": r["seed"], "id": r["id"],
                         "steps_done": g.get("steps_done"),
                         "pf": (g.get("fold_counts") or {}).get("pf"),
                         "used": g.get("fold_budget_used"),
                         "threads": g.get("sd_threads_reported"),
                         "seq": g.get("designed_sequence")})
    return per_seed, acct


def main() -> int:
    per_seed, acct = load_campaign()
    b0 = json.load(open(B0))
    b0_rows = {r["id"]: r for r in b0["rows"]}

    print("=" * 72)
    print("1. campaign 的折叠记账 vs #6 实测")
    print("=" * 72)
    steps = sorted({a["steps_done"] for a in acct})
    pfs = sorted({a["pf"] for a in acct})
    thr = sorted({a["threads"] for a in acct})
    print(f"  steps_done（全部跑）     : {steps}")
    print(f"  记账 pf                  : {pfs}")
    print(f"  sd_threads_reported      : {thr}")
    for s in steps:
        if s is None:
            continue
        print(f"  {s} 步：记账 {s}×2500 = {s*2500:,}   "
              f"实测真值 {s}×2501 = {s*2501:,}   低报 {s} 次 "
              f"({s/(s*2501)*100:.2f}%)")

    print()
    print("=" * 72)
    print("2. 同一 seed 下，第 0 步的 x* 是不是同一条？（能不能做对比的前提）")
    print("=" * 72)
    # B=0 试点用 seed=1。campaign 里 seed=1 的 designed_sequence 是 4 步后的最优，
    # 不是第 0 步的 x*，所以这里只能比「长度与字符集」这种弱一致性，
    # 真正的强检验要重跑 campaign 的 seed 配置 1 步 —— 见下方说明。
    s1 = [a for a in acct if a["seed"] == 1]
    print(f"  campaign seed=1 记录数: {len(s1)}")
    print("  ⚠️ campaign 只存了 4 步**之后**的 Best Design，没存第 0 步的 x*，")
    print("     所以无法逐字节核对初始化。下面的对比按『同一 seed、同一初始化分布』")
    print("     处理，这是弱假设而不是已验证事实 —— 报告里必须这么写。")

    print()
    print("=" * 72)
    print("3. 解出题数：B=0（初始化） vs 4 步（campaign）")
    print("=" * 72)
    n_all = b0["n"]
    ids_all = sorted(b0_rows)
    ids_27 = [i for i in ids_all if i not in EXCLUDE]

    def cnt(hits: dict[int, bool], ids) -> int:
        return sum(1 for i in ids if hits.get(i))

    camp_counts = {s: cnt(h, ids_all) for s, h in sorted(per_seed.items())}
    camp_vals = list(camp_counts.values())
    camp_mean = statistics.mean(camp_vals)
    camp_sd = statistics.stdev(camp_vals) if len(camp_vals) > 1 else 0.0
    camp_union = {i for i in ids_all if any(h.get(i) for h in per_seed.values())}

    b0_hits = {i: r["b0_hit"] for i, r in b0_rows.items()}
    bk_hits = {i: r["bk_hit"] for i, r in b0_rows.items()}

    print(f"  {'口径':<34} {'29 题':>8} {'27 题':>8}  seed")
    print("  " + "-" * 62)
    print(f"  {'B=0（只取初始化 x*）':<30} {cnt(b0_hits, ids_all):>8} "
          f"{cnt(b0_hits, ids_27):>8}  1")
    print(f"  {'B=10（第 0 步 best_k=10 里挑）':<28} {cnt(bk_hits, ids_all):>8} "
          f"{cnt(bk_hits, ids_27):>8}  1")
    print(f"  {'campaign 4 步（seed 均值）':<30} {camp_mean:>8.1f} "
          f"{statistics.mean([cnt(h, ids_27) for h in per_seed.values()]):>8.1f}  "
          f"{len(per_seed)}")
    print(f"  {'campaign 4 步（± SD）':<32} {camp_sd:>8.1f}")
    print(f"  {'campaign 4 步（16 seed 并集）':<28} {len(camp_union):>8} "
          f"{len(camp_union - EXCLUDE):>8}  并集")
    print(f"  {'campaign 单 seed 范围':<32} "
          f"{min(camp_vals):>3}–{max(camp_vals):<4}")

    print()
    print(f"  seed=1 的 campaign 值: {camp_counts.get(1)}/29")
    print(f"  → 同 seed 下 4 步相对 B=0 的增量: "
          f"{camp_counts.get(1, 0) - cnt(b0_hits, ids_all):+d} 题")
    print(f"  → 同 seed 下 4 步相对 B=10 的增量: "
          f"{camp_counts.get(1, 0) - cnt(bk_hits, ids_all):+d} 题")

    print()
    print("  ⚠️ 题数相同不等于题集相同。seed=1 的逐题核对：")
    s1h = per_seed.get(1, {})
    set_camp = {i for i in ids_all if s1h.get(i)}
    set_b0 = {i for i in ids_all if b0_hits.get(i)}
    set_bk = {i for i in ids_all if bk_hits.get(i)}
    print(f"    campaign seed=1 解出: {sorted(set_camp)}")
    print(f"    B=10  （同 seed）解出: {sorted(set_bk)}")
    print(f"    B=0   （同 seed）解出: {sorted(set_b0)}")
    print(f"    集合相等（camp == B=10）? {'是' if set_camp == set_bk else '否'}")
    if set_camp != set_bk:
        print(f"      4 步独有（梯度换来的）: {sorted(set_camp - set_bk) or '无'}")
        print(f"      B=10 独有（梯度丢掉的）: {sorted(set_bk - set_camp) or '无'}")
    print(f"    B=0 ⊆ campaign seed=1 ? {'是' if set_b0 <= set_camp else '否'}"
          f"（不成立说明梯度会把初始化已经解出的题弄丢：{sorted(set_b0 - set_camp)}）")

    # ---------------- 16 seed 的配对表（正式口径） ----------------
    seed_files = sorted(glob.glob(B0_SEEDS))
    if seed_files:
        print()
        print("=" * 72)
        print(f"3b. 16 seed 配对表（和 campaign 同一套 seed 0–15）")
        print("=" * 72)
        per = []
        for f in seed_files:
            d = json.load(open(f))
            per.append({r["id"]: r for r in d["rows"]})

        def agg(key_fn, ids):
            vals = [sum(1 for i in ids if key_fn(p.get(i))) for p in per]
            return (statistics.mean(vals),
                    statistics.stdev(vals) if len(vals) > 1 else 0.0,
                    min(vals), max(vals),
                    {i for p in per for i in ids if key_fn(p.get(i))})

        rowsout = []
        m, sd, lo, hi, un = agg(lambda r: r and r["b0_hit"], ids_all)
        rowsout.append(("B=0（初始化 argmax）", 0, m, sd, lo, hi, un))
        # 选择预算曲线：first_hit_k <= k
        for k in (1, 3, 10):
            m, sd, lo, hi, un = agg(
                lambda r, k=k: r and r.get("first_hit_k") is not None
                and r["first_hit_k"] <= k, ids_all)
            rowsout.append((f"B={k}（第 0 步候选池前 {k} 条）", k, m, sd, lo, hi, un))
        rowsout.append(("campaign 4 步梯度", 10004, camp_mean, camp_sd,
                        min(camp_vals), max(camp_vals), camp_union))

        print(f"  {'口径':<30} {'解出(29 题)':>14} {'范围':>8} {'并集':>5} {'折叠':>8}")
        print("  " + "-" * 70)
        for lab, k, m, sd, lo, hi, un in rowsout:
            folds = ("0" if k == 0 else
                     f"{10004:,}" if k == 10004 else f"{2501 + k:,}")
            print(f"  {lab:<28} {m:>8.1f} ± {sd:<4.1f} {lo:>4}-{hi:<4} "
                  f"{len(un):>5} {folds:>8}")
        print()
        b0_un = rowsout[0][6]
        bk_un = rowsout[-2][6]
        print(f"  B=0 跨 seed 方差 = {rowsout[0][3]:.1f}"
              f"（初始化只看靶标配对表，eps 扰动的是分布不是 argmax → 确定性）")
        print(f"  B=10 并集 {len(bk_un)} vs campaign 并集 {len(camp_union)}："
              f"{'完全相同' if bk_un == camp_union else '不同 ' + str(sorted(bk_un ^ camp_union))}")
        print(f"  → 梯度的贡献 = {camp_mean - rowsout[-2][2]:+.1f} 题"
              f"（多花 {10004 - 2511:,} 次折叠）")

    print()
    print("=" * 72)
    print("4. 逐题：谁解出了什么")
    print("=" * 72)
    print(f"  {'id':>4} {'L':>5}  B=0  B=10  camp(命中 seed 数/16)  备注")
    print("  " + "-" * 60)
    for i in ids_all:
        r = b0_rows[i]
        nh = sum(1 for h in per_seed.values() if h.get(i))
        note = "p>1 已剔" if i in EXCLUDE else ""
        print(f"  {i:>4} {r['length']:>5}  "
              f"{'✅' if r['b0_hit'] else '— '}   "
              f"{'✅' if r['bk_hit'] else '— '}   "
              f"{nh:>4}/{len(per_seed)}            {note}")

    only_b0 = [i for i in ids_all
               if b0_hits.get(i) and not any(h.get(i) for h in per_seed.values())]
    only_camp = [i for i in ids_all
                 if not bk_hits.get(i) and any(h.get(i) for h in per_seed.values())]
    print()
    print(f"  只有 B=0 解出、campaign 全 16 seed 都没解出: {only_b0 or '无'}")
    print(f"  B=10 没解出、campaign 有 seed 解出:          {only_camp or '无'}")

    print()
    print("=" * 72)
    print("5. 单步墙钟 vs 题长（给首次命中全扫描做成本标定）")
    print("=" * 72)
    print(f"  {'L':>5} {'单步秒':>9} {'秒/步/nt²×1e6':>15}")
    print("  " + "-" * 32)
    for i in sorted(ids_all, key=lambda j: b0_rows[j]["length"]):
        r = b0_rows[i]
        L, w = r["length"], r["wall_sec"]
        print(f"  {L:>5} {w:>9.1f} {w / L**2 * 1e6:>15.1f}")
    short = [b0_rows[i] for i in ids_all if b0_rows[i]["length"] <= 120]
    long_ = [b0_rows[i] for i in ids_all if b0_rows[i]["length"] >= 300]
    print()
    print(f"  L≤120 均值: {statistics.mean(r['wall_sec'] for r in short):.1f} s/步")
    print(f"  L≥300 均值: {statistics.mean(r['wall_sec'] for r in long_):.1f} s/步")
    print(f"  → 2000 步（campaign 请求值）在 L≥300 上 = "
          f"{statistics.mean(r['wall_sec'] for r in long_) * 2000 / 3600:,.0f} 小时/题（单线程）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
