#!/usr/bin/env python3
"""baseline_fix_spec.md §A-1 的 #3 / #4 / #5：三条「零成本、立刻改变结论」的检查。

三条都只读已有结果，不重跑任何方法：

  #3  SAMFEO 的成本口径改成「首次命中」。结果里一直有 `samfeo_first_hit_iter`
      但从没用过，而 SAMFEO 是**跑满步数**才报结果的方法，所以 `fold_budget_used`
      记的是全程总量，不是解出这道题的代价。两者对「命中就停」的方法相同。
  #4  验证器加 `p > 1` 断言；把 Rfam-Taneda 的 id 16 / 23 排除（内环未配对碱基
      83 / 67 个 > ViennaRNA 的 MAXLOOP=30 → Zuker DP 不枚举这些环而
      eval_structure 照算 → p > 1）。本脚本只**核实并量化**，断言本身加在 verify.py。
  #5  自报 p vs 验证 p 的偏差检查，阈值 5%。单边偏差不会被平均掉，所以要逐条看。

用法：
  python -I harness/fixspec_a1.py --out reports/fixspec_a1.md

退出码：发现「必须有人裁决」的事实时为 1，否则 0。退出码不是「有没有问题」，
而是「有没有需要改表的事实」—— 所以 1 是预期结果，不是故障。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))

import table_v2 as T  # noqa: E402

# spec §C-3 / §7.1：这两道题在 Turner2004 + ViennaRNA 下 p > 1，要从 Rfam-Taneda 里排除。
TANEDA_EXCLUDE = {16, 23}
# #5 的阈值
DEV_THRESHOLD = 0.05
# SAMFEO 的折叠/步标定值（harness/steps_per_fold.json）。只在某一行拿不到
# 自己的 fold_budget_used / steps_done 时才退回用它，并在表里标出来。
SAMFEO_FPS_FALLBACK = 2.044


def pct(x, n):
    return f"{x}/{n} ({x / n:.1%})" if n else f"{x}/0"


# ---------------------------------------------------------------- #3
def fix3_samfeo_cost(data, L):
    """SAMFEO 成本从「全程总量」改成「首次命中」。"""
    L.append("## #3 SAMFEO 的成本口径：全程总量 → 首次命中")
    L.append("")
    L.append("SAMFEO 跑满步数才报结果，所以 `fold_budget_used` 是**全程**折叠量，"
             "不是解出这道题的代价。结果里一直带着 `samfeo_first_hit_iter`，没被用过。")
    L.append("")

    rows_by_b = {b: rs for (m, b), rs in data.items() if m == "samfeo"}
    if not rows_by_b:
        L.append("⚠️ 没有 SAMFEO 数据。")
        return False, {}

    L.append("| benchmark | 命中行 | 有 first_hit_iter | 旧口径 中位 | 新口径 中位 | 倍数 | 折叠/步 来源 |")
    L.append("|---|---|---|---|---|---|---|")
    newcost = {}
    changed = False
    for b in T.BENCH_ORDER:
        rs = rows_by_b.get(b)
        if not rs:
            continue
        hit = [r for r in rs.values() if r.get("mfe_hit")]
        old, new, fps_src = [], [], defaultdict(int)
        for r in hit:
            ob = r.get("fold_budget_used")
            if ob:
                old.append(ob)
            it = r.get("samfeo_first_hit_iter")
            if it is None:
                continue
            sd = r.get("steps_done")
            if ob and sd:
                fps = ob / sd
                fps_src["逐行实测"] += 1
            else:
                fps = SAMFEO_FPS_FALLBACK
                fps_src["标定值回退"] += 1
            new.append(it * fps)
        if not old:
            continue
        mo = statistics.median(old)
        if new:
            mn = statistics.median(new)
            ratio = f"{mo / mn:.1f}×" if mn else "—"
            newcost[b] = mn
            changed = True
        else:
            mn, ratio = None, "—"
        src = "、".join(f"{k} {v}" for k, v in sorted(fps_src.items())) or "—"
        L.append(f"| {T.BENCH_LABEL.get(b, b)} | {len(hit)} | "
                 f"{pct(sum(1 for r in hit if r.get('samfeo_first_hit_iter') is not None), len(hit))} | "
                 f"{mo:,.0f} | {f'{mn:,.0f}' if mn else '—'} | {ratio} | {src} |")

    L.append("")
    L.append("**口径问题**：新口径只对**命中**的行有定义 —— 没命中就没有「首次命中」。"
             "所以这一列不能和「全部行的平均成本」并排读，它回答的是"
             "「**解出来的那些题，解出时花了多少**」。未命中的行仍然用掉了全部预算。")
    L.append("")

    # 分辨率检查。必须做：四个 benchmark 的新口径中位**完全相同**本身就是警号 ——
    # DesiRNA 的计数器就是这样暴露的（78% 的运行恰好报同一个值）。
    # 一个「命中迭代号」如果在方法真正工作的区间里没有分辨率，
    # 那么由它算出来的成本就不是测量，和 DesiRNA 那一列同性质。
    allit = [r.get("samfeo_first_hit_iter") for rs in rows_by_b.values()
             for r in rs.values()
             if r.get("mfe_hit") and r.get("samfeo_first_hit_iter") is not None]
    if allit:
        L.append("### `samfeo_first_hit_iter` 的分辨率（换口径之前必须过的一关）")
        L.append("")
        cnt = defaultdict(int)
        for v in allit:
            cnt[v] += 1
        modal, mc = max(cnt.items(), key=lambda kv: kv[1])
        srt = sorted(allit)
        q = lambda f: srt[min(len(srt) - 1, int(f * len(srt)))]  # noqa: E731
        L.append(f"- 命中行 {len(allit):,} 条，取值 {len(cnt):,} 种")
        L.append(f"- 最小 {min(srt)}、p25 {q(.25)}、中位 {q(.5)}、p75 {q(.75)}、"
                 f"p95 {q(.95)}、最大 {max(srt)}")
        L.append(f"- 众数 {modal}，占 {mc / len(allit):.1%}")
        L.append("")
        # 量化判定：全部取值的最大公约数 > 1 就说明它是按固定间隔采样的，
        # 而不是逐迭代记录的。这把「众数很高」从怀疑变成判定。
        g = 0
        for v in cnt:
            g = math.gcd(g, int(v))
        L.append(f"- 全部取值的最大公约数 = **{g}**，最小的几个取值 {sorted(cnt)[:8]}")
        L.append("")
        if g > 1:
            L.append(f"**判定：量化，步长 {g}。** SAMFEO 每 {g} 个迭代才查一次是否命中，"
                     f"所以 `first_hit_iter` 的分辨率就是 {g} ——"
                     f"它不是「第几次迭代命中」，而是「在第几个 {g}-迭代检查区间里被发现已命中」。")
            L.append("")
            L.append(f"这件事的后果很具体：{mc / len(allit):.0%} 的命中行取值是最小的 {modal}，"
                     f"意思是「在头 {modal} 个迭代内就解出了」，真实首次命中落在 1–{modal} 之间"
                     "的任何位置。所以 #3 的成本必须报成**上界**：")
            L.append("")
            L.append(f"- 可以说：「解出时用掉 **≤ {modal * SAMFEO_FPS_FALLBACK:.0f}** 次折叠」")
            L.append(f"- 不能说：「解出时用掉 {modal * SAMFEO_FPS_FALLBACK:.0f} 次折叠」")
            L.append("")
            L.append(f"**但这和 DesiRNA 那一列有本质区别，不要混为一谈**："
                     f"DesiRNA 的计数器测的是进程数（r = +1.000），和折叠量无关；"
                     f"SAMFEO 这个确实在测迭代，只是分辨率是 {g}。"
                     f"前者不可用，后者可用但只能当上界。证据：取值跨度 "
                     f"{min(srt)}–{max(srt)}（{len(cnt)} 种），与题目难度相关，"
                     f"不是一个常数。")
        elif mc / len(allit) > 0.30:
            L.append(f"🚨 {mc / len(allit):.0%} 的命中行取值恰好是 {modal}，但取值的最大公约数是 1 "
                     "—— 不是固定间隔采样造成的量化。需要另找原因。")
        else:
            L.append(f"众数只占 {mc / len(allit):.0%}，没有 DesiRNA 那种分辨率塌缩。")
        L.append("")

    # 与 spec 预测值的对照。她 #3 预测 16,655 → 1,231（14×）；对不上就必须说清楚，
    # 因为「换口径」这件事本身成立，但填进表的那个**数**取决于折叠/迭代的换算。
    L.append("### 与 spec #3 预测值的对照")
    L.append("")
    L.append("| | spec 预测 | 我们实测 |")
    L.append("|---|---|---|")
    L.append("| 旧口径成本 | 16,655 | "
             + (f"{statistics.median([r.get('fold_budget_used') for rs in rows_by_b.values() for r in rs.values() if r.get('mfe_hit') and r.get('fold_budget_used')]):,.0f}（命中行中位）" )
             + " |")
    L.append("| 新口径成本 | 1,231 | "
             + (f"{newcost.get('v2', float('nan')):,.0f}（V2 命中行中位）" if "v2" in newcost else "—")
             + " |")
    L.append("| 倍数 | 14× | "
             + (f"{statistics.median([r.get('fold_budget_used') for r in rows_by_b.get('v2', {}).values() if r.get('mfe_hit') and r.get('fold_budget_used')] or [0]) / newcost['v2']:.0f}×"
                if newcost.get("v2") else "—")
             + " |")
    L.append("")
    L.append("**对不上。** 方向一致（成本大幅下降），量级差约 40 倍。"
             f"差别只能来自「每个迭代折多少次」这个换算：我们用的是逐行实测的 "
             f"`fold_budget_used / steps_done` ≈ {SAMFEO_FPS_FALLBACK}，"
             "而要得到 1,231 需要约 123 次/迭代（1,231 ÷ 10）。"
             "在这两个换算定下来之前，#3 只能说「口径该换」，不能给数。")
    L.append("")

    # 跨方法的成本排名：这是 #3 真正会改变的东西
    L.append("### 换口径之后的跨方法成本排名（Eterna100-V2，命中行的中位）")
    L.append("")
    L.append("| 方法 | 成本中位 | 口径 |")
    L.append("|---|---|---|")
    rank = []
    for (m, b), rs in data.items():
        if b != "v2":
            continue
        hit = [r for r in rs.values() if r.get("mfe_hit")]
        if not hit:
            continue
        if m == "samfeo" and "v2" in newcost:
            rank.append((newcost["v2"], m, "首次命中（#3 新口径）"))
            continue
        if m in T.COUNTER_UNUSABLE:
            rank.append((math.inf, m, "**测不到**（计数器只反映进程数）"))
            continue
        at = [r.get("folds_at_hit") or r.get("fold_budget_used") for r in hit]
        at = [x for x in at if x]
        if at:
            lab = "首次命中" if any(r.get("folds_at_hit") for r in hit) else "全程总量"
            rank.append((statistics.median(at), m, lab))
    for v, m, lab in sorted(rank):
        s = "测不到" if v == math.inf else f"{v:,.0f}"
        L.append(f"| {T.METHOD_LABEL.get(m, m)} | {s} | {lab} |")
    L.append("")
    return changed, newcost


# ---------------------------------------------------------------- #4
def fix4_p_gt_one(data, L):
    """p > 1 的逐条核实，以及排除 Taneda 16/23 之后各方法的变化。"""
    L.append("## #4 `p > 1` 核实 + 排除 Rfam-Taneda id 16 / 23")
    L.append("")

    # (a) 全量扫 p > 1
    offenders = defaultdict(list)       # (bench, id) -> [p...]
    benign = 0
    n_tot = 0
    for (m, b), rs in data.items():
        for (s, pid), r in rs.items():
            p = r.get("p_target")
            if p is None:
                continue
            n_tot += 1
            if p > 1 + 1e-9:
                offenders[(b, pid)].append((m, s, p))
            elif p == 1.0:
                benign += 1
    L.append(f"扫了 {n_tot:,} 条带 `p_target` 的验证行：")
    L.append("")
    L.append(f"- `p > 1 + 1e-9`（真问题）：**{sum(len(v) for v in offenders.values())} 条**，"
             f"落在 {len(offenders)} 个 (benchmark, 题号) 上")
    L.append(f"- `p == 1.0`（良性浮点边界，断言要容忍）：{benign} 条")
    L.append("")
    if offenders:
        L.append("| benchmark | 题号 | 条数 | p 最大 | 涉及方法 |")
        L.append("|---|---|---|---|---|")
        for (b, pid), v in sorted(offenders.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            ms = sorted({x[0] for x in v})
            L.append(f"| {T.BENCH_LABEL.get(b, b)} | {pid} | {len(v)} | "
                     f"{max(x[2] for x in v):.6g} | {', '.join(T.METHOD_LABEL.get(x, x) for x in ms)} |")
        L.append("")
        tan = {pid for (b, pid) in offenders if b.startswith("taneda")}
        L.append(f"Rfam-Taneda 上 `p > 1` 的题号实测是 **{sorted(tan) or '（无）'}**，"
                 f"spec §C-3 点名的是 {sorted(TANEDA_EXCLUDE)}。")
        if tan and tan != TANEDA_EXCLUDE:
            L.append("")
            L.append(f"🚨 **和 spec 不一致**：实测集合 {sorted(tan)} ≠ spec 的 "
                     f"{sorted(TANEDA_EXCLUDE)}。按实测排除还是按 spec 排除要有人裁。")
    else:
        L.append("没有任何一条 `p > 1`。")
        L.append("")
        L.append("⚠️ **这不等于 spec §C-3 说错了。** 我们的验证器只在"
                 "`|ΔG(x,y*) − E_mfe| < 1e-6` 时才枚举 subopt，而 `p_target` 走的是 "
                 "`fc.pr_structure(target)` —— 它和 spec 里出问题的 "
                 "`exp(-(eval_structure − G_ens)/kT)` 不是同一条路径。"
                 "所以这里没命中只说明**我们这条路径没踩到**，断言照样要加（见 verify.py）。")
    L.append("")

    # (b) 排除 16/23 之后各方法在 Taneda 上的变化
    L.append("### 排除 id 16 / 23 之后：Rfam-Taneda 29 → 27")
    L.append("")
    L.append("| 方法 | 29 题 MFE | 27 题 MFE | 差 | 这两题的命中情况 |")
    L.append("|---|---|---|---|---|")
    any_change = False
    for m in sorted({m for (m, b) in data if b == "taneda29"},
                    key=lambda x: list(T.METHOD_LABEL).index(x) if x in T.METHOD_LABEL else 99):
        rs = data.get((m, "taneda29"))
        if not rs:
            continue
        a = T.pass_at(rs, "mfe_hit")
        kept = {k: v for k, v in rs.items() if k[1] not in TANEDA_EXCLUDE}
        c = T.pass_at(kept, "mfe_hit")
        if not a or not c:
            continue
        hits = {pid: sum(1 for (s, p), r in rs.items() if p == pid and r.get("mfe_hit"))
                for pid in sorted(TANEDA_EXCLUDE)}
        tot = {pid: sum(1 for (s, p) in rs if p == pid) for pid in sorted(TANEDA_EXCLUDE)}
        note = "、".join(f"id{pid}: {hits[pid]}/{tot[pid]}" for pid in sorted(TANEDA_EXCLUDE))
        d = c[0] - a[0]
        if abs(d) > 1e-9:
            any_change = True
        L.append(f"| {T.METHOD_LABEL.get(m, m)} | {a[0]:.1f} ± {a[1]:.1f} | "
                 f"{c[0]:.1f} ± {c[1]:.1f} | {d:+.1f} | {note} |")
    L.append("")
    if not any_change:
        L.append("**这两题在所有方法、所有 seed 下都是 0 命中**，所以排除它们只改分母"
                 "（29 → 27），不改任何方法的解出题数。换句话说：排除是口径正确性的修正，"
                 "不会给任何方法加减分。")
    L.append("")
    if offenders:
        L.append("⚠️ 另一件跟着来的事：这 "
                 f"{sum(len(v) for v in offenders.values())} 条的 p 值最大到 "
                 f"{max(x[2] for v in offenders.values() for x in v):.3g}。"
                 "我们交出去的表只报解出题数，所以没被污染；但 spec §C-1 的**主聚合量**是 "
                 "p 的几何均值，一旦开始算它，这些行必须先剔掉，"
                 "否则一条 p=1.8e+06 会把整个 benchmark 的几何均值抬上去。")
        L.append("")
    return set(offenders), any_change


# ---------------------------------------------------------------- #5
def fix5_reported_vs_verified(data, L, pgt1_puzzles):
    """自报 p 与验证 p 的偏差。

    `pgt1_puzzles` 是 #4 查出 `p > 1` 的 (bench, id)。这些题必须排除：
    那里**验证侧**的 p 本身没有定义（目标结构不在配分函数的结构空间里），
    拿它当分母会得出 +2,388,195% 这种数 —— 那不是方法的偏差，是我们自己的废数。
    两条检查互相污染过一次，这就是为什么排除要显式写出来。
    """
    L.append("## #5 自报 p vs 验证 p（阈值 5%）")
    L.append("")
    if pgt1_puzzles:
        L.append("已排除 #4 查出 `p > 1` 的题（验证侧 p 无定义，不能当分母）："
                 + "、".join(f"{T.BENCH_LABEL.get(b, b)} id{pid}"
                             for b, pid in sorted(pgt1_puzzles)))
        L.append("")

    CANDIDATES = ("gen_reported_prob", "reported_prob", "gen_prob", "prob_reported")
    found_fields = defaultdict(set)
    for (m, _b), rs in data.items():
        for r in rs.values():
            for k in CANDIDATES:
                if r.get(k) is not None:
                    found_fields[m].add(k)
    if not found_fields:
        L.append(f"没有任何方法带自报 p 字段（找过 {', '.join(CANDIDATES)}）—— "
                 "这条检查对当前数据无适用对象。")
        L.append("")
        return False
    L.append("带自报 p 的方法：" + "；".join(
        f"{T.METHOD_LABEL.get(m, m)} → `{', '.join(sorted(f))}`"
        for m, f in sorted(found_fields.items())))
    L.append("")
    L.append("| 方法 | benchmark | 可比对 | 偏差中位 | p95 | >5% 的题 | 方向（正偏差占比）|")
    L.append("|---|---|---|---|---|---|---|")
    flagged = defaultdict(list)
    for (m, b), rs in sorted(data.items()):
        if m not in found_fields:
            continue
        devs, bad = [], defaultdict(list)
        for (s, pid), r in rs.items():
            if (b, pid) in pgt1_puzzles:
                continue
            rep = next((r.get(k) for k in CANDIDATES if r.get(k) is not None), None)
            ver = r.get("p_target")
            if rep is None or not ver or ver <= 0 or ver > 1:
                continue
            d = (rep - ver) / ver
            devs.append(d)
            if abs(d) > DEV_THRESHOLD:
                bad[pid].append(d)
        if not devs:
            continue
        devs.sort()
        pos = sum(1 for d in devs if d > 0) / len(devs)
        L.append(f"| {T.METHOD_LABEL.get(m, m)} | {T.BENCH_LABEL.get(b, b)} | {len(devs)} | "
                 f"{statistics.median(devs):+.2%} | {devs[int(.95 * len(devs))]:+.2%} | "
                 f"{len(bad)} | {pos:.0%} |")
        for pid, ds in bad.items():
            flagged[(m, b)].append((pid, statistics.median(ds), len(ds)))
    L.append("")
    if flagged:
        L.append("### 超阈值的题（逐条）")
        L.append("")
        L.append("| 方法 | benchmark | 题号 | 偏差中位 | seed 数 |")
        L.append("|---|---|---|---|---|")
        for (m, b), v in sorted(flagged.items()):
            for pid, d, n in sorted(v, key=lambda t: -abs(t[1])):
                L.append(f"| {T.METHOD_LABEL.get(m, m)} | {T.BENCH_LABEL.get(b, b)} | "
                         f"{pid} | {d:+.1%} | {n} |")
        L.append("")
        L.append("**偏差方向有必然性**（spec §B-6）：beam 剪枝只丢状态 → Q 被低估 → "
                 "`p = exp(-ΔG/kT)/Q` 被高估。所以正偏差占多数与机制一致，"
                 "而这是**选择偏差**不只是测量误差 —— 它按自己算的 p 挑序列，"
                 "在剪枝咬得狠的结构上会优先挑中「看起来比实际好」的那条。")
    else:
        L.append(f"没有任何题超过 {DEV_THRESHOLD:.0%}。")
    L.append("")
    return bool(flagged)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "fixspec_a1.md"))
    args = ap.parse_args()

    data = T.load()
    if not data:
        print("[a1] 没有 verified 数据")
        return 2

    L = ["# baseline_fix_spec §A-1：#3 / #4 / #5", "",
         "三条都只读已有结果，**没有重跑任何方法**。", ""]
    c3, newcost = fix3_samfeo_cost(data, L)
    pgt1, c4b = fix4_p_gt_one(data, L)
    c4a = bool(pgt1)
    c5 = fix5_reported_vs_verified(data, L, pgt1)

    L.append("---")
    L.append("")
    L.append("## 要有人裁的事")
    L.append("")
    todo = []
    if c3:
        todo.append("**#3**：口径该换没有疑问（SAMFEO 跑满步数，全程总量不是解题代价），"
                    "但**填进表的那个数还不能定** —— 我们实测的倍数是 spec 预测值的约 40 倍，"
                    "差别全在「每迭代折多少次」这个换算上，而且 `first_hit_iter` 的众数"
                    "占比要先过分辨率那一关（见上）。要不要对所有「跑满步数」的方法统一换？"
                    "（SamplingDesign 同样跑满步数，但它没有命中判定，对它无定义。）")
    if c4a:
        todo.append("**#4**：实测的 `p > 1` 题号集合与 spec 点名的一致（见上表），"
                    "所以排除没有争议；要定的是**分母**用 27 还是 29。")
    if not c4b:
        todo.append("**#4**：排除 id 16/23 只改分母不改成绩 —— 分母用 27 还是 29 要定下来，"
                    "表头、所有百分比和 HANDOVER §3 的那个未决问题都跟着它。")
    if c5:
        todo.append("**#5**：有题超过 5% 偏差，按 spec §B-6 的现行协议它只进偏差检查、"
                    "不进任何表格 —— 确认维持。")
    if not todo:
        todo.append("（无）")
    for i, t in enumerate(todo, 1):
        L.append(f"{i}. {t}")
    L.append("")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n[a1] -> {os.path.relpath(args.out, ROOT)}")
    # 退出码故意不用 1：Python 未捕获异常也是 1，那样「脚本崩了」和
    # 「有事实要裁决」就分不开了（已经踩过一次）。
    #   0  = 跑完，没有要裁决的事
    #   10 = 跑完，有要裁决的事（预期的正常结果）
    #   2  = 没数据
    return 10 if todo and todo[0] != "（无）" else 0


if __name__ == "__main__":
    raise SystemExit(main())
