#!/usr/bin/env python3
"""DesiRNA 五个变体的裁决表（baseline_fix_spec #9–#12）。

五个变体是什么
-------------------------------------------------------------------------------
| 目录后缀   | -e      | DesiRNA.py 补丁 | 预算闸 | 对应 spec 条目 |
| （无）     | 100     | 无（% 10）      | 失效   | 原始状态        |
| `_fix`     | 100     | 无              | ?      | 早期尝试        |
| `_gate`    | 100     | 无              | #9 **坏版** | 闸响=设计全毁 |
| `_gate2`   | 100     | #9out（break）  | #9 修好 | **参考列**     |
| `_fix12`   | 1       | #11（% 1）      | #9 修好 | #9+#10+#11+#12 |

`_gate` 和 `_gate2` 的区别是那个 bug：旧闸每次折叠都重新抛
`FoldBudgetExceeded`，于是 DesiRNA 的输出阶段也被炸掉，29/29 条全是 0 命中 ——
**预算轴是对的（10,001–10,008），解出题数却是废的**。修法两part：
闸只响一次（`foldcount._FIRED`）+ 在 DesiRNA 主循环处 `break` 而不是让异常穿出
（`env/patch_desirna.py --patches p9out`）。所以能当参考列的只有 `_gate2`。

spec 在 §A-2 DesiRNA 那节留了一条硬约束：

  ⚠️ #10/#11 会改变搜索动力学（副本交换频率变了）。必须同时留一组 `-e 100` 的
     原文配置跑参考列，并验证解出题数没显著掉落；掉了就改用 `-e 10` 折中。

所以这个脚本回答两件事，缺一不可：
  (a) #9 的闸真的生效了吗？—— 看 fold_budget_used 的分布有没有压到 B 以下
  (b) #10/#11 把方法改坏了吗？—— 看解出题数相对 `-e 100` 参考列掉没掉

判据
-------------------------------------------------------------------------------
解出 = verified.jsonl 的 mfe_hit / umfe_hit（权威判据，harness/verify.py）。
每个 seed 单独算解出题数，再跨 seed 报均值 ± SD —— 和交出去的表同一个口径。
先检查每个 seed 是不是都覆盖了全部题；不覆盖就不能比均值，脚本会直接标出来。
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

# verify.py 查出的 p>1 题号：MAXLOOP=30 之外的靶标，任何序列都不可能以它为 MFE。
# 这两题在所有方法所有 seed 下都是 0 命中（reports/fixspec_a1.md #4），
# 所以剔除只改分母，不改任何方法的解出题数 —— 两列都报，让这一点看得见。
TANEDA_EXCLUDE = {16, 23}

BENCHES = ["taneda29", "v1", "v2", "archiveii"]
VARIANTS = [("", "原始（-e 100, %10, 闸失效）"),
            ("_fix", "_fix（-e 100, %10）"),
            ("_gate", "_gate（-e 100, %10, #9 闸·坏版）"),
            ("_gate2", "_gate2（-e 100, %10, -s 148）★参考列"),
            # -e 曲线：三列都是 -s 1000（预算成为唯一停止条件），所以唯一变的是 -e。
            # _e100 还兼作 -s 惰性对照 —— 它和 _gate2 只差 -s。
            ("_e100", "_e100（-e 100, %10, -s 1000）"),
            ("_e10", "_e10（-e 10,  %10, -s 1000）"),
            ("_e1", "_e1（-e 1,   %10, -s 1000）"),
            ("_fix12", "_fix12（-e 1, %1, -s 148·预算未花满）")]


# 预算可切换：spec #18 要 B ∈ {10², 10³, 10⁴, 10⁵} 的扫描，而目录名里带着 B。
# 用环境变量而不是改常量，这样同一个脚本能对照不同预算。
BUDGET = int(os.environ.get("RNA_BUDGET", "10000"))


def load_variant(bench: str, suffix: str):
    d = os.path.join(CV2, f"desirna_{bench}_B{BUDGET}{suffix}")
    if not os.path.isdir(d):
        return None
    per_seed_mfe: dict[int, set] = defaultdict(set)
    per_seed_umfe: dict[int, set] = defaultdict(set)
    per_seed_ids: dict[int, set] = defaultdict(set)
    # 坏行**计数并上报**，绝不静默跳过：results/campaignV2/desirna_v2_B10000 里
    # 有撞裂写入的行（两条记录交织），静默跳过会让某个 seed 少几道题，
    # 而解出题数是按 seed 计的 → 均值被悄悄改掉。见 harness/jsonl_integrity.py
    nbad = 0
    for f in sorted(glob.glob(os.path.join(d, "*.verified.jsonl"))):
        for line in open(f):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                nbad += 1
                continue
            s = r["seed"]
            per_seed_ids[s].add(r["id"])
            if r.get("mfe_hit"):
                per_seed_mfe[s].add(r["id"])
            if r.get("umfe_hit"):
                per_seed_umfe[s].add(r["id"])
    # 成本字段按可信度排序取用：
    #   budget_fired_at   闸触发点 = 该报的搜索成本（闸只响一次之后才有这个字段）
    #   fold_budget_shared 跨进程共享计数器的最终值（run_counted 的注释：唯一可信）
    #   fold_budget_used  各 pid 周期落盘的加总 —— **会漏**（os._exit 的子进程丢最后一段），
    #                     实测 _gate 上低报 30%（6,954 vs 10,002）
    used, over, cfg, src = [], 0, set(), set()
    post = []
    for f in sorted(glob.glob(os.path.join(d, "*chunk*.jsonl"))):
        if f.endswith(".verified.jsonl"):
            continue
        for line in open(f):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                nbad += 1
                continue
            for key in ("budget_fired_at", "fold_budget_shared", "fold_budget_used"):
                u = r.get(key)
                if u is not None:
                    used.append(u)
                    src.add(key)
                    over += (u > r.get("budget", BUDGET))
                    break
            if r.get("post_gate_folds") is not None:
                post.append(r["post_gate_folds"])
            cfg.add((r.get("desirna_config"), r.get("desirna_exchange"),
                     r.get("desirna_patched")))
    return {"dir": d, "mfe": per_seed_mfe, "umfe": per_seed_umfe,
            "ids": per_seed_ids, "used": used, "over": over, "cfg": cfg,
            "cost_src": src, "post": post, "nbad": nbad}


def stat(sets: dict[int, set], ids_keep: set | None,
         seeds: list[int]) -> tuple[float, float, int]:
    """跨 seed 的解出题数均值 ± SD。

    **seed 列表必须从 ids 来，不能从命中集合来**：一个 0 命中的 seed 根本不会出现在
    命中 defaultdict 里，拿它的 keys 当 seed 列表会把那些 seed 整个漏掉 ——
    _gate 变体 29/29 条全是 0 命中，先前就因此报成 nan 而不是 0.0。
    """
    vals = [len((sets.get(s) or set()) & ids_keep) if ids_keep is not None
            else len(sets.get(s) or set()) for s in seeds]
    if not vals:
        return (float("nan"), float("nan"), 0)
    return (statistics.mean(vals),
            statistics.stdev(vals) if len(vals) > 1 else 0.0,
            len(vals))


def main() -> int:
    for bench in BENCHES:
        loaded = [(suf, lab, load_variant(bench, suf)) for suf, lab in VARIANTS]
        loaded = [(s, l, v) for s, l, v in loaded if v]
        if not loaded:
            continue
        print("=" * 86)
        print(f"benchmark = {bench}")
        print("=" * 86)

        # --- 前提检查：每个 seed 必须覆盖同一套题，否则均值不可比 ---
        allids = set()
        for _, _, v in loaded:
            for s in v["ids"].values():
                allids |= s
        bad = []
        for suf, lab, v in loaded:
            for sd, s in sorted(v["ids"].items()):
                if s != allids:
                    bad.append((suf or "原始", sd, len(s), len(allids)))
        if bad:
            print("  ⚠️ 覆盖不全的 (变体, seed)：均值不可比，逐条列出")
            for b in bad[:12]:
                print(f"     {b[0]:<8} seed={b[1]:<3} 覆盖 {b[2]}/{b[3]} 题")
            if len(bad) > 12:
                print(f"     ...（共 {len(bad)} 条）")
        else:
            print(f"  前提检查：所有变体所有 seed 都覆盖全部 {len(allids)} 题 ✅")

        keep = (allids - TANEDA_EXCLUDE) if bench == "taneda29" else None
        n_den = len(keep) if keep is not None else len(allids)

        print()
        hdr = (f"  {'变体':<30} {'MFE':>13} {'uMFE':>13} {'seed':>5} {'有设计':>7}"
               f"  {'折叠中位':>9} {'最大':>9} {'超 B':>8}")
        print(hdr)
        print("  " + "-" * 92)
        for suf, lab, v in loaded:
            seeds = sorted(v["ids"])
            m, msd, ns = stat(v["mfe"], keep, seeds)
            u, usd, _ = stat(v["umfe"], keep, seeds)
            used = v["used"]
            med = f"{statistics.median(used):,.0f}" if used else "—"
            mx = f"{max(used):,}" if used else "—"
            ov = (f"{v['over']}/{len(used)}" if used else "—")
            # 「有设计」= verified 侧 valid_seq 的条数占比，0 就说明这一列不可用
            nhit_any = len(set().union(*v["mfe"].values())) if v["mfe"] else 0
            flag = " ⚠️0命中" if nhit_any == 0 else ""
            print(f"  {lab:<28} {m:>6.1f}±{msd:<5.1f} {u:>6.1f}±{usd:<5.1f} "
                  f"{ns:>5} {'':>7}  {med:>9} {mx:>9} {ov:>8}{flag}")
        print(f"  （分母 {n_den} 题"
              + ("，已剔 p>1 的 id 16/23" if bench == "taneda29" else "")
              + f"；B={BUDGET:,}）")

        print()
        for suf, lab, v in loaded:
            srcs = sorted(v["cost_src"]) or ["（无成本字段）"]
            extra = ""
            if v["post"]:
                extra = f"  闸后折叠 max={max(v['post'])}"
            if v["nbad"]:
                extra += f"  ⚠️ 坏行 {v['nbad']} 条"
            print(f"  {suf or '原始':<8} 配置={sorted(v['cfg'])}")
            print(f"  {'':<8} 成本字段={srcs}{extra}")

        # --- 单变量配对比较 -------------------------------------------------
        byname = {s: v for s, l, v in loaded}

        def paired(ref_s: str, new_s: str, what: str) -> None:
            ref, new = byname.get(ref_s), byname.get(new_s)
            if not (ref and new):
                return
            rm, _, _ = stat(ref["mfe"], keep, sorted(ref["ids"]))
            nm, _, _ = stat(new["mfe"], keep, sorted(new["ids"]))
            common = sorted(set(ref["ids"]) & set(new["ids"]))

            def nh(v, s):
                h = v["mfe"].get(s) or set()
                return len(h & keep) if keep else len(h)
            d = [nh(new, s) - nh(ref, s) for s in common]
            print(f"\n  ▶ {what}：{new_s} vs {ref_s}")
            print(f"     均值 {nm:.1f} vs {rm:.1f}  →  {nm - rm:+.1f} 题")
            if d:
                nneg = sum(1 for x in d if x < 0)
                npos = sum(1 for x in d if x > 0)
                print(f"     同 seed 配对差（{len(d)} 个 seed）: "
                      f"{statistics.mean(d):+.2f} ± "
                      f"{statistics.stdev(d) if len(d) > 1 else 0.0:.2f}"
                      f"  变差 {nneg}/{len(d)}  变好 {npos}/{len(d)}")
                print(f"     逐 seed: {d}")
                # 配对符号检验。**均值 ± SD 在这里会低估显著性**：
                # 配对差是整数且有大量 0（平局），SD 被平局拉大，
                # 于是 −0.69 ± 0.70 看着"跨过 0"。但 9 个变差、0 个变好、7 个平局，
                # 符号检验（只看非平局项）是 p = 2 × 0.5^9 = 0.004 —— 明确显著。
                # 平局不计入是符号检验的标准做法（Wilcoxon 的零差处理同理）。
                nt = nneg + npos
                if nt:
                    k = min(nneg, npos)
                    # 双侧精确二项，p = 0.5
                    from math import comb
                    pv = 2 * sum(comb(nt, i) for i in range(k + 1)) / (2 ** nt)
                    pv = min(1.0, pv)
                    print(f"     配对符号检验（忽略 {len(d) - nt} 个平局）: "
                          f"{nneg}−/{npos}+  双侧 p = {pv:.4f}"
                          f"  {'显著' if pv < 0.05 else '不显著'}")
                else:
                    print(f"     配对符号检验: 全部 {len(d)} 个 seed 都是平局 → 无差异")
            # 成本也要并排报，否则"掉了几题"没有意义
            for tag, v in ((ref_s, ref), (new_s, new)):
                u = v["used"]
                if u:
                    print(f"     {tag:<8} 折叠中位 {statistics.median(u):>9,.0f}"
                          f"  字段={sorted(v['cost_src'])}")

        print()
        print("  " + "=" * 84)
        print("  单变量配对比较（每一条只动一个量）")
        print("  " + "=" * 84)
        paired("_gate2", "_e100", "`-s` 是否惰性（闸先响时 -s 应当无影响）")
        paired("_e100", "_e10", "#10 折中：-e 100 → 10")
        paired("_e100", "_e1", "#10 单独：-e 100 → 1")
        paired("_e1", "_fix12", "#11 净效应：% 10 → % 1（-e 固定 1）⚠️ -s 也不同")

        # --- 旧的那条比较：保留，但它**不是单变量** ---
        ref_suf = next((s for s in ("_gate2", "_gate")
                        if any(x == s for x, _, _ in loaded)), None)
        ref = byname.get(ref_suf)
        new = byname.get("_fix12")
        if ref and new:
            print("\n  （下面这条**同时动了 -e、% 10 和 -s**，留着是为了和早先的记录对账，"
                  "不能单独解读）")
            if ref_suf == "_gate":
                print("  ⚠️ 参考列退化成 _gate（闸坏版，全 0 命中）——"
                      "这个比较**不可用**，先跑 _gate2")
            rm, _, _ = stat(ref["mfe"], keep, sorted(ref["ids"]))
            nm, _, _ = stat(new["mfe"], keep, sorted(new["ids"]))
            common = sorted(set(ref["ids"]) & set(new["ids"]))
            def nh(v, s):
                h = v["mfe"].get(s) or set()
                return len(h & keep) if keep else len(h)
            # 名字不能叫 paired —— 上面那个 paired 是函数，同一个作用域里
            # 再赋一次就把它遮掉了（这里调用在前、赋值在后，运行时不报错，
            # 但下一个人在中间插一句调用就会炸）。
            pdiff = [nh(new, s) - nh(ref, s) for s in common]
            print()
            print(f"  ▶ #10+#11（-e 1, %1） vs 参考列 {ref_suf}（-e 100, %10）：")
            print(f"     均值 {nm:.1f} vs {rm:.1f}  →  {nm - rm:+.1f} 题")
            if pdiff:
                pm = statistics.mean(pdiff)
                psd = statistics.stdev(pdiff) if len(pdiff) > 1 else 0.0
                print(f"     同 seed 配对差（{len(pdiff)} 个 seed）: "
                      f"{pm:+.2f} ± {psd:.2f}  逐 seed: {pdiff}")
                worse = sum(1 for p in pdiff if p < 0)
                print(f"     变差的 seed 数: {worse}/{len(pdiff)}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
