#!/usr/bin/env python3
"""DesiRNA 的「首次命中成本」——修正版，并且**自带验证**（spec #19 + #21）。

spec #19 要的是「成本 = 首次命中，不是全程」。DesiRNA 一直填不了这一格，
spec §B-2 自己记了原因：

  > `steps_done` 800 条全是 `None`，所以 harness 里所有「每步折叠数」的算术
  > （含 `folds_at_hit = re_step × 122.5`）都是用**输入的** `steps_requested`
  > 去除，从头到尾没有意义。

`harness/table_v2.py` 因此把 desirna 放进 `COUNTER_UNUSABLE` 直接排除 ——
**交出去的表没有错数**，只是这一格空着。

旧算法错在两处，而且两处都偏同一个方向
-------------------------------------------------------------------------------
`desirna_traj.folds_at_hit` = `re_step_at_hit × (fold_budget_used / steps_requested)`

1. **分子错**：`fold_budget_used` 是各 pid 周期落盘的加总，实测比真值低报 31%
   （`_e100` 上 6,877 vs 真值 10,001）。真值在 `budget_fired_at` / `fold_budget_shared`。
2. **分母错**：`steps_requested` 是**传进去的** `-s`（新跑是 1000），
   而运行是被预算闸掐停的，根本没做满 1000 步。实际做了几步要从轨迹读。

两错叠加：`_e100` 的某条记录算出 `folds_at_hit = 7`
（= 1 × 6,877/1000），而正确值是 1 × 10,001/4 ≈ **2,500** —— 差 357 倍。

修正
-------------------------------------------------------------------------------
    re_steps_done   = traj_sim_step_max / traj_sim_steps_per_re_step   ← 轨迹实测
    folds_per_re    = 真实总折叠 / re_steps_done                       ← 真值分子
    first_hit_folds = re_step_at_hit × folds_per_re

**这仍然有一个假设**：折叠在各 RE 步之间是均匀的。那是假设，不是测量，所以要验。

### 验证该拿哪一列做参照 —— 我第一版选错了

第一版拿 `-e 10` / `-e 1` 的"解出就停"条做参照，理由是"它们实际花掉的折叠就是
首次命中成本"。**那句话是错的**，而且错得有规律：实测推算/实测 = 中位 **0.10×**，
min 也是 0.10× —— 一个硬生生的 10 倍。

10 这个数就是 `% 10 == 0`。这两列**没打 p11**，解出判定每 10 个 global step
才做一次，所以运行会一直走到命中之后的第一个 10 的倍数才停。
命中在第 1 步、停在第 10 步 ⇒ 推算/实测 = 0.1。
**于是我那一关比的是两个不同的量**：公式算的是"命中时花了多少"，
参照却是"发现命中时花了多少"，两者差的正是 `% 10` 的延迟。

正确的参照是 `_fix12`（`-e 1` + **`% 1`**）：每步都查，所以"停下来的花费"
才约等于"命中时的花费"。这同时量化了 spec #11 的真正价值 ——
它不改解出题数（0/16 个 seed 变差），但把**成本记账的保真度**提了约 10 倍。

用法: python3 -I harness/desirna_first_hit.py [benchmark]
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import sys

ROOT = "/path/to/RNA"
CV2 = os.path.join(ROOT, "results", "campaignV2")
COLS = [(100, "_e100"), (10, "_e10"), (1, "_e1")]
BUDGET = int(os.environ.get("RNA_BUDGET", "10000"))


def true_folds(r: dict):
    """真实总折叠。顺序就是可信度顺序；`fold_budget_used` 一律不用。"""
    for k in ("budget_fired_at", "fold_budget_shared"):
        if r.get(k):
            return r[k], k
    return None, None


def re_steps_done(r: dict):
    mx, per = r.get("traj_sim_step_max"), r.get("traj_sim_steps_per_re_step")
    if not mx or not per:
        return None
    return max(1, int(round(mx / per)))


def predict(r: dict):
    """公式推算的首次命中折叠数。

    ⚠️ `re_step_at_hit` 可以是 **0**：`desirna_traj` 算的是 `sim_step // per_re`，
    命中发生在第一个 RE 步**之内**时就得 0。直接乘出来就是**成本 0**，
    于是这条记录在任何预算下都算"解出"——
    `-e 100` 在 B=10² 报出 13.6 题就是这么来的，而它一个 RE 步要花 2,500 次折叠，
    **不可能**有任何一条真的在 100 次折叠内命中。

    正确的记法：命中所在的那个 RE 步**没有走完也得算钱**（折叠已经花掉了），
    所以最少记一个 RE 步。这是保守方向 —— 宁可高报成本，不可凭空得分。
    """
    tf, _ = true_folds(r)
    nre = re_steps_done(r)
    at = r.get("re_step_at_hit")
    if not tf or not nre or at is None:
        return None
    return max(1, at) * (tf / nre)


def load(bench: str, suffix: str):
    d = os.path.join(CV2, f"desirna_{bench}_B{BUDGET}{suffix}")
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*chunk*.jsonl"))):
        if f.endswith(".verified.jsonl"):
            continue
        for line in open(f):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return d, rows


def main(argv: list[str]) -> int:
    bench = (argv or ["taneda29"])[0]
    print(f"benchmark = {bench}   B = {BUDGET:,}\n")

    print("=" * 92)
    print("第 1 关：公式 vs 实测")
    print("  参照必须是 `% 1`（_fix12）那一列 —— 见文件头，拿 `% 10` 的列做参照")
    print("  比的是两个不同的量（命中 vs 发现命中），会得到一个假的 0.10x。")
    print("=" * 92)
    ok_all = None
    # (列名, 后缀, 是否每步都查解出)
    CHECK_COLS = [("_fix12（-e 1, % 1）★参照", "_fix12", True),
                  ("_e1（-e 1, % 10）", "_e1", False),
                  ("_e10（-e 10, % 10）", "_e10", False),
                  ("_e100（-e 100, % 10）", "_e100", False)]
    for lab, suf, every_step in CHECK_COLS:
        d, rows = load(bench, suf)
        if not rows:
            continue
        pairs = []
        for r in rows:
            # "解出就停" = 没撞预算 + 有设计。
            if r.get("budget_fired_at") or not r.get("designed_sequence"):
                continue
            meas = r.get("fold_budget_shared")
            pred = predict(r)
            if meas and pred:
                pairs.append((meas, pred))
        if not pairs:
            print(f"  {lab:<26} 没有「解出就停」的条 → 无法参照"
                  f"（{len(rows)} 条全靠闸掐停）")
            continue
        rat = [p / m for m, p in pairs]
        bad = sum(1 for x in rat if x > 2 or x < 0.5)
        ok = bad == 0
        tag = ("✅" if ok else "❌") if every_step else \
              ("（不该用作参照：% 10 的延迟会把比值压到 ~0.1）")
        if every_step:
            ok_all = ok
        print(f"  {lab:<26} n={len(pairs):<4} 推算/实测 中位 "
              f"{statistics.median(rat):.2f}x  min {min(rat):.2f}x  "
              f"max {max(rat):.2f}x  超 2 倍 {bad}/{len(rat)}  {tag}")
    # ---- 第 1b 关：真正检验「每 RE 步折叠数均匀」这个假设 -------------------
    # 为什么第 1 关检验不了它：对 _fix12，`true_folds` 和 `meas` 取的是**同一个字段**
    # （`fold_budget_shared`，因为它没有 budget_fired_at），于是
    #     推算/实测 = re_step_at_hit / re_steps_done
    # 比值里把折叠数**约掉了** —— 它只能告诉我们"运行是不是正好停在命中步"
    # （`% 1` 应当保证这件事），完全碰不到均匀性。
    #
    # 能碰到均匀性的检验：同一个 `-e` 下，不同运行做的 RE 步数不同。
    # 若每步折叠数是常数，那么 总折叠 对 RE步数 应当**过原点的线性**。
    # 所以看 总折叠/RE步数 这个比值在列内的离散度 —— 离散度小才支持均匀。
    print()
    print("=" * 92)
    print("第 1b 关：均匀性假设本身（第 1 关碰不到它，见代码注释）")
    print("  判据：同一列内 `总折叠 / 实际RE步数` 的离散度。小 ⇒ 支持均匀。")
    print("=" * 92)
    for lab, suf, _ in CHECK_COLS:
        d, rows = load(bench, suf)
        if not rows:
            continue
        fps, nsteps = [], []
        for r in rows:
            tf, _k = true_folds(r)
            nre = re_steps_done(r)
            if tf and nre:
                fps.append(tf / nre)
                nsteps.append(nre)
        if len(fps) < 3:
            print(f"  {lab:<26} 样本太少（n={len(fps)}）")
            continue
        med = statistics.median(fps)
        iqr_lo = sorted(fps)[int(.25 * len(fps))]
        iqr_hi = sorted(fps)[int(.75 * len(fps))]
        spread = (iqr_hi / iqr_lo) if iqr_lo else float("inf")
        print(f"  {lab:<26} n={len(fps):<4} 折叠/RE步 中位 {med:>8,.0f}"
              f"  IQR {iqr_lo:,.0f}–{iqr_hi:,.0f}（{spread:.1f}x）"
              f"  RE步数范围 {min(nsteps)}–{max(nsteps)}")
        if spread > 3:
            print(f"     ⚠️ 四分位间差 {spread:.1f} 倍 ⇒ 每步折叠数**不是常数**，"
                  f"均匀性假设在这一列站不住")
    print("\n  结论的用法：均匀性若站不住，首次命中成本就只能报成"
          "「带明示假设的估计」，\n  不能当测量值，也不能进 #21 的那个 2 倍交叉校验。")

    if ok_all is None:
        verdict = "⚠️ 没有 % 1 的参照列（_fix12 缺失）→ 公式未验证，第 2/3 关只能当探索"
    elif ok_all:
        verdict = "✅ 公式通过验证（在 % 1 的参照列上），可用于其余列的推算"
    else:
        verdict = "❌ 公式在 % 1 的参照列上也没过 —— 推算值一律不要用"
    print(f"\n  {verdict}")

    print()
    print("=" * 92)
    print("第 2 关：首次命中成本（#19 的口径）vs 全程成本")
    print("=" * 92)
    print(f"  {'-e':>5} {'n命中':>6} {'首命中中位':>11} {'首命中p90':>10} "
          f"{'全程中位':>9} {'全程/首命中':>11}")
    print("  " + "-" * 70)
    for e, suf in COLS:
        d, rows = load(bench, suf)
        if not rows:
            continue
        fh, full = [], []
        for r in rows:
            if not r.get("traj_hit"):
                continue
            p = predict(r)
            tf, _ = true_folds(r)
            # `if p` 而不是 `if p is not None` 会**静默丢掉成本为 0 的条**。
            # 修 max(1, at) 之前，_e100 的 464 条里有 218 条 re_step_at_hit=0 → p=0，
            # 于是第 2 关只数到 166 条命中（真值 384），而第 3 关用的是
            # `p is not None` 所以把它们全算成"0 成本解出" —— 同一个 0，
            # 两关一个漏一个超算。两处都按 `is not None` 统一。
            if p is not None and tf:
                fh.append(p)
                full.append(tf)
        if not fh:
            continue
        mf, mt = statistics.median(fh), statistics.median(full)
        print(f"  {e:>5} {len(fh):>6} {mf:>11,.0f} "
              f"{sorted(fh)[int(.9 * len(fh)) - 1]:>10,.0f} {mt:>9,.0f} "
              f"{mt / mf if mf else 0:>10.1f}x")
    print("\n  ↑ 「全程/首命中」就是 spec #19 说的那个差：")
    print("    对「命中就停」的方法它接近 1，对「跑满步数」的方法它可以很大。")
    print("    -e 100 一条都不「命中就停」，所以它最大。")

    print()
    print("=" * 92)
    print("第 3 关：按首次命中重算 solved@B（这才是 #19/#20 要的分）")
    print("=" * 92)
    for b in (100, 1000, 10000, 100000):
        line = f"  B={b:>7,}  "
        for e, suf in COLS:
            d, rows = load(bench, suf)
            if not rows:
                continue
            per_seed: dict = {}
            for r in rows:
                per_seed.setdefault(r["seed"], [0, 0])
                per_seed[r["seed"]][1] += 1
                if not r.get("traj_hit"):
                    continue
                p = predict(r)
                if p is not None and p <= b:
                    per_seed[r["seed"]][0] += 1
            vals = [v[0] for v in per_seed.values()]
            if vals:
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                line += f"-e{e:<4}{statistics.mean(vals):>6.1f}±{sd:<4.1f}  "
        print(line)
    print("\n  ⚠️ 若第 1 关没过，这张表只能当探索，不能进交付表。")
    print("  ⚠️ 每列的 B 轴**刻度**（= 一个 RE 步的折叠数）和可取值个数：")
    for lab, suf, _ in CHECK_COLS:
        d, rows = load(bench, suf)
        if not rows:
            continue
        fps, ats = [], []
        for r in rows:
            tf, _k = true_folds(r)
            nre = re_steps_done(r)
            if tf and nre:
                fps.append(tf / nre)
            if r.get("re_step_at_hit") is not None:
                ats.append(max(1, r["re_step_at_hit"]))
        if not fps:
            continue
        g = statistics.median(fps)
        print(f"     {lab:<26} 刻度 ≈ {g:>7,.0f} 次折叠/步"
              f"   命中步取值 {min(ats) if ats else '-'}–{max(ats) if ats else '-'}"
              f"   ⇒ 成本最小值 ≈ {g:,.0f}")
    print("     **刻度不同的列不该直接比小 B 的分**：一列的成本不可能低于它自己的刻度。")
    print("     -e 100 一步 ≈ 2,500 次折叠，所以它的 B 轴刻度就是 2,500 ——")
    print("     命中步为 1 的条只能说「≤ 2,500」，不能说得更细。")
    print("     -e 1 一步 ≈ 20 次折叠，刻度细得多。**刻度不同的列不该直接比小 B 的分。**")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
