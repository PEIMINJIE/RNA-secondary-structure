#!/usr/bin/env python3
"""用「直接在 B 上跑」去校验「首次命中估计」（补上 spec #21 式的交叉校验）。

为什么这是个真的交叉校验
-------------------------------------------------------------------------------
solved@(B, τ) 有两条互相独立的路：

  (a) **测量**：真的把预算设成 B 跑一遍，数解出多少。零假设。
      —— 这就是 `slurm/92_...sbatch` 带 `BUDGET=1000` 的那三列干的事。
  (b) **估计**：拿 B=10⁴ 的那次运行，估出每条的"首次命中折叠数"，
      再数有多少条 ≤ 10³。依赖「每 RE 步折叠数均匀」这个假设。

我先前在 `reports/desirna_gate.md` §10 写「不能进 spec #21 的 2 倍交叉校验，
因为只有一个口径加一个假设」。**那句话在 B=10³ 的那三列跑完之后就不成立了**：
(a) 和 (b) 是两个独立口径，差多少就是这个假设值多少钱。

判据
-------------------------------------------------------------------------------
照 spec #21 的规矩：两个口径差 > 2 倍 ⇒ 该量的计费模型有问题，不得进表。
这里的量是"每 seed 的解出题数"，所以按 seed 配对比，报差值和比值两样。

⚠️ 方向是有意义的：估计 (b) 用 `max(1, re_step_at_hit)`（命中所在那步也算钱），
所以它**偏保守**，预期 (b) ≤ (a)。若 (b) > (a)，说明估计偏乐观，那更要紧。

用法: python3 -I harness/desirna_estimator_check.py <benchmark> <小预算>
      python3 -I harness/desirna_estimator_check.py taneda29 1000
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import sys

ROOT = "/path/to/RNA"
CV2 = os.path.join(ROOT, "results", "campaignV2")
TANEDA_EXCLUDE = {16, 23}
COLS = [(100, "_e100"), (10, "_e10"), (1, "_e1")]


def rows_of(bench: str, budget: int, suffix: str, verified: bool):
    d = os.path.join(CV2, f"desirna_{bench}_B{budget}{suffix}")
    pat = "*.verified.jsonl" if verified else "*chunk*.jsonl"
    out = []
    for f in sorted(glob.glob(os.path.join(d, pat))):
        if not verified and f.endswith(".verified.jsonl"):
            continue
        for line in open(f):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def measured(bench: str, budget: int, suffix: str, keep):
    """(a) 真的在 B 上跑出来的解出题数，按 seed。"""
    per: dict[int, int] = {}
    for r in rows_of(bench, budget, suffix, True):
        per.setdefault(r["seed"], 0)
        if r.get("mfe_hit") and (keep is None or r["id"] in keep):
            per[r["seed"]] += 1
    return per


def estimated(bench: str, big: int, suffix: str, small: int, keep):
    """(b) 从 B=big 的运行估首次命中成本，数 ≤ small 的，按 seed。"""
    per: dict[int, int] = {}
    for r in rows_of(bench, big, suffix, False):
        per.setdefault(r["seed"], 0)
        if not r.get("traj_hit"):
            continue
        if keep is not None and r["id"] not in keep:
            continue
        tf = r.get("budget_fired_at") or r.get("fold_budget_shared")
        mx, pr = r.get("traj_sim_step_max"), r.get("traj_sim_steps_per_re_step")
        at = r.get("re_step_at_hit")
        if not tf or not mx or not pr or at is None:
            continue
        nre = max(1, int(round(mx / pr)))
        if max(1, at) * (tf / nre) <= small:
            per[r["seed"]] += 1
    return per


def main(argv: list[str]) -> int:
    bench = argv[0] if argv else "taneda29"
    small = int(argv[1]) if len(argv) > 1 else 1000
    big = int(argv[2]) if len(argv) > 2 else 10000

    # 分母：从 benchmark 源文件读，别用观察到的并集（见 jsonl_integrity.bench_ids）
    bf = {"v2": "data/eterna100/eterna100_v2.jsonl",
          "v1": "data/eterna100/eterna100_v1.jsonl",
          "taneda29": "data/taneda/taneda29.jsonl",
          "archiveii": "data/archiveii/archiveii1144.jsonl"}.get(bench)
    allids = set()
    if bf and os.path.isfile(os.path.join(ROOT, bf)):
        for line in open(os.path.join(ROOT, bf)):
            if line.strip():
                allids.add(json.loads(line)["id"])
    keep = (allids - TANEDA_EXCLUDE) if bench == "taneda29" else (allids or None)

    print(f"benchmark = {bench}   小预算 B = {small:,}   "
          f"估计来源 = B {big:,} 的运行   分母 {len(keep) if keep else '?'} 题\n")
    print(f"  {'-e':>5} {'(a)实测@B':>12} {'(b)估计@B':>12} {'配对差':>10} "
          f"{'比值':>8} {'seed':>5}  判定")
    print("  " + "-" * 72)
    any_bad = False
    for e, suf in COLS:
        a = measured(bench, small, suf, keep)
        b = estimated(bench, big, suf, small, keep)
        common = sorted(set(a) & set(b))
        if not common:
            print(f"  {e:>5} {'—':>12} {'—':>12}  （缺一边：实测 "
                  f"{len(a)} 个 seed / 估计 {len(b)} 个 seed）")
            continue
        av = [a[s] for s in common]
        bv = [b[s] for s in common]
        ma, mb = statistics.mean(av), statistics.mean(bv)
        diff = [b[s] - a[s] for s in common]
        ratio = (mb / ma) if ma else float("inf")
        bad = ratio > 2 or ratio < 0.5
        any_bad |= bad
        note = "❌ 超 2 倍" if bad else ("✅" if mb <= ma + 1e-9 else "⚠️ 估计偏乐观")
        print(f"  {e:>5} {ma:>12.1f} {mb:>12.1f} "
              f"{statistics.mean(diff):>+10.2f} {ratio:>8.2f}x {len(common):>5}  {note}")
    print()
    if any_bad:
        print("  ⇒ 有列超出 #21 的 2 倍线：首次命中估计在那一列不可用，交付表只报实测。")
    else:
        print("  ⇒ 两个口径在 2 倍线内一致 ⇒ 首次命中估计拿到了独立支持，")
        print("     可以报成『估计（已对照同预算实测）』，而不只是『带假设的估计』。")
    print("\n  ⚠️ 方向有意义：估计用 max(1, re_step_at_hit)（命中那步也算钱），")
    print("     所以它**偏保守**，预期 (b) ≤ (a)。(b) > (a) 才是需要解释的方向。")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
