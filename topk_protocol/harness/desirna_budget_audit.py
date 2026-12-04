"""DesiRNA 折叠预算到底该读哪个字段 —— 四个 benchmark 的完整分布。

起因：交付出去的 table_s7 里 DesiRNA 的「折叠预算(中位/题)」在**四个 benchmark 上
都正好是 800**，用户怀疑「这个方法本身是固定折叠 N 次」。

两个竞争解释：
  (a) 方法真的固定折叠 N 次 → 800 是真实值，表没错；
  (b) 我们读的字段漏计 → 800 是漏计后的常数，表错了。

reports/desirna_gate.md 已经为 (b) 留下证据：`fold_budget_used` 在 464 条上
**恒等于 80**（跨度 1.0×），而 `fold_budget_shared` 是 60–9,580（跨度 159.7×）；
根因是 `n_counting_processes` 只有 2 而 `-R 10` 是 10 个 replica，
worker 每轮只折 ~1.35 次、达不到 --flush-every 200 的落盘阈值 → dump 文件根本没产生。

🚨 但不能直接换字段就算完：实测有记录 shared(60) < used(80)，
   两个计数器不一致的方向**不止一个**。所以这里把两者的完整分布、
   与长度/难度的相关性、以及 n_counting_processes 都量出来，再决定该报哪个。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = {b: f"results/campaignV2/desirna_{b}_B10000_fix12"
        for b in ("v1", "v2", "taneda29", "archiveii")}
CHUNK_RE = re.compile(r"^seed\d+_chunk\d+\.jsonl$")


def load(bench: str):
    d = os.path.join(ROOT, RUNS[bench])
    rows = []
    if not os.path.isdir(d):
        return rows
    for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        if not CHUNK_RE.match(os.path.basename(p)):
            continue                      # 只收生成侧的 chunk，不混 verified
        with open(p) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def desc(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    return (f"min {min(vals):>7,.0f}  中位 {st.median(vals):>8,.0f}  "
            f"max {max(vals):>8,.0f}  不同取值 {len(set(vals)):>4d}  "
            f"跨度 {max(vals)/max(1e-9, min(vals)):>7.1f}×")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/topk/out/desirna_budget_audit.json")
    a = ap.parse_args()
    report = {}
    for b in RUNS:
        rows = load(b)
        print(f"\n{'='*86}\n{b}：{len(rows)} 条记录\n{'='*86}")
        if not rows:
            print("  （目录不存在或为空）")
            continue
        used = [r.get("fold_budget_used") for r in rows]
        shared = [r.get("fold_budget_shared") for r in rows]
        nproc = [r.get("n_counting_processes") for r in rows]
        print(f"  fold_budget_used   : {desc(used)}")
        print(f"  fold_budget_shared : {desc(shared)}")
        print(f"  n_counting_processes: {desc(nproc)}")
        # 与长度的相关性：有分辨率的字段应该随题变
        lens = [r.get("length") for r in rows]
        def corr(x, y):
            xs = [(p, q) for p, q in zip(x, y) if p is not None and q is not None]
            if len(xs) < 3:
                return None
            mx = sum(p for p, _ in xs) / len(xs); my = sum(q for _, q in xs) / len(xs)
            sx = sum((p - mx) ** 2 for p, _ in xs) ** 0.5
            sy = sum((q - my) ** 2 for _, q in xs) ** 0.5
            if sx == 0 or sy == 0:
                return 0.0
            return sum((p - mx) * (q - my) for p, q in xs) / (sx * sy)
        c_u, c_s = corr(lens, used), corr(lens, shared)
        print(f"  r(长度, used)   = {c_u if c_u is None else round(c_u,3)}"
              f"      r(长度, shared) = {c_s if c_s is None else round(c_s,3)}")
        # 两者谁大
        both = [(u, s) for u, s in zip(used, shared) if u is not None and s is not None]
        gt = sum(1 for u, s in both if s > u); lt = sum(1 for u, s in both if s < u)
        eq = sum(1 for u, s in both if s == u)
        print(f"  shared > used: {gt}  shared < used: {lt}  相等: {eq}  （共 {len(both)}）")
        # 解出与否分层
        solved = [r for r in rows if r.get("gen_solved")]
        unsolved = [r for r in rows if not r.get("gen_solved")]
        print(f"  解出 {len(solved)} 条: used {desc([r.get('fold_budget_used') for r in solved])}")
        print(f"            shared {desc([r.get('fold_budget_shared') for r in solved])}")
        print(f"  未解 {len(unsolved)} 条: used {desc([r.get('fold_budget_used') for r in unsolved])}")
        print(f"            shared {desc([r.get('fold_budget_shared') for r in unsolved])}")
        sr = [r.get("stop_reason") for r in rows]
        print(f"  stop_reason: " + ", ".join(f"{k}={sr.count(k)}" for k in sorted(set(sr))))
        report[b] = {
            "n": len(rows),
            "used": {"min": min(used), "median": st.median(used), "max": max(used),
                     "n_distinct": len(set(used))},
            "shared": {"min": min(x for x in shared if x is not None),
                       "median": st.median([x for x in shared if x is not None]),
                       "max": max(x for x in shared if x is not None),
                       "n_distinct": len({x for x in shared if x is not None})},
            "r_len_used": c_u, "r_len_shared": c_s,
            "shared_gt_used": gt, "shared_lt_used": lt, "shared_eq_used": eq,
            "stop_reason": {k: sr.count(k) for k in sorted(set(sr))},
        }

    print(f"\n{'='*86}\n结论判据\n{'='*86}")
    for b, d in report.items():
        u, s = d["used"], d["shared"]
        verdict = []
        if u["n_distinct"] <= 2:
            verdict.append(f"used 只有 {u['n_distinct']} 个取值 → **无分辨率**")
        if s["n_distinct"] > 10 * max(1, u["n_distinct"]):
            verdict.append(f"shared 有 {s['n_distinct']} 个取值 → 有分辨率")
        print(f"  {b:<10} used 中位 {u['median']:>8,.0f}（{u['n_distinct']} 种） | "
              f"shared 中位 {s['median']:>8,.0f}（{s['n_distinct']} 种） | "
              + ("；".join(verdict) if verdict else ""))
    op = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(op), exist_ok=True)
    with open(op, "w") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"\n写了 {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
