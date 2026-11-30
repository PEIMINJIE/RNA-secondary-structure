#!/usr/bin/env python3
"""DesiRNA 的折叠计数器到底能不能测？—— 检验 HANDOVER §2.3 的结论

HANDOVER §2.3 的现行结论是「DesiRNA 的折叠调用数测不到，三个计数列留空」，
证据是 3,208 次运行上 `折叠数 = 进程数 × 132.2`（折叠/进程 SD 2.1，r = +1.000），
77% 的取值恰好是 13,480。

那个证据用的是 `fold_budget_used` —— 各 pid 周期落盘（`--flush-every 200`）
事后由 `merge_pid_dumps` 加总。而 `run_counted.py` 自己的注释就写着
「共享总量是**唯一**可信的跨进程折叠量」：走 `os._exit` 的 fork 子进程
atexit 不执行，最后一段计数丢掉。

v2 起多了一个字段 `fold_budget_shared`（mp.Value，每个进程每次折叠都在同一把锁下 +1，
fork 继承同一块共享内存）。所以可以直接检验：**同一批运行里，两个字段谁有分辨率。**

判据（三条，都要过才算「能测」）
-------------------------------------------------------------------------------
1. **离散度**：取值跨度（max/min）。恒定值 = 零分辨率。
2. **和进程数的相关**：如果计数只是进程数的线性函数，它测的就是进程数不是折叠。
3. **和独立量的相关**：墙钟。真折叠数应当和墙钟正相关（同一机型、同一线程数下）。

注意第 3 条不是充分条件 —— 进程数也和墙钟相关。所以要看的是**偏相关**：
固定进程数之后，计数还跟墙钟走吗。样本量不够做正经偏相关时，就分组看。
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


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sx = statistics.pstdev(xs)
    sy = statistics.pstdev(ys)
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (n * sx * sy)


def load(pattern: str) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(os.path.join(CV2, pattern))):
        if f.endswith(".verified.jsonl"):
            continue
        for line in open(f):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def report(name: str, rows: list[dict]) -> None:
    rows = [r for r in rows if r.get("wall_sec") and r.get("n_counting_processes")]
    if not rows:
        print(f"  {name}: 无可用记录")
        return
    print("=" * 80)
    print(f"{name}   n={len(rows)}")
    print("=" * 80)
    for field in ("fold_budget_used", "fold_budget_shared"):
        vals = [r.get(field) for r in rows]
        if any(v is None for v in vals):
            print(f"  {field:<20} 字段缺失（旧 harness 产物）")
            continue
        nproc = [r["n_counting_processes"] for r in rows]
        wall = [r["wall_sec"] for r in rows]
        lo, hi = min(vals), max(vals)
        span = (hi / lo) if lo else float("inf")
        per_proc = [v / p for v, p in zip(vals, nproc) if p]
        print(f"  {field}")
        print(f"     取值     min {lo:,}  中位 {statistics.median(vals):,.0f}  "
              f"max {hi:,}   跨度 {span:.1f}×"
              + ("   ← 恒定，零分辨率" if hi == lo else ""))
        print(f"     折叠/进程 均值 {statistics.mean(per_proc):.1f}  "
              f"SD {statistics.pstdev(per_proc):.1f}"
              + ("   ← SD 极小 = 它测的是进程数" if statistics.pstdev(per_proc) < 5 else ""))
        print(f"     r(计数, 进程数) = {pearson(vals, nproc):+.3f}")
        print(f"     r(计数, 墙钟)   = {pearson(vals, wall):+.3f}")
        # 固定进程数分组，看组内还有没有分辨率
        by_p = defaultdict(list)
        for v, p, w in zip(vals, nproc, wall):
            by_p[p].append((v, w))
        big = sorted(by_p.items(), key=lambda kv: -len(kv[1]))[:3]
        for p, pairs in big:
            if len(pairs) < 3:
                continue
            vv = [a for a, _ in pairs]
            ww = [b for _, b in pairs]
            print(f"     进程数={p} 的 {len(pairs)} 条：计数跨度 "
                  f"{min(vv):,}–{max(vv):,}   r(计数,墙钟)={pearson(vv, ww):+.3f}")
    print()


def main() -> int:
    report("desirna taneda29 _fix12（-e 1, %1，闸未触发）",
           load("desirna_taneda29_B10000_fix12/*chunk*.jsonl"))
    report("desirna taneda29 _gate（闸触发，29/29 无设计）",
           load("desirna_taneda29_B10000_gate/*chunk*.jsonl"))
    report("desirna taneda29 _fix（无闸，旧 harness）",
           load("desirna_taneda29_B10000_fix/*chunk*.jsonl"))
    report("desirna v2 _fix12",
           load("desirna_v2_B10000_fix12/*chunk*.jsonl"))
    print("=" * 80)
    print("怎么读")
    print("=" * 80)
    print("""
  fold_budget_used  若「折叠/进程」的 SD 极小、r(计数,进程数) ≈ +1 ——
                    它测的是进程数，不是折叠量。这就是 HANDOVER §2.3 的依据。
  fold_budget_shared 若取值跨度大、且固定进程数之后组内仍与墙钟相关 ——
                    它是真计数，§2.3 的「测不到」只适用于前一个字段。
""".rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
