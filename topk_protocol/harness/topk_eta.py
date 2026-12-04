"""剩余工作量与完工时间估算（ArchiveII seed 1-9 那波 + V1/V2 补 seed）。

口径说明（避免把三个不同的"小时"混为一谈）：
  * 项耗时      = 池日志 [done] 行的墙钟秒，**一个 item = 50 道题**，这是真实观测值；
  * 核时        = 项耗时 × 该方法的核需求（desirna 10、samplingdesign 8、其余 1）；
  * 完工时间    = 剩余核时 ÷ 实际能拿到的并发核数，再乘一个打包损失系数。

为什么不用权威 seed0 目录里的 wall_sec 求和：那是逐条记录的墙钟和，对多核方法
（desirna / samplingdesign）既不是墙钟也不是核时，拿来折算会系统性偏大 3 倍以上。
优先用池日志的实测项耗时；没有实测的方法才回退到 seed0 的单核口径。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics

CORES = {"nemo": 1, "rnainverse": 1, "samfeo": 1, "desirna": 10, "samplingdesign": 8}
SUF = {"nemo": "", "rnainverse": "", "samfeo": "_fix",
       "desirna": "_fix12", "samplingdesign": "_k50"}
DONE_RE = re.compile(r"^\[done\] (\w+)/(\w+)/s(\d+)/c(\d+)\s+\S+\s+(\d+)s")

# 没有实测项耗时时的回退值（秒/项，50 题），来自权威 seed0 的单核墙钟 ÷ 23 chunk
FALLBACK = {"nemo": 302, "rnainverse": 2249, "samfeo": 1433,
            "desirna": 1290, "samplingdesign": 400}


def observed(log_glob):
    """从池日志抽每方法的实测项耗时（秒）。"""
    per = {}
    for f in glob.glob(log_glob):
        try:
            fh = open(f, errors="replace")
        except OSError:
            continue
        with fh:
            for ln in fh:
                m = DONE_RE.match(ln)
                if m:
                    per.setdefault(m.group(1), []).append(int(m.group(5)))
    return per


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--logs", default="logs/57_pool_*.out")
    ap.add_argument("--cores", type=int, required=True, help="实际能并发拿到的核数")
    ap.add_argument("--pack", type=float, default=0.80,
                    help="打包效率（池里总有装不满的空隙），默认 0.80")
    a = ap.parse_args()

    obs = observed(a.logs)
    items = [l.split() for l in open(a.queue) if l.strip()]

    print(f"{'方法':<16}{'核/项':>6}{'实测秒/项':>11}{'n':>4}{'来源':>8}"
          f"{'剩余项':>7}{'剩余核时':>10}")
    total_ch = 0.0
    rows = []
    for m in CORES:
        q = [it for it in items if it[0] == m]
        d = f"results/campaignV2/{m}_archiveii_B10000{SUF[m]}_s19"
        have = {os.path.basename(p) for p in glob.glob(d + "/*.verified.jsonl")}
        left = sum(1 for it in q
                   if f"seed{it[2]}_chunk{it[3]}.verified.jsonl" not in have)
        o = obs.get(m, [])
        if len(o) >= 3:
            sec, src, n = statistics.median(o), "实测", len(o)
        else:
            sec, src, n = FALLBACK[m], "回退", len(o)
        ch = left * sec * CORES[m] / 3600.0
        total_ch += ch
        rows.append((m, left, ch))
        print(f"{m:<16}{CORES[m]:>6}{sec:>11.0f}{n:>4}{src:>8}{left:>7}{ch:>10.1f}")

    eff = a.cores * a.pack
    print(f"\n剩余合计 {total_ch:,.0f} 核时")
    print(f"并发 {a.cores} 核 × 打包效率 {a.pack:.0%} = 有效 {eff:.0f} 核")
    print(f"→ ArchiveII 这波还要 **{total_ch / eff:.1f} 小时**")
    print("\n主导项（占剩余核时最大的）：")
    for m, left, ch in sorted(rows, key=lambda r: -r[2])[:3]:
        print(f"  {m:<16} {left:>4} 项 {ch:>8.1f} 核时 "
              f"({ch / total_ch * 100:.0f}%)")
    print("\n⚠️ 这个数只含 ArchiveII seed1-9。V1/V2 补 seed 与 LM 另算（见下）。")
    print("⚠️ 打包效率是估的：池里装不满的空隙、项耗时的长尾、"
          "以及新池的排队等待都会让实际时间偏长。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
