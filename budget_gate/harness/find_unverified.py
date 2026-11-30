#!/usr/bin/env python3
"""找出生成了但**没判分**的 chunk（覆盖缺口的一个常见成因）。

起因
-------------------------------------------------------------------------------
2026-11-29 `jsonl_integrity.py` 改成拿 benchmark 源文件当满集之后，立刻查出
`results/campaignV2/desirna_v1_B10000` 的 **8 个 seed 全都缺 id 81–100**。
查文件发现 `seed*_chunk4.jsonl` 都在（16–18 行，本身也没跑满 20），
但 `seed*_chunk4.verified.jsonl` **一个都没有** —— 判分那一步从来没跑。

交付表是从 `*.verified.jsonl` 算的，所以这 8×(16~18) 条结果等于不存在，
而均值的分母是 100 → `原始` 那一列的 v1 数字是低报的，且没有任何报错。

这个脚本只做一件事：列出 `*chunk*.jsonl` 里缺对应 `.verified.jsonl` 的，
并给出可直接跑的 verify 命令。**不自动改任何文件**。
"""
from __future__ import annotations

import glob
import json
import os
import sys

ROOT = "/path/to/RNA"


def main(argv: list[str]) -> int:
    roots = argv or [os.path.join(ROOT, "results")]
    orphans = []
    for r in roots:
        for f in sorted(glob.glob(os.path.join(r, "**", "*.jsonl"),
                                  recursive=True)):
            b = os.path.basename(f)
            if ".verified." in b or ".provenance." in b:
                continue
            if "_chunk" not in b:
                continue
            v = f[:-len(".jsonl")] + ".verified.jsonl"
            if os.path.isfile(v):
                continue
            n = sum(1 for line in open(f) if line.strip())
            orphans.append((f, n))

    if not orphans:
        print("没有未判分的 chunk ✅")
        return 0

    print(f"未判分的 chunk：{len(orphans)} 个\n")
    bydir: dict[str, list] = {}
    for f, n in orphans:
        bydir.setdefault(os.path.dirname(f), []).append((f, n))
    for d, lst in sorted(bydir.items()):
        tot = sum(n for _, n in lst)
        print(f"  {os.path.relpath(d, ROOT)}   {len(lst)} 个文件，{tot} 条记录")
        for f, n in sorted(lst):
            print(f"     {os.path.basename(f):<34} {n:>4} 条")
    print("\n# 可直接跑（判分是纯 CPU，不碰 GPU）：")
    for f, _ in sorted(orphans):
        v = f[:-len(".jsonl")] + ".verified.jsonl"
        print(f"python3 -I harness/verify.py --in {os.path.relpath(f, ROOT)} "
              f"--out {os.path.relpath(v, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
