"""核对 benchmark 之间的靶标重叠（LM 交叉核对的副产物发现）。

2026-12-03：跑 lm_testset_crosscheck.py 时发现一个**我们自己表里要披露**的事实：
LM 仓库的 eterna100.jsonl（V1，100 条）同时命中我们的 v1=100、v2=81，
说明 **Eterna100-V1 与 V2 共享 81 个完全相同的靶标结构**。
→ V1 与 V2 不是独立 benchmark，跨这两个库做配对检验/平均时必须说明。
本脚本只读本地 benchmark 文件，逐对报重叠数与重叠题号。
"""
from __future__ import annotations
import json, os, sys
from itertools import combinations

ROOT = "/path/to/RNA"
sys.path.insert(0, os.path.join(ROOT, "harness"))
from run_campaign_v2 import BENCHES


def load(rel):
    out = {}
    with open(os.path.join(ROOT, rel)) as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            s = r.get("target_structure")
            if isinstance(s, str) and s:
                out.setdefault(s, []).append(r.get("id"))
    return out


B = {b: load(rel) for b, rel in BENCHES.items()}
print("benchmark 规模（去重结构 / 记录数）")
for b, d in sorted(B.items()):
    print(f"  {b:<12} {len(d):>5} 去重  /  {sum(len(v) for v in d.values()):>5} 条")

print("\n两两重叠（完全相同的靶标结构）")
for a, b in combinations(sorted(B), 2):
    sh = set(B[a]) & set(B[b])
    if not sh:
        print(f"  {a:<12} ∩ {b:<12} = 0")
        continue
    pairs = sorted((B[a][s][0], B[b][s][0]) for s in sh)
    print(f"  {a:<12} ∩ {b:<12} = {len(sh)}  "
          f"({len(sh)}/{len(B[a])} of {a}, {len(sh)}/{len(B[b])} of {b})")
    print(f"      题号对（{a}→{b}）前 20: {pairs[:20]}")

print("\n库内重复（同一文件里结构完全相同的不同题号）")
for b, d in sorted(B.items()):
    dup = {s: ids for s, ids in d.items() if len(ids) > 1}
    print(f"  {b:<12} {len(dup)} 组重复" + (f"  {list(dup.values())[:10]}" if dup else ""))
