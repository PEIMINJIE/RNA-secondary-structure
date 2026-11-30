#!/usr/bin/env python3
"""为什么「首次命中估计」在 -e 100 上给 0.0 而实测给 14.2？

两条路数的**事件不是同一个事件**：
  (a) 实测  = 外部判分器 harness/verify.py 对**最终交回的序列**重折叠。
      → 只要最后那条序列的 MFE 等于目标就算解出，DesiRNA 自己知不知道无关。
  (b) 估计  = 轨迹里**第一次被 DesiRNA 自己察觉**的命中（re_step_at_hit）。
      → 「察觉」蕴含「拥有」，但「拥有」不蕴含「察觉」。

所以这个脚本直接数：mfe_hit=True 但 traj_hit 为假的条数。
若 -e 100 在 B=10³ 上这类条数 ≈ 14/29×16，机制就确认了。
"""
import glob, json, os, sys
from collections import Counter

CV2 = "/path/to/RNA/results/campaignV2"
EXC = {16, 23}

def rows(d, pat):
    out = []
    for f in sorted(glob.glob(os.path.join(CV2, d, pat))):
        if pat.endswith("chunk*.jsonl") and f.endswith(".verified.jsonl"):
            continue
        for ln in open(f):
            if ln.strip():
                try: out.append(json.loads(ln))
                except Exception: pass
    return out

def probe(bench, B, suf):
    d = f"desirna_{bench}_B{B}{suf}"
    if not os.path.isdir(os.path.join(CV2, d)):
        print(f"  {d}: 目录不存在"); return
    ver = {(r["seed"], r["id"]): r for r in rows(d, "*.verified.jsonl")}
    raw = {(r["seed"], r["id"]): r for r in rows(d, "*chunk*.jsonl")}
    c = Counter(); nre_at = []
    for k, v in ver.items():
        if bench == "taneda29" and k[1] in EXC:
            continue
        hit = bool(v.get("mfe_hit"))
        r = raw.get(k, {})
        tj = bool(r.get("traj_hit"))
        at = r.get("re_step_at_hit")
        c[(hit, tj)] += 1
        if hit and tj and at is not None:
            nre_at.append(at)
    n = sum(c.values())
    print(f"  {d}   {n} 条（已剔 {sorted(EXC) if bench=='taneda29' else '—'}）")
    print(f"    判分解出 + 轨迹察觉   : {c[(True, True)]:>5}")
    print(f"    判分解出 + 轨迹**没察觉**: {c[(True, False)]:>5}   ← 估计漏掉的就是这些")
    print(f"    判分没解出 + 轨迹察觉  : {c[(False, True)]:>5}   ← 察觉了但最终序列不对（被换掉）")
    print(f"    两边都没                : {c[(False, False)]:>5}")
    if nre_at:
        nre_at.sort()
        print(f"    察觉命中的 re_step_at_hit: min {nre_at[0]} 中位 "
              f"{nre_at[len(nre_at)//2]} max {nre_at[-1]}")
    print()

def fuse(bench, B, suf):
    d = f"desirna_{bench}_B{B}{suf}"
    bad = [r for r in rows(d, "*chunk*.jsonl")
           if r.get("stop_reason") != "steps_exhausted_or_solved"]
    for r in bad:
        print(f"  ⚠️ {d} seed={r.get('seed')} id={r.get('id')} "
              f"stop={r.get('stop_reason')} rc={r.get('rc')} "
              f"wall={r.get('wall_sec')} used={r.get('fold_budget_used')} "
              f"designed={'有' if r.get('designed_sequence') else '无'}")
    if not bad:
        print(f"  {d}: 无异常停止记录")

if __name__ == "__main__":
    print("=== 口径对照：判分解出 vs 轨迹察觉 ===\n")
    for B in (1000, 10000):
        print(f"--- B = {B:,} ---")
        for suf in ("_e100", "_e10", "_e1"):
            probe("taneda29", B, suf)
    print("=== 异常停止记录（fuse_wall 等）===")
    for B in (1000, 10000):
        for suf in ("_e100", "_e10", "_e1"):
            fuse("taneda29", B, suf)
