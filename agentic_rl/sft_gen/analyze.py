#!/usr/bin/env python3
"""统计 gen_agentic.py 的输出：DAPO 动态采样会丢掉多少组、长度够不够、哪些轨迹能做 SFT。

丢组判据与 verl 完全一致（verl/trainer/ppo/v1/replay_buffer.py:312）：
    组内 reward（score）的 np.std == 0.0 且组大小 > 1 → 整组丢掉。

用法:
  python -I agentic_rl/sft_gen/analyze.py agentic_rl/sft_gen/runs/pilot.jsonl [--n 8]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys

import numpy as np


def pct(x, n):
    return f"{x/n:6.1%}" if n else "   n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--n", type=int, default=8, help="只统计凑满 n 条的组")
    ap.add_argument("--response-length", type=int, default=8192)
    a = ap.parse_args()

    recs = []
    for f in a.files:
        for line in open(f):
            if line.strip():
                recs.append(json.loads(line))
    groups = collections.defaultdict(list)
    for r in recs:
        groups[r["index"]].append(r)
    full = {k: v for k, v in groups.items() if len(v) >= a.n}
    N = len(recs)
    print(f"轨迹 {N} 条 | prompt {len(groups)} 个 | 凑满 n={a.n} 的组 {len(full)} 个\n")

    # ---------------- 1) 动态采样丢组率（核心问题）
    def filt(key):
        drop = zero = nonzero_same = 0
        for v in full.values():
            s = [x[key]["score"] for x in v[:a.n]]
            if float(np.std(s)) == 0.0:
                drop += 1
                zero += s[0] == 0.0
                nonzero_same += s[0] != 0.0
        return drop, zero, nonzero_same
    G = len(full)
    print("== DAPO 动态采样（组内 reward std==0 → 丢）")
    for key, name in (("reward_rl", "RL 口径（2B tokenizer 截到 response_length）"),
                      ("reward_full", "不截断（教师完整轨迹）")):
        d, z, nz = filt(key)
        print(f"  {name}: 丢 {d}/{G} = {pct(d, G)}  （全 0: {z}，全同非 0: {nz}） → 保留 {pct(G-d, G)}")
    print("  参照：2B 自己在 RL 里的丢组率 ≈ 92%（用户报告）\n")

    # ---------------- 2) 逐条结果
    rl = [r["reward_rl"] for r in recs]
    print("== 逐条（RL 口径）")
    print(f"  给出合法候选 {pct(sum(x['gave_candidate'] > 0 for x in rl), N)} | "
          f"solved(MFE 命中) {pct(sum(x['solved'] > 0 for x in rl), N)} | "
          f"mean reward {np.mean([x['score'] for x in rl]):.4f}")
    fl = [r["reward_full"] for r in recs]
    print(f"  不截断时 solved {pct(sum(x['solved'] > 0 for x in fl), N)} | "
          f"mean reward {np.mean([x['score'] for x in fl]):.4f}")
    lost = sum(f["solved"] > 0 and r["solved"] == 0 for f, r in zip(fl, rl))
    print(f"  因截断到 {a.response_length} 而丢掉的 solved：{lost} 条\n")

    # ---------------- 3) 长度
    st = np.array([r["student_response_tokens"] for r in recs])
    te = np.array([r["teacher_response_tokens"] for r in recs])
    print("== response 长度（含工具返回；2B tokenizer）")
    qs = np.percentile(st, [50, 75, 90, 95, 99]).astype(int)
    print(f"  p50 {qs[0]} | p75 {qs[1]} | p90 {qs[2]} | p95 {qs[3]} | p99 {qs[4]} | max {st.max()}")
    print(f"  超过 {a.response_length}（会被截断）: {pct(int((st > a.response_length).sum()), N)}")
    print(f"  教师 tokenizer 下 p50 {int(np.median(te))}，2B/教师 比值中位 "
          f"{np.median(st / np.maximum(te, 1)):.2f}\n")

    # ---------------- 4) 终止原因 / 轮数 / 工具
    print("== 终止原因")
    for k, c in collections.Counter(r["termination"] for r in recs).most_common():
        print(f"  {k:16s} {c:6d}  {pct(c, N)}")
    print("== assistant 轮数分布:", dict(sorted(collections.Counter(
        r["n_assistant_turns"] for r in recs).items())))
    calls = collections.Counter()
    for r in recs:
        for m in r["messages"]:
            for tc in m.get("tool_calls") or []:
                calls[tc["function"]["name"]] += 1
    print("== 工具调用次数:", dict(calls.most_common()),
          f"| 超出并行上限被丢的调用 {sum(r['n_dropped_calls'] for r in recs)}\n")

    # ---------------- 5) 按长度分档
    print("== 按靶标长度分档（RL 口径）")
    print("  长度档      组数  丢组率  solved  response p50  截断率")
    bins = [(0, 100), (100, 200), (200, 300), (300, 401)]
    for lo, hi in bins:
        gs = [v for v in full.values() if lo <= v[0]["length"] < hi]
        rs = [r for r in recs if lo <= r["length"] < hi]
        if not rs:
            continue
        d = sum(float(np.std([x["reward_rl"]["score"] for x in v[:a.n]])) == 0.0 for v in gs)
        sl = np.array([r["student_response_tokens"] for r in rs])
        print(f"  {lo:3d}-{hi-1:<3d}   {len(gs):6d}  {pct(d, len(gs))}  "
              f"{pct(sum(r['reward_rl']['solved'] > 0 for r in rs), len(rs))}  "
              f"{int(np.median(sl)):12d}  {pct(int((sl > a.response_length).sum()), len(rs))}")

    # ---------------- 6) 可用于 SFT 的轨迹
    ok = [r for r in recs if r["reward_rl"]["solved"] > 0 and not r["student_truncated"]]
    print(f"\n== 可直接做 SFT 的轨迹（solved 且未截断）: {len(ok)} 条，覆盖 "
          f"{len({r['index'] for r in ok})}/{len(groups)} 个 prompt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
