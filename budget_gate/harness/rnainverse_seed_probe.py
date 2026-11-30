#!/usr/bin/env python3
"""RNAinverse 的 C 层折叠数为什么**不可复现**（baseline_fix_spec #13 的副产品）。

观察到的事
-------------------------------------------------------------------------------
同一个 seed、同一个预算、同一道题，两次带垫片的运行，C 层真计数不一样：

    id   4 题试点(53323639)   10 题(53328355)   比
     1        4,088               2,811        1.45
     8        1,190               1,343        0.89
    13        3,323               4,537        0.73
    25        2,254               1,083*       —    (*这是 estimated，真计数 2,792)

初始序列不可能不同：`solve_one` 每题现开一个 `random.Random(seed)`，所以
`random_start()` 的输出对 (题, seed, init) 是定的。而 `steps_done`（=restarts）
每题都是 1，`inverse_pf_fold` 入口次数也都是 1 —— **一次调用，输入相同，
内部折叠次数却不同**。那差异只能来自 C 里的随机源。

假设
-------------------------------------------------------------------------------
ViennaRNA 的 `urn()` 用 `erand48(rand_xsubi)`，而 `vrna_init_rand()` 是按
**时间 + pid** 播种的。harness 从来没调 `RNA.init_rand()`，而每道题都在一个
**新 fork 的子进程**里求解（`solve_one_bounded`，为了能按墙钟掐断）→ pid 每次不同
→ 随机流不同 → adaptive walk 走的路不同 → 折叠次数不同。

也就是说：campaign 里 RNAinverse 的 `--seed` **只控制了初始序列**，
没控制 C 里的游走。报 ± SD 的时候，seed 间方差里混进了一份"时间/pid"的噪声，
而且同一个 seed 重跑也不复现。

三关判据（每一关都能单独证伪上面的假设）
-------------------------------------------------------------------------------
1. 同一进程内连续两次调用、输入相同 → 计数**应当不同**（随机流在往前走）
2. 两次都先 `RNA.init_rand(k)`（同一个 k）→ 计数**应当相同**
3. 两个 fork 的子进程，都不播种 → 计数**应当不同**（pid 不同）
   两个 fork 的子进程，都 `init_rand(k)` → 计数**应当相同**

用法: FOLDSHIM_* 与 LD_PRELOAD 设好后 python3 -I harness/rnainverse_seed_probe.py
"""
from __future__ import annotations

import multiprocessing
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _one(target: str, seq0: str, seed: int | None) -> int:
    """跑一次 inverse_pf_fold，返回这次调用内部的 C 层折叠数。

    ⚠️ `pin_env()` 必须调。第一版没调，于是探针量到 318 而 campaign 对**同一道题、
    同一个 seq0** 量到 2,811–4,088 —— 差 10 倍。那就不是在测同一件事了：
    `pin_env` 钉的是温度/dangles/参数表，而这些直接决定折叠的工作量。
    探针和被解释的现象必须跑在同一个环境里，否则解释的是另一个系统。
    """
    import rnaenv
    rnaenv.pin_env()
    import RNA
    import foldshim
    if seed is not None:
        RNA.init_rand(seed)
    base = foldshim.read()
    RNA.inverse_pf_fold(seq0, target)
    d = foldshim.delta(base)
    return d.get("fold", 0) + d.get("pf_fold", 0)


def _child(target, seq0, seed, q):
    q.put((os.getpid(), _one(target, seq0, seed)))


def main() -> int:
    import RNA
    import foldshim
    if not foldshim.active():
        print("❌ 垫片没在位 —— 必须用 slurm 脚本把 LD_PRELOAD 设好再跑")
        return 2
    print("垫片在位 ✅", foldshim.provenance())

    # ⚠️ 必须用**真实出现过分歧的那道题**，不能用手搓的靶标。
    # 2026-11-29 第一版用了一个手搓的 L=64 靶标，结果播种/不播种都是 171 ——
    # 那道题太容易，171 是地板，随机流怎么走都到同一个地方。
    # 于是第 4 关看着像"证伪了假设"，其实是**判别力为零**：
    # 一个分不出两种情况的实验，两种情况下都给同样的答案。
    # 改用 Rfam-Taneda id=1（L=117），三次 campaign 实测 2,811 / 3,361 / 4,088，
    # 而且 seq0 严格按 harness 的做法生成（`random_start` + `random.Random(seed)`），
    # 这样探针和 campaign 问的是同一个问题。
    import run_rnainverse as rinv
    bench = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "data", "taneda", "taneda29.jsonl")
    pid = int(os.environ.get("PROBE_PUZZLE_ID", "1"))
    target = None
    import json as _json
    for line in open(bench):
        if line.strip():
            r = _json.loads(line)
            if r["id"] == pid:
                target = r["target_structure"]
                break
    if target is None:
        print(f"❌ taneda29 里没有 id={pid}")
        return 2
    seq0 = rinv.random_start(target, random.Random(0), "random")
    print(f"题 id={pid}  L = {len(target)}   seq0 = {seq0[:30]}...")
    print("  （三次 campaign 对这道题的 C 层真计数：2,811 / 3,361 / 4,088）")

    print("\n--- 第 1 关：同进程连续两次，都不播种 ---")
    a, b = _one(target, seq0, None), _one(target, seq0, None)
    print(f"  {a:,} vs {b:,}   {'不同 ✅（随机流在往前走）' if a != b else '相同 ❌（假设被证伪）'}")

    print("\n--- 第 2 关：同进程连续两次，都 init_rand(777) ---")
    c, d = _one(target, seq0, 777), _one(target, seq0, 777)
    print(f"  {c:,} vs {d:,}   {'相同 ✅（播种后可复现）' if c == d else '不同 ❌'}")

    ctx = multiprocessing.get_context("fork")
    for label, sd in (("都不播种", None), ("都 init_rand(777)", 777)):
        print(f"\n--- 第 3 关：两个 fork 的子进程，{label} ---")
        got = []
        for _ in range(2):
            q = ctx.Queue()
            p = ctx.Process(target=_child, args=(target, seq0, sd, q))
            p.start()
            got.append(q.get())
            p.join()
        (p1, v1), (p2, v2) = got
        same = v1 == v2
        want = "相同" if sd is not None else "不同"
        ok = "✅" if (same == (sd is not None)) else "❌"
        print(f"  pid {p1}: {v1:,}   pid {p2}: {v2:,}   "
              f"→ {'相同' if same else '不同'}（预期{want}）{ok}")

    # ---- 第 4 关：这才是决定性的那一关 --------------------------------------
    # 第 3 关设计错了：父进程在第 1/2 关里**已经把 RNG 初始化过**，两个 fork 的
    # 子进程继承的是同一个状态，所以"相同"只证明了 fork 会继承状态，
    # 没证明"全新进程的首次调用用什么播种"。
    # ViennaRNA 的 `urn()` 是**惰性初始化**的（首次用时 `vrna_init_rand()` 按时间播种），
    # 而 campaign 的父进程从不调 inverse_*，每道题的子进程都是**自己**第一次用 ——
    # 所以要测的是"全新进程的首次调用"。用 spawn 而不是 fork 才能做到。
    print("\n--- 第 4 关：全新进程（spawn，不继承 C 状态）各跑一次首次调用 ---")
    sctx = multiprocessing.get_context("spawn")
    for label, sd in (("都不播种", None), ("都 init_rand(777)", 777)):
        got = []
        for _ in range(3):
            q = sctx.Queue()
            p = sctx.Process(target=_child, args=(target, seq0, sd, q))
            p.start()
            got.append(q.get()[1])
            p.join()
        same = len(set(got)) == 1
        want = "相同" if sd is not None else "不同"
        ok = "✅" if (same == (sd is not None)) else "❌"
        print(f"  {label:<18} {got}  → {'全相同' if same else '不全相同'}"
              f"（预期{want}）{ok}")

    print("\n读法：")
    print("  第 4 关『不播种』**不全相同** + 『init_rand』**全相同**")
    print("    → 首次调用是按时间惰性播种的，`--seed` 没控制 C 层游走。")
    print("      修法是一行：`_solve_worker` 和非 fork 分支里 `RNA.init_rand(seed)`。")
    print("      这是 harness 侧的确定性控制，不是改方法。")
    print("  第 4 关『不播种』**全相同** → 播种源是固定的，那两次 campaign 的差异")
    print("    得另找原因（下一个嫌疑：节点间 libRNA/参数文件不同，或 pin_env 没生效）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
