#!/usr/bin/env python3
"""SamplingDesign 的 B=0 左端点：只用 `targeted` 初始化的 argmax，不走任何梯度步。

为什么要有这一格
-------------------------------------------------------------------------------
#8 的实测（作业 53309750）发现两道短题的首次命中都在**第 0 步的 x\***。读
src/main.cpp:707 的主循环可知：每步先在当前分布上采样、评估 x*、打印，**之后**
才施加梯度。所以第 0 步的 x* 就是初始化（init=targeted, eps=0.75）的 argmax，
一次梯度都没走过。

于是 #8 报的「首次命中 2,502 次折叠」是把成本归错了地方：那 2,501 次内部折叠
花在采样上，为的是算一个从未被用到的梯度；真正报出来的设计只需要初始化。
初始化只看靶标的配对表，**不折叠**，所以这一格的搜索折叠预算是 0 ——
和 #1 给 RNA-Design-LM 做的贪心 B=0 左端点同一个约定（只有一条候选，
没有选择余地 → 选择折叠为 0；事后的 ViennaRNA 判定算测量，不算预算）。

这一格直接检验 spec §E 那句「SamplingDesign 的质量数字测的是初始化」。

口径
-------------------------------------------------------------------------------
B=0  ：只取 x*（1 条候选，0 次选择折叠）
B=k  ：取第 0 步 best samples 里 ViennaRNA 判据下最好的一条 → k 次选择折叠
       （外加该实现为产生它而花掉的 2,501 次内部折叠，单独报，不混进选择成本）
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rnaenv  # noqa: E402
from sd_firsthit import mfe_hit, parse_stdout  # noqa: E402

ROOT = "/path/to/RNA"
SD = os.path.join(ROOT, "third_party", "samplingdesign")


def run_one(target: str, seed: int, best_k: int, timeout: float) -> dict:
    """跑 1 步，拿第 0 步的 x* 和 best samples。"""
    env = dict(os.environ, SD_EXE="bin/main_cnt", TMPDIR="/tmp")
    cmd = [sys.executable, "-u", "./main", "--step", "1",
           "--num_threads", "1", "--seed", str(seed), "--best_k", str(best_k)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, input=target + "\n", cwd=SD, env=env,
                           capture_output=True, text=True, timeout=timeout)
        out, to = p.stdout, False
    except subprocess.TimeoutExpired as e:
        out = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or ""))
        to = True
    wall = time.perf_counter() - t0

    tmp = os.path.join("/tmp", f"sd_b0_{os.getpid()}.txt")
    with open(tmp, "w") as fh:
        fh.write(out)
    steps = parse_stdout(tmp)
    os.unlink(tmp)

    rec = {"wall_sec": round(wall, 2), "timeout": to,
           "xstar": None, "best": [], "pf": None}
    if steps:
        s0 = steps[0]
        rec.update(xstar=s0["xstar"], best=s0["best"], pf=s0["pf"])
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="taneda29")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--best-k", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    rnaenv.pin_env()

    os.chdir(ROOT)
    from run_campaign_v2 import BENCHES
    rows = [json.loads(l) for l in open(BENCHES[a.bench]) if l.strip()]
    rows.sort(key=lambda r: r["length"])

    print(f"bench={a.bench}  题数={len(rows)}  seed={a.seed}  best_k={a.best_k}")
    print(f"{'id':>4} {'L':>5} {'墙钟':>7} {'内部 pf':>9}  B=0(x*)  B={a.best_k}(best)")
    print("-" * 56)

    out_rows = []
    n_b0 = n_bk = 0
    for r in rows:
        tgt = r["target_structure"]
        g = run_one(tgt, a.seed, a.best_k, a.timeout)
        hit0 = bool(g["xstar"]) and mfe_hit(tgt, g["xstar"])
        # 候选顺序 = [x*] + best samples。上游把 best samples 按目标值从好到坏打印，
        # 所以「第一个命中的下标」就等于「取前 k 条才够」的那个 k —— 记下它，
        # 任意 B 事后都能读出来，不用为每个 k 重跑（和 #7/#17 同一个做法）。
        first_k = 0 if hit0 else None
        if first_k is None:
            for j, c in enumerate(g["best"], start=1):
                if mfe_hit(tgt, c):
                    first_k = j
                    break
        hitk = first_k is not None
        n_b0 += hit0
        n_bk += hitk
        mark = lambda b: " ✅  " if b else " —   "
        print(f"{r['id']:>4} {r['length']:>5} {g['wall_sec']:>7.1f} "
              f"{(g['pf'] or 0):>9,} {mark(hit0)}  {mark(hitk)}"
              f"{'  ⏱超时' if g['timeout'] else ''}")
        out_rows.append({"id": r["id"], "length": r["length"],
                         "wall_sec": g["wall_sec"], "timeout": g["timeout"],
                         "internal_pf_step0": g["pf"],
                         "xstar": g["xstar"], "b0_hit": hit0,
                         "bk_hit": hitk, "first_hit_k": first_k,
                         "best_k": a.best_k})

    n = len(rows)
    print("-" * 56)
    print(f"  B=0  （只取初始化的 x*，0 次选择折叠）: {n_b0}/{n} = {n_b0/n*100:.1f}%")
    print(f"  B={a.best_k}（第 0 步 best_k 条里挑）    : {n_bk}/{n} = {n_bk/n*100:.1f}%")
    print(f"  → 调大 best_k 从 1 到 {a.best_k} 多解出 {n_bk - n_b0} 题，"
          f"代价 {a.best_k - 1} 次/题的额外选择折叠")
    print()
    print("  选择预算曲线（solved@B，B = 为比对靶标而花的折叠次数）：")
    ks = list(range(a.best_k + 1))
    cum = [sum(1 for r in out_rows
               if r["first_hit_k"] is not None and r["first_hit_k"] <= k) for k in ks]
    print("    B     " + " ".join(f"{k:>4}" for k in ks))
    print("    solved" + " ".join(f"{c:>4}" for c in cum))
    print()
    tot_pf = sum(r["internal_pf_step0"] or 0 for r in out_rows)
    print(f"  ⚠️ 该实现为产生这些设计花掉的内部折叠共 {tot_pf:,} 次"
          f"（{tot_pf/n:,.0f} 次/题），全部用于算第 0 步那个**从未被施加**的梯度。")
    print(f"     这是实现的开销，不是设计本身的成本 —— 初始化只看靶标配对表，不折叠。")

    with open(a.out, "w") as fh:
        json.dump({"bench": a.bench, "seed": a.seed, "best_k": a.best_k,
                   "n": n, "b0_solved": n_b0, "bk_solved": n_bk,
                   "internal_pf_total": tot_pf, "rows": out_rows}, fh, indent=2)
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
