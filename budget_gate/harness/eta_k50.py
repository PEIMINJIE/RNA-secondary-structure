"""估算 SamplingDesign k=50 全量重跑（#2）还要多久。

不靠猜，两步：

  1  **模型**：原配置那一轮每道题的 `wall_sec` 都记在
     results/campaignV2/samplingdesign_*_B10000/ 里。按 launch_campaign_v3.sh 的
     分块规则重现每个 array 任务的题目集合，把该集合的墙钟加起来再乘实测比，
     就是这个任务的预期串行时长。
     比值**按长度分桶**取：61 号探针测到比值随长度变（短题 2.08×、中等 1.80×、
     长题 2.00×），而各 chunk 的长度构成不同，拿单一标量乘全场会把长题块估偏。

  2  **标定**：已经跑完的 array 任务有真实 Elapsed（sacct）。拿它和模型的预测
     对一下，得到一个标定系数，再乘到剩下的任务上。模型里没有的东西（conda
     启动、verify.py 后处理、节点快慢）都在这个系数里。

临界路径 = 最长的那个单任务。总时长 ≥ 临界路径，也 ≥ 剩余串行 ÷ 并发数。
两个下界都报，取大的那个 —— 只报一个会把另一个约束藏掉。

坑（已踩过一次）：格子里 `seed*_chunk*.jsonl` 同时匹配 `*.verified.jsonl`，
而 verified 行有 id+seed 但**没有 wall_sec**，排序后覆盖掉原始行，
结果 3208 个 (seed,id) 全变成「缺 wall_sec」。所以必须显式排除。
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))

# launch_campaign_v3.sh 里的分块规则，必须和它一致，否则估的是另一个作业
SEEDS = {"v2": 8, "v1": 8, "taneda29": 16, "archiveii": 1}
CHUNKSZ = {"v2": 20, "v1": 20, "taneda29": 29, "archiveii": 50}
# 本次 k=50 全量的 array 作业号（launch_campaign_v3.sh 的提交输出）
JOBS = {"v2": "53215065", "v1": "53215066",
        "taneda29": "53215067", "archiveii": "53215068"}
BURST_CORES = 540          # burst-qos 的 cpu 上限

# 61 号探针的配对测量：(长度上限, 墙钟比)
RATIO_BUCKETS = [(50, 2.08), (150, 1.80), (10 ** 9, 2.04)]


def ratio_for(length: int) -> float:
    for hi, r in RATIO_BUCKETS:
        if length <= hi:
            return r
    return RATIO_BUCKETS[-1][1]


def load_cell(bench: str, suffix: str = "") -> dict:
    """读一个格子的**原始**行（排除 .verified.jsonl），返回 {(seed, id): row}。"""
    d = os.path.join(ROOT, "results", "campaignV2",
                     f"samplingdesign_{bench}_B10000{suffix}")
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "seed*_chunk*.jsonl"))):
        if f.endswith(".verified.jsonl"):
            continue                      # 见模块文档里的坑
        for ln in open(f, encoding="utf-8"):
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            out[(r.get("seed"), r.get("id"))] = r
    return out


def bench_ids(bench: str) -> list:
    from run_campaign_v2 import BENCHES
    p = os.path.join(ROOT, BENCHES[bench])
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return sorted((r["id"], r["length"]) for r in rows)


def sacct_elapsed() -> dict:
    """{(jobid, array_task): (state, elapsed_sec)}，只取有 Elapsed 的行。"""
    try:
        p = subprocess.run(["sacct", "-j", ",".join(JOBS.values()),
                            "--format=JobID%-24,State%-14,Elapsed%-12", "-n", "-P"],
                           capture_output=True, text=True, timeout=120)
    except Exception as e:
        print(f"  （sacct 调不动：{e}）")
        return {}
    out = {}
    for ln in p.stdout.splitlines():
        parts = [x.strip() for x in ln.split("|")]
        if len(parts) < 3:
            continue
        jid, state, el = parts[0], parts[1], parts[2]
        if "." in jid:                     # .batch / .extern 子步骤
            continue
        m = re.match(r"^(\d+)_(\d+)$", jid)
        if not m:
            continue                       # 0-39 这种未展开的区间
        hh = re.match(r"^(?:(\d+)-)?(\d+):(\d+):(\d+)$", el)
        if not hh:
            continue
        d, h, mi, s = hh.groups()
        sec = int(d or 0) * 86400 + int(h) * 3600 + int(mi) * 60 + int(s)
        out[(m.group(1), int(m.group(2)))] = (state, sec)
    return out


def main() -> int:
    print("=" * 78)
    print("SamplingDesign k=50 全量（#2）剩余时间估算")
    print("=" * 78)

    meas = sacct_elapsed()
    tasks = []          # (bench, seed, chunk, task_id, est_h, remain_h, n, missing)
    progress = []

    for bench in ("v2", "v1", "taneda29", "archiveii"):
        orig = load_cell(bench)
        new = load_cell(bench, "_k50")
        ids = bench_ids(bench)
        lens = dict(ids)
        n_chunks = (len(ids) + CHUNKSZ[bench] - 1) // CHUNKSZ[bench]
        done = set(new.keys())
        progress.append((bench, len(done), len(ids) * SEEDS[bench]))

        for seed in range(SEEDS[bench]):
            for ci in range(n_chunks):
                tid = seed * n_chunks + ci          # 51_campaign_v3.sbatch 的反函数
                chunk_ids = [i for i, _L in
                             ids[ci * CHUNKSZ[bench]:(ci + 1) * CHUNKSZ[bench]]]
                est = rem = 0.0
                missing = 0
                for pid in chunk_ids:
                    r = orig.get((seed, pid))
                    if r is None or r.get("wall_sec") is None:
                        missing += 1
                        continue
                    t = float(r["wall_sec"]) * ratio_for(lens.get(pid, 0))
                    est += t
                    if (seed, pid) not in done:
                        rem += t
                tasks.append((bench, seed, ci, tid, est / 3600.0, rem / 3600.0,
                              len(chunk_ids), missing))

    print()
    print("进度（已写出的 (seed,id) 行 / 应有）")
    for b, d, t in progress:
        print(f"  {b:<10} {d:>6} / {t:<6} {100.0 * d / t:5.1f}%")
    da, ta = sum(x[1] for x in progress), sum(x[2] for x in progress)
    print(f"  {'合计':<9} {da:>6} / {ta:<6} {100.0 * da / ta:5.1f}%")

    miss_tot = sum(t[7] for t in tasks)
    if miss_tot:
        print(f"\n  ⚠️ 原配置里 {miss_tot} 个 (seed,id) 没有 wall_sec，这部分没计入 —— 估的是下界")

    # ---- 标定：模型预测 vs 已完成任务的真实 Elapsed ----
    print()
    print("标定（已跑完的任务：模型预测 vs 真实 Elapsed）")
    cal = []
    for b, s, c, tid, est, _rem, _n, _m in sorted(tasks, key=lambda x: x[3]):
        got = meas.get((JOBS[b], tid))
        if not got or not got[0].startswith("COMPLETED") or est <= 0:
            continue
        real_h = got[1] / 3600.0
        cal.append(real_h / est)
        print(f"  {b:<10} seed{s} chunk{c} (task {tid:>2})  "
              f"预测 {est * 60:>6.1f}min   实测 {real_h * 60:>6.1f}min   "
              f"比 {real_h / est:>5.2f}×")
    if cal:
        cal.sort()
        k = cal[len(cal) // 2]
        print(f"  → 标定系数（中位）{k:.2f}×   "
              f"（>1 说明模型漏了固定开销：conda 启动、verify.py 后处理、节点快慢）")
    else:
        k = 1.0
        print("  还没有任务跑完，暂用 1.00×（未标定）")

    print()
    print(f"最长的 8 个 array 任务（临界路径在这里；已乘标定 {k:.2f}×）")
    print(f"  {'bench':<10} {'seed':>4} {'chunk':>5} {'题数':>4} {'预期串行':>10} {'尚余':>9}")
    for b, s, c, _tid, est, rem, n, miss in sorted(tasks, key=lambda x: -x[4])[:8]:
        print(f"  {b:<10} {s:>4} {c:>5} {n:>4} {est * k * 60:>8.1f}min "
              f"{rem * k * 60:>7.1f}min" + (f"  (缺 {miss})" if miss else ""))

    serial = sum(t[4] for t in tasks) * k
    remain = sum(t[5] for t in tasks) * k
    crit = max((t[4] for t in tasks), default=0.0) * k
    # 并发：burst 540 核 ÷ 32 核每任务
    conc_cap = BURST_CORES // 32

    print()
    print(f"总串行时间（全量）     {serial:7.2f} h  = {serial * 32:7.0f} 核时"
          f"   （原配置实测 492 核时）")
    print(f"尚余串行时间           {remain:7.2f} h  = {remain * 32:7.0f} 核时")
    print(f"最长单任务（临界路径） {crit * 60:6.1f} min")
    print()
    print(f"墙钟下界（两个约束取大者；QOS 上限给的并发 = {BURST_CORES} ÷ 32 = {conc_cap}）")
    print(f"  {'并发':>5} {'受并发约束':>12} {'受临界路径':>12} {'→ 预计':>12}")
    for conc in (2, 4, 8, conc_cap):
        by_conc = remain / conc
        eta = max(by_conc, crit)
        print(f"  {conc:>5} {by_conc * 60:>10.0f}min {crit * 60:>10.0f}min "
              f"{eta:>9.1f}h")
    print()
    print("并发实际取决于集群排队（现在挂 (Priority)，不是 QOS 上限），")
    print(f"所以 {conc_cap} 那一行是顺利情况，2 那一行是拥挤情况。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
