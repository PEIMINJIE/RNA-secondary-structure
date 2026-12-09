"""验证 verl_rna/fold_worker.py 的分片进程池：加速比、结果一致性、事件循环是否还活着。

不 import verl（训练环境可能还没建好），只复刻 tools.py 里那段路由逻辑。

三件事:
  A. 一致性 —— 同进程执行和子进程执行必须给出**逐字相同**的文本和计费。
     这是最重要的一项:并行化如果改了工具返回，整个 reward 口径就变了。
  B. 加速比 —— 串行 vs N 分片。
  C. 事件循环 —— 跑一个 10 ms 心跳协程，量它的 tick 抖动。
     原先的同步调用会把事件循环冻住 180~280 ms，心跳最大间隔会直接暴露这件事。
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, "harness"))
sys.path.insert(0, os.path.join(PKG, "verl_rna"))

import fold_worker  # noqa: E402
import rna_tools as T  # noqa: E402
import rnaenv  # noqa: E402

NSHARD = int(os.environ.get("RNA_TOOL_WORKERS", "8"))
NTRAJ = int(os.environ.get("BENCH_NTRAJ", "32"))
NCALL = int(os.environ.get("BENCH_NCALL", "4"))
LEN = int(os.environ.get("BENCH_LEN", "320"))


def make_work(n_traj: int, n_call: int, length: int):
    """造 n_traj 条轨迹 × n_call 次调用。序列各不相同，避免缓存把测量变成空测。"""
    import random
    rng = random.Random(1234)
    work = []
    for t in range(n_traj):
        target = "." * length
        calls = []
        for c in range(n_call):
            seq = "".join(rng.choice("ACGU") for _ in range(length))
            calls.append(("ensemble", {"sequence": seq, "structure": target}))
        work.append(("traj%03d" % t, target, calls))
    return work


def run_serial(work):
    """同进程串行：原先的行为。"""
    out = []
    for iid, target, calls in work:
        sess = T.ToolSession(target=target, budget=None, cache=True)
        for name, params in calls:
            before = sess.charged
            text = sess.call(name, dict(params))
            out.append((iid, str(text), round(sess.charged - before, 6)))
    return out


async def run_pool(work, shards):
    """分片池 + 亲和性路由：tools.py 里的那段逻辑。"""
    loop = asyncio.get_running_loop()
    results: dict[tuple, tuple] = {}

    async def one_traj(iid, target, calls):
        i = sum(ord(ch) for ch in iid) % len(shards)   # 固定路由（不用 hash，便于复现）
        for k, (name, params) in enumerate(calls):
            text, delta = await loop.run_in_executor(
                shards[i], fold_worker.call_in_worker, iid, target, name, dict(params))
            results[(iid, k)] = (iid, str(text), round(delta, 6))

    # 心跳：每 10 ms 醒一次，记录实际间隔
    ticks = []
    stop = False

    async def heartbeat():
        last = time.perf_counter()
        while not stop:
            await asyncio.sleep(0.010)
            now = time.perf_counter()
            ticks.append((now - last) * 1000.0)
            last = now

    hb = asyncio.create_task(heartbeat())
    t0 = time.perf_counter()
    await asyncio.gather(*(one_traj(*w) for w in work))
    dt = time.perf_counter() - t0
    stop = True
    await hb
    ordered = [results[(iid, k)] for iid, _, calls in work for k in range(len(calls))]
    return ordered, dt, ticks


async def run_inproc_async(work):
    """同进程 + async：证明 async def 本身救不了 —— 事件循环照样被冻住。"""
    results = []
    ticks = []
    stop = False

    async def heartbeat():
        last = time.perf_counter()
        while not stop:
            await asyncio.sleep(0.010)
            now = time.perf_counter()
            ticks.append((now - last) * 1000.0)
            last = now

    async def one_traj(iid, target, calls):
        sess = T.ToolSession(target=target, budget=None, cache=True)
        for name, params in calls:
            text = sess.call(name, dict(params))       # 同步调用，就是改之前的样子
            results.append((iid, str(text)))

    hb = asyncio.create_task(heartbeat())
    t0 = time.perf_counter()
    await asyncio.gather(*(one_traj(*w) for w in work))
    dt = time.perf_counter() - t0
    stop = True
    await hb
    return dt, ticks


def stat(ticks):
    if not ticks:
        return "无数据"
    return ("n=%d  中位 %.1f ms  p95 %.1f ms  最大 %.1f ms"
            % (len(ticks), statistics.median(ticks),
               sorted(ticks)[int(len(ticks) * 0.95)], max(ticks)))


def main():
    rnaenv.pin_env()
    print("ViennaRNA %s  分片 %d  轨迹 %d × 调用 %d  序列长 %d nt"
          % (__import__("RNA").__version__, NSHARD, NTRAJ, NCALL, LEN))
    work = make_work(NTRAJ, NCALL, LEN)
    ncall = NTRAJ * NCALL

    print("\n=== 基线：同进程串行（改之前的行为）===")
    t0 = time.perf_counter()
    serial = run_serial(work)
    t_serial = time.perf_counter() - t0
    print("  %.2f s   每次调用 %.1f ms" % (t_serial, t_serial / ncall * 1000))

    print("\n=== 对照：同进程 + async（证明 async def 本身不解决问题）===")
    t_async, ticks_async = asyncio.run(run_inproc_async(work))
    print("  %.2f s   加速 %.2f×" % (t_async, t_serial / t_async))
    print("  心跳（目标 10 ms）: %s" % stat(ticks_async))

    print("\n=== 修法：%d 个单进程分片 + 亲和性路由 ===" % NSHARD)
    ctx = mp.get_context("spawn")
    t_build = time.perf_counter()
    shards = [ProcessPoolExecutor(max_workers=1, mp_context=ctx,
                                  initializer=fold_worker.init_worker)
              for _ in range(NSHARD)]
    for ex in shards:   # 探针，把 initializer 的失败提前暴露
        ex.submit(fold_worker.call_in_worker, "__probe__", "...", "pair_table", {}).result(timeout=180)
    print("  建池 %.1f s（一次性）" % (time.perf_counter() - t_build))
    pooled, t_pool, ticks_pool = asyncio.run(run_pool(work, shards))
    print("  %.2f s   加速 %.2f×   每次调用 %.1f ms"
          % (t_pool, t_serial / t_pool, t_pool / ncall * 1000))
    print("  心跳（目标 10 ms）: %s" % stat(ticks_pool))

    print("\n=== 一致性：逐字对比串行 vs 子进程 ===")
    assert len(serial) == len(pooled), (len(serial), len(pooled))
    bad_text = [i for i, (a, b) in enumerate(zip(serial, pooled)) if a[1] != b[1]]
    bad_cost = [i for i, (a, b) in enumerate(zip(serial, pooled)) if a[2] != b[2]]
    print("  %d 次调用：文本不一致 %d 处，计费不一致 %d 处" % (len(serial), len(bad_text), len(bad_cost)))
    if bad_text:
        print("  ❌ 第一处不一致 index %d" % bad_text[0])
        print("     串行: %r" % serial[bad_text[0]][1][:200])
        print("     子进程: %r" % pooled[bad_text[0]][1][:200])
    for ex in shards:
        ex.shutdown(wait=False, cancel_futures=True)
    ok = not bad_text and not bad_cost
    print("\n%s" % ("✅ 一致性通过" if ok else "❌ 一致性失败"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
