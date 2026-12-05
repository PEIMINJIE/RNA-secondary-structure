#!/usr/bin/env python3
"""靶标池验收检查（规格「验收检查」一节的五项）。

前两项不过就是 bug，不要交：
  1. oracle 回放（硬不变式，必须 100%）：重折 oracle_seq，目标结构的能量必须等于记录的 e_mfe。
  2. 零重叠：在**产出文件**上重扫三道门，不是相信建池时的计数器。
  3. 可设计性抽检：RNAinverse 4 次随机重启，预期 70–80%（当 smoke test 用）。
  4. 结构词汇：环类型分布，能一眼看出源有没有弄错。
  5. 长度直方图：和 benchmark 等权列并排打印。

用法：python -I rfam_pool_accept.py --pool data/rl_pool_rfam -j 128
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import RNA                                          # noqa: E402

import rnaenv                                       # noqa: E402
from make_rfam_pool import (BENCH_EQUAL_WEIGHT, EXCLUDE_BENCHES, LEN_BINS,  # noqa: E402
                            NEAR_DUP_MAX, bench_structures, is_trivial, loop_profile)
from rfam_exclude import build as build_exclusion   # noqa: E402

_G = {}


def _init(bench_all, bench_index):
    rnaenv.pin_env()
    _G["md"] = rnaenv.model_details()
    _G["bench_all"] = bench_all
    _G["bench_index"] = bench_index


def _check_one(r):
    """检查 1 + 检查 2 + 检查 4 的逐条部分。返回 (oracle_ok, 命中的门, 环统计)。"""
    md, t = _G["md"], r["target_structure"]
    fc = RNA.fold_compound(r["oracle_seq"], md)
    ok = abs(fc.eval_structure(t) - r["oracle_e_mfe"]) < 1e-6
    gate = None
    if t in _G["bench_all"]:
        gate = "gate_exact"
    else:
        for b in _G["bench_index"].get(len(t), ()):
            if RNA.bp_distance(t, b) / len(t) < NEAR_DUP_MAX:
                gate = "gate_near_dup"
                break
    return ok, gate, loop_profile(t)


def _inverse_one(args):
    """检查 3：RNAinverse 4 次随机重启，用 mfe_hit 判据（能量相等，不是结构串相等）。"""
    target, seed = args
    rng = random.Random(seed)
    md = _G["md"]
    for _ in range(4):
        start = "".join(rng.choice("ACGU") for _ in range(len(target)))
        seq, _d = RNA.inverse_fold(start, target)
        fc = RNA.fold_compound(seq, md)
        _s, e_mfe = fc.mfe()
        if abs(fc.eval_structure(target) - e_mfe) < 1e-6:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=os.path.join(ROOT, "data/rl_pool_rfam"))
    ap.add_argument("--raw", default=os.path.join(ROOT, "data/rfam/raw"))
    ap.add_argument("-j", "--jobs", type=int, default=0)
    ap.add_argument("--n-inverse", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    jobs = a.jobs or os.cpu_count() or 1
    rnaenv.pin_env()

    rows = []
    for split in ("train", "dev"):
        p = os.path.join(a.pool, f"{split}.jsonl")
        rows += [json.loads(line) for line in open(p) if line.strip()]
    print(f"验收 {len(rows):,} 条（{a.pool}）| ViennaRNA {RNA.__version__} | {jobs} 进程\n")

    bench_all, bench_per, bench_index = bench_structures()
    excl, _, _ = build_exclusion(a.raw)
    fails = 0

    with mp.Pool(jobs, initializer=_init, initargs=(bench_all, bench_index)) as pool:
        res = pool.map(_check_one, rows, chunksize=max(1, len(rows) // (jobs * 8) or 1))

        # --- 1. oracle 回放
        bad = [r["id"] for r, (ok, _, _) in zip(rows, res) if not ok]
        print(f"1. oracle 回放（必须 100%）：{len(rows)-len(bad):,}/{len(rows):,} 通过"
              + (f"  ❌ 不过 {len(bad)} 条，前几个 id {bad[:5]}" if bad else "  ✅"))
        fails += bool(bad)

        # --- 2. 零重叠
        gates = collections.Counter(g for _, g, _ in res if g)
        per_bench = collections.Counter()
        allt = [r["target_structure"] for r in rows]
        for name in EXCLUDE_BENCHES:
            s = bench_per[name]
            per_bench[name] = sum(1 for t in allt if t in s)
        from_excl = sum(1 for r in rows if r["rfam_acc"] in excl)
        line = "  ".join(f"{k} {per_bench[k]}" for k in EXCLUDE_BENCHES)
        bad2 = sum(per_bench.values()) + gates["gate_near_dup"] + from_excl
        print(f"2. 零重叠（在产出文件上重扫）：")
        print(f"     精确字符串：{line}")
        print(f"     near-dup < {NEAR_DUP_MAX} 对任一 benchmark 靶标：{gates['gate_near_dup']}")
        print(f"     来自排除家族的记录：{from_excl}")
        print(f"     {'✅ 全 0' if bad2 == 0 else f'❌ 共 {bad2} 条有问题'}")
        fails += bool(bad2)

        # --- 4. 结构词汇
        agg = collections.Counter()
        for _, _, lp in res:
            agg.update(lp)
        non_stack = agg["hairpin"] + agg["bulge"] + agg["internal"] + agg["multi"]
        internal_pct = 100 * agg["internal"] / max(1, non_stack)
        bulge_pct = 100 * agg["bulge"] / max(1, non_stack)
        mzu_pct = 100 * agg["multi_zero_unpaired"] / max(1, agg["multi"])
        unpaired_frac = agg["unpaired"] / max(1, agg["len"])

        # --- 3. 可设计性抽检
        rng = random.Random(a.seed)
        samp = rng.sample(rows, min(a.n_inverse, len(rows)))
        hits = pool.map(_inverse_one, [(r["target_structure"], a.seed + i)
                                       for i, r in enumerate(samp)])
    pct = 100 * sum(hits) / max(1, len(hits))
    print(f"\n3. 可设计性抽检（RNAinverse 4 次重启，{len(samp)} 条）：{sum(hits)}/{len(samp)} = {pct:.0f}%")
    print(f"     预期 70–80%；对照 合成文法 16–37% / Rfam 共识结构 56% / 随机序列 MFE 95%")
    print(f"     {'✅' if pct >= 40 else '❌ 掉到 40% 以下，池里混进了不该有的东西'}")
    fails += pct < 40

    print(f"\n4. 结构词汇（预期值来自规格在 233 条天然序列 MFE 上的实测）：")
    for label, got, want, bad_if in (
            ("内环占非堆叠环", internal_pct, "约 34%", internal_pct < 15),
            ("凸环占非堆叠环", bulge_pct, "约 21%", bulge_pct < 10),
            ("多分支接头 0 未配对", mzu_pct, "约 6%", mzu_pct > 40),
            ("未配对碱基比例", 100 * unpaired_frac, "约 42%", unpaired_frac < 0.35)):
        print(f"     {label:22s} {got:5.1f}%   预期 {want:8s} {'⚠️ 异常' if bad_if else '✅'}")
    print(f"     （合成文法对照：内环 0.0% / 凸环 5% / 零松弛接头 75% / 未配对 30.4%）")

    print(f"\n5. 长度直方图（不要求对齐，我们不重采样；除 30–50 档外其他 bin 不应差过 10 个百分点）：")
    lens = [r["length"] for r in rows]
    print(f"     {'bin':>9}  {'条数':>7}  {'本池':>6}  {'等权':>6}  差")
    for (lo, hi), eq in zip(LEN_BINS, BENCH_EQUAL_WEIGHT):
        k = sum(lo <= L < hi for L in lens)
        p = 100 * k / max(1, len(lens))
        d = p - eq
        flag = "" if (abs(d) <= 10 or (lo, hi) == (30, 50)) else "  ⚠️"
        print(f"     {lo:>4}-{hi:<4} {k:>7,}  {p:5.1f}%  {eq:5.1f}%  {d:+5.1f}{flag}")
    print(f"     长度 min {min(lens)} / 中位 {statistics.median(lens):g} / max {max(lens)}")

    print(f"\n{'✅ 验收通过' if fails == 0 else f'❌ 有 {fails} 项不过'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
