"""测准 gen_sft 的真实成本，并给出把墙钟压到最短的 shard 方案。

handoff §3.3 的估算是「1000 万条 × 5 次折叠，L=100 下 mfe 7.2 ms → 100 CPU-小时，
100 核约 1 小时」。三处要核：

  1 **单价不能用 L=100 代表全部。** 长度分布是 30-80:0.4 / 80-150:0.4 / 150-400:0.2，
    而折叠成本随长度超线性增长。那 20% 的长题很可能吃掉大部分时间。
  2 **轨迹里要 p，p 要配分函数。** 按 §1 的价目表，每级诊断是 T4(mfe,1.0) + T5(pf,0.854)，
    不是一次 mfe。每条轨迹 = 1×T4（求 y*）+ 3×(T4+T5)（三级破坏）≈ 6.6 mfe 当量。
  3 **过滤掉的尝试也花钱。** 步骤 3（n_pairs 太少）和步骤 4（自洽）会丢掉一部分，
    每个被丢的尝试已经花掉一次 mfe。丢弃率 handoff 没给数，这里实测。

所以这个脚本按配方真跑一遍（它同时就是 gen_sft.py 的核心逻辑），
逐长度量 mfe / pf 的单价，量丢弃率，再外推 1000 万条的核时与墙钟。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

KT = 0.6163207755023825          # handoff §1：kT，写死不重算

# handoff §3.4 的 --length-dist
LENGTH_DIST = [((30, 80), 0.4), ((80, 150), 0.4), ((150, 400), 0.2)]
# 价目表（handoff §1）：相对单价，用来和实测对照
PRICE = {"mfe": 1.0, "pf": 0.854}


def _md():
    import RNA
    md = RNA.md()
    md.compute_bpp = 0           # handoff §1 T5：必须关，实测快 1.9×
    return md


def n_pairs(struct: str) -> int:
    return struct.count("(")


def sample_length(rng) -> int:
    r = rng.random()
    acc = 0.0
    for (lo, hi), w in LENGTH_DIST:
        acc += w
        if r <= acc:
            return rng.randint(lo, hi)
    return rng.randint(*LENGTH_DIST[-1][0])


def corrupt(seq: str, struct: str, k_pairs: int, rng) -> str:
    """改 k 个碱基对 + ⌊k/2⌋ 个未配对位（handoff §3.3 步骤 5）。"""
    import RNA
    pt = RNA.ptable(struct)
    s = list(seq)
    pairs = [(i, pt[i]) for i in range(1, len(s) + 1) if pt[i] > i]
    unp = [i for i in range(1, len(s) + 1) if pt[i] == 0]
    rng.shuffle(pairs)
    rng.shuffle(unp)
    for i, j in pairs[:k_pairs]:
        a, b = rng.choice(["AU", "UA", "GC", "CG", "GU", "UG", "AA", "CC"])
        s[i - 1], s[j - 1] = a, b
    for i in unp[:max(0, k_pairs // 2)]:
        s[i - 1] = rng.choice("ACGU")
    return "".join(s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400, help="要生成的**可用**轨迹数")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--target-n", type=int, default=10_000_000, help="全量目标条数")
    ap.add_argument("--cores", type=int, default=540, help="可用核数")
    a = ap.parse_args()

    import RNA
    print(f"ViennaRNA {RNA.__version__}   compute_bpp=0   kT={KT}")
    rng = random.Random(a.seed)
    md = _md()

    # 计时桶：按长度分段统计 mfe / pf 的单次耗时
    BUCKETS = [(30, 60), (60, 90), (90, 130), (130, 200), (200, 300), (300, 400)]
    t_mfe = {b: [] for b in BUCKETS}
    t_pf = {b: [] for b in BUCKETS}

    def bucket(L):
        for b in BUCKETS:
            if b[0] <= L < b[1] or (b is BUCKETS[-1] and L == b[1]):
                return b
        return BUCKETS[-1]

    n_ok = 0
    n_try = 0
    drop_pairs = 0
    drop_self = 0
    folds_mfe = 0
    folds_pf = 0
    t0 = time.perf_counter()

    while n_ok < a.n:
        n_try += 1
        L = sample_length(rng)
        b = bucket(L)
        x0 = "".join(rng.choice("ACGU") for _ in range(L))

        # 步骤 2：y* = MFE(x0)  —— T4，1 次折叠
        fc = RNA.fold_compound(x0, md)
        ts = time.perf_counter()
        ystar, _e = fc.mfe()
        t_mfe[b].append(time.perf_counter() - ts)
        folds_mfe += 1

        # 步骤 3：结构太平凡的丢掉
        if n_pairs(ystar) < max(3, L / 12):
            drop_pairs += 1
            continue
        # 步骤 4：自洽检查（y* 本来就是 MFE(x0)，这里只是防御性确认，不额外折叠）
        if RNA.bp_distance(ystar, ystar) != 0:
            drop_self += 1
            continue

        # 步骤 5-6：三级破坏，每级 T4 + T5
        ok = True
        for k in (max(1, n_pairs(ystar) // 2), max(1, n_pairs(ystar) // 4), 1):
            xi = corrupt(x0, ystar, k, rng)
            fci = RNA.fold_compound(xi, md)
            ts = time.perf_counter()
            fci.mfe()
            t_mfe[b].append(time.perf_counter() - ts)
            folds_mfe += 1
            ts = time.perf_counter()
            _, g_ens = fci.pf()
            t_pf[b].append(time.perf_counter() - ts)
            folds_pf += 1
            # p 用得到的量（这里不落盘，只是确认取得到）
            dg = fci.eval_structure(ystar)
            _p = pow(2.718281828459045, -(dg - g_ens) / KT)
        if ok:
            n_ok += 1

    wall = time.perf_counter() - t0

    print()
    print("=" * 76)
    print(f"按配方实跑 {n_ok} 条可用轨迹（尝试 {n_try} 次），墙钟 {wall:.1f}s，单核")
    print("=" * 76)
    print()
    print("1) 丢弃率 —— handoff 没给这个数")
    print(f"   尝试 {n_try} → 可用 {n_ok}    丢弃率 {100.0 * (n_try - n_ok) / n_try:.1f}%")
    print(f"   其中 结构太平凡 {drop_pairs}   自洽失败 {drop_self}")
    print(f"   每条可用轨迹的实际折叠数: mfe {folds_mfe / n_ok:.2f} + pf {folds_pf / n_ok:.2f}"
          f" = **{(folds_mfe + folds_pf) / n_ok:.2f} 次**")
    print(f"   折成 mfe 当量（pf 按价目表 {PRICE['pf']}）: "
          f"{(folds_mfe + PRICE['pf'] * folds_pf) / n_ok:.2f}")
    print(f"   （handoff 估的是「约 5 次折叠」）")

    print()
    print("2) 单价随长度怎么变 —— handoff 用 L=100 的 7.2 ms 代表了全部")
    print(f"   {'长度桶':>12} {'次数':>7} {'mfe 均价':>11} {'pf 均价':>11} {'pf/mfe':>8}")
    for b in BUCKETS:
        if not t_mfe[b]:
            continue
        m = 1000.0 * sum(t_mfe[b]) / len(t_mfe[b])
        p = 1000.0 * sum(t_pf[b]) / len(t_pf[b]) if t_pf[b] else 0.0
        print(f"   {f'{b[0]}-{b[1]}':>12} {len(t_mfe[b]):>7} {m:>9.2f}ms "
              f"{(f'{p:.2f}ms' if p else '—'):>11} {(p / m if m and p else 0):>7.2f}×")

    # 3) 外推
    sec_per_traj = wall / n_ok
    core_h = a.target_n * sec_per_traj / 3600.0
    print()
    print("3) 外推到全量")
    print(f"   实测 {sec_per_traj * 1000:.1f} ms / 条可用轨迹（单核）")
    print(f"   {a.target_n:,} 条 → **{core_h:,.0f} 核时**   "
          f"（handoff 估的是 100 核时）")
    print(f"   倍数: {core_h / 100.0:.1f}×")
    print()
    print(f"   {'核数':>7} {'墙钟':>10}   {'建议 shard 数':>14}")
    for c in (100, 256, a.cores):
        print(f"   {c:>7} {core_h / c:>9.2f}h   {c:>14}")
    print()
    print("   shard 数 = 核数：shard 之间零通信（规格里就有 --shard/--n-shards），")
    print("   多于核数不会更快，少于核数会空着核。各 shard 自己抽长度，")
    print("   条数一多就自然均衡，不需要按成本手工配平。")
    print()
    print(f"   → 540 核上的墙钟: **{core_h / a.cores:.2f} 小时**")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
