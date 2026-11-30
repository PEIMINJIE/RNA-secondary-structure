"""SFT 轨迹生成器（handoff §2 格式 + §3 配方）。

用法见 handoff §3.4。与那份规格的几处**有意偏离**，都在这里写明理由：

1. **assistant 轮的标签是「那一次尝试本身」，不是 x0。**
   §3.1 步骤 7 写「每轮的标准答案都是 x0」，但 §2.3 的 `<fold>` 块里**没有序列**，
   只有诊断（bpd/p/ned/gap/got/bad_pairs）。于是模型要知道"上一次我交的是什么"，
   唯一的来源就是 assistant 自己那一轮。teacher forcing 下 context 里的 token
   就是 label，所以不可能既让 context 显示 x_i、又让 loss 目标是 x0。
   §2.5 那条「真实样本」也印证：第 1 个 assistant 轮的序列与 §2.6 的 `answer`
   逐位不同，是被破坏过的版本。
   → 本实现按 §2.3/§2.5 的格式走（x_{t-1} 式参数化，最后一轮正好是 x0）。
   → 真正的 x0 预测需要把尝试回显进 `<fold>` 块，那是改格式，值得做成消融。
   由 `--label-mode` 保留两条路：`attempt`（默认，按格式）/ `x0`（回显式，实验性）。

2. **真实靶标与文法靶标要先解一遍**（§3.2 的 20%+10% 没有现成答案）。
   这里用「启发式初猜 + 爬山修复」，折叠预算由 `--max-solver-folds` 卡死，
   解不出就丢弃并计入 `drop_unsolved`。**它比均匀随机那条路贵得多**，
   所以 stats 里按来源分别报成本 —— 全量规模要按这个数来定，
   不能用 `gen_sft_cost.py` 那个只测了均匀随机分支的 468 核时。

3. **评测基准一律不进训练数据**：Eterna100 V1/V2、Rfam-Taneda 都被显式排除，
   真实靶标只取 ArchiveII。见 `--real-source` 的硬编码白名单与 stats 里的
   `leakage_guard` 字段。

4. 序列在 jsonl 里存**紧凑**形式；§2.2 的空格分隔在 tokenize 时再加
   （`harness/render_sft.py`）。这样 jsonl 小一半，且分隔符方案可改而不必重跑数据。
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import RNA  # noqa: E402
from rnaenv import KT_37C, model_details, pin_env, provenance  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- §3.3 分布
LENGTH_DIST = [((30, 80), 0.4), ((80, 150), 0.4), ((150, 400), 0.2)]
CORRUPT_DIST = [((0.0, 0.1), 0.3), ((0.1, 0.3), 0.4), ((0.3, 0.6), 0.2), ((0.6, 1.0), 0.1)]
TURNS_DIST = [((1, 1), 0.3), ((2, 3), 0.5), ((4, 6), 0.2)]
SOURCE_DIST = [("uniform_random", 0.7), ("real_archiveii", 0.2), ("synthetic_grammar", 0.1)]
MONOTONE_FRAC = 0.8

# 评测基准 —— 绝不可进训练集
FORBIDDEN_SOURCES = ("eterna100_v1.jsonl", "eterna100_v2.jsonl",
                     "taneda27.jsonl", "taneda29.jsonl", "designs.jsonl")
REAL_SOURCE = "data/archiveii/archiveii1144.jsonl"


def pick(dist, rng):
    r = rng.random()
    acc = 0.0
    for item, w in dist:
        acc += w
        if r <= acc:
            return item
    return dist[-1][0]


def sample_length(rng) -> int:
    lo, hi = pick(LENGTH_DIST, rng)
    return rng.randint(lo, hi)


def sample_n_turns(rng) -> int:
    lo, hi = pick(TURNS_DIST, rng)
    return rng.randint(lo, hi)


def n_pairs(struct: str) -> int:
    return struct.count("(")


# ---------------------------------------------------------------- 折叠诊断
def fold_diag(seq: str, target: str, md, counter: dict) -> dict:
    """一次 T4 + 一次 T5，拿 §2.3 要求的整套面板。"""
    fc = RNA.fold_compound(seq, md)
    mfe_s, e_mfe = fc.mfe()
    counter["mfe"] += 1
    # 长序列的配分函数会溢出；用 MFE 做 rescale。RNAinverse 那次不可复现的调查里
    # pf_scale 是头号嫌疑，所以这里显式固定它的来源，并记进 provenance。
    fc.exp_params_rescale(e_mfe)
    _ss_ens, g_ens = fc.pf()
    counter["pf"] += 1
    dg = fc.eval_structure(target)
    ned = fc.ensemble_defect(target)
    p = math.exp(-(dg - g_ens) / KT_37C)
    return {
        "bpd": int(RNA.bp_distance(mfe_s, target)),
        "p": p,
        "ned": float(ned),
        "gap": float(dg - e_mfe),
        "mfe": mfe_s,
        "bad_pairs": bad_positions(mfe_s, target),
        "_e_mfe": float(e_mfe),
        "_dg_target": float(dg),
    }


def bad_positions(got: str, target: str) -> list[int]:
    """§2.3：两个配对列表的差集，按位置报（1-indexed）。"""
    pg, pt = RNA.ptable(got), RNA.ptable(target)
    out = [i for i in range(1, len(target) + 1)
           if pg[i] != pt[i] and (pg[i] or pt[i])]
    return out


# ---------------------------------------------------------------- §3.1 破坏
PAIR_CHOICES = ["AU", "UA", "GC", "CG", "GU", "UG", "AA", "CC"]


def corrupt(seq: str, struct: str, k_pairs: int, rng) -> str:
    """改 k 个碱基对 + ⌊k/2⌋ 个未配对位（§3.3 步骤 5）。"""
    pt = RNA.ptable(struct)
    s = list(seq)
    pairs = [(i, pt[i]) for i in range(1, len(s) + 1) if pt[i] > i]
    unp = [i for i in range(1, len(s) + 1) if pt[i] == 0]
    rng.shuffle(pairs)
    rng.shuffle(unp)
    for i, j in pairs[:k_pairs]:
        a, b = rng.choice(PAIR_CHOICES)
        s[i - 1], s[j - 1] = a, b
    for i in unp[:max(0, k_pairs // 2)]:
        s[i - 1] = rng.choice("ACGU")
    return "".join(s)


# ---------------------------------------------------------------- 靶标来源
def target_uniform(rng, md, counter, L=None):
    """70%：均匀随机序列折出来（§3.2 实测最接近真实靶标）。"""
    L = L or sample_length(rng)
    x0 = "".join(rng.choice("ACGU") for _ in range(L))
    fc = RNA.fold_compound(x0, md)
    ystar, _ = fc.mfe()
    counter["mfe"] += 1
    if n_pairs(ystar) < max(3, L / 12):          # §3.1 步骤 3
        return None, None, "trivial"
    return x0, ystar, None


def grammar_target(rng, L: int) -> str:
    """10%：合成文法 —— 长螺旋 / 嵌套多分支 / 对称，模仿人类设计的谜题。"""
    def gen(n, depth=0):
        if n < 5:
            return "." * n
        # 发夹
        if n < 12 or (depth > 3 and rng.random() < 0.6):
            stem = min((n - 3) // 2, rng.randint(2, 8))
            loop = n - 2 * stem
            return "(" * stem + "." * loop + ")" * stem
        r = rng.random()
        if r < 0.45:                              # 长螺旋包一层
            stem = rng.randint(3, max(3, min(12, (n - 6) // 2)))
            inner = n - 2 * stem
            return "(" * stem + gen(inner, depth + 1) + ")" * stem
        if r < 0.8:                               # 多分支
            k = rng.randint(2, 3)
            pad = rng.randint(0, 3)
            budget = n - 2 - pad
            if budget < k * 6:
                stem = max(2, (n - 5) // 2)
                return "(" * stem + "." * (n - 2 * stem) + ")" * stem
            parts, rem = [], budget
            for b in range(k):
                take = rem if b == k - 1 else max(6, int(rem / (k - b) * rng.uniform(0.7, 1.3)))
                take = min(take, rem - 6 * (k - b - 1)) if b < k - 1 else rem
                parts.append(gen(take, depth + 1))
                rem -= take
            return "(" + "".join(parts) + ")" + "." * pad
        # 对称串联
        half = n // 2
        a = gen(half, depth + 1)
        return a + gen(n - len(a), depth + 1)

    s = gen(L)
    return (s + "." * (L - len(s)))[:L]


def solve_target(target: str, rng, md, counter, budget: int):
    """给定结构找一条能折成它的序列：启发式初猜 + 爬山修复。

    返回 (seq 或 None, folds_used, best_seq, best_bpd)。

    实测（作业 53480282，各 12 个靶标）：这个爬山**比 ViennaRNA 自带的
    `inverse_fold` 更值** —— ArchiveII 上 4/12 @1.86 s/条，而 inverse_fold ×2
    只有 1/12 @8.14 s/条；文法靶标上 2/12 @2.65 s vs 3/12 @18.33 s。
    所以不换成 inverse_fold（也就避开了 RNAinverse 那个「同输入三次跑出三个结果」
    的不可复现问题，见 reports/rnainverse_counting.md §5）。
    """
    pt = RNA.ptable(target)
    L = len(target)
    s = ["A"] * L
    for i in range(1, L + 1):                     # 初猜：配对位给 GC/CG，未配对给 A
        j = pt[i]
        if j > i:
            a, b = rng.choice(["GC", "CG", "GC", "CG", "AU", "UA"])
            s[i - 1], s[j - 1] = a, b
    seq = "".join(s)

    used = 0
    best, best_bpd = seq, None
    while used < budget:
        fc = RNA.fold_compound(seq, md)
        mfe_s, _ = fc.mfe()
        counter["mfe"] += 1
        used += 1
        bpd = RNA.bp_distance(mfe_s, target)
        if best_bpd is None or bpd < best_bpd:
            best, best_bpd = seq, bpd
        if bpd == 0:
            return seq, used, seq, 0
        bad = bad_positions(mfe_s, target)
        if not bad:
            bad = list(range(1, L + 1))
        s = list(best)
        # 每轮改一小撮坏位；偶尔大改跳出局部极小
        k = max(1, int(len(bad) * (0.5 if rng.random() < 0.15 else 0.15)))
        for i in rng.sample(bad, min(k, len(bad))):
            j = pt[i]
            if j and j != i:
                a, b = rng.choice(["GC", "CG", "AU", "UA", "GU", "UG"])
                s[min(i, j) - 1], s[max(i, j) - 1] = (a, b) if i < j else (b, a)
            else:
                s[i - 1] = rng.choice("ACGU")
        seq = "".join(s)
    return None, used, best, best_bpd


# ---------------------------------------------------------------- 一条轨迹
def make_trajectory(idx, rng, md, real_pool, args, counter, stats):
    src = pick(SOURCE_DIST, rng) if args.source == "mix" else args.source
    t_start = time.perf_counter()
    folds_before = counter["mfe"] + counter["pf"]
    solver_folds = 0
    relaxed_from_bpd = None

    if src == "uniform_random":
        x0, ystar, why = target_uniform(rng, md, counter)
        if x0 is None:
            stats["drop_" + why] += 1
            return None
    else:
        if src == "real_archiveii":
            if not real_pool:
                stats["drop_no_real_pool"] += 1
                return None
            ystar = rng.choice(real_pool)
        else:
            ystar = grammar_target(rng, sample_length(rng))
        L = len(ystar)
        if n_pairs(ystar) < max(3, L / 12):
            stats["drop_trivial"] += 1
            return None
        x0, solver_folds, best, best_bpd = solve_target(
            ystar, rng, md, counter, args.max_solver_folds)
        if x0 is None and args.real_fallback and best is not None:
            # 解不出就**把已经花掉的折叠变成可用数据**：取最好那条序列自己的 MFE 结构
            # 当靶标 —— bpd=0 由构造保证，而它离原始共识结构只有 best_bpd 的距离，
            # 所以仍然带着真实结构的分支复杂度（§3.2 要的就是这个）。
            # 记 relaxed_from_bpd，数据自己说明漂移了多少，别在论文里说成"真实靶标"。
            fcb = RNA.fold_compound(best, md)
            mb, _ = fcb.mfe()
            counter["mfe"] += 1
            solver_folds += 1
            if n_pairs(mb) >= max(3, len(mb) / 12):
                ystar, x0 = mb, best
                src = src + "_relaxed"
                relaxed_from_bpd = best_bpd
                stats["relaxed_" + src] += 1
            else:
                stats["drop_relaxed_trivial"] += 1
                return None
        if x0 is None:
            stats["drop_unsolved"] += 1
            stats["solver_folds_wasted"] += solver_folds
            return None

    L = len(ystar)
    np_target = n_pairs(ystar)

    # §3.1 步骤 4：自洽检查（x0 必须真折成 ystar）
    ans = fold_diag(x0, ystar, md, counter)
    if ans["bpd"] != 0:
        stats["drop_selfcheck"] += 1
        return None

    # §3.3(f) 难度均衡：按 n_pairs/length 分层，拒绝过采样的层
    stratum = min(9, int(np_target / max(1, L) * 20))
    if args.balance_difficulty:
        seen = stats["stratum"][stratum]
        tgt = (sum(stats["stratum"].values()) + 1) / 10.0
        if seen > tgt * args.balance_slack and rng.random() < 0.7:
            stats["drop_balance"] += 1
            return None
    stats["stratum"][stratum] += 1

    # §3.3(c) 轮数：n_turns 个 assistant 轮 = (n_turns-1) 次破坏 + 最后一轮正确答案
    n_turns = sample_n_turns(rng)
    n_corrupt = n_turns - 1
    monotone = rng.random() < args.monotone_frac   # §3.3(d)，必须在排序之前定
    levels, turns = [], []
    for _ in range(n_corrupt):
        lo, hi = pick(CORRUPT_DIST, rng)          # §3.3(b) 破坏强度 = 改动对数/总对数
        frac = rng.uniform(lo, hi)
        k = max(1, min(np_target, int(round(frac * np_target))))
        levels.append(k)
    if monotone:
        levels.sort(reverse=True)                 # 破坏递减（§3.1 步骤 5「k 递减」）
    # 非单调那 20% **故意不排 k**：实测里只要 k 递减，p 几乎必然递增
    # （150 条 pilot 里 146 条单调，远高于请求的 80%）。保留 i.i.d. 的抽样顺序，
    # 才会自然出现 §2.5 那条 bpd 12→15→7→0 的轨迹。

    for k in levels:
        xi = corrupt(x0, ystar, k, rng)
        d = fold_diag(xi, ystar, md, counter)
        turns.append({"seq": xi, "k_pairs": k, "fold": d})

    if monotone:
        turns.sort(key=lambda t: t["fold"]["p"])   # p 升序 = 越来越好
    real_mono = all(turns[i]["fold"]["p"] <= turns[i + 1]["fold"]["p"]
                    for i in range(len(turns) - 1)) if len(turns) > 1 else True

    rec = {
        "id": f"traj_{args.shard:04d}_{idx:09d}",
        "target": ystar,
        "length": L,
        "n_pairs": np_target,
        "target_source": src,
        "answer": x0,
        "answer_eval": {"bpd": 0, "p": ans["p"], "ned": ans["ned"],
                        "e_mfe": ans["_e_mfe"], "dg_target": ans["_dg_target"]},
        "turns": [{"seq": t["seq"],
                   "fold": {kk: vv for kk, vv in t["fold"].items() if not kk.startswith("_")}}
                  for t in turns],
        "monotone": bool(real_mono),
        "monotone_requested": bool(monotone),
        "corruption_levels": [t["k_pairs"] for t in turns],
        "fold_calls_used": (counter["mfe"] + counter["pf"]) - folds_before,
        "solver_folds": solver_folds,
        "relaxed_from_bpd": relaxed_from_bpd,   # None = 靶标就是原始来源；整数 = 离原结构的 bpd
        "stratum": stratum,
        "prompt_variant_id": rng.randrange(args.n_prompt_variants),
        "wall_ms": round(1000 * (time.perf_counter() - t_start), 2),
    }
    return rec


# ---------------------------------------------------------------- main
def load_real_pool(args, stats):
    path = os.path.join(ROOT, REAL_SOURCE)
    for bad in FORBIDDEN_SOURCES:
        if bad in path:
            raise SystemExit(f"FATAL: 真实靶标来源命中评测基准白名单之外: {path}")
    pool = []
    if not os.path.exists(path):
        stats["real_pool_missing"] = 1
        return pool
    with open(path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue
            st = (r.get("target_structure") or r.get("structure")
                  or r.get("target") or r.get("struct"))
            if not st:
                continue
            st = st.strip()
            if not (args.real_min_len <= len(st) <= args.real_max_len):
                continue
            if set(st) - set("().") or st.count("(") != st.count(")"):
                continue
            pool.append(st)
    stats["real_pool_size"] = len(pool)
    if pool:
        ls = sorted(len(s) for s in pool)
        stats["real_pool_len"] = {"min": ls[0], "median": ls[len(ls) // 2], "max": ls[-1]}
        # 实测 ArchiveII-1144：min 30 / 中位 116 / max 234。所以 §3.3(a) 的
        # 150-400 长题桶里，**超过 234 的那一段没有真实靶标**，只能来自均匀随机与文法。
        # 要补满长题的真实分支复杂度，得另找长的真实结构集（Rfam 共识结构）。
        stats["real_pool_caveat"] = ("ArchiveII-1144 max_len=%d < 150；长题桶无真实靶标"
                                     % ls[-1]) if ls[-1] < 150 else None
    return pool


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True, help="本 shard 要产出的可用轨迹数")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True, help=".jsonl 或 .jsonl.gz")
    ap.add_argument("--stats-out", default=None)
    ap.add_argument("--source", default="mix",
                    choices=["mix", "uniform_random", "real_archiveii", "synthetic_grammar"])
    ap.add_argument("--max-solver-folds", type=int, default=400)
    ap.add_argument("--real-fallback", action="store_true",
                    help="真实/文法靶标解不出时，改用「最好那条序列自己的 MFE」当靶标。"
                         "实测解出率只有 real 33% / grammar 17%（作业 53480282），"
                         "不开这个开关就拿不到 §3.2 的 70/20/10 配比。"
                         "产出的 target_source 带 _relaxed 后缀，并记 relaxed_from_bpd。")
    ap.add_argument("--monotone-frac", type=float, default=MONOTONE_FRAC)
    ap.add_argument("--n-prompt-variants", type=int, default=100_000)
    ap.add_argument("--balance-difficulty", action="store_true")
    ap.add_argument("--balance-slack", type=float, default=1.6)
    ap.add_argument("--real-min-len", type=int, default=30)
    ap.add_argument("--real-max-len", type=int, default=400)
    ap.add_argument("--label-mode", default="attempt", choices=["attempt", "x0"],
                    help="见文件头第 1 条；默认 attempt（按 §2.3/§2.5 的格式）")
    ap.add_argument("--time-budget-sec", type=float, default=0.0,
                    help=">0 时到点就停，已产出的照常落盘（stats 记 stopped_on_time）")
    a = ap.parse_args()

    pin_env()
    md = model_details()
    md.compute_bpp = 0                            # §1 T5：必须关，实测快 1.9×

    rng = random.Random((a.seed * 1_000_003 + a.shard) % (2 ** 63))
    counter = {"mfe": 0, "pf": 0}
    stats = Counter()
    stats["stratum"] = Counter()
    meta = {}
    real_pool = load_real_pool(a, meta)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    opener = gzip.open if a.out.endswith(".gz") else open
    t0 = time.perf_counter()
    n_ok = 0
    n_try = 0
    per_src = {s: {"n": 0, "folds": 0, "wall": 0.0}
               for s in [k for k, _ in SOURCE_DIST] + [k + "_relaxed" for k, _ in SOURCE_DIST]}
    prov = provenance({"compute_bpp": 0, "pf_scale": "exp_params_rescale(e_mfe)",
                       "generator": "harness/gen_sft.py", "label_mode": a.label_mode,
                       "seed": a.seed, "shard": a.shard, "n_shards": a.n_shards})

    with opener(a.out, "wt") as fh:
        while n_ok < a.n:
            if a.time_budget_sec and (time.perf_counter() - t0) > a.time_budget_sec:
                stats["stopped_on_time"] = 1
                break
            n_try += 1
            rec = make_trajectory(n_ok, rng, md, real_pool, a, counter, stats)
            if rec is None:
                continue
            rec["provenance"] = prov
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            s = rec["target_source"]
            per_src[s]["n"] += 1
            # fold_calls_used 已经包含 solver 的折叠（solve_target 用的是同一个 counter），
            # 所以**不能**再加 solver_folds —— 第一版加了，real 分支报出 807 折叠/条，
            # 而预算只有 400，正是这个重复计数。
            per_src[s]["folds"] += rec["fold_calls_used"]
            per_src[s]["wall"] += rec["wall_ms"] / 1000.0
            n_ok += 1

    wall = time.perf_counter() - t0
    out = {
        "shard": a.shard, "n_shards": a.n_shards, "n_requested": a.n, "n_written": n_ok,
        "n_attempts": n_try, "wall_sec": round(wall, 2),
        "sec_per_traj": round(wall / max(1, n_ok), 4),
        "folds": dict(counter),
        "folds_per_traj": round((counter["mfe"] + counter["pf"]) / max(1, n_ok), 2),
        "drops": {k: v for k, v in stats.items() if str(k).startswith("drop_")},
        "drop_rate": round((n_try - n_ok) / max(1, n_try), 4),
        "stopped_on_time": int(stats.get("stopped_on_time", 0)),
        "per_source": {s: {**v, "sec_per_traj": round(v["wall"] / v["n"], 4) if v["n"] else None,
                           "folds_per_traj": round(v["folds"] / v["n"], 2) if v["n"] else None}
                       for s, v in per_src.items()},
        "stratum_hist": dict(sorted(stats["stratum"].items())),
        "leakage_guard": {"real_source": REAL_SOURCE, "forbidden": list(FORBIDDEN_SOURCES),
                          **meta},
        "provenance": prov,
    }
    # 实际分布 vs 请求分布（§3.4 要求）
    out["requested"] = {"length_dist": [[list(k), w] for k, w in LENGTH_DIST],
                        "corrupt_dist": [[list(k), w] for k, w in CORRUPT_DIST],
                        "turns_dist": [[list(k), w] for k, w in TURNS_DIST],
                        "source_dist": SOURCE_DIST, "monotone_frac": a.monotone_frac}
    sp = a.stats_out or (a.out.replace(".jsonl.gz", "").replace(".jsonl", "") + ".stats.json")
    with open(sp, "w") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in
                      ("shard", "n_written", "n_attempts", "wall_sec", "sec_per_traj",
                       "folds_per_traj", "drop_rate", "per_source")},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
