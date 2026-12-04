"""RL 训练靶标池（要求 ① 的训练数据 + 要求 ⑤ 的「不得用 benchmark 数据」）。

和 SFT 那条路线的关键差别，必须写在这里，否则会被重复踩：

  🚨 `gen_sft.py` 的 `leakage_guard` 只查 `REAL_SOURCE` 的**路径字符串**里有没有
     `FORBIDDEN_SOURCES` 的文件名，而 `archiveii1144.jsonl` 不在那张手抄名单里 ——
     于是那道门对 ArchiveII 永远放行，实测 823/1144 道评测题进了 SFT 轨迹
     （见 release/extra/README_topk_protocol.md §2.8）。

  本文件改成两道门，都在**内容**层面：
     1. 真实靶标来源一个都不用。池子只由 `uniform_random`（随机序列折出来）和
        `synthetic_grammar`（合成文法）两个**生成式**来源构成，天生不含任何题库。
     2. 生成出来的每一条，仍然逐条对**全部五个** benchmark 的靶标集合做精确比对，
        命中就丢。随机生成撞上评测题是可能的（短题的结构空间很小），
        所以第 1 道门不能替代第 2 道门。

  要求 ① 不做 SFT，所以那 823 道污染轨迹在这条路线上**根本不被使用**；
  但训练靶标自己必须干净，这就是本文件的全部职责。

长度分布按 handoff §3.3(a)：[30,80) 0.4 / [80,150) 0.4 / [150,400) 0.2。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import RNA  # noqa: E402
import rnaenv  # noqa: E402
from topk_eval import BENCH_FILES  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LENGTH_DIST = [((30, 80), 0.4), ((80, 150), 0.4), ((150, 400), 0.2)]


def bench_structures() -> tuple[set[str], dict[str, set[str]]]:
    allset, per = set(), {}
    for name, rel in BENCH_FILES.items():
        s = set()
        with open(os.path.join(ROOT, rel)) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                t = r.get("target_structure") or r.get("target") or r.get("structure")
                if t:
                    s.add(t.strip())
        per[name] = s
        allset |= s
    return allset, per


def sample_length(rng) -> int:
    r, acc = rng.random(), 0.0
    for (lo, hi), w in LENGTH_DIST:
        acc += w
        if r <= acc:
            return rng.randint(lo, hi - 1)
    return rng.randint(30, 79)


def n_pairs(s: str) -> int:
    return s.count("(")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000, help="训练池条数")
    ap.add_argument("--n-dev", type=int, default=256,
                    help="开发集条数（同样不是 benchmark，用来在不碰评测集的前提下看曲线）")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--out-dir", default="data/rl_pool")
    ap.add_argument("--grammar-frac", type=float, default=0.3)
    ap.add_argument("--drop-seed-solvable", action="store_true",
                    help="丢掉「一条平凡构造序列就能解」的靶标。"
                         "实测（作业 54162926）seed 在 uniform_random 上命中 55.8%%、"
                         "在 synthetic_grammar 上只有 6.8%%，而在 Eterna100 上是 13%% —— "
                         "不过滤的话训练池里大半题是白送的：RL 学不到东西"
                         "（组内全对，Dynamic Sampling 照样丢），"
                         "而且在这个池上报的分数会高估。每丢一条要花 1 次 pf。")
    a = ap.parse_args()

    rnaenv.pin_env()
    import gen_sft  # 只借两个靶标生成器，不碰它的轨迹逻辑

    md = rnaenv.model_details()
    bench_all, bench_per = bench_structures()
    print(f"[pool] benchmark 靶标集合：" +
          "，".join(f"{k} {len(v)}" for k, v in bench_per.items()) +
          f"；并集去重后 {len(bench_all)}")

    rng = random.Random(a.seed)
    counter = {"mfe": 0}
    want = a.n + a.n_dev
    seen: set[str] = set()
    rows = []
    stats = {"trivial": 0, "dup": 0, "bench_collision": 0, "tries": 0,
             "drop_seed_solvable": 0,
             "src_uniform_random": 0, "src_synthetic_grammar": 0}
    while len(rows) < want:
        stats["tries"] += 1
        if stats["tries"] > want * 200:
            print("❌ 采样次数超上限，没凑满池子")
            return 3
        L = sample_length(rng)
        if rng.random() < a.grammar_frac:
            src, t = "synthetic_grammar", gen_sft.grammar_target(rng, L)
        else:
            src = "uniform_random"
            _, t, why = gen_sft.target_uniform(rng, md, counter, L=L)
            if t is None:
                stats["trivial"] += 1
                continue
        if n_pairs(t) < max(3, L / 12):
            stats["trivial"] += 1
            continue
        if t in bench_all:                      # 第 2 道门：内容级
            stats["bench_collision"] += 1
            continue
        if a.drop_seed_solvable:
            # 🚨 判据必须和 verify.py 的 `mfe_hit` **一样**：
            #    `abs(e_target - e_mfe) < 1e-6`（靶标处在 MFE 能量上），
            #    **不是** 「MFE 结构串相等」。共最优时结构串可以不同而能量相同，
            #    那种题 verify 仍判命中。
            #    第一版用结构串相等，结果新池 dev 上还漏了 1/192 —— 两个判据
            #    悄悄分叉，而「这个池子 seed 解不出」这个性质就不精确了。
            import rna_tools as _T
            sd = _T.seed_sequence(t)
            fcs = RNA.fold_compound(sd, md)
            _, e_mfe = fcs.mfe()
            e_t = fcs.eval_structure(t)          # O(L)，不额外计 mfe
            counter["mfe"] += 1
            if abs(e_t - e_mfe) < 1e-6:
                stats["drop_seed_solvable"] += 1
                continue
        if t in seen:
            stats["dup"] += 1
            continue
        seen.add(t)
        stats["src_" + src] += 1
        rows.append({"id": len(rows), "target_structure": t, "length": len(t),
                     "n_pairs": n_pairs(t), "source": src})

    rng.shuffle(rows)
    dev, train = rows[:a.n_dev], rows[a.n_dev:]
    for i, r in enumerate(dev):
        r["id"] = i
    for i, r in enumerate(train):
        r["id"] = i
    outd = os.path.join(ROOT, a.out_dir)
    os.makedirs(outd, exist_ok=True)
    for name, part in (("train", train), ("dev", dev)):
        p = os.path.join(outd, f"{name}.jsonl")
        with open(p, "w") as fh:
            for r in part:
                fh.write(json.dumps(r) + "\n")
        print(f"[pool] {p}  {len(part)} 条")

    # ---- 复核：产出文件再独立扫一遍（不信内存里的那次判断）
    bad = {k: 0 for k in BENCH_FILES}
    tot = 0
    for name in ("train", "dev"):
        for line in open(os.path.join(outd, f"{name}.jsonl")):
            t = json.loads(line)["target_structure"]
            tot += 1
            for bn, bs in bench_per.items():
                if t in bs:
                    bad[bn] += 1
    prov = rnaenv.provenance({
        "n_train": len(train), "n_dev": len(dev), "seed": a.seed,
        "grammar_frac": a.grammar_frac, "length_dist": LENGTH_DIST,
        "drop_seed_solvable": a.drop_seed_solvable,
        "sources": ["uniform_random", "synthetic_grammar"],
        "real_target_sources_used": [],
        "stats": stats, "folds_used": counter,
        "bench_overlap_recheck": bad, "n_checked": tot,
    })
    with open(os.path.join(outd, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=2, ensure_ascii=False)

    print(f"\n[pool] 采样统计 {stats}")
    print(f"[pool] 用掉的折叠 {counter}")
    print("\n=== 与五个 benchmark 的重叠复核（产出文件逐条扫）===")
    for k, v in bad.items():
        print(f"  {k:12s} {v}")
    if any(bad.values()):
        print("❌ 池子里有 benchmark 题，不能用于训练")
        return 3
    print(f"✅ {tot} 条训练/开发靶标与全部五个 benchmark 零重叠（要求 ⑤）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
