"""「评测基准不得进入训练集」这条要求的**内容级**核验：训练轨迹的靶标里有没有评测基准的题。

为什么必须做内容级，而不是只看代码：
    gen_sft.py 的 leakage_guard 只做一件事 —— 检查 REAL_SOURCE 的**路径字符串**
    里有没有出现 FORBIDDEN_SOURCES 里的文件名：

        FORBIDDEN_SOURCES = ("eterna100_v1.jsonl", "eterna100_v2.jsonl",
                             "taneda27.jsonl", "taneda29.jsonl", "designs.jsonl")
        REAL_SOURCE       = "data/archiveii/archiveii1144.jsonl"

    `archiveii1144.jsonl` 不在那个列表里，所以这道门**永远放行**。
    而 topk_eval.py 的 BENCH_FILES["archiveii"] 正是同一个
    `data/archiveii/archiveii1144.jsonl`。
    也就是说：代码级"保证"覆盖 V1/V2/Taneda，**不覆盖 ArchiveII**。
    ArchiveII 是 2026-12-03 统一协议新纳入的第四个 benchmark，
    而 SFT 数据是 11-30 生成的 —— 这是时间差造成的，不是谁写错了，
    但在新协议下必须当作污染处理并交代清楚。

本脚本不信代码，只比内容：把五个 benchmark 的靶标结构做成集合，
逐条扫全部训练轨迹的 `target` 字段做精确匹配。

口径说明（别把两件事混了）：
  * **精确命中** = 训练轨迹的靶标与某道 benchmark 题的 target_structure 逐字符相同
    → 这是真污染，不可辩解。
  * **衍生但不同** = target_source == "real_archiveii" 却没精确命中。
    gen_sft.py 的 real_fallback 会在解不出时改用"最好那条序列自己的 MFE 结构"
    当靶标（记在 relaxed_from_bpd 里），于是结构漂了一两对。
    这类**不是**精确命中，但也绝不能说成"干净"：它仍由 benchmark 的结构派生。
    两个数都报。
"""

from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 与 harness/topk_eval.py 的 BENCH_FILES 保持一致（taneda27 是 taneda29 的重编号子集，
# 两个都查：协议打分用 27，但 29 的两道题也在仓库里）
BENCH_FILES = {
    "v2":        "data/eterna100/eterna100_v2.jsonl",
    "v1":        "data/eterna100/eterna100_v1.jsonl",
    "taneda29":  "data/taneda/taneda29.jsonl",
    "taneda27":  "data/taneda/taneda27.jsonl",
    "archiveii": "data/archiveii/archiveii1144.jsonl",
}

_BENCH: dict = {}


def load_bench() -> dict:
    """结构字符串 -> [(bench, id, name), ...]。同一结构可能在多个 benchmark 里出现。"""
    idx = collections.defaultdict(list)
    counts = {}
    for b, rel in BENCH_FILES.items():
        p = os.path.join(ROOT, rel)
        n = 0
        with open(p) as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                s = r.get("target_structure")
                if not s:
                    continue
                idx[s].append((b, r.get("id"), r.get("name")))
                n += 1
        counts[b] = n
    return dict(idx), counts


def _init(bench_idx):
    global _BENCH
    _BENCH = bench_idx


def scan(path: str):
    """返回 (文件, 记录数, 命中明细, 按 target_source 的计数, 衍生计数)。"""
    n = 0
    hits = []                                   # (bench, bench_id, traj_id, target_source)
    by_src = collections.Counter()
    derived = collections.Counter()             # target_source == real_archiveii 的分解
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            n += 1
            src = r.get("target_source", "?")
            by_src[src] += 1
            tgt = r.get("target")
            if tgt is None:
                continue
            m = _BENCH.get(tgt)
            if m:
                for b, bid, _name in m:
                    hits.append((b, bid, r.get("id"), src))
            if src == "real_archiveii":
                # relaxed_from_bpd 可能在顶层，也可能在 answer_eval 里，两处都看
                rb = r.get("relaxed_from_bpd")
                if rb is None and isinstance(r.get("answer_eval"), dict):
                    rb = r["answer_eval"].get("relaxed_from_bpd")
                key = "exact_bench_hit" if m else (
                    "relaxed" if rb is not None else "derived_not_exact")
                derived[key] += 1
    return path, n, hits, by_src, derived


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+",
                    default=["data/sft", "data/sft_topup", "data/sft_pilot"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    bench_idx, bench_counts = load_bench()
    print("=== benchmark 靶标集合 ===")
    for b, n in bench_counts.items():
        print(f"  {b:10s} {n:5d} 题")
    print(f"  去重后的不同结构：{len(bench_idx)}")
    # 同一结构出现在多个 benchmark 的情况（taneda27 ⊂ taneda29 必然如此）
    multi = sum(1 for v in bench_idx.values() if len({x[0] for x in v}) > 1)
    print(f"  跨 benchmark 重复的结构：{multi}\n")

    files = []
    for d in a.dirs:
        files += sorted(glob.glob(os.path.join(ROOT, d, "*.jsonl.gz")))
        files += sorted(glob.glob(os.path.join(ROOT, d, "*.jsonl")))
    if not files:
        print("没有找到训练轨迹文件 → 不能下结论")
        return 1
    print(f"=== 扫描 {len(files)} 个轨迹文件（{a.procs} 进程）===")

    tot = 0
    all_hits = []
    by_src = collections.Counter()
    derived = collections.Counter()
    per_bench = collections.Counter()
    per_bench_ids = collections.defaultdict(set)
    with Pool(a.procs, initializer=_init, initargs=(bench_idx,)) as pool:
        for i, (p, n, hits, bs, dv) in enumerate(
                pool.imap_unordered(scan, files, chunksize=4), 1):
            tot += n
            all_hits += hits
            by_src += bs
            derived += dv
            for b, bid, _tid, _s in hits:
                per_bench[b] += 1
                per_bench_ids[b].add(bid)
            if i % 100 == 0 or i == len(files):
                print(f"  {i}/{len(files)} 文件，{tot} 条，累计精确命中 {len(all_hits)}")

    print(f"\n=== 结果 ===")
    print(f"训练轨迹总数：{tot}")
    print("按靶标来源：")
    for s, n in by_src.most_common():
        print(f"  {s:18s} {n:9d}  ({100.0 * n / max(1, tot):5.2f}%)")

    print("\n精确命中 benchmark 靶标的轨迹数（逐 benchmark）：")
    if not per_bench:
        print("  0 —— 四个 benchmark 一个都没命中")
    for b in BENCH_FILES:
        n = per_bench.get(b, 0)
        nid = len(per_bench_ids.get(b, ()))
        flag = "🚨" if n else "✅"
        print(f"  {flag} {b:10s} 命中轨迹 {n:8d}　涉及 benchmark 题目 "
              f"{nid}/{bench_counts[b]}")

    if derived:
        print("\ntarget_source == real_archiveii 的分解：")
        for k, n in derived.most_common():
            print(f"  {k:20s} {n:9d}")

    out = {
        "n_trajectories": tot,
        "bench_counts": bench_counts,
        "by_target_source": dict(by_src),
        "exact_hits_per_bench": {b: per_bench.get(b, 0) for b in BENCH_FILES},
        "bench_ids_hit_per_bench": {b: sorted(per_bench_ids.get(b, ()))
                                    for b in BENCH_FILES},
        "n_bench_ids_hit": {b: len(per_bench_ids.get(b, ())) for b in BENCH_FILES},
        "real_archiveii_breakdown": dict(derived),
        "dirs": a.dirs,
        "n_files": len(files),
    }
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=2)
        print(f"\n-> {a.out}")

    clean = [b for b in ("v1", "v2", "taneda27") if not per_bench.get(b)]
    dirty = [b for b in BENCH_FILES if per_bench.get(b)]
    print(f"\n判定：干净 {clean}　污染 {dirty}")
    print("✅ 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
