#!/usr/bin/env python3
"""扫描所有 campaign 产物的 jsonl 完整性。

起因
-------------------------------------------------------------------------------
2026-11-29 在 results/campaignV2/desirna_v2_B10000/seed0_chunk0.jsonl 第 8 行
发现**撕裂写入**：

    {"id": 8, "puzzle_nam{"id": 97, "puzzle_name": "Hoglafractal", ...

两条记录交织在同一行 —— 多个进程往同一个文件追加、某次写入被另一次截断。
这类坏行的后果不是"少一条记录"：如果读取方用 `json.loads` 逐行读并且不处理异常，
整个文件就读不下去；如果用 try/except 跳过，那条记录就**静默丢失**，
而解出题数是按 seed 计数的 → 分母变了，均值跟着变，且没有任何报错。

所以必须先查清波及范围，再谈任何 DesiRNA 的裁决数字。

查三件事
-------------------------------------------------------------------------------
1. 坏行：json.loads 失败的行
2. 重复：同一个 (seed, id) 出现多次（并发写的另一种症状）
3. 缺失：某个 seed 没覆盖该 benchmark 的全部题号

对交付表最要紧的是 *.verified.jsonl（表是从它算出来的），所以两类文件分开报。
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = "/path/to/RNA"

# benchmark 的**声明**题号集合，不是从结果里观察到的并集。
# 为什么必须从源头读：第一版的覆盖检查拿「该目录下各 seed 的题号并集」当满集，
# 于是**所有 seed 都缺同一批题**的情况完全看不见 ——
# results/campaignV2/desirna_v1_B10000 的 8 个 seed 全都只有 80/100 题
# （少一个 20 题的 chunk），并集也是 80，于是检查说"无 ✅"。
# 那一列的均值是按 100 道题的分母报的，所以它低报了至多 20 题，而没有任何报错。
BENCH_FILES = {
    "v2": "data/eterna100/eterna100_v2.jsonl",
    "v1": "data/eterna100/eterna100_v1.jsonl",
    "taneda29": "data/taneda/taneda29.jsonl",
    "taneda27": "data/taneda/taneda27.jsonl",
    "archiveii": "data/archiveii/archiveii1144.jsonl",
}


def bench_ids(name: str) -> set | None:
    f = BENCH_FILES.get(name)
    if not f or not os.path.isfile(os.path.join(ROOT, f)):
        return None
    ids = set()
    for line in open(os.path.join(ROOT, f)):
        if line.strip():
            try:
                ids.add(json.loads(line)["id"])
            except Exception:
                pass
    return ids or None


def is_run_output(path: str) -> bool:
    """campaign 的运行产物：`seed{S}_chunk{C}*.jsonl`。

    **只有这类文件才有「每个 (seed, id) 恰好一条」的契约**，也只有它们的重复
    会真的污染解出题数（按 seed 计数 → 多一条就多算一题）。

    汇总文件没有这个契约，套上去就是一串假阳性，我已经踩了三轮：
      第一版 (seed,id)                      → 5,841 条，大头是 lm/*_decode.jsonl 候选池
      第二版 (seed,id,method,variant)       → 303 条，大头是 koodli/resprobe 汇总
      第三版 同上但 koodli 还有 `trial` 字段 → 3,003 条（键更细反而更多行超过 1 次）
    koodli_verified.jsonl 的真实唯一键是 (id, method, variant, trial)，
    而别的汇总文件各有各的键。与其猜每个文件的键，不如只对有契约的那类文件判重。
    """
    return os.path.basename(path).startswith("seed") and "_chunk" in os.path.basename(path)


def is_pool(path: str) -> bool:
    """候选池文件：按设计每题多条（LM 的 N 条候选）。

    这类文件里 (seed, id) 重复是**正常**的，拿「每题一条」去判会得出 5,841 条
    假重复（2026-11-29 第一版就是这么错的）。对它们该查的是另一件事：
    每个 (seed, id) 的候选条数是否一致 —— 不一致说明某题的池子被截断了。
    """
    return os.path.basename(path).endswith("_decode.jsonl")


def scan(path: str):
    bad, recs = [], []
    with open(path, "rb") as fh:
        for i, raw in enumerate(fh, 1):
            line = raw.decode("utf-8", "replace")
            if not line.strip():
                continue
            try:
                recs.append(json.loads(line))
            except Exception as e:
                bad.append((i, str(e), line[:90]))
    # 唯一性键要带上 method/variant：results/koodli_verified.jsonl 这类汇总文件
    # 每题存 30–45 个 (method, variant) 行、seed 全是 None，拿 (seed,id) 判
    # 会把它们全报成重复（第二版还剩 303 条假阳性就是这么来的）。
    mult = Counter((r.get("seed"), r.get("id"),
                    r.get("method"), r.get("variant")) for r in recs)
    if is_pool(path):
        # 池文件（lm/*_decode.jsonl）：每题 N 条候选是设计如此，该查的是池子整不整齐 ——
        # 某题的池子被截断才是问题。
        sizes = sorted(set(mult.values()))
        dup = [] if len(sizes) <= 1 else [("池大小不齐", sizes[:6])]
    elif is_run_output(path):
        dup = [k for k, c in mult.items() if c > 1]
    else:
        dup = []          # 汇总文件没有唯一性契约，见 is_run_output 的注释
    return bad, recs, dup


def main(argv=None) -> int:
    roots = argv or [os.path.join(ROOT, "results")]
    files = []
    for r in roots:
        files += sorted(glob.glob(os.path.join(r, "**", "*.jsonl"),
                                  recursive=True))
    print(f"扫描 {len(files)} 个 jsonl\n")

    tot_bad = tot_dup = 0
    bad_files_verified, bad_files_gen = [], []
    per_dir_ids: dict[tuple[str, str], dict] = defaultdict(
        lambda: {"seeds": defaultdict(set), "allids": set()})

    for f in files:
        bad, recs, dup = scan(f)
        tot_bad += len(bad)
        tot_dup += len(dup)
        if bad or dup:
            rel = os.path.relpath(f, ROOT)
            tag = "verified" if f.endswith(".verified.jsonl") else "gen"
            (bad_files_verified if tag == "verified" else bad_files_gen).append(
                (rel, len(bad), len(dup), bad[:1]))
        d = os.path.dirname(f)
        kind = "verified" if f.endswith(".verified.jsonl") else "gen"
        for r in recs:
            if r.get("seed") is None or r.get("id") is None:
                continue
            # **按 benchmark 分组**：results/campaignV2/lm 一个目录里混了
            # archiveii(1144)/v1(100)/v2(100)/taneda29(29)，拿目录内题号并集
            # 去判覆盖会把每个 seed 都报成「不全」（第一版就报了 15 个假缺口）。
            key = (d, kind, r.get("benchmark") or "?")
            per_dir_ids[key]["seeds"][r["seed"]].add(r["id"])
            per_dir_ids[key]["allids"].add(r["id"])

    print("=" * 84)
    print(f"1. 坏行 / 重复记录   坏行合计 {tot_bad}   重复 (seed,id) 合计 {tot_dup}")
    print("=" * 84)
    for label, lst in (("*.verified.jsonl（交付表的来源，最要紧）", bad_files_verified),
                       ("生成侧 *.jsonl", bad_files_gen)):
        print(f"\n  --- {label} ---")
        if not lst:
            print("     干净 ✅")
            continue
        for rel, nb, nd, sample in lst:
            print(f"     {rel}")
            print(f"        坏行 {nb}  重复 {nd}")
            if sample:
                print(f"        首个坏行 #{sample[0][0]}: {sample[0][1]}")
                print(f"        内容: {sample[0][2]}")

    print()
    print("=" * 84)
    print("2. seed 覆盖不全的 (目录, benchmark)（只看 verified，因为表是从它算的）")
    print("   满集取自 benchmark 源文件，不是各 seed 的并集 —— 见 bench_ids 的注释")
    print("=" * 84)
    holes = 0
    bcache: dict[str, set | None] = {}
    for (d, kind, bench), v in sorted(per_dir_ids.items()):
        if kind != "verified" or not v["seeds"]:
            continue
        if bench not in bcache:
            bcache[bench] = bench_ids(bench)
        declared = bcache[bench]
        full = declared if declared else v["allids"]
        tag = "源文件" if declared else "⚠️ 并集（源文件读不到）"
        short = {s: len(ids & full) for s, ids in v["seeds"].items()
                 if (ids & full) != full}
        if short:
            holes += 1
            print(f"  {os.path.relpath(d, ROOT)}  [{bench}]  "
                  f"(满集 {len(full)} 题，来源={tag}，seed 数 {len(v['seeds'])})")
            allmiss = set(full)
            for s, ids in v["seeds"].items():
                allmiss &= (full - ids)
            for s, n in sorted(short.items())[:6]:
                print(f"     seed={s:<4} 只有 {n} 题  (缺 {len(full) - n})")
            if len(short) > 6:
                print(f"     ...（共 {len(short)} 个 seed 不全）")
            if allmiss:
                print(f"     ⚠️ **所有 seed 都缺**的题号 {len(allmiss)} 个: "
                      f"{sorted(allmiss)[:24]}")
                print(f"        这类缺口在"
                      f"「拿并集当满集」的旧判据下完全隐形，而均值的分母是满集。")
    if not holes:
        print("  无 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or None))
