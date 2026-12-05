#!/usr/bin/env python3
"""用 Rfam seed 比对里的天然 RNA 序列建 RL 训练靶标池。

按《RNA 训练靶标池构建规格（Rfam 天然序列）》实现。替换 synthetic_grammar + uniform_random
合成池。核心性质：每条靶标的可设计性由构造保证 —— 天然序列本身就是一个解。

流程：
  解析 seed（按序列名聚合，Stockholm 会折行）
    → 清洗（去 gap / T→U / 删简并符，简并符占比 >5% 丢）
    → 长度窗口 30–450
    → 家族内按序列去重（免费，先做省折叠）
    → 第一道门 gate_family：排除表里的家族整个丢
    → 并行折叠，每条一次 mfe()
    → 转平凡过滤 + 第二道门 gate_exact + 第三道门 gate_near_dup
    → 家族内按结构去重，再限额（顺序不能反）
    → 按家族切 train/dev（按条切会让 dev 泄漏）
    → 写 train.jsonl / dev.jsonl / pool_provenance.json

用法（要用 ViennaRNA 2.8.0 的环境，即 rnad_eval）：
    python -I make_rfam_pool.py --out data/rl_pool_rfam -j 128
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
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # agentic_rl/
sys.path.insert(0, HERE)

import RNA                                          # noqa: E402

import rnaenv                                       # noqa: E402
from rfam_exclude import build as build_exclusion   # noqa: E402
from rfam_seed import clean_family, iter_families   # noqa: E402
from topk_eval import BENCH_FILES                   # noqa: E402

# 规格：排除要宽，用 taneda29 那份而不是 27（27 是 29 的子集，评测才用 27）。
EXCLUDE_BENCHES = ("v1", "v2", "taneda29", "archiveii")
NEAR_DUP_MAX = 0.10          # 归一化碱基对距离 < 0.10 算近重复
LEN_BINS = [(30, 50), (50, 70), (70, 100), (100, 150), (150, 200),
            (200, 250), (250, 300), (300, 400), (400, 451)]
BENCH_EQUAL_WEIGHT = [7.1, 7.4, 18.1, 36.5, 6.9, 4.5, 2.1, 14.8, 2.6]   # 规格里那张表

_G = {}


# --------------------------------------------------------------------------- 工具

def n_pairs(struct: str) -> int:
    return struct.count("(")


def is_trivial(struct: str) -> bool:
    """规格第 4 步：和现有 make_rl_pool.py 同一判据，不要改。"""
    return n_pairs(struct) < max(3, len(struct) / 12)


def bench_structures():
    """读四个评测集，返回 (并集, {名字: 集合}, {长度: [结构]})。"""
    per, index = {}, collections.defaultdict(list)
    for name in EXCLUDE_BENCHES:
        path = os.path.join(ROOT, BENCH_FILES[name])
        s = set()
        for line in open(path):
            line = line.strip()
            if line:
                s.add(json.loads(line)["target_structure"])
        per[name] = s
    allset = set().union(*per.values())
    for t in allset:
        index[len(t)].append(t)
    return allset, per, dict(index)


def loop_profile(struct: str):
    """环类型统计，用于验收检查 4（结构词汇）。

    按闭合碱基对枚举环：环内含 0 个碱基对是发卡；含 1 个且两侧都无未配对碱基是堆叠，
    只有一侧有是凸环，两侧都有是内环；含 ≥2 个是多分支接头。
    """
    pt = RNA.ptable(struct)
    n = len(struct)
    out = collections.Counter()
    # 对每个闭合对（含外部环 0）找它直接包含的子对
    pairs = [(i, pt[i]) for i in range(1, n + 1) if pt[i] > i]
    for i, j in pairs:
        kids, unpaired, k = [], 0, i + 1
        while k < j:
            if pt[k] > k:
                kids.append((k, pt[k]))
                k = pt[k] + 1
            elif pt[k] == 0:
                unpaired += 1
                k += 1
            else:
                k += 1
        if not kids:
            out["hairpin"] += 1
        elif len(kids) == 1:
            a, b = kids[0]
            left, right = a - i - 1, j - b - 1
            if left == 0 and right == 0:
                out["stack"] += 1
            elif left == 0 or right == 0:
                out["bulge"] += 1
            else:
                out["internal"] += 1
        else:
            out["multi"] += 1
            if unpaired == 0:
                out["multi_zero_unpaired"] += 1
    out["unpaired"] = struct.count(".")
    out["len"] = n
    return out


# --------------------------------------------------------------------------- 并行折叠

def _init(bench_all, bench_index, temperature, dangles, no_lp):
    rnaenv.pin_env(temperature=temperature, dangles=dangles, no_lonely_pairs=no_lp)
    _G["md"] = rnaenv.model_details(temperature, dangles, no_lp)
    _G["bench_all"] = bench_all
    _G["bench_index"] = bench_index


def _fold_one(item):
    """折一条序列并过前三道门（family 门在父进程里已经过完）。

    返回 (acc, rid, name, seq, struct, e_mfe, verdict)。verdict 是 ok / trivial /
    gate_exact / gate_near_dup。
    """
    acc, rid, name, seq = item
    fc = RNA.fold_compound(seq, _G["md"])
    struct, e_mfe = fc.mfe()
    if is_trivial(struct):
        return acc, rid, name, seq, struct, e_mfe, "trivial"
    if struct in _G["bench_all"]:                      # 第二道门：精确字符串
        return acc, rid, name, seq, struct, e_mfe, "gate_exact"
    for b in _G["bench_index"].get(len(struct), ()):   # 第三道门：近重复，只比同长度
        if RNA.bp_distance(struct, b) / len(struct) < NEAR_DUP_MAX:
            return acc, rid, name, seq, struct, e_mfe, "gate_near_dup"
    return acc, rid, name, seq, struct, e_mfe, "ok"


# --------------------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=os.path.join(ROOT, "data/rfam/raw"),
                    help="fetch_rfam_sources.sh 下载的源文件目录")
    ap.add_argument("--out", default=os.path.join(ROOT, "data/rl_pool_rfam"))
    ap.add_argument("--min-len", type=int, default=30)
    ap.add_argument("--max-len", type=int, default=450,
                    help="规格窗口上界：V1/V2 最长 400、Taneda 382、ArchiveII 234，再长没有对应考题")
    ap.add_argument("--family-cap", type=int, default=0,
                    help="每家族限额 N，0 = 不限。N 的作用是家族间平衡不是控总量；"
                         "过完排除门后最大家族只占 2.0%%，所以默认不限额")
    ap.add_argument("--n-dev", type=int, default=256, help="开发集条数（规格要求 200–300）")
    ap.add_argument("-j", "--jobs", type=int, default=0, help="并行进程数，0 = 全部 CPU")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    jobs = a.jobs or os.cpu_count() or 1
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    rnaenv.pin_env()
    print(f"[pool] ViennaRNA {RNA.__version__} | Turner2004 | 37°C | dangles=2 | noLP=0 | {jobs} 进程")

    # ---- 排除表（第一道门）
    excl, fams_meta, _ = build_exclusion(a.raw)
    print(f"[pool] 排除表 {len(excl)} / {len(fams_meta)} 个家族（family+clan+文本 三路合并）")

    # ---- 评测集
    bench_all, bench_per, bench_index = bench_structures()
    print("[pool] 排除用 benchmark：" + "，".join(f"{k} {len(v)}" for k, v in bench_per.items())
          + f"；并集去重 {len(bench_all)}")

    # ---- 解析 + 清洗 + 窗口 + 家族内序列去重 + 第一道门
    cnt = collections.Counter()
    todo, fam_of = [], {}
    seed_path = os.path.join(a.raw, "Rfam.seed.gz")
    for fam in iter_families(seed_path):
        kept, c = clean_family(fam, a.min_len, a.max_len)
        for k, v in c.items():
            cnt[k] += v
        if fam.acc in excl:
            cnt["gate_family"] += len(kept)
            continue
        if kept:
            fam_of[fam.acc] = fam.rid
            todo.extend((fam.acc, fam.rid, name, seq) for name, seq in kept)
    print(f"[pool] 原始序列 {cnt['n_seqs']:,} | 简并符>5% 丢 {cnt['too_many_ambiguous']:,} "
          f"| 窗口外丢 {cnt['out_of_window']:,} | 家族内序列重复丢 {cnt['dup_seq_within_family']:,} "
          f"| gate_family 丢 {cnt['gate_family']:,}")
    print(f"[pool] 待折叠 {len(todo):,} 条，来自 {len(fam_of):,} 个家族")

    # ---- 并行折叠 + 第二、三道门
    t0 = time.time()
    chunk = max(1, len(todo) // (jobs * 8) or 1)
    with mp.Pool(jobs, initializer=_init,
                 initargs=(bench_all, bench_index, 37.0, 2, False)) as pool:
        results = pool.map(_fold_one, todo, chunksize=chunk)
    cnt["folds_used"] = len(todo)
    dt_fold = time.time() - t0
    print(f"[pool] 折叠完成 {len(todo):,} 次 mfe()，用时 {dt_fold:.1f}s "
          f"（{1000*dt_fold/max(1,len(todo)):.2f} ms/条 墙钟，{jobs} 进程）")

    by_fam = collections.defaultdict(list)
    for acc, rid, name, seq, struct, e_mfe, verdict in results:
        if verdict != "ok":
            cnt[verdict] += 1
            continue
        by_fam[acc].append((rid, name, seq, struct, e_mfe))
    print(f"[pool] 转平凡丢 {cnt['trivial']:,} | gate_exact 丢 {cnt['gate_exact']:,} "
          f"| gate_near_dup 丢 {cnt['gate_near_dup']:,}")

    # ---- 家族内：先按结构去重，再限额（顺序不能反，反了会让低多样性家族占完配额再被去成几条）
    rng = random.Random(a.seed)
    pool_by_fam = {}
    for acc, rows in by_fam.items():
        seen, uniq = set(), []
        for rid, name, seq, struct, e_mfe in rows:
            if struct in seen:
                cnt["dup_structure_within_family"] += 1
                continue
            seen.add(struct)
            uniq.append((rid, name, seq, struct, e_mfe))
        if a.family_cap and len(uniq) > a.family_cap:
            cnt["over_family_cap"] += len(uniq) - a.family_cap
            rng.shuffle(uniq)
            uniq = uniq[:a.family_cap]
        if uniq:
            pool_by_fam[acc] = uniq
    total = sum(len(v) for v in pool_by_fam.values())
    print(f"[pool] 家族内结构去重丢 {cnt['dup_structure_within_family']:,} "
          f"| 超限额丢 {cnt['over_family_cap']:,} → 池 {total:,} 条 / {len(pool_by_fam):,} 个家族")

    # ---- 按家族切 train/dev（按条切会让 dev 泄漏：同家族同源序列彼此相关）
    accs = sorted(pool_by_fam)
    rng.shuffle(accs)
    dev_accs, n = [], 0
    for acc in accs:
        if n >= a.n_dev:
            break
        dev_accs.append(acc)
        n += len(pool_by_fam[acc])
    dev_set = set(dev_accs)

    gid = 0
    splits = {"train": [], "dev": []}
    for acc in accs:
        where = "dev" if acc in dev_set else "train"
        for rid, name, seq, struct, e_mfe in pool_by_fam[acc]:
            splits[where].append({
                "id": gid, "target_structure": struct, "length": len(struct),
                "n_pairs": n_pairs(struct), "source": "rfam_natural",
                "rfam_acc": acc, "rfam_id": rid, "seq_name": name,
                "oracle_seq": seq, "oracle_e_mfe": round(float(e_mfe), 6),
                "n_mutations": 0,
            })
            gid += 1
    for name, rows in splits.items():
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[pool] train {len(splits['train']):,} 条 / {len(accs)-len(dev_accs):,} 个家族"
          f" | dev {len(splits['dev']):,} 条 / {len(dev_accs)} 个家族（按家族切，无交集）")

    # ---- 长度直方图
    lens = [r["length"] for rows in splits.values() for r in rows]
    hist = []
    for (lo, hi), eq in zip(LEN_BINS, BENCH_EQUAL_WEIGHT):
        k = sum(lo <= L < hi for L in lens)
        hist.append({"bin": f"{lo}-{hi}", "n": k,
                     "pct": round(100 * k / max(1, len(lens)), 2), "bench_equal_weight_pct": eq})

    # ---- 排除表落盘
    excl_path = os.path.join(a.out, "exclusion_table.tsv")
    with open(excl_path, "w") as fh:
        fh.write("rfam_acc\trfam_id\trna_type\troutes\twhy\tdescription\n")
        for acc in sorted(excl):
            r = excl[acc]
            fh.write(f"{acc}\t{r['rfam_id']}\t{r['rna_type']}\t{'+'.join(r['routes'])}"
                     f"\t{'; '.join(r['why'])}\t{r['description']}\n")

    # ---- provenance
    bench_meta = {}
    for name in EXCLUDE_BENCHES:
        p = os.path.join(ROOT, BENCH_FILES[name])
        bench_meta[name] = {"path": BENCH_FILES[name],
                            "n": sum(1 for line in open(p) if line.strip()),
                            "sha256": rnaenv.sha256_file(p)}
    raw_meta = {f: {"sha256": rnaenv.sha256_file(os.path.join(a.raw, f)),
                    "bytes": os.path.getsize(os.path.join(a.raw, f))}
                for f in sorted(os.listdir(a.raw))}
    prov = rnaenv.provenance({
        "pool": "rl_pool_rfam",
        "spec": "RNA 训练靶标池构建规格（Rfam 天然序列）, Dec 5 2026",
        "rfam_version": "15.1",
        "rfam_n_families": len(fams_meta),
        "source_files": raw_meta,
        "benchmarks_excluded": bench_meta,
        "bench_union_unique": len(bench_all),
        "exclusion_table": {"n_families": len(excl), "file": "exclusion_table.tsv",
                            "accessions": sorted(excl)},
        "gates": {"gate_family": cnt["gate_family"], "gate_exact": cnt["gate_exact"],
                  "gate_near_dup": cnt["gate_near_dup"], "near_dup_threshold": NEAR_DUP_MAX},
        "filters": {"trivial": cnt["trivial"],
                    "too_many_ambiguous": cnt["too_many_ambiguous"],
                    "out_of_window": cnt["out_of_window"],
                    "dup_seq_within_family": cnt["dup_seq_within_family"],
                    "dup_structure_within_family": cnt["dup_structure_within_family"],
                    "over_family_cap": cnt["over_family_cap"]},
        "n_train": len(splits["train"]), "n_dev": len(splits["dev"]),
        "n_families": len(accs), "n_families_dev": len(dev_accs),
        "family_cap": a.family_cap or None,
        "length_window": [a.min_len, a.max_len],
        "length_hist": hist,
        "length_stats": {"min": min(lens), "median": statistics.median(lens),
                         "mean": round(statistics.mean(lens), 1), "max": max(lens)},
        "folds_used": {"mfe": cnt["folds_used"]},
        "seed": a.seed, "jobs": jobs,
        "wall_seconds": round(time.time() - t_start, 1),
    })
    with open(os.path.join(a.out, "pool_provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=2, sort_keys=True, ensure_ascii=False)
    print(f"[pool] 写入 {a.out}/ → train.jsonl, dev.jsonl, pool_provenance.json, exclusion_table.tsv")
    print(f"[pool] 总用时 {time.time()-t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
