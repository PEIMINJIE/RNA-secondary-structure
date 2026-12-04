"""RNA-Design-LM 按协议 §3 **Case C** 交出 10 条有序候选。

为什么是 Case C 而不是 Case B（这一条我先前判错了，要改）：
协议 §3C 的原文是「如果某种方法可以生成 10,000 条候选 sequence，并且具有自身的
ranking 机制，则按照该方法原本的 ranking，取排名最高的前十条」——
这就是 RNA-Design-LM：它每题解码 N 条候选（V2 是 80,000 条），
并且**有自己的排序依据**（`lm_select.py` 的规则：逐条折叠，命中即取，
否则取碱基对距离最小的那条）。协议举的例子甚至就是 10,000 条，
而 LM 在 V2 上的 N 正好是 10,000。

先前我按 Case B 处理（把候选重切成 10 份、每份内部 best-of-N 各交 1 条），有三个问题：
  1. 它**改了方法的单次预算** N（V2 10,000→8,000、V1 1,000→800、
     ArchiveII 1,000→**100**）。ArchiveII 那一档等于让它用基线 1/100 的预算比。
  2. 它完全不考察「会不会把好的排前面」—— 而这正是协议 §5 第 3 条要测的维度，
     也是 Score 相对 Top-10 唯一多出来的信息。
  3. Case B 的原文是「每次运行能够随机生成**一条** sequence」，而 LM 一次解码
     就是一大批候选，更贴 Case C 的描述。

**排序依据必须是方法自己的，不能是最终测试指标**（协议 §9.5）。
所以这里排序用碱基对距离 `d`（= `lm_select.py` 的选法），**不是** q = p(y*|x)。
同分时按生成顺序（候选在解码文件里的下标）打破，这个顺序是预先固定的。
不去重：协议没要求去重，重复出现的序列照样占位置，
由报告里的「唯一序列数 / 多样性」两列把它暴露出来。

§3C 还要求记录实际候选数与计算成本，所以每条记录都带：
  n_candidates_ranked  这一题排了多少条候选（= 方法真实要付的折叠数）
  folds_computed       我们实际折了多少次（按序列去重后的，仅为省机时）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))

BENCHES = {
    "v2": "data/eterna100/eterna100_v2.jsonl",
    "v1": "data/eterna100/eterna100_v1.jsonl",
    "taneda29": "data/taneda/taneda29.jsonl",
    "taneda27": "data/taneda/taneda27.jsonl",
    "archiveii": "data/archiveii/archiveii1144.jsonl",
}
N_SLOTS = 10
_G: dict = {}


def bp_set(db: str):
    st, out = [], set()
    for i, c in enumerate(db):
        if c == "(":
            st.append(i)
        elif c == ")":
            out.add((st.pop(), i))
    return out


def _rank_one(pid):
    """给一题的全部候选排序，取前 10。"""
    import RNA
    args = _G["args"]
    m = _G["meta"][pid]
    target = m["target_structure"]
    tbp = _G["tbp"][pid]
    cands = _G["cand"][pid]

    seen = {}                      # 序列 -> 碱基对距离（同一序列只折一次）
    scored = []                    # (d, 首次出现下标, 序列)
    for idx, s in enumerate(cands):
        if len(s) != len(target):
            continue
        d = seen.get(s)
        if d is None:
            fc = RNA.fold_compound(s)
            st, _ = fc.mfe()
            d = len(tbp ^ bp_set(st))
            seen[s] = d
            scored.append((d, idx, s))
        else:
            scored.append((d, idx, s))
    scored.sort(key=lambda t: (t[0], t[1]))      # 方法自身的排序依据，同分按生成顺序
    top = scored[:N_SLOTS]

    out = []
    for rank, (d, idx, s) in enumerate(top):
        out.append({
            "id": pid, "puzzle_name": m.get("name"), "benchmark": args.bench,
            "target_structure": target, "length": m["length"],
            "method": f"rna_design_lm_{args.flavor}_rank",
            "variant": f"caseC top10 of N={len(cands)}",
            "gen_engine": "lm_constrained_decode",
            "seed": rank,                      # 位置 = 自身 ranking 的名次
            "rank": rank, "budget": len(cands),
            "designed_sequence": s,
            "gen_reported_bpd": d,
            "gen_solved": d == 0,
            "cand_index": idx,
            "fold_counts": {"mfe": len(seen) if rank == 0 else 0, "pf": 0, "subopt": 0},
            "fold_budget_used": len(cands) if rank == 0 else 0,
            "counting": "exact_full_rank",
            "n_candidates_ranked": len(cands),
            "folds_computed": len(seen),
            "stop_reason": "ranked_all",
            "censored": False,
            "protocol": "unified_topk_caseC",
        })
    # 候选不足 10 条时留空位，由 topk_eval 记 q=0 并报出来
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode", required=True)
    ap.add_argument("--bench", required=True, choices=sorted(BENCHES))
    ap.add_argument("--flavor", default="slrl")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import rnaenv
    rnaenv.pin_env()

    meta = {}
    for l in open(os.path.join(ROOT, BENCHES[args.bench])):
        l = l.strip()
        if l:
            d = json.loads(l)
            st = d.get("target_structure") or d.get("structure")
            meta[d["id"]] = {"target_structure": st, "length": len(st),
                             "name": d.get("puzzle_name") or d.get("name")}

    cand = defaultdict(list)
    with open(args.decode) as fh:
        for l in fh:
            l = l.strip()
            if not l:
                continue
            d = json.loads(l)
            s = (d.get("designed_sequence") or "").strip().upper()
            if s:
                cand[d["id"]].append(s)
    tot = sum(len(v) for v in cand.values())
    print(f"[rank] {len(cand)} 题，候选 {tot:,} 条，procs={args.procs}", flush=True)

    _G.update(args=args, meta=meta, cand=cand,
              tbp={p: bp_set(meta[p]["target_structure"]) for p in cand if p in meta})

    ids = [p for p in sorted(cand) if p in meta]
    rows = []
    t0 = time.time()
    if args.procs <= 1:
        for i, p in enumerate(ids, 1):
            rows += _rank_one(p)
            if i % 20 == 0:
                print(f"  {i}/{len(ids)}  {time.time()-t0:.0f}s", flush=True)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("fork")        # fork 才能继承候选，不用 pickle 几百万条
        with ctx.Pool(args.procs) as pool:
            for i, r in enumerate(pool.imap_unordered(_rank_one, ids, chunksize=1), 1):
                rows += r
                if i % 20 == 0:
                    print(f"  {i}/{len(ids)}  {time.time()-t0:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["id"], r["rank"]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    short = sum(1 for p in ids if len({r["id"] for r in rows if r["id"] == p}) and
                sum(1 for r in rows if r["id"] == p) < N_SLOTS)
    print(f"[rank] 写出 {len(rows)} 行（{len(ids)} 题），不足 10 条候选的题 {short} 道")
    print(f"[rank] -> {args.out}（{time.time()-t0:.0f}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
