#!/usr/bin/env python3
"""把「平凡脚手架自己就能解掉」的靶标从池子里过滤掉。

## 为什么必须有这一步

`REPORT_agentic_rl.md` §7.9 的零模型对照钉死过这件事：不过滤的话，
`seed_sequence()`（O(L)、零折叠、配对位填 G-C/C-G 交替）自己就 MFE 命中大半靶标，
于是
  (i) 模型的最优策略是**把脚手架原样抄回来** —— 2B/9B 的实测净贡献都是空集，
      命中的全部是逐字节复述 seed；
  (ii) 组内 reward 全同，DAPO 的 Dynamic Sampling 把整组丢掉，训练没有信号；
  (iii) 在这个池上报的任何分数都会高估真实能力。
当时的 `rl_pool_v2/v3` 用 `make_rl_pool.py --drop-seed-solvable` 修掉了，过滤后
`seed 命中 train 0/400、dev 0/192`。

Rfam 天然序列池（2026-12-05 建）**漏了这个闸**：实测 600 条抽样里 64.2% 脚手架自解
（30–70 nt 段高达 78%）。这个脚本是后置补上，不用重建整池。

## 顺带拦下 p>1 的病例

§7.9(b)：seed 的 poly-GC 长茎会造成共最优结构数天文量级，`pr_structure` 曾返回
p = 8.62 > 1。这类靶标单独计一类（`seed_p_pathological`），也一并丢掉 ——
它们在 reward 的 log p 项上没有意义。

## 判据

与 `verify.py` 的 `mfe_hit` 一致：**靶标处在 MFE 能量上**（能量相等），
不是「MFE 结构串等于靶标串」—— 共最优时串可以不同而能量相同。

用法:
  python filter_seed_solvable.py --pool ../data/rl_pool_rfam --out ../data/rl_pool_rfam_hard -j 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rna_tools as T          # noqa: E402
import rnaenv                  # noqa: E402

LOG_P_MIN = math.log(1e-20)


def _init():
    rnaenv.pin_env()


def classify(rec: dict) -> dict:
    """返回 {id, seed_solves, seed_logp, verdict}。每条花 1 次 mfe + 1 次 pf。"""
    import RNA
    md = rnaenv.model_details()
    tgt = rec["target_structure"]
    seed = T.seed_sequence(tgt)

    fc = RNA.fold_compound(seed, md)
    _struct, e_mfe = fc.mfe()
    solves = abs(fc.eval_structure(tgt) - e_mfe) < 1e-6      # mfe_hit 判据

    fc2 = RNA.fold_compound(seed, md)
    fc2.pf()
    p = fc2.pr_structure(tgt)
    patho = not (p is not None and 0.0 <= p <= 1.0)          # §7.9(b) 的 p>1 病例
    lp = max(LOG_P_MIN, math.log(p)) if (p and 0 < p <= 1.0) else LOG_P_MIN

    verdict = "seed_p_pathological" if patho else ("seed_solvable" if solves else "keep")
    return {"id": rec["id"], "seed_solves": bool(solves), "seed_logp": float(lp),
            "seed_p": (float(p) if p is not None else None), "verdict": verdict}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-j", "--jobs", type=int, default=0, help="0 = 用满所有核")
    ap.add_argument("--keep-stats", action="store_true", help="把 seed_logp 写进保留的记录里")
    a = ap.parse_args()
    jobs = a.jobs or os.cpu_count() or 1
    os.makedirs(a.out, exist_ok=True)
    rnaenv.pin_env()

    summary = {}
    for split in ("train", "dev"):
        src = os.path.join(a.pool, f"{split}.jsonl")
        rows = [json.loads(line) for line in open(src) if line.strip()]
        with ProcessPoolExecutor(jobs, initializer=_init) as ex:
            verds = list(ex.map(classify, rows, chunksize=16))

        counts = {"keep": 0, "seed_solvable": 0, "seed_p_pathological": 0}
        kept = []
        for rec, v in zip(rows, verds):
            counts[v["verdict"]] += 1
            if v["verdict"] == "keep":
                if a.keep_stats:
                    rec["seed_logp"] = v["seed_logp"]
                    rec["seed_solves"] = False
                kept.append(rec)

        with open(os.path.join(a.out, f"{split}.jsonl"), "w") as fh:
            for rec in kept:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with open(os.path.join(a.out, f"{split}_seed_verdicts.jsonl"), "w") as fh:
            for v in verds:
                fh.write(json.dumps(v, ensure_ascii=False) + "\n")

        n = len(rows)
        print(f"{split}: {n:,} → 保留 {len(kept):,} ({100*len(kept)/n:.1f}%) | "
              f"脚手架自解丢掉 {counts['seed_solvable']:,} ({100*counts['seed_solvable']/n:.1f}%) | "
              f"p>1 病例丢掉 {counts['seed_p_pathological']:,}")
        if kept:
            L = sorted(r["length"] for r in kept)
            print(f"       保留的长度: min {L[0]} 中位 {L[len(L)//2]} max {L[-1]}")
        summary[split] = {"n_in": n, "n_kept": len(kept), **counts}

    prov = {"source_pool": os.path.abspath(a.pool),
            "criterion": "mfe_hit (energy equality), same as verify.py",
            "why": "REPORT_agentic_rl.md §7.9: 不过滤则最优策略是复述脚手架，组内无方差",
            "env": rnaenv.provenance(), "splits": summary}
    with open(os.path.join(a.out, "seed_filter_provenance.json"), "w") as fh:
        json.dump(prov, fh, ensure_ascii=False, indent=2)
    print(f"→ {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
