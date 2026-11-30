#!/usr/bin/env python3
"""把贪心解码（#1）的产物组装成 campaign 行，预算轴记 0。

为什么不走 lm_select.py：它的工作是「把 N 条候选各折一次、挑命中的那条」，
折叠次数就是方法的决策成本。贪心解码每题只有 1 条候选，**没有可挑的**，
所以搜索阶段一次折叠都不需要 —— 这正是 B=0 这一格的全部意义。
若走 lm_select，它会折那唯一一条并把 fold_counts 记成 1，预算轴就变成 B=1，
这一格也就不再是左端点了。

所以这里直接写行、把折叠计数全部置 0，再交给 harness/verify.py 做权威重验证
（那一次评估折叠按 spec §4 不计入 B，和所有其他格子一样）。

口径（报告里要原样写上）：
  · B=0 指**搜索**不花折叠调用。约束解码只读目标结构的配对表，不调用任何折叠。
  · 事后用 ViennaRNA 2.8.0 核对是否命中 = 测量，不计预算。
  · seed 数 = 1，且贪心解码是确定性的，所以没有 seed 方差可报（std = 0 by construction），
    这一点必须写明，不能让人以为是只跑了一个 seed 的抽样结果。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "harness"))

BENCHES = {
    "v2": "data/eterna100/eterna100_v2.jsonl",
    "v1": "data/eterna100/eterna100_v1.jsonl",
    "taneda29": "data/taneda/taneda29.jsonl",
    "archiveii": "data/archiveii/archiveii1144.jsonl",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decode", required=True)
    ap.add_argument("--bench", required=True, choices=sorted(BENCHES))
    ap.add_argument("--flavor", default="slrl")
    ap.add_argument("--gpu", default="", help="显卡型号（#15），原样记进行里")
    ap.add_argument("--decode-wall-sec", type=float, default=None,
                    help="该 benchmark 的解码墙钟（#15），整格一个数")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    meta = {}
    for ln in open(os.path.join(ROOT, BENCHES[a.bench])):
        if ln.strip():
            r = json.loads(ln)
            meta[r["id"]] = r

    seen = {}
    for ln in open(a.decode):
        ln = ln.strip()
        if not ln:
            continue
        d = json.loads(ln)
        s = (d.get("designed_sequence") or "").strip().upper()
        if not s:
            continue
        if d["id"] in seen:
            print(f"❌ id={d['id']} 在解码文件里出现多次 —— 贪心解码应当每题 1 条。"
                  f"这通常是重投导致的追加写，不能悄悄取第一条。", file=sys.stderr)
            return 9
        seen[d["id"]] = s

    missing = sorted(set(meta) - set(seen))
    if missing:
        print(f"❌ 缺 {len(missing)} 题：{missing[:20]}", file=sys.stderr)
        return 9

    # 解码时间按题分摊只是为了让每行都有数；整格的真实墙钟单独记在 decode_wall_sec_total。
    per = (a.decode_wall_sec / len(seen)) if a.decode_wall_sec else None

    rows = []
    for pid in sorted(seen):
        m = meta[pid]
        tgt = m["target_structure"]
        rows.append({
            "id": pid,
            "puzzle_name": m.get("puzzle_name") or m.get("name") or f"{a.bench}_{pid}",
            "benchmark": a.bench,
            "target_structure": tgt,
            "length": len(tgt),
            "method": "rna_design_lm",
            "variant": f"b0_greedy_{a.flavor}",
            "gen_engine": "constrained_decoding",
            "seed": 0,
            # ↓ 这一格的全部要点
            "budget": 0,
            "designed_sequence": seen[pid],
            "fold_counts": {"mfe": 0, "pf": 0, "subopt": 0},
            "fold_budget_used": 0,
            "counting": "exact_by_construction_zero",
            "n_candidates_in_block": 1,
            "stop_reason": "greedy_single_candidate",
            "censored": False,
            "protocol": "b0_greedy_no_search_folds",
            # #15：GPU 侧的量单独记，不进折叠主轴
            "gpu_model": a.gpu or None,
            "decode_wall_sec_total": a.decode_wall_sec,
            "decode_wall_sec_per_puzzle_mean": per,
            # 贪心是确定性的，seed 方差不存在（不是「只跑了一个 seed」）
            "deterministic": True,
        })

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[b0] {a.bench}: {len(rows)} 行 -> {a.out}  "
          f"（budget=0，fold_counts 全 0，gpu={a.gpu or '未记'}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
