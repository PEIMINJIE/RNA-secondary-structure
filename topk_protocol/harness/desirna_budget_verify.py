"""独立核验 DesiRNA 更正后的折叠预算列 —— **不走 topk_eval.py**。

为什么要另写一份：那一列的值是我改过 `topk_eval.py` 之后重算出来的，
用同一份代码去验等于自证。这里用自己的加载器、按表里那一列的**定义**
（每题 = 10 个 seed 的 `fold_budget_shared` 之和；列值 = 各题的中位数）
重算一遍，再和 json 对照。

同时回答两个必须披露的问题：
  1. 有多少条记录**没有** `fold_budget_shared`（ArchiveII 的字段是混用的，
     所以它的 10,340 只能作为**下界**报出，不能当精确值）；
  2. 解出 / 未解出两组各自的取值，确认「解出约 60、未解出撞 9,580 闸」这个画像。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_FILES = {
    "v1": "data/eterna100/eterna100_v1.jsonl",
    "v2": "data/eterna100/eterna100_v2.jsonl",
    "taneda29": "data/taneda/taneda29.jsonl",
    "archiveii": "data/archiveii/archiveii1144.jsonl",
}
RUN = "results/campaignV2/desirna_{b}_B10000_fix12"
CHUNK_RE = re.compile(r"^seed(\d+)_chunk\d+\.jsonl$")
# 🚨 目录范围必须和 topk_eval 一致：base **加上**所有 `_s<数字>` 补跑目录。
#    第一版只读了 base，于是 v1/v2 只拿到 8 个 seed（缺 _s89）、
#    archiveii 每题只拿到 1 条（缺 _s19 的 1031 个文件），四个 benchmark 全报不一致。
#    那是核验脚本的缺陷，不是被核验的数有问题。
#    `_dr2probe` / `_repro_s1c22` 这类探针目录**不**算（和 topk_eval 的 NEW_WAVE_RE 一致）。
WAVE_RE = re.compile(r"_s\d+$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default="results/topk/out/desirna_budget_verify.json")
    a = ap.parse_args()
    seeds = list(range(a.seeds))
    report = {}

    for b, bf in BENCH_FILES.items():
        # 该 benchmark 的题号
        tids = []
        with open(os.path.join(ROOT, bf)) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    tids.append(json.loads(line)["id"])
        # 协议剔除的题号必须照剔，否则中位数的分母不同（taneda29 剔 id 16/23 → N=27）
        jp0 = os.path.join(ROOT, f"results/topk/out/{b}.json")
        excl = set()
        if os.path.exists(jp0):
            excl = set(json.load(open(jp0)).get("excluded_ids") or [])
        if excl:
            tids = [t for t in tids if t not in excl]
            print(f"  （{b}: 按协议剔除 {sorted(excl)} → N={len(tids)}）")
        base = os.path.join(ROOT, RUN.format(b=b))
        dirs = [base] + sorted(x for x in glob.glob(base + "_s*")
                               if os.path.isdir(x) and WAVE_RE.search(os.path.basename(x)))
        dirs = [x for x in dirs if os.path.isdir(x)]
        if not dirs:
            print(f"{b}: 缺运行目录"); continue

        # (seed, id) -> 记录；同一格多份时保留最后一个（和 topk_eval 的 variant
        # 优先级不同，所以若两边数不一致要先怀疑这里，不要直接改数）
        rec = {}
        n_rows = 0
        for d in dirs:                       # 后面的目录覆盖前面的（补跑优先）
            for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
                m = CHUNK_RE.match(os.path.basename(p))
                if not m:
                    continue
                sd = int(m.group(1))
                with open(p) as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        r = json.loads(line); n_rows += 1
                        rec[(sd, r["id"])] = r

        per_target, miss_shared, n_slots = [], 0, 0
        solved_vals, unsolved_vals = [], []
        for t in tids:
            tot = 0
            for s in seeds:
                r = rec.get((s, t))
                if r is None:
                    continue
                n_slots += 1
                sh = r.get("fold_budget_shared")
                if sh is None:
                    miss_shared += 1
                    tot += r.get("fold_budget_used") or 0
                else:
                    tot += sh
                    (solved_vals if r.get("gen_solved") else unsolved_vals).append(sh)
            per_target.append(tot)

        med = st.median(per_target) if per_target else 0
        # 与 json 对照
        jp = os.path.join(ROOT, f"results/topk/out/{b}.json")
        jm = None
        if os.path.exists(jp):
            jm = json.load(open(jp))["methods"].get("desirna", {}) \
                   .get("fold_budget_used_median_per_target")
        ok = (jm is not None and abs(med - jm) < 1e-6)
        print(f"\n=== {b} ===")
        print(f"  题数 {len(tids)}，目录 {len(dirs)} 个，读到记录 {n_rows}，填上的格 {n_slots}")
        print(f"  独立重算的中位/题 = {med:,.0f}")
        print(f"  topk_eval 报的     = {jm if jm is None else f'{jm:,.0f}'}"
              f"   → {'✅ 一致' if ok else '❌ 不一致'}")
        print(f"  缺 shared 的格 = {miss_shared}/{n_slots}"
              f"（{miss_shared/max(1,n_slots):.1%}）"
              + ("  ← 这部分用了会漏计的 used，所以该列是**下界**" if miss_shared else ""))
        if solved_vals:
            print(f"  解出的 shared : 中位 {st.median(solved_vals):,.0f}  "
                  f"min {min(solved_vals):,}  max {max(solved_vals):,}  n={len(solved_vals)}")
        if unsolved_vals:
            print(f"  未解的 shared : 中位 {st.median(unsolved_vals):,.0f}  "
                  f"min {min(unsolved_vals):,}  max {max(unsolved_vals):,}  n={len(unsolved_vals)}"
                  + ("  ← 全部同值 = 撞预算闸" if len(set(unsolved_vals)) == 1 else ""))
        report[b] = {"median_recomputed": med, "median_in_json": jm, "match": ok,
                     "n_targets": len(tids), "n_slots": n_slots,
                     "missing_shared_slots": miss_shared,
                     "solved_median": (st.median(solved_vals) if solved_vals else None),
                     "unsolved_median": (st.median(unsolved_vals) if unsolved_vals else None),
                     "unsolved_all_same": (len(set(unsolved_vals)) == 1 if unsolved_vals else None)}

    print(f"\n{'='*70}")
    bad = [b for b, r in report.items() if not r["match"]]
    lb = [b for b, r in report.items() if r["missing_shared_slots"]]
    if bad:
        print(f"❌ 这些 benchmark 两边不一致，**先别推**：{bad}")
    else:
        print("✅ 四个 benchmark 的更正值都与独立重算一致")
    if lb:
        print(f"⚠️ 这些 benchmark 有格缺 shared，列值只能作为**下界**：{lb}")
    op = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(op), exist_ok=True)
    with open(op, "w") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"写了 {op}")
    return 3 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
