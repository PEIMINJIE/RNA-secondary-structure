"""seed 脚手架的**零模型对照**：光靠那条构造出来的起始序列能解几道？

🚨 为什么这是必须做的：2026-12-04 作业 54160183（2B + seed）里
   「turn-0 的第一条候选 16 条、MFE 命中 8 条」。但 seed 是
   「配对位 G-C/C-G 交替、未配对位 A」—— 这种序列对简单发夹**本身**就可能
   正好折成靶标。如果 seed 自己就解了 8 道，那模型的贡献是 0，
   而上面那个数看起来像是 agentic 起作用了。

   把 seed 单独跑一遍，它解掉的那部分必须从模型的功劳里扣掉。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rna_tools as T  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="data/rl_pool/dev.jsonl")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--min-len", type=int, default=30)
    ap.add_argument("--max-len", type=int, default=90)
    ap.add_argument("--out", default="results/agentic/seed_control.json")
    a = ap.parse_args()

    import rnaenv
    import verify
    rnaenv.pin_env()

    rows = []
    with open(os.path.join(ROOT, a.targets)) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            t = r["target_structure"]
            if not (a.min_len <= len(t) <= a.max_len):
                continue
            rows.append(r)
            if len(rows) >= a.limit:
                break

    print(f"{len(rows)} 个靶标（与 118/119/120 用的是同一批、同样的筛选）\n")
    print(f"{'id':>4} {'L':>4} {'对':>4} {'bpd':>5} {'命中':>5} {'p(target)':>12}")
    hit = 0
    out = []
    for r in rows:
        t = r["target_structure"]
        sd = T.seed_sequence(t)
        v = verify.verify_one(t, sd, want_umfe=False)
        hit += bool(v["mfe_hit"])
        out.append({"id": r["id"], "length": len(t), "n_pairs": r["n_pairs"],
                    "seed": sd, "mfe_hit": bool(v["mfe_hit"]),
                    "bpd": v["bp_distance"], "p": v["p_target"]})
        print(f"{r['id']:>4} {len(t):>4} {r['n_pairs']:>4} {v['bp_distance']:>5} "
              f"{'✓' if v['mfe_hit'] else '':>5} {v['p_target']:>12.3e}")

    print(f"\n{'='*64}")
    print(f"光靠 seed（零模型、零折叠预算）：MFE 命中 **{hit}/{len(rows)}**")
    # 按配对数分层
    for lo, hi in ((0, 15), (15, 30), (30, 10 ** 9)):
        sub = [o for o in out if lo <= o["n_pairs"] < hi]
        if sub:
            h = sum(1 for o in sub if o["mfe_hit"])
            print(f"  {lo}–{hi if hi < 10**9 else '∞'} 对: {h}/{len(sub)}")
    print(f"\n读法：模型在 agentic 条件下报出的命中，必须减掉这里的 {hit} 道，"
          f"剩下的才是「工具 + 反馈流」真正带来的。")

    op = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(op), exist_ok=True)
    with open(op, "w") as fh:
        json.dump({"n": len(rows), "seed_hits": hit, "rows": out}, fh,
                  indent=2, ensure_ascii=False)
    print(f"写了 {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
