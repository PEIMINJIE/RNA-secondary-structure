"""给 #16（LM 补预算到 B=10,000）定量：要多少 GPU 小时，以及曲线是否还在涨。

成本模型用已标定的 0.1003 ms/(候选·token)（run_lm.py 注释里那条，关掉 cuDNN SDP
后在 B200 上的实测值）。每条候选的 token 数 = 目标结构长度，所以总成本 ∝ Σ_题 L。

顺带核两件事：
  · #17 的候选池在不在盘上（decode jsonl 每条候选一行，这里数每题实际条数）
  · 各 benchmark 的 solved@N 曲线末端斜率（涨不动的就不值得补）
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEC_PER_CAND_TOKEN = 0.1003 / 1000.0

BENCH = {"v1": "data/eterna100/eterna100_v1.jsonl",
         "taneda29": "data/taneda/taneda29.jsonl",
         "archiveii": "data/archiveii/archiveii1144.jsonl",
         "v2": "data/eterna100/eterna100_v2.jsonl"}


def main():
    print("=" * 78)
    print("1) 各 benchmark 的 token 规模")
    print("=" * 78)
    print(f"{'bench':>10} {'题数':>6} {'ΣL':>10} {'平均 L':>8} {'最长':>6}")
    sums = {}
    for b, p in BENCH.items():
        rows = [json.loads(l) for l in open(os.path.join(ROOT, p)) if l.strip()]
        L = [len(r["target_structure"]) for r in rows]
        sums[b] = sum(L)
        print(f"{b:>10} {len(L):>6} {sum(L):>10} {sum(L) / len(L):>8.1f} {max(L):>6}")

    print()
    print("=" * 78)
    print("2) 现有候选池实际有多少条/题（#17：池子在不在盘上）")
    print("=" * 78)
    for b in ("v1", "taneda29", "archiveii", "v2"):
        for f in sorted(glob.glob(os.path.join(
                ROOT, f"results/campaignV2/lm/full_slrl_{b}*_decode.jsonl"))):
            if "_lm_test" in f:
                continue
            per, n = {}, 0
            for l in open(f):
                if not l.strip():
                    continue
                n += 1
                i = json.loads(l).get("id")
                per[i] = per.get(i, 0) + 1
            if per:
                v = sorted(per.values())
                print(f"  {os.path.basename(f):<44} 行 {n:>9,}  题 {len(per):>5}  "
                      f"每题候选 min {v[0]} / 中位 {v[len(v) // 2]} / max {v[-1]}")

    print()
    print("=" * 78)
    print("3) solved@N 曲线末端还在不在涨（决定 #16 值不值得）")
    print("=" * 78)
    for b in ("v1", "taneda29", "archiveii", "v2"):
        p = os.path.join(ROOT, f"results/campaignV2/lm/full_slrl_{b}_curve.json")
        if not os.path.exists(p):
            print(f"  {b}: 没有 curve 文件")
            continue
        d = json.load(open(p))
        print(f"  {b}: 顶层键 {list(d)[:10]}")
        for k, v in d.items():
            if isinstance(v, dict) and len(v) > 2:
                try:
                    pts = sorted((int(a), c) for a, c in v.items())
                except Exception:
                    print(f"     {k}: {str(v)[:160]}")
                    continue
                print(f"     {k}: " + "  ".join(f"N={a}:{c}" for a, c in pts[-6:]))
            elif isinstance(v, list) and v:
                print(f"     {k}: 末尾 {str(v[-3:])[:160]}")

    print()
    print("=" * 78)
    print("4) #16 补跑成本（单位成本来自已标定的 0.1003 ms/候选·token）")
    print("=" * 78)
    print(f"{'bench':>10} {'现有 N':>7} {'目标 N':>7} {'要补':>7} "
          f"{'GPU 小时':>10} {'4 卡墙钟':>10}")
    tot = 0.0
    for b, have, want in [("v1", 1000, 10000), ("taneda29", 1000, 10000),
                          ("archiveii", 1000, 10000)]:
        gh = (want - have) * sums[b] * SEC_PER_CAND_TOKEN / 3600.0
        tot += gh
        print(f"{b:>10} {have:>7} {want:>7} {want - have:>7} {gh:>10.1f} {gh / 4:>9.1f}h")
    print(f"{'合计':>10} {'':>7} {'':>7} {'':>7} {tot:>10.1f} {tot / 4:>9.1f}h")
    print()
    print("注：只算解码。折叠判据在 CPU 侧，另算。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
