"""「把 seed 原样交出去」能拿多少 reward —— Dr.GRPO 奖励曲线的平凡基线。

🚨 为什么必须有这条：§6.4 的 reward 里，逐轮 telescoping 的起点势能是
   log(P_MIN) = log(1e-20) ≈ -46.05，所以

       R ≈ clip(log p_final, log 1e-20, 0) - log(1e-20) + α·1[命中] - λ·C_T - β·malformed
         ≈ log p_final + 46.05 + ...

   也就是说 **R 基本就是「最终候选的 log p 加 46」**。训练日志里 R 从 +3.5 涨到 +25
   只意味着 p 从 ~1e-19 涨到 ~1e-9。而 prompt 里本来就塞了一条 seed ——
   如果 seed 自己的 p 就在 1e-9 这个量级，那条上升曲线就只是「模型学会了抄 seed」，
   和 2026-12-04 早先那个混淆是同一个形状，只是搬到了 reward 空间。

   所以：把 seed 当成最终答案，按同一个公式算 R，这就是曲线必须超过的那条线。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rna_tools as T  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_P_MIN = math.log(T.P_MIN)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="data/rl_pool_v3/train.jsonl")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--min-len", type=int, default=30)
    ap.add_argument("--max-len", type=int, default=70)
    ap.add_argument("--alpha-mfe", type=float, default=2.0)
    ap.add_argument("--out", default="results/agentic/seed_reward.json")
    a = ap.parse_args()

    import RNA
    import rnaenv
    rnaenv.pin_env()
    md = rnaenv.model_details()
    md.compute_bpp = 1          # NED 需要 bpp（作业 54160837 实测 bpp=0 时恒为 -1）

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

    Rs, ps, neds, hits = [], [], [], 0
    for r in rows:
        t = r["target_structure"]
        sd = T.seed_sequence(t)
        fc = RNA.fold_compound(sd, md)
        fc.pf()
        p = fc.pr_structure(t)
        try:
            ned = fc.ensemble_defect(t)
        except Exception:
            ned = None
        lp = max(LOG_P_MIN, math.log(p)) if p and p > 0 else LOG_P_MIN
        # 与 rl_drgrpo.episode_reward 同一个公式：seed 作为唯一候选、不调工具
        # （C_T = 0、malformed = 0），命中项由 MFE 能量判据给
        fc2 = RNA.fold_compound(sd)
        _, e_mfe = fc2.mfe()
        e_t = fc2.eval_structure(t)
        solved = abs(e_t - e_mfe) < 1e-6
        hits += solved
        R = (min(lp, 0.0) - LOG_P_MIN) + (a.alpha_mfe if solved else 0.0)
        Rs.append(R)
        ps.append(p)
        if ned is not None and 0 <= ned <= 1:
            neds.append(ned)

    n = len(Rs)
    print(f"靶标 {n} 条（{a.targets}，长度 {a.min_len}–{a.max_len}）\n")
    print(f"把 seed 直接当最终答案，按 §6.4 的公式算 R：")
    print(f"  R 均值   {statistics.mean(Rs):+8.3f}")
    print(f"  R 中位   {statistics.median(Rs):+8.3f}")
    print(f"  R 区间   [{min(Rs):+.2f}, {max(Rs):+.2f}]")
    print(f"  R 四分位 {statistics.quantiles(Rs, n=4)[0]:+.2f} / "
          f"{statistics.quantiles(Rs, n=4)[2]:+.2f}")
    print(f"  seed 命中 {hits}/{n}")
    print(f"  p(target|seed) 中位 {statistics.median(ps):.3e}")
    if neds:
        print(f"  NED 中位 {statistics.median(neds):.3f}（n={len(neds)}，bpp=1）")
    print(f"\n{'='*72}")
    print(f"读法：训练日志里的 `R=` 要**明显高于 {statistics.mean(Rs):+.1f}** 才说明")
    print(f"      模型做到了「抄 seed」以外的事。低于或等于它 = 还在抄。")

    op = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(op), exist_ok=True)
    with open(op, "w") as fh:
        json.dump({"n": n, "targets": a.targets,
                   "R_mean": statistics.mean(Rs), "R_median": statistics.median(Rs),
                   "R_min": min(Rs), "R_max": max(Rs),
                   "seed_hits": hits, "p_median": statistics.median(ps),
                   "ned_median": (statistics.median(neds) if neds else None)},
                  fh, indent=2, ensure_ascii=False)
    print(f"写了 {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
