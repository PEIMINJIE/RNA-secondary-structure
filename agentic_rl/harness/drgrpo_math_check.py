"""四项修正的**数学**自测（要求 ④）—— 不碰模型、不碰 GPU。

为什么值得单独测：Dr.GRPO 和 DAPO 的这四项都属于「写错了也能正常训练、
只是悄悄退回原版 GRPO」的改动。loss 曲线上看不出来，日志里也不会报错。
所以每一项都在这里用写死的数算一遍，断言它确实是那一项。
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LOG_P_MIN = math.log(1e-20)


def main() -> int:
    # 刻意**不**依赖 torch：这几项都是标量/向量算术，纯 Python 就能验，
    # 于是它可以在任何 env 里跑（第一版 import torch，在 rnad_eval 里直接 ModuleNotFound）。
    ok = []

    # ---- Dr.GRPO 修正①：advantage 只减均值，不除组内 std
    R = [3.0, 1.0, 1.0, 1.0]
    mu = sum(R) / len(R)
    a_dr = [r - mu for r in R]
    var = sum((r - mu) ** 2 for r in R) / (len(R) - 1)
    sd = math.sqrt(var)
    a_gr = [(r - mu) / sd for r in R]
    ok.append(("Dr.GRPO 的 A 不除 std（和为 0，最好那条 +1.5）",
               abs(sum(a_dr)) < 1e-9 and abs(a_dr[0] - 1.5) < 1e-9))
    # 🚨 这条断言第一版写错了：原来写的是「/std 会把 A 放大」，
    #    但 R=[3,1,1,1] 恰好 sd=1.0，两边都是 1.500，断言失败。
    #    放大/缩小取决于具体的 R，**不是** /std 的性质。
    #    /std 真正的病是**尺度不变**：组内奖励差 1e-6 和差 10 给出同样大的梯度。
    eps_small, eps_big = 1e-6, 10.0
    def adv(R, std):
        mu = sum(R) / len(R)
        if not std:
            return [r - mu for r in R]
        v = sum((r - mu) ** 2 for r in R) / (len(R) - 1)
        sd = math.sqrt(v) or 1.0
        return [(r - mu) / sd for r in R]
    a_s_gr, a_b_gr = adv([1, 1, 1, 1 + eps_small], True), adv([1, 1, 1, 1 + eps_big], True)
    a_s_dr, a_b_dr = adv([1, 1, 1, 1 + eps_small], False), adv([1, 1, 1, 1 + eps_big], False)
    ok.append((f"原版 GRPO 尺度不变：奖励差 {eps_small:g} 和差 {eps_big:g} 的两组，"
               f"最好那条的 A 都是 {a_b_gr[3]:.4f} —— 组内差多少被整条抹掉",
               abs(a_s_gr[3] - a_b_gr[3]) < 1e-9))
    ok.append((f"Dr.GRPO 保留量级：同两组的 A 是 {a_s_dr[3]:.3e} 和 {a_b_dr[3]:.3f}，"
               f"相差 {a_b_dr[3]/a_s_dr[3]:.0e} 倍 → 真实差别进了梯度",
               a_b_dr[3] / a_s_dr[3] > 1e5))
    R2 = [2.0, 2.0, 2.0]
    mu2 = sum(R2) / len(R2)
    var2 = sum((r - mu2) ** 2 for r in R2) / (len(R2) - 1)
    ok.append(("全同组的 std = 0 → 原版 GRPO 在这里 0/0；"
               "DAPO 的 Dynamic Sampling 治的就是这个病根", var2 == 0.0))

    # ---- Dr.GRPO 修正②：常数 normalizer 去长度偏置
    # 两条样本，逐 token 的 pg 完全相同，只有长度不同（4 vs 20）。
    n_s, n_l = 4, 20                 # 两条样本的长度
    pg_s, pg_l = float(n_s), float(n_l)   # 逐 token 的 pg 都是 1 → 和 = 长度
    const, mb = 100.0, float(n_s + n_l)
    l_const = (pg_s / const + pg_l / const) / 2
    w_s_const = (pg_s / const / 2) / l_const
    l_seq = (pg_s / n_s + pg_l / n_l) / 2
    w_s_seq = (pg_s / n_s / 2) / l_seq
    l_tok = pg_s / mb + pg_l / mb
    w_s_tok = (pg_s / mb) / l_tok
    ok.append((f"const normalizer：短样本占 loss 的 {w_s_const:.4f} = token 占比 4/24",
               abs(w_s_const - n_s / (n_s + n_l)) < 1e-9))
    ok.append((f"token-mean：同样是 {w_s_tok:.4f}",
               abs(w_s_tok - n_s / (n_s + n_l)) < 1e-9))
    ok.append((f"seq-mean（原版）：短样本被抬到 {w_s_seq:.4f} —— 这就是长度偏置",
               abs(w_s_seq - 0.5) < 1e-9))

    # ---- DAPO Clip-Higher：上下界必须不对称
    lo, hi = 0.2, 0.28
    clamp = lambda x: min(max(x, 1 - lo), 1 + hi)
    ok.append((f"下界 {clamp(0.75):.2f} 生效", abs(clamp(0.75) - 0.8) < 1e-9))
    ok.append((f"上界 {clamp(1.35):.2f} 生效（不是对称的 1.20）—— 这一项防熵崩塌",
               abs(clamp(1.35) - 1.28) < 1e-9))

    # ---- §6.4 reward：telescoping 之和严格等于终局改进量
    lps = [-16.183, -4.644, -2.716, -0.4335]          # handoff §6.4 的真实轨迹
    rs = [min(b, 0.0) - min(a, 0.0) for a, b in zip(lps[:-1], lps[1:])]
    ok.append((f"Σr_t = {sum(rs):+.3f} = log p_final − log p_init "
               f"= {lps[-1] - lps[0]:+.3f}（potential-based shaping，不引入偏差）",
               abs(sum(rs) - (lps[-1] - lps[0])) < 1e-9))
    ok.append((f"第一次修复拿到最大的那份奖励（{rs[0]:+.3f} vs {rs[1]:+.3f}/{rs[2]:+.3f}）"
               "→ credit 落在「哪一步修复有价值」上",
               rs[0] > rs[1] and rs[0] > rs[2]))
    raw = math.log(1e-300)
    ok.append(("log p 被裁到 log(1e-20)：一轮灾难性失败不能主导整条轨迹",
               max(LOG_P_MIN, raw) == LOG_P_MIN))

    # ---- 成本项的量级：λ 不能把终局奖励压掉
    lam, alpha = 0.02, 2.0
    ok.append((f"λ={lam} 时，花满 30 mfe-等效扣 {lam*30:.2f}，"
               f"仍小于命中奖励 {alpha}（否则策略学会「不作为」）", lam * 30 < alpha))

    bad = [n for n, v in ok if not v]
    for n, v in ok:
        print(("  ✅ " if v else "  ❌ ") + n)
    print()
    if bad:
        print(f"❌ {len(bad)} 项没过")
        return 3
    print("✅ 四项修正的数学全部核对通过：A 不除 std / 常数 normalizer 去长度偏置 / "
          "Clip-Higher 不对称 / telescoping 无偏且已裁剪")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
