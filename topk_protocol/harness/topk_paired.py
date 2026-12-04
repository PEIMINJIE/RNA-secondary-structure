"""方法之间的**配对**比较：逐题比 Score，做双侧精确二项（符号）检验。

为什么必须配对：所有方法跑的是同一批靶标，而**题目之间的难度差异远大于方法之间的差异**
—— Taneda27 上题间 SD 约 0.25–0.40，而前三名彼此只差 0.013。
拿「均值 ± 题间 SD」去比就是把题目难度的方差当成方法的噪声，必然得出"都分辨不出来"。
配对之后，题目难度被差分消掉。

口径与本项目 DesiRNA 那批 #10/#11 归因、以及 agentic 反馈流的归因对照一致：
配对的整数/有界量上用双侧精确二项（忽略平手），不用 mean±SD。
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os



def _log_pmf(n: int, i: int) -> float:
    """log P(X=i)，X ~ Bin(n, 0.5)。用 lgamma，不用 comb*0.5**n。

    🚨 2026-12-04 踩的坑：原来写 `math.comb(n, i) * 0.5 ** n`。n=27 时没事，
       n=1144 时 **整个检验崩掉**：math.comb(1144, 572) ≈ 1e342 超出 float 上限，
       而 0.5**1144 先下溢成 0.0，于是 int*float 在 int→float 转换处抛
       OverflowError: int too large to convert to float。
       ArchiveII 的 N=1144 正好撞上，Taneda 的 N=27 侥幸没撞 —— 典型的
       「小样本上测过就以为对」。改到对数域后 n 多大都不会溢。
    """
    return (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            - n * math.log(2.0))


def binom_two_sided_log10(k: int, n: int) -> float:
    """双侧精确二项检验（p=0.5，k 是较少的那一边），返回 **log10(p)**。

    为什么返回对数：N=1144 下 27 连胜那种情形的 p 远小于 1e-308，float 会下溢成
    0.0，表里就只能印个 0 —— 看不出是「极显著」还是「算炸了」。
    双侧口径沿用原来的「小概率法」：把所有 P(X=i) <= P(X=k) 的 i 都算进去
    （p=0.5 时与 2*P(X<=k) 等价，但对一般情形更稳妥）。
    """
    if n == 0:
        return 0.0
    obs = _log_pmf(n, k)
    terms = []
    for i in range(n + 1):
        lp = _log_pmf(n, i)
        if lp <= obs + 1e-9:          # 对数域容差，对应相对误差 ~1e-9
            terms.append(lp)
    if not terms:
        return 0.0
    mx = max(terms)
    tot = mx + math.log(sum(math.exp(t - mx) for t in terms))   # log-sum-exp
    return min(0.0, tot / math.log(10.0))


def binom_two_sided(k: int, n: int) -> float:
    """同上，但返回线性 p（下溢时给 0.0）。保留给旧调用方。"""
    lp = binom_two_sided_log10(k, n)
    return 10.0 ** lp if lp > -300.0 else 0.0


def fmt_p(lp: float) -> str:
    """把 log10(p) 印成人能读的样子，下溢也不丢信息。"""
    if lp > -300.0:
        return f"{10.0 ** lp:.4g}"
    return f"~1e{lp:.0f}"          # 已下溢：只给数量级，避免 "1e-330.9" 被误读


def holm_log10(lps: list) -> list:
    """Holm–Bonferroni 校正，在 log10 域做。方法两两比会做 C(m,2) 次检验，
    不校正会虚报显著。在对数域做是为了别在乘 (m-rank) 之前先把 p 下溢成 0。"""
    idx = sorted(range(len(lps)), key=lambda i: lps[i])
    out = [0.0] * len(lps)
    m = len(lps)
    prev = -float("inf")
    for rank, i in enumerate(idx):
        adj = min(0.0, math.log10(m - rank) + lps[i])
        prev = max(prev, adj)
        out[i] = prev
    return out
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="topk_eval.py 的 json")
    ap.add_argument("--key", default="score", choices=["score", "top1", "top5", "top10"])
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    d = json.load(open(a.input))
    oks = {m: r for m, r in d["methods"].items() if r.get("status") == "ok"}
    per = {m: {t["id"]: t[a.key] for t in r["per_target"]} for m, r in oks.items()}
    order = sorted(oks, key=lambda m: -oks[m][{"score": "final_score"}.get(a.key, a.key)]["mean"])

    L = []
    L.append(f"### 方法两两配对比较（逐题 {a.key}，{d['bench']}，N = {d['n_targets']}）\n")
    L.append("| A | B | A 更好 | B 更好 | 平手 | 平均配对差 | 精确二项 p | Holm 校正 p | 判读 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---|")

    rows, praw = [], []
    for ma, mb in itertools.combinations(order, 2):
        ids = sorted(set(per[ma]) & set(per[mb]))
        w = sum(1 for i in ids if per[ma][i] > per[mb][i])
        l = sum(1 for i in ids if per[ma][i] < per[mb][i])
        t = len(ids) - w - l
        diff = sum(per[ma][i] - per[mb][i] for i in ids) / len(ids) if ids else 0.0
        lp = binom_two_sided_log10(min(w, l), w + l)
        rows.append([ma, mb, w, l, t, diff, lp])
        praw.append(lp)
    padj = holm_log10(praw)                 # 全程在 log10 域，避免下溢

    for r, pa in zip(rows, padj):
        ma, mb, w, l, t, diff, lp = r
        sig = math.log10(0.05)              # 显著阈值也搬到 log10 域
        verdict = "**A 显著更好**" if (pa < sig and w > l) else \
                  ("**B 显著更好**" if (pa < sig and l > w) else "分辨不出")
        L.append(f"| {ma} | {mb} | {w} | {l} | {t} | {diff:+.4f} | {fmt_p(lp)} | {fmt_p(pa)} | {verdict} |")
    L.append("\n平均配对差 = 逐题 (A−B) 的均值，正值表示 A 更好。")
    L.append(f"Holm–Bonferroni 校正覆盖本表全部 {len(rows)} 次两两检验"
             "（不校正会虚报显著）。")
    L.append("\n⚠️ 符号检验只用了差的**方向**，不用大小，所以它对"
             "「A 在多数题上小胜、在少数题上大败」这种情形是保守的。"
             "平均配对差那一列就是用来看这件事的：方向与均值差符号不一致时要当心。\n")

    txt = "\n".join(L)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        open(a.out, "w", encoding="utf-8").write(txt + "\n")
        print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
