"""归因对照的**配对**比较：同一批题，逐题比两支的末轮 bpd，做双侧精确二项（符号）检验。

为什么必须配对：三支跑的是同一批 20 道题，而题目之间的难度差异（bpd 从 3 到 200）
远大于分支之间的差异。非配对地比"改善率"在 n=20 下毫无分辨力 ——
实测同一条件（T=0.8、real）前后两次跑出 0.35 和 0.50。

为什么用符号检验而不是 mean±SD：配对的整数计数上，mean±SD 会低估显著性；
双侧精确二项（忽略平手）是对的口径。这与本项目 DesiRNA 那批 #10/#11 归因用的是同一套。
"""

from __future__ import annotations

import argparse
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    d = json.load(open(p))
    out = {}
    for r in d["results"]:
        b = [x["bpd"] for x in r["turns"] if "bpd" in x]
        if b:
            out[str(r["id"])] = {"first": b[0], "last": b[-1], "best": min(b), "n_turns": len(b)}
    return d["summary"], out


def binom_two_sided(k, n):
    """双侧精确二项检验，p=0.5。忽略平手后的 n。"""
    if n == 0:
        return 1.0
    def pmf(i):
        return math.comb(n, i) * 0.5 ** n
    obs = pmf(k)
    return min(1.0, sum(pmf(i) for i in range(n + 1) if pmf(i) <= obs + 1e-15))


def compare(name_a, a, name_b, b, key="last"):
    ids = sorted(set(a) & set(b))
    wins = losses = ties = 0
    diffs = []
    for i in ids:
        da, db = a[i][key], b[i][key]
        diffs.append(da - db)
        if da < db:
            wins += 1          # a 的 bpd 更小 = a 更好
        elif da > db:
            losses += 1
        else:
            ties += 1
    n = wins + losses
    p = binom_two_sided(min(wins, losses), n)
    mean = sum(diffs) / len(diffs) if diffs else 0.0
    print(f"  {name_a} vs {name_b}（{key} bpd，越小越好，共 {len(ids)} 题）")
    print(f"    {name_a} 更好 {wins} / {name_b} 更好 {losses} / 平手 {ties}")
    print(f"    平均差 {mean:+.2f} bpd    双侧精确二项 p = {p:.4f}")
    verdict = ("有差异" if p < 0.05 else "**无显著差异**")
    print(f"    → {verdict}")
    return {"a": name_a, "b": name_b, "key": key, "wins": wins, "losses": losses,
            "ties": ties, "mean_diff": round(mean, 3), "p": round(p, 5)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="runs/sft1_ablate_fb_real_T08.json")
    ap.add_argument("--shuffled", default="runs/sft1_ablate_fb_shuffled_T08.json")
    ap.add_argument("--none", default="runs/sft1_ablate_fb_none_T08.json")
    ap.add_argument("--out", default="runs/sft1_ablate_fb_paired.json")
    a = ap.parse_args()

    res = {}
    data = {}
    for nm, p in (("real", a.real), ("shuffled", a.shuffled), ("none", a.none)):
        if os.path.exists(p if os.path.isabs(p) else os.path.join(ROOT, p)):
            s, d = load(p)
            data[nm] = d
            res[nm + "_summary"] = {k: s[k] for k in
                                    ("solved", "n", "multi_turn_gain", "format_ok_rate")
                                    if k in s}
            imp = sum(1 for v in d.values() if v["last"] < v["first"])
            wor = sum(1 for v in d.values() if v["last"] > v["first"])
            print(f"{nm:9s} 解出 {s['solved']}/{s['n']}   "
                  f"bpd 改善 {imp} / 变差 {wor} / 不变 {len(d)-imp-wor}   "
                  f"（单支内部的首末比较，n={len(d)}）")
            res[nm + "_within"] = {"improved": imp, "worsened": wor,
                                   "unchanged": len(d) - imp - wor,
                                   "p_within": round(binom_two_sided(min(imp, wor), imp + wor), 5)}
    print()
    print("=== 配对比较（同一批题）===")
    cmps = []
    if "real" in data and "shuffled" in data:
        cmps.append(compare("real", data["real"], "shuffled", data["shuffled"], "last"))
        cmps.append(compare("real", data["real"], "shuffled", data["shuffled"], "best"))
    if "real" in data and "none" in data:
        cmps.append(compare("real", data["real"], "none", data["none"], "last"))
    res["paired"] = cmps
    op = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    json.dump(res, open(op, "w"), ensure_ascii=False, indent=1)
    print(f"\n-> {op}")
    print("\n判读：real 显著优于 shuffled → 模型真的在用反馈；"
          "无显著差异 → 改善只是多采样的运气，闭环没起作用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
