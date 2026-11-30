"""核实「rf29 的第 16/23 行因内环超 MAXLOOP 而不可达」这条判据。

为什么要单独核实：HANDOVER §3 的三条待定事项全压在这一条事实上 ——
  · §3-1  SAMFEO 的 2 次崩溃（seed4/题16、seed12/题23）算未解还是剔除
  · §3-3  Rfam-Taneda 分母 29 还是 27
  · p > 1 的 116 行（最大 1.78e+06）要不要从 p 的几何均值里剔除
三条都落在同样的两道题上。如果判据错了，三个结论一起错，所以不能只凭结构眼看。

做法：对每道靶标，枚举所有「由一个碱基对闭合、内部恰好再有一个碱基对」的内环
（interior loop，含 bulge），算出两侧未配对碱基数之和。ViennaRNA 的 Zuker DP 在
枚举内环时把这个和限制在 MAXLOOP（默认 30）以内，超过的内环根本不在它的
搜索空间里 —— 于是该结构不可能成为任何序列的 MFE 输出，而 eval_structure
仍然会给它打分（那就是 p > 1 的来源：分子算了一个分母里没有的状态）。

判定：只有第 16/23 行超过 30，其余 27 道都不超 → 判据成立，且与先前文献用的
27 道完全重合。
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAXLOOP = 30          # ViennaRNA 的默认值；下面会从库里读出来核对


def pair_table(s: str) -> list:
    """点括号 -> 配对表（0-based，未配对为 -1）。"""
    pt = [-1] * len(s)
    st = []
    for i, c in enumerate(s):
        if c in "([{<":
            st.append(i)
        elif c in ")]}>":
            if not st:
                raise ValueError(f"括号不匹配于位置 {i}")
            j = st.pop()
            pt[i], pt[j] = j, i
    if st:
        raise ValueError("括号不匹配：有未闭合的")
    return pt


def max_interior_loop(s: str):
    """返回 (最大内环未配对碱基数, 该内环的位置描述)。没有内环则 (0, None)。"""
    pt = pair_table(s)
    n = len(s)
    best, where = 0, None
    for i in range(n):
        j = pt[i]
        if j <= i:
            continue                      # 只从左括号看
        # 在 (i, j) 内部找「紧接着的」碱基对 (p, q)：i 右边第一个配对位置
        p = i + 1
        while p < j and pt[p] == -1:
            p += 1
        if p >= j:
            continue                      # (i,j) 闭合的是 hairpin，不是内环
        q = pt[p]
        if q <= p or q >= j:
            continue                      # 多分支（multiloop），不是内环
        # 确认 (p,q) 之后到 j 之间没有别的碱基对 —— 否则是 multiloop
        k = q + 1
        multi = False
        while k < j:
            if pt[k] != -1:
                multi = True
                break
            k += 1
        if multi:
            continue
        unpaired = (p - i - 1) + (j - q - 1)
        if unpaired > best:
            best = unpaired
            where = f"({i + 1},{j + 1}) 内嵌 ({p + 1},{q + 1})：左 {p - i - 1} + 右 {j - q - 1}"
    return best, where


def main() -> int:
    try:
        import RNA
        ml = getattr(RNA, "MAXLOOP", None)
        print(f"ViennaRNA {RNA.__version__}   RNA.MAXLOOP = {ml}")
        maxloop = int(ml) if ml else MAXLOOP
    except Exception as e:
        print(f"（读不到 RNA.MAXLOOP：{e}，用默认 {MAXLOOP}）")
        maxloop = MAXLOOP
    print()

    rows = [json.loads(l) for l in
            open(os.path.join(ROOT, "data/taneda/taneda29.jsonl"), encoding="utf-8")
            if l.strip()]
    rows27 = [json.loads(l) for l in
              open(os.path.join(ROOT, "data/taneda/taneda27.jsonl"), encoding="utf-8")
              if l.strip()]
    s27 = {r["target_structure"] if "target_structure" in r else r.get("structure")
           for r in rows27}

    print(f"{'rf29行':>7} {'L':>5} {'最大内环':>9} {'超MAXLOOP':>10} {'在27里':>7}  最大内环位置")
    over = []
    for r in rows:
        tgt = r.get("target_structure") or r.get("structure")
        rid = r["id"]
        try:
            best, where = max_interior_loop(tgt)
        except ValueError as e:
            print(f"{rid:>7} {len(tgt):>5}   解析失败：{e}")
            continue
        is_over = best > maxloop
        in27 = tgt in s27
        if is_over:
            over.append((rid, len(tgt), best, in27))
        print(f"{rid:>7} {len(tgt):>5} {best:>9} {('是' if is_over else '-'):>10} "
              f"{('是' if in27 else '**否**'):>7}  {where or '—'}")

    print()
    print("=" * 72)
    ids_over = sorted(x[0] for x in over)
    print(f"超过 MAXLOOP={maxloop} 的 rf29 行号: {ids_over}")
    not_in_27 = sorted(r["id"] for r in rows
                       if (r.get("target_structure") or r.get("structure")) not in s27)
    print(f"不在 27 道里的 rf29 行号:         {not_in_27}")

    ok = True
    if ids_over == not_in_27 == [16, 23]:
        print()
        print("✅ 判据成立：恰好第 16/23 行内环超 MAXLOOP，且恰好就是先前文献那 27 道之外的两道。")
        print("   → 这两道靶标不在 Zuker DP 的结构空间里，任何序列都不可能以它为 MFE；")
        print("     eval_structure 仍会给它打分，这就是 p > 1 的来源。")
        print("   → 分母取 27 不是为了好看，是取回与先前工作可比的那一套。")
    else:
        ok = False
        print()
        print("❌ 判据不成立 —— 两个集合不一致，HANDOVER §3 的三条结论都要重审：")
        if ids_over != [16, 23]:
            print(f"   超 MAXLOOP 的是 {ids_over}，不是 [16, 23]")
        if not_in_27 != [16, 23]:
            print(f"   27 道之外的是 {not_in_27}，不是 [16, 23]")
        if ids_over != not_in_27:
            print("   「超 MAXLOOP」与「不在 27 里」不是同一组题 —— 那两件事就没有因果关系，"
                  "27 的理由必须另找")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
