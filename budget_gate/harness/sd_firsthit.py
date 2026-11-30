#!/usr/bin/env python3
"""baseline_fix_spec #8：从 SamplingDesign 的 stdout 里取**每步**的候选，
按 ViennaRNA 判据找首次命中步，并把折叠成本按首次命中口径（#19）算出来。

为什么这样做，而不是按 spec #7 加预算闸
-------------------------------------------------------------------------------
#7 的方案是「达到上限时置 running = false，让主循环自然退出」。实测（作业 53307873）
否掉了这个方案：SamplingDesign 每步固定折 2,501 次（sample_size=2500 条样本 + 1 条
x*），所以闸放在步边界时，B=10,000 下的超额上界是 2,501/10,000 = **25%**。
把闸塞进采样循环也不行 —— 那一步的梯度就建立在不完整的样本上，或者得让
LinearPartition::parse() 返回垃圾值。

正确做法和 LM 那边 #17 完全一样：**不要闸，保留轨迹，事后对任意 B 读取。**
每步的 stdout 里本来就有该步的最优候选，我在 #6 里又加了累计折叠数（`CNT:` 行），
于是「预算 B 下这个方法能拿到什么」= 累计折叠 ≤ B 的最后一步的最优候选。
一次跑覆盖所有预算，零行为改动，零超额。

预算口径（必须和 LM 一致）
-------------------------------------------------------------------------------
LM 的 B = 候选数 = 用于**选择**的折叠调用数。所以这里我们自己为了比对靶标而做的
折叠也要计进预算，不能只算方法内部的折叠：

    总折叠(步 k) = 内部 pf(累计) + 内部 mfe(累计) + 我们的选择折叠(累计)

`--best_k 1` 时每步的候选是 {x*, 该步最优样本} 两条 → 每步 2 次选择折叠，
相对 2,501 次内部折叠可忽略。调大 best_k 会线性加这一项，调用方自己权衡。

用法
-------------------------------------------------------------------------------
    python -I harness/sd_firsthit.py --stdout <日志> --target "<结构>" \
        [--budgets 100,1000,10000,100000] [--out rec.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import RNA  # noqa: E402

import rnaenv  # noqa: E402  —— 统一 ViennaRNA 模型参数（Turner2004 / 37°C / dangles=2）

CNT_RE = re.compile(r"^CNT: step=(\d+) pf=(\d+) mfe=(\d+)")
STEP_RE = re.compile(r"^step:\s*(\d+),")
XSTAR_RE = re.compile(r"^max-probability solution:\s+([ACGU]+)\s")
SEQ_RE = re.compile(r"^([ACGU]+)\s")


def parse_stdout(path: str) -> list[dict]:
    """把 SamplingDesign 的 stdout 切成每步一条记录。

    每步的输出顺序（src/main.cpp:786-830）：
        step: k, ...                     ← 步开始
        CNT: step=k pf=N mfe=M           ← #6 插桩加的
        max-probability solution: <seq> <val>
        distribution entropy: ...
        KL divergence: ...
        [boxplot: ...]                   ← 只在 --boxplot 下
        best samples
        <seq> <val>   × best_k
    """
    steps: list[dict] = []
    cur: dict | None = None
    in_best = False
    for ln in open(path, errors="replace"):
        m = STEP_RE.match(ln)
        if m:
            cur = {"step": int(m.group(1)), "pf": None, "mfe": None,
                   "xstar": None, "best": []}
            steps.append(cur)
            in_best = False
            continue
        if cur is None:
            continue
        m = CNT_RE.match(ln)
        if m:
            cur["pf"], cur["mfe"] = int(m.group(2)), int(m.group(3))
            continue
        m = XSTAR_RE.match(ln)
        if m:
            cur["xstar"] = m.group(1)
            continue
        if ln.startswith("best samples"):
            in_best = True
            continue
        if in_best:
            m = SEQ_RE.match(ln)
            if m:
                cur["best"].append(m.group(1))
            else:
                in_best = False
    return steps


def mfe_hit(target: str, seq: str) -> bool:
    """便宜的命中判据：只折一次 MFE，不算配分函数。

    判据与 harness/verify.py:143 完全一致（|E(target) − E_mfe| < 1e-6），
    即「目标结构落在 MFE 能量上」。权威记录仍由 verify_one 出，这里只用来定位
    首次命中步 —— 和 LM 那边 lm_curve.py 便宜扫描 + verify.py 权威复核的两段式一样。
    """
    if not seq or len(seq) != len(target):
        return False
    fc = RNA.fold_compound(seq)
    _, e_mfe = fc.mfe()
    return abs(fc.eval_structure(target) - e_mfe) < 1e-6


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stdout", required=True, help="SamplingDesign 的 stdout 文件")
    ap.add_argument("--target", required=True, help="靶标二级结构")
    ap.add_argument("--budgets", default="100,1000,10000,100000",
                    help="要读的预算点，逗号分隔")
    ap.add_argument("--out", default=None, help="写 json 记录")
    a = ap.parse_args(argv)

    # 必须显式钉死能量模型。rnaenv.py:3「所有验证都必须经过 pin_env()」——
    # 光 import 不生效，verify.py:220 也是在 main 里调的。
    rnaenv.pin_env()

    target = a.target.strip()
    steps = parse_stdout(a.stdout)
    if not steps:
        print("❌ 没从 stdout 里解析出任何步", file=sys.stderr)
        return 2
    missing = [s["step"] for s in steps if s["pf"] is None]
    if missing:
        print(f"❌ {len(missing)} 步没有 CNT: 行（例 {missing[:5]}）—— "
              f"这份 stdout 不是插桩版 bin/main_cnt 跑的，无法算折叠成本", file=sys.stderr)
        return 3

    print(f"靶标 L={len(target)}，解析到 {len(steps)} 步，"
          f"每步候选 {len(steps[0]['best'])} 条 best + 1 条 x*")
    print()

    # 逐步扫描，累计我们自己的选择折叠数
    sel_folds = 0
    first = None
    rows = []
    for s in steps:
        cands = ([s["xstar"]] if s["xstar"] else []) + s["best"]
        cands = [c for c in dict.fromkeys(cands)]  # 去重但保序
        hit_seq = None
        for c in cands:
            sel_folds += 1
            if mfe_hit(target, c):
                hit_seq = c
                break
        total = s["pf"] + s["mfe"] + sel_folds
        rows.append({"step": s["step"], "pf": s["pf"], "mfe": s["mfe"],
                     "sel_folds": sel_folds, "total_folds": total,
                     "hit": hit_seq is not None, "hit_seq": hit_seq})
        if hit_seq and first is None:
            first = rows[-1]
            break   # 首次命中即停 —— #19 的成本口径就是首次命中

    print(f"  {'步':>5} {'内部 pf':>10} {'选择折叠':>9} {'总折叠':>10}  命中")
    for r in rows[-min(len(rows), 12):]:
        print(f"  {r['step']:>5} {r['pf']:>10,} {r['sel_folds']:>9,} "
              f"{r['total_folds']:>10,}  {'✅' if r['hit'] else '—'}")
    print()

    rec: dict = {"target_length": len(target), "n_steps_parsed": len(steps),
                 "best_k_seen": len(steps[0]["best"]),
                 "first_hit": None, "budget_table": []}

    if first is None:
        print(f"  在解析到的 {len(steps)} 步内**没有命中**。"
              f"最后一步总折叠 {rows[-1]['total_folds']:,}。")
    else:
        print(f"  ✅ 首次命中在第 {first['step']} 步，"
              f"总折叠 **{first['total_folds']:,}** 次"
              f"（内部 {first['pf']:,} + 选择 {first['sel_folds']:,}）")
        # 权威复核：只对这一条跑完整 verify_one
        from verify import verify_one
        v = verify_one(target, first["hit_seq"])
        print(f"     权威复核: MFE {v['mfe_hit']}  uMFE {v['umfe_hit']}  "
              f"p={v.get('p_target')}")
        rec["first_hit"] = {**first, "verified": v}

    # 任意 B 下「这个方法能拿到什么」= 总折叠 ≤ B 的最后一步
    print()
    print("  预算读表（总折叠 ≤ B 的最后一步）：")
    for B in [int(x) for x in a.budgets.split(",") if x.strip()]:
        ok = [r for r in rows if r["total_folds"] <= B]
        if not ok:
            # 连一步都走不完 —— 这正是 §D-2 说的「预算低于它的地板」
            need = rows[0]["total_folds"]
            print(f"    B={B:>7,}: **一步都走不完**（第 0 步就要 {need:,} 次折叠）")
            rec["budget_table"].append({"B": B, "steps_affordable": 0,
                                        "solved": False, "floor_folds": need})
            continue
        last = ok[-1]
        solved = any(r["hit"] for r in ok)
        print(f"    B={B:>7,}: 走到第 {last['step']} 步"
              f"（{last['total_folds']:,} 次），命中 {'✅' if solved else '—'}")
        rec["budget_table"].append({"B": B, "steps_affordable": last["step"] + 1,
                                    "folds_used": last["total_folds"], "solved": solved})

    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rec, fh, indent=2)
        print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
