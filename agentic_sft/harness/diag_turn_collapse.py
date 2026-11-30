"""诊断：多轮闭环没有增益，是**贪心解码坍缩**还是**真的无视 `<fold>` 反馈**？

两者的处理方式完全不同：
  * 坍缩（每轮逐字节吐同一条序列）→ 解码问题。加温度 / 加重复惩罚 / 约束解码就能动，
    不说明模型没学到反馈。
  * 反馈无效（序列每轮都变，但 bpd 不往下走）→ 真的没学会用诊断，
    那就是 handoff §5.2 的 on-policy 轮和 §6 的 RL 必须补上的理由。

判据（逐题统计）：
  identical  : 各轮序列**逐字节相同**的题数 → 坍缩的直接证据
  moved      : bpd 跨轮发生过变化的题数
  improved   : 最后一轮 bpd < 第一轮的题数
  worsened   : 最后一轮 bpd > 第一轮的题数
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def one(path: str):
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    s = d["summary"]
    n = ident = moved = imp = wors = 0
    first_last = []
    for r in d["results"]:
        sq = r.get("sequences") or []
        b = [x["bpd"] for x in r["turns"] if "bpd" in x]
        if len(b) < 2:
            continue
        n += 1
        if len(sq) > 1 and len(set(sq)) == 1:
            ident += 1
        if len(set(b)) > 1:
            moved += 1
        if b[-1] < b[0]:
            imp += 1
        elif b[-1] > b[0]:
            wors += 1
        first_last.append((b[0], b[-1]))
    return {
        "file": os.path.basename(p),
        "temperature": s.get("provenance", {}).get("temperature"),
        "lenient": s.get("lenient"),
        "solved": f"{s['solved']}/{s['n']}",
        "turn0": s["solved_turn0"],
        "multi_turn_gain": s["multi_turn_gain"],
        "format_ok_rate": s["format_ok_rate"],
        "multi_turn_puzzles": n,
        "identical_seq_all_turns": ident,
        "bpd_moved": moved,
        "bpd_improved": imp,
        "bpd_worsened": wors,
        "first_last_bpd_sample": first_last[:8],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", default=[
        "runs/sft1_eval_v1_20_strict.json",
        "runs/sft1_eval_v1_20_temp08.json",
        "runs/sft1_eval_v1_20_temp10.json",
    ])
    a = ap.parse_args()
    rows = [r for r in (one(f) for f in a.files) if r]
    if not rows:
        print("没有可读的评测结果文件")
        return 1
    for r in rows:
        print("=" * 72)
        for k, v in r.items():
            print(f"  {k:26s} {v}")
    print("=" * 72)
    print("判读：")
    for r in rows:
        n = max(1, r["multi_turn_puzzles"])
        if r["identical_seq_all_turns"] / n > 0.8:
            verdict = "逐轮完全重复 → **解码坍缩**占主导"
        elif r["bpd_moved"] / n > 0.5 and r["bpd_improved"] <= r["bpd_worsened"]:
            verdict = "序列在变但 bpd 不改善 → **反馈没学会**（§5.2 的 on-policy 轮必需）"
        elif r["bpd_improved"] > r["bpd_worsened"]:
            verdict = "bpd 在改善 → 闭环部分有效"
        else:
            verdict = "不确定，样本太少"
        print(f"  T={r['temperature']}: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
