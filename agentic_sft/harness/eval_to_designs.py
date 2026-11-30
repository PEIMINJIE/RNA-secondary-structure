"""把 infer_sft.py 的闭环结果导出成 verify.py 能吃的 designs.jsonl。

为什么要这一步（handoff §7.1）：
  「统一验证器（和生成侧完全分开的一套代码）」。
  `infer_sft.py` 里的折叠判定和 `gen_sft.py` 共用 `rnaenv` / `render_sft` ——
  同一套代码既产数据又判对错，不满足 §7.1 的独立性要求。
  本项目已有的 `harness/verify.py` 是所有 baseline 数字的独立重验证路径
  （"不信上游自己的输出"），让闭环结果也过它一遍，解出判定才算站得住。

导出的是**每道题最后一轮的序列**，以及（可选）该题所有轮的序列（--all-turns），
后者用来独立核对"闭环有没有在改进"这件事，而不是只信 infer 自己报的 bpd。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True, help="infer_sft.py 的输出 json")
    ap.add_argument("--out", required=True, help="designs.jsonl")
    ap.add_argument("--all-turns", action="store_true",
                    help="导出每一轮（默认只导每题最后一轮有效序列）")
    a = ap.parse_args()

    d = json.load(open(a.inp if os.path.isabs(a.inp) else os.path.join(ROOT, a.inp)))
    rows = []
    for r in d["results"]:
        # infer_sft 没有把序列本身存进 turns（只存诊断），所以这里只能用
        # solved 的那一轮；未解出的题没有可导出的序列 —— 如实记为缺失，
        # 不要拿 raw_head 去猜。
        seqs = r.get("sequences") or []
        if not seqs:
            continue
        pick = seqs if a.all_turns else seqs[-1:]
        for i, s in enumerate(pick):
            rows.append({"id": f"{r['id']}_t{i}" if a.all_turns else r["id"],
                         "name": r.get("name"),
                         "target_structure": r["target"],
                         "designed_sequence": s,
                         "turn": i, "bench": d["summary"]["bench"]})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"导出 {len(rows)} 条 -> {a.out}")
    if not rows:
        print("⚠️ 0 条：infer 结果里没有任何可导出的序列（要么全没解出，"
              "要么跑的是未加 --keep-sequences 的旧版 infer_sft.py）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
