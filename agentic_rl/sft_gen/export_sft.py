#!/usr/bin/env python3
"""把 gen_agentic.py 的轨迹筛成 SFT 数据（messages + tools，Qwen3.5 模板可直接 apply_chat_template）。

筛选（默认）：
  - RL 口径 solved（2B tokenizer 截到 response_length 后仍然 MFE 命中靶标）；
  - 没被截断（student_response_tokens ≤ response_length），保证 SFT 学到的是 RL 里放得下的轨迹；
  - 每个 prompt 最多留 --per-prompt 条，按 reward 高 → response 短 排序。

输出每行：{"messages": [...], "tools": [...], "meta": {...}}
  - assistant 消息带 reasoning_content（thinking），tool_calls 的 arguments 是 dict（Qwen3.5 模板要求）；
  - tool 消息就是 RL 里模型看到的文本（已按 1152 字符中间截断）。

用法:
  python -I agentic_rl/sft_gen/export_sft.py agentic_rl/sft_gen/runs/pilot_high.jsonl \
      --out agentic_rl/sft_gen/runs/sft_pilot_high.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import sys


def to_sft_msgs(msgs: list[dict]) -> list[dict]:
    out = []
    for m in msgs:
        m2 = {"role": m["role"], "content": m.get("content") or ""}
        if m["role"] == "assistant":
            m2["reasoning_content"] = m.get("reasoning_content") or ""
            if m.get("tool_calls"):
                m2["tool_calls"] = [{"type": "function", "function": {
                    "name": tc["function"]["name"],
                    "arguments": json.loads(tc["function"]["arguments"] or "{}")}}
                    for tc in m["tool_calls"]]
        out.append(m2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-prompt", type=int, default=2)
    ap.add_argument("--min-reward", type=float, default=0.0, help="reward_rl.score 下限（solved 之外再卡 p）")
    ap.add_argument("--allow-truncated", action="store_true")
    a = ap.parse_args()

    by_idx = collections.defaultdict(list)
    n_in = 0
    for f in a.files:
        for line in open(f):
            if not line.strip():
                continue
            n_in += 1
            r = json.loads(line)
            if r["reward_rl"]["solved"] <= 0 or r["reward_rl"]["score"] < a.min_reward:
                continue
            if r["student_truncated"] and not a.allow_truncated:
                continue
            by_idx[r["index"]].append(r)

    n_out = 0
    with open(a.out, "w") as fh:
        for idx, rs in by_idx.items():
            rs.sort(key=lambda r: (-r["reward_rl"]["score"], r["student_response_tokens"]))
            for r in rs[:a.per_prompt]:
                fh.write(json.dumps({
                    "messages": to_sft_msgs(r["messages"]), "tools": r["tools"],
                    "meta": {"index": idx, "sample": r["sample"], "target": r["target"],
                             "length": r["length"], "rfam_acc": r["rfam_acc"],
                             "reward": r["reward_rl"]["score"],
                             "student_response_tokens": r["student_response_tokens"],
                             "n_assistant_turns": r["n_assistant_turns"],
                             "termination": r["termination"], "gen_cfg": r["gen_cfg"]},
                }, ensure_ascii=False) + "\n")
                n_out += 1
    print(f"读入 {n_in} 条轨迹 → 合格 prompt {len(by_idx)} 个 → 写出 {n_out} 条 SFT 样本 → {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
