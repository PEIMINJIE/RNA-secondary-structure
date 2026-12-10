#!/usr/bin/env python3
"""从 harness/rna_tools.py 的 tool_schemas() 生成 verl 的 tool_config.yaml。

工具 schema 的单一事实源是 rna_tools.py。改了那边就重跑这个脚本，
不要手改 YAML —— 两边不一致会让 prompt 里的工具声明和实际执行的工具对不上。

用法: python -I agentic_rl/verl_rna/gen_tool_config.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, "harness"))

import yaml                       # noqa: E402

import rna_tools as T             # noqa: E402

CLS = {
    "pair_table": "PairTableTool",
    "energy_of": "EnergyOfTool",
    "energy_breakdown": "EnergyBreakdownTool",
    "fold": "FoldTool",
    "ensemble": "EnsembleTool",
    "mutate": "MutateTool",
    "seed": "SeedTool",
}

HEADER = """# verl 的 multi_turn.tool_config_path 配置。**自动生成，不要手改**：
#   python -I agentic_rl/verl_rna/gen_tool_config.py
# 单一事实源是 harness/rna_tools.py 的 tool_schemas() 和 COST；
# 价格写在每个工具的 description 里，会随 tools= 一起进 prompt。
"""


def main():
    # tool_config.yaml 带 seed（默认）；tool_config_noseed.yaml 是 scaffold=none 对照
    for fname, inc in (("tool_config.yaml", True), ("tool_config_noseed.yaml", False)):
        tools = []
        for s in T.tool_schemas(include_seed=inc):
            fn = s["function"]
            tools.append({
                "class_name": f"agentic_rl.verl_rna.tools.{CLS[fn['name']]}",
                "config": {"type": "native"},
                "tool_schema": {"type": "function", "function": {
                    "name": fn["name"], "description": fn["description"],
                    "parameters": fn["parameters"]}},
            })
        out = os.path.join(HERE, fname)
        with open(out, "w") as fh:
            fh.write(HEADER + yaml.safe_dump({"tools": tools}, allow_unicode=True,
                                             sort_keys=False, width=100))
        print(f"写入 {out}：{len(tools)} 个工具 "
              f"{[t['tool_schema']['function']['name'] for t in tools]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
