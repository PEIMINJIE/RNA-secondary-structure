"""把 harness/rna_tools.py 的 5 个工具包成 verl 的 BaseTool 子类。

单一事实源仍然是 `harness/rna_tools.py`：工具名、参数名、返回文本、价格都从那里来，
这一层只做 verl 接口适配（create / execute / release）和 per-trajectory 的靶标存取。

## 为什么不用 @function_tool

`fold` / `ensemble` / `energy_of` 都要知道**本条轨迹的靶标**才能给出有用的反馈
（bpd、哪些靶标配对没形成、SOLVED、p(target|seq)）。function_tool 只能拿到模型传的
参数，拿不到 per-trajectory 状态，所以必须走 BaseTool + create_kwargs。

## 为什么不跨工具共享 ToolSession

ToolSession 的跨工具状态只有三样：预算累计与切断、折叠缓存、非法计数。
在 `max_assistant_turns=4` + `max_parallel_calls=4` 下，一条轨迹最多发 16 次调用，
即使全是最贵的 `fold` 也只花 16.0 mfe-等效，仍低于 `--budget 30` —— **预算切断不会
触发**。所以这里每个工具实例独立，`charged` / `n_malformed` 由 reward.py 在轨迹
结束时数一遍轨迹文本得出，口径与 ToolSession 的 COST 字典一致。
⚠️ 这个假设的成立条件是 `max_assistant_turns × max_parallel_calls × 1.0 < budget`。
   把轮数或并行数调大到越过 30 时就不成立了，那时要改回共享 session 并在工具层切断。
   reward.py 里有同一条断言，训练脚本里也有一处检查。
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Optional
from uuid import uuid4

HARNESS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "harness")
if HARNESS not in sys.path:
    sys.path.insert(0, HARNESS)

from verl.tools.base_tool import BaseTool                      # noqa: E402
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse   # noqa: E402

import rna_tools as T                                          # noqa: E402
import rnaenv                                                  # noqa: E402

logger = logging.getLogger(__file__)

_PINNED = False


def _pin_once():
    """每个 agent-loop worker 进程里锁一次能量模型。参数必须和评测完全一致。"""
    global _PINNED
    if not _PINNED:
        rnaenv.pin_env()          # ViennaRNA 2.8.0 + Turner2004 + 37°C + dangles=2 + noLP=0
        _PINNED = True


class _RNATool(BaseTool):
    """5 个工具的公共壳：建实例时记下本条轨迹的靶标，execute 时转给 ToolSession。

    每个实例自带一个 ToolSession（budget=None，不切断），所以 `pair_table` 之类
    对靶标的调用拿得到长度校验；跨工具的总花费在 reward 里统一算。
    """

    tool_name: str = ""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._inst: dict[str, T.ToolSession] = {}

    async def create(self, instance_id: Optional[str] = None, create_kwargs: Optional[dict] = None,
                     **kwargs) -> tuple[str, ToolResponse]:
        _pin_once()
        instance_id = instance_id or str(uuid4())
        target = (create_kwargs or {}).get("target", "")
        # budget=None：不在工具层切断，见模块 docstring
        self._inst[instance_id] = T.ToolSession(target=target, budget=None, cache=True)
        return instance_id, ToolResponse()

    async def execute(self, instance_id: str, parameters: dict[str, Any],
                      **kwargs) -> tuple[ToolResponse, float, dict]:
        sess = self._inst.get(instance_id)
        if sess is None:                      # create 没跑到（不该发生），兜底成无靶标会话
            _pin_once()
            sess = self._inst[instance_id] = T.ToolSession(target="", budget=None, cache=True)
        try:
            text = sess.call(self.tool_name, dict(parameters or {}))
        except Exception as e:                # 工具永远不要把 rollout 打挂，回错误文本让模型自己改
            logger.warning("tool %s failed: %s", self.tool_name, e)
            text = f"error: {type(e).__name__}: {e}"
        # tool_reward_score 恒 0：reward 全部在轨迹结束时算（reward.py），
        # 不走 verl 的 tool-level reward，否则会和 telescoping 口径重复计分。
        return ToolResponse(text=str(text)), 0.0, {"charged": sess.charged}

    async def release(self, instance_id: str, **kwargs) -> None:
        self._inst.pop(instance_id, None)


class PairTableTool(_RNATool):
    tool_name = "pair_table"


class EnergyOfTool(_RNATool):
    tool_name = "energy_of"


class EnergyBreakdownTool(_RNATool):
    tool_name = "energy_breakdown"


class FoldTool(_RNATool):
    tool_name = "fold"


class EnsembleTool(_RNATool):
    tool_name = "ensemble"
