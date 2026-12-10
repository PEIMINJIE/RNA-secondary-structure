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

## 折叠为什么走子进程（2026-12-06 加）

`execute` 虽然是 `async def`，原先却在里面同步调 `sess.call()`。ViennaRNA 的 C 扩展
不放 GIL，于是这个调用把整个 AgentLoopWorker 的事件循环冻住 180~280 ms ——
同一个 worker 下所有并发轨迹的 token 生成在这段时间里全停。实测:
    16 次 pf(320nt)   串行 2857 ms | 8 线程 2891 ms (0.99×) | 8 进程 417 ms (6.85×)
线程完全无效，`asyncio.to_thread` 也无效（工作线程握着 GIL）。所以改成进程池。

池的结构是 **N 个单进程执行器**，按 `hash(instance_id) % N` 路由，不是一个 N 进程池:
同一条轨迹的调用因此始终落在同一个子进程，`ToolSession` 的折叠缓存和计费口径与
原先单进程时**完全一致**。代价是某个分片排队时别的分片可能空闲 —— 这就是亲和性的价钱。

`RNA_TOOL_WORKERS` 控制每个 agent-loop worker 起几个折叠子进程，**默认 1**。
并行度主要来自 verl 自己的 `rollout.agent.num_workers`（默认 8）:8 个 agent-loop
worker × 1 = 8 个折叠进程，正好对上实测 6.85× 那一档。调大之前先算总数
`agent.num_workers × RNA_TOOL_WORKERS ≤ 分到的 CPU 数`，否则过订阅反而更慢。
设 `RNA_TOOL_WORKERS=0` 退回同进程执行（出问题时对照用）。
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import multiprocessing as mp
import os
import sys
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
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


# ---- 折叠子进程池（见模块 docstring 最后一节）

_SHARDS: Optional[list] = None


def _shutdown_shards():
    global _SHARDS
    for ex in (_SHARDS or []):
        try:
            ex.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
    _SHARDS = None


def _shards() -> list:
    """懒建分片池。建不起来就返回空表 -> 调用方退回同进程执行。

    每个分片建好后立刻发一个探针调用:`initializer` 里的 `pin_env()` 带 ViennaRNA
    版本硬检查，建池阶段就要把它暴露出来。不探的话 initializer 失败会等到第一次真调用
    才以 BrokenProcessPool 的形式冒出来,那时已经在 rollout 中间了。
    """
    global _SHARDS
    if _SHARDS is not None:
        return _SHARDS
    n = int(os.environ.get("RNA_TOOL_WORKERS", "1"))
    if n <= 0:
        logger.info("RNA_TOOL_WORKERS=%d -> 折叠在同进程执行（事件循环会被阻塞）", n)
        _SHARDS = []
        return _SHARDS
    from . import fold_worker          # 轻量模块,子进程只 import 它,不 import verl/torch
    ctx = mp.get_context("spawn")      # 不能用 fork:父进程里已经有 CUDA / Ray
    built = []
    try:
        for _ in range(n):
            ex = ProcessPoolExecutor(max_workers=1, mp_context=ctx,
                                     initializer=fold_worker.init_worker)
            # 探针:空参数的 pair_table,只为验证子进程能起来且 pin_env 通过
            ex.submit(fold_worker.call_in_worker, "__probe__", "...", "pair_table", {}).result(timeout=180)
            ex.submit(fold_worker.release_in_worker, "__probe__").result(timeout=30)
            built.append(ex)
    except Exception as e:
        logger.error("折叠进程池建不起来(%s: %s) -> 退回同进程执行。"
                     "常见原因是子进程里的 ViennaRNA 版本不对(pin_env 会硬检查)。",
                     type(e).__name__, e)
        for ex in built:
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        _SHARDS = []
        return _SHARDS
    logger.info("折叠进程池就绪:%d 个分片(每个 1 进程),按 instance_id 分片路由", n)
    _SHARDS = built
    atexit.register(_shutdown_shards)
    return _SHARDS


# pair_table 是纯 Python 字符串处理(COST 0.0),不碰 ViennaRNA,
# 送进子进程的 IPC 开销比它本身还贵 -> 留在同进程。
_INPROC_TOOLS = {"pair_table", "mutate", "seed"}   # 都是纯字符串操作


class _RNATool(BaseTool):
    """5 个工具的公共壳：建实例时记下本条轨迹的靶标，execute 时转给 ToolSession。

    每个实例自带一个 ToolSession（budget=None，不切断），所以 `pair_table` 之类
    对靶标的调用拿得到长度校验；跨工具的总花费在 reward 里统一算。
    """

    tool_name: str = ""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._inst: dict[str, T.ToolSession] = {}
        self._target: dict[str, str] = {}      # 子进程要靠它重建会话
        self._charged: dict[str, float] = {}   # 子进程回的计费增量在父进程累加

    async def create(self, instance_id: Optional[str] = None, create_kwargs: Optional[dict] = None,
                     **kwargs) -> tuple[str, ToolResponse]:
        _pin_once()
        instance_id = instance_id or str(uuid4())
        target = (create_kwargs or {}).get("target", "")
        # budget=None：不在工具层切断，见模块 docstring
        self._inst[instance_id] = T.ToolSession(target=target, budget=None, cache=True)
        self._target[instance_id] = target
        self._charged[instance_id] = 0.0
        return instance_id, ToolResponse()

    def _inproc(self, instance_id: str, parameters: dict[str, Any]) -> str:
        """同进程执行（pair_table，以及进程池不可用时的兜底）。"""
        sess = self._inst.get(instance_id)
        if sess is None:                      # create 没跑到（不该发生），兜底成无靶标会话
            _pin_once()
            sess = self._inst[instance_id] = T.ToolSession(target="", budget=None, cache=True)
        try:
            return str(sess.call(self.tool_name, dict(parameters or {})))
        except Exception as e:                # 工具永远不要把 rollout 打挂，回错误文本让模型自己改
            logger.warning("tool %s failed: %s", self.tool_name, e)
            return f"error: {type(e).__name__}: {e}"

    async def execute(self, instance_id: str, parameters: dict[str, Any],
                      **kwargs) -> tuple[ToolResponse, float, dict]:
        # 旧 parquet 的 tools_kwargs 只给 5 个老工具带了靶标（mutate / seed 是 2026-12-09 新加的），
        # 这里从同一条轨迹的其它工具的 create_kwargs 里补上，不用重新生成数据。
        if not self._target.get(instance_id):
            tk = getattr(kwargs.get("agent_data"), "tools_kwargs", None) or {}
            for v in tk.values():
                t = (v or {}).get("create_kwargs", {}).get("target")
                if t:
                    self._target[instance_id] = t
                    self._inst[instance_id] = T.ToolSession(target=t, budget=None, cache=True)
                    break
        shards = _shards()
        if shards and self.tool_name not in _INPROC_TOOLS:
            from . import fold_worker
            i = hash(instance_id) % len(shards)      # 亲和性：同一轨迹固定一个分片
            try:
                loop = asyncio.get_running_loop()
                text, delta = await loop.run_in_executor(
                    shards[i], fold_worker.call_in_worker,
                    instance_id, self._target.get(instance_id, ""),
                    self.tool_name, dict(parameters or {}))
                self._charged[instance_id] = self._charged.get(instance_id, 0.0) + delta
            except (BrokenExecutor, RuntimeError) as e:
                # 子进程死了（OOM、被 kill）。重建那个分片，这一次退回同进程，不让 rollout 废掉。
                logger.error("折叠分片 %d 挂了(%s: %s) -> 本次同进程执行并重建分片",
                             i, type(e).__name__, e)
                try:
                    shards[i].shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
                from . import fold_worker as _fw
                try:
                    shards[i] = ProcessPoolExecutor(max_workers=1,
                                                    mp_context=mp.get_context("spawn"),
                                                    initializer=_fw.init_worker)
                except Exception:
                    pass
                text = self._inproc(instance_id, parameters)
        else:
            text = self._inproc(instance_id, parameters)

        # charged 口径：同进程那份挂在 self._inst[...]，子进程那份在 self._charged 累加。
        # 两者相加才是这个工具在这条轨迹上的花费（跨工具的总花费由 reward.py 统一算）。
        sess = self._inst.get(instance_id)
        charged = (sess.charged if sess is not None else 0.0) + self._charged.get(instance_id, 0.0)
        # tool_reward_score 恒 0：reward 全部在轨迹结束时算（reward.py），
        # 不走 verl 的 tool-level reward，否则会和 telescoping 口径重复计分。
        return ToolResponse(text=str(text)), 0.0, {"charged": charged}

    async def release(self, instance_id: str, **kwargs) -> None:
        self._inst.pop(instance_id, None)
        self._target.pop(instance_id, None)
        self._charged.pop(instance_id, None)
        shards = _SHARDS
        if shards:
            from . import fold_worker
            i = hash(instance_id) % len(shards)
            try:    # 不 await：释放不该拖住 rollout。子进程里还有 LRU 上界兜底。
                shards[i].submit(fold_worker.release_in_worker, instance_id)
            except Exception:
                pass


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


class MutateTool(_RNATool):
    tool_name = "mutate"


class SeedTool(_RNATool):
    tool_name = "seed"
