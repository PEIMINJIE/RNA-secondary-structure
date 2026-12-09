"""跑在**子进程**里的折叠执行体。

## 为什么要单独一个文件

ViennaRNA 的 C 扩展不放 GIL：实测 16 次 pf(320nt) 串行 2857 ms、8 线程 2891 ms
（0.99×，等于没并行）、8 进程 417 ms（6.85×）。所以必须用进程，不能用线程，
`asyncio.to_thread` 也不行 —— 工作线程握着 GIL，事件循环同样跑不动 Python 字节码。

进程池用 spawn 启动，子进程按**模块名**反序列化要执行的函数。如果这个函数定义在
`tools.py` 里，子进程就要 `import` 那个模块，而它顶部有
`from verl.tools.base_tool import BaseTool` → 连带 import verl → import torch：
每个子进程多花十几秒启动、多占 ~1 GB 内存，8 个子进程就是 8 GB。
所以执行体放这里，本文件**只依赖 rna_tools 和 rnaenv**（约 200 MB/进程）。

## 状态怎么办

`ToolSession` 带 per-trajectory 状态（靶标、折叠缓存、计费）。做法是：
子进程里存一份 `instance_id -> ToolSession`，父进程**把同一个 instance_id 始终发给
同一个子进程**（见 tools.py 的分片路由），所以缓存命中率和计费口径与原来单进程时**完全一致**。
子进程返回这次调用的计费**增量**，父进程自己累加。

子进程里的会话字典有上界（`_MAX_SESSIONS`），超了按插入顺序淘汰最老的。
淘汰只会丢缓存（下次重算），不会算错 —— 折叠在锁定的能量模型下是确定性的。
"""

from __future__ import annotations

import os
import sys
from collections import OrderedDict

_HARNESS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "harness")
if _HARNESS not in sys.path:
    sys.path.insert(0, _HARNESS)

_SESS: "OrderedDict[str, object]" = OrderedDict()
_MAX_SESSIONS = int(os.environ.get("RNA_TOOL_MAX_SESSIONS", "512"))
_T = None


def init_worker() -> None:
    """每个子进程起来时跑一次：锁能量模型。

    参数必须和评测完全一致（ViennaRNA 2.8.0 + Turner2004 + 37°C + dangles=2 + noLP=0）。
    pin_env 自己带版本硬检查，版本不对会抛 —— 那时整个池建不起来，父进程会退回同进程
    执行并打警告，不会静默用错的能量模型跑完一轮训练。
    """
    global _T
    import rna_tools
    import rnaenv
    rnaenv.pin_env()
    _T = rna_tools


def call_in_worker(instance_id: str, target: str, tool_name: str, params: dict) -> tuple[str, float]:
    """执行一次工具调用，返回 (文本, 本次计费增量)。

    永远不抛：工具炸了也只回错误文本，让模型自己改。把异常放出去会让
    `run_in_executor` 的 future 带着异常回到 rollout，一条轨迹就废了。
    """
    global _T
    try:
        if _T is None:            # initializer 没跑到（不该发生），兜底
            init_worker()
        sess = _SESS.get(instance_id)
        if sess is None:
            if len(_SESS) >= _MAX_SESSIONS:
                _SESS.popitem(last=False)
            # budget=None：不在工具层切断，口径见 tools.py 模块 docstring
            sess = _SESS[instance_id] = _T.ToolSession(target=target, budget=None, cache=True)
        else:
            _SESS.move_to_end(instance_id)
        before = sess.charged
        text = sess.call(tool_name, dict(params or {}))   # call 自己已经吞掉异常并回错误文本
        return str(text), float(sess.charged - before)
    except BaseException as e:    # noqa: BLE001 —— 包括 MemoryError 之类，绝不让它飞回父进程
        return "error: %s: %s" % (type(e).__name__, e), 0.0


def release_in_worker(instance_id: str) -> None:
    _SESS.pop(instance_id, None)
