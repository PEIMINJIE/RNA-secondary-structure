"""折叠调用计数器（Python baseline 用）。

用法 A — 代码里显式包住：
    from foldcount import FoldCounter
    with FoldCounter() as fc:
        ...  # 任何调用 ViennaRNA 的代码
    fc.dump("counts.json")

用法 B — 不改 baseline 源码，靠 PYTHONSTARTUP 之外的注入：
    python -c "import foldcount; foldcount.install(dump_at_exit='counts.json')" 之后 runpy 目标脚本，
    或直接：python harness/run_counted.py --out counts.json -- <目标脚本> [args...]

计数口径（分类型，不折算）：
    mfe      : RNA.fold / fold_compound.mfe / mfe_window / subopt_zuker 的一次 O(L^3) 内外循环
    pf       : fold_compound.pf / RNA.pf_fold / 任何触发 McCaskill 的调用
    subopt   : fold_compound.subopt
    eval     : fold_compound.eval_structure 等 O(L) 查表（极便宜，单独记，不并入预算主轴）
    pr/ned   : pr_structure / ensemble_defect（需要 pf 已算过；若内部触发 pf 由 pf 计数捕获）
    sample   : pbacktrack（采样）
    inverse  : RNA.inverse_fold / inverse_pf_fold（内部自己调折叠，另记）

mfe-等效折算在报表阶段做（harness/cost_model.json 由 calibrate_cost.py 标定），
这里只保证**原始次数不丢**。
"""

from __future__ import annotations

import atexit
import json
import os
import threading
import time
from collections import Counter

import RNA

_LOCK = threading.Lock()
_INSTALLED = False
_ORIG: dict = {}

# 全局计数（install 模式）；FoldCounter 另有自己的栈式快照
COUNTS: Counter = Counter()
WALL: Counter = Counter()
LENGTH_HIST: Counter = Counter()

# (属主, 属性名, 计数类别)。属主为 None 表示 RNA 模块本身。
_TARGETS = [
    (None, "fold", "mfe"),
    (None, "pf_fold", "pf"),
    (None, "inverse_fold", "inverse"),
    (None, "inverse_pf_fold", "inverse"),
    ("fold_compound", "mfe", "mfe"),
    ("fold_compound", "mfe_window", "mfe"),
    ("fold_compound", "subopt_zuker", "mfe"),
    ("fold_compound", "pf", "pf"),
    ("fold_compound", "pf_window", "pf"),
    ("fold_compound", "subopt", "subopt"),
    ("fold_compound", "eval_structure", "eval"),
    ("fold_compound", "eval_structure_pt", "eval"),
    ("fold_compound", "pr_structure", "pr"),
    ("fold_compound", "ensemble_defect", "ned"),
    ("fold_compound", "pbacktrack", "sample"),
    ("fold_compound", "pbacktrack5", "sample"),
]


def _seq_len(args) -> int:
    for a in args:
        if isinstance(a, str) and a and set(a.upper()) <= set("ACGUTN&"):
            return len(a)
    try:  # fold_compound self
        return int(getattr(args[0], "length", 0) or 0)
    except Exception:
        return 0


# ---- 预算闸与周期性落盘（多进程方法必需，见下面 install 的 docstring）----
BUDGET_KINDS = ("mfe", "pf", "subopt")   # 计入预算主轴的类别；eval/pr/ned/sample 不计
_PREFIX: str | None = None
_FLUSH_EVERY = 0
_SINCE_FLUSH = 0
_LIMIT = 0
_EXTRA: dict = {}


class FoldBudgetExceeded(RuntimeError):
    """折叠预算用尽。故意让它从 baseline 的主循环里冒出来，由 run_counted 捕获。"""


# ---- 跨进程共享的预算计数（baseline_fix_spec §A-2 #9）----
#
# 为什么必须有：上面那个 COUNTS 是**模块级**的，fork 出来的子进程拿到的是副本。
# DesiRNA 的 `mp.Pool(replicas)` 建在 `mutate_sequence_re()` 内部，而那个函数
# 每一轮外层循环都被调一次 —— 于是每轮 fork 一批新子进程，每个子进程的计数器
# 都从 0 重新开始，`_LIMIT` 这道闸**永远不会响**。
# 实测后果：800 次运行的 fold_budget_used 最小值 13,480，低于名义预算 10,000 的
# 运行数 = 0；未解出的那批中位 147,480。预算本是用来约束难题的，结果难题拿到最多。
#
# 修法：在**父进程、任何 fork 之前**建一个 mp.Value('q') + mp.Lock()。
# fork 的子进程继承的是同一块共享内存，所以增量会汇总，闸按真实总量判。
# 只共享「计入预算的总次数」这一个数 —— 分类型明细仍按进程各记各的，
# 由 merge_pid_dumps 事后加总，这样共享区里只有一个 8 字节整数，锁争用最小。
_SHARED = None          # mp.Value('q') 或 None
_SHARED_LOCK = None     # mp.Lock() 或 None

# ---- 闸「只响一次」（2026-11-29）----
#
# 为什么必须只响一次：闸的判据是 `shared_now > _LIMIT`，而这个条件一旦成立就
# **永久成立** —— 之后每一次折叠调用都会再抛一次。后果是 baseline 即使优雅地跳出
# 主循环，它的收尾输出路径只要再折一次就又被打断，设计照样丢。
# 实测：results/campaignV2/desirna_*_gate 的 29/29 条记录 designed_sequence 全是
# None、rc=7，而 fold_budget_shared 恰好 10,001–10,006 —— 闸在预算轴上完全正确，
# 却把结果全毁了。而 spec §A-2 #9 要的是 NEMO 那种行为：到上限后**走正常输出路径**。
#
# 所以：首次触发时把触发点记进共享内存，之后所有进程（含后续 fork 出来的）都不再抛。
# 搜索之后的折叠（收尾输出、我们自己的判定）本来就不该计进搜索预算 ——
# 这和「事后的 ViennaRNA 判定算测量、不算预算」是同一条约定。
# 但不能因此失去监督：fired_at 和之后又折了多少次都记下来，
# 一个方法如果吞掉异常继续搜索，post_gate 会很大，一眼看得出来。
_FIRED = None           # mp.Value('q', 0)：首次触发时的共享总量；0 = 没触发过
_LOCAL_FIRED_AT = 0     # 单进程路径的同一件事（0 = 没触发过）


def enable_shared_budget():
    """建立跨进程共享的预算计数器。**必须在父进程、任何 fork 之前调用。**

    返回那个 mp.Value，便于调用方事后读真实总量。
    """
    global _SHARED, _SHARED_LOCK, _FIRED
    if _SHARED is not None:
        return _SHARED
    import multiprocessing as _mp
    # 用 fork 上下文：DesiRNA 的 mp.Pool 走默认（Linux 上是 fork），
    # 共享内存靠继承传递。spawn 下子进程不继承，这个方案就不成立 ——
    # 所以这里显式取 fork，并在 shared_total() 里留下可核对的痕迹。
    ctx = _mp.get_context("fork")
    _SHARED = ctx.Value("q", 0)
    _SHARED_LOCK = ctx.Lock()
    _FIRED = ctx.Value("q", 0)
    return _SHARED


def shared_total() -> int | None:
    """共享计数器的当前值；没启用则 None。"""
    if _SHARED is None:
        return None
    with _SHARED_LOCK:
        return int(_SHARED.value)


def fired_at() -> int | None:
    """闸首次触发时的折叠总量；没触发过返回 None。

    报成本时要用的是**这个**数而不是 shared_total()：闸之后的折叠属于收尾输出，
    不属于搜索。两者之差由 post_gate_folds() 给出，用来监督有没有人吞异常接着搜。
    """
    if _FIRED is not None:
        v = int(_FIRED.value)
        return v or None
    return _LOCAL_FIRED_AT or None


def post_gate_folds() -> int:
    """闸响之后又折了多少次（应当很小 —— 只有收尾输出该在这里）。"""
    f = fired_at()
    if not f:
        return 0
    tot = shared_total()
    if tot is None:
        tot = sum(COUNTS[k] for k in BUDGET_KINDS)
    return max(0, tot - f)


def _flush_path() -> str:
    return f"{_PREFIX}.{os.getpid()}.json"


def _flush() -> None:
    if not _PREFIX:
        return
    try:
        dump(_flush_path(), dict(_EXTRA))
    except Exception:  # 落盘失败绝不能把 baseline 带崩
        pass


def _wrap(fn, kind):
    def wrapper(*args, **kwargs):
        global _SINCE_FLUSH, _LOCAL_FIRED_AT
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            with _LOCK:
                COUNTS[kind] += 1
                WALL[kind] += dt
                n = _seq_len(args)
                if n:
                    LENGTH_HIST[f"{kind}:L{n}"] += 1
                _SINCE_FLUSH += 1
                flush_now = bool(_PREFIX) and _FLUSH_EVERY and _SINCE_FLUSH >= _FLUSH_EVERY
                if flush_now:
                    _SINCE_FLUSH = 0
                local_total = sum(COUNTS[k] for k in BUDGET_KINDS)
                # `and not _LOCAL_FIRED_AT`：闸只响一次，之后的折叠算收尾不算搜索
                over = bool(_LIMIT) and local_total > _LIMIT and not _LOCAL_FIRED_AT
            # 共享计数要在本进程的锁**之外**更新：两把锁嵌套（线程锁套进程锁）
            # 在 fork 出来的子进程里是死锁的常见来源 —— fork 时如果另一个线程
            # 正持有进程锁，子进程继承的就是一把永远不会被释放的锁。
            if _SHARED is not None and kind in BUDGET_KINDS:
                # 触发判定和「标记已触发」必须在**同一把锁**里完成，否则两个进程
                # 会同时看到 _FIRED==0、各抛一次。
                with _SHARED_LOCK:
                    _SHARED.value += 1
                    shared_now = int(_SHARED.value)
                    first_fire = bool(_LIMIT) and shared_now > _LIMIT \
                        and int(_FIRED.value) == 0
                    if first_fire:
                        _FIRED.value = shared_now
                if first_fire:
                    # 以**全局**总量判闸，这才是 #9 要修的那件事
                    over = True
                    _flush()
                    raise FoldBudgetExceeded(
                        f"折叠预算 {_LIMIT} 用尽（全局共享计数 {shared_now}，"
                        f"本进程 {local_total}，pid {os.getpid()}）")
            if flush_now:
                _flush()
            if over:
                _LOCAL_FIRED_AT = local_total
                _flush()
                raise FoldBudgetExceeded(
                    f"折叠预算 {_LIMIT} 用尽（pid {os.getpid()} 本进程计数 {local_total}；"
                    f"注意这是**进程内**判定，跨进程方法要用 enable_shared_budget）")

    wrapper.__name__ = getattr(fn, "__name__", kind)
    wrapper.__doc__ = getattr(fn, "__doc__", None)
    wrapper._foldcount_wrapped = True
    return wrapper


def configure(prefix: str | None = None, flush_every: int = 0, limit: int = 0,
              extra: dict | None = None, shared_budget: bool = False) -> None:
    """周期性落盘 + 预算闸。

    为什么需要「周期性」：DesiRNA 用 `mp.Pool(replicas)`，而 multiprocessing 的
    fork 子进程是走 `os._exit` 结束的，**atexit 不会执行** —— 只在退出时落盘的话，
    10 个 replica 的计数全部丢失（Phase 0 就是因为这个数不到 DesiRNA）。
    所以每 flush_every 次折叠就把当前计数写到 `<prefix>.<pid>.json`，
    最后由调用方把所有 pid 文件加总。

    limit > 0 时，BUDGET_KINDS 的总次数一超就抛 FoldBudgetExceeded（安全网；
    正常情况下靠步数参数控制，闸不该响）。

    shared_budget=True 时，limit 按**跨进程总量**判（见 enable_shared_budget）。
    多进程 baseline 必须开，否则闸按每进程判，等于没有闸。
    """
    global _PREFIX, _FLUSH_EVERY, _LIMIT, _EXTRA
    if shared_budget:
        enable_shared_budget()
    if prefix is not None:
        _PREFIX = prefix
        os.makedirs(os.path.dirname(os.path.abspath(prefix)) or ".", exist_ok=True)
        atexit.register(_flush)
    if flush_every:
        _FLUSH_EVERY = int(flush_every)
    if limit:
        _LIMIT = int(limit)
    if extra:
        _EXTRA.update(extra)


def merge_pid_dumps(prefix: str) -> dict:
    """把 `<prefix>.<pid>.json` 全部加总。返回 {counts, by_length, n_processes, pids}。"""
    import glob as _glob
    tot, bylen, pids, wall = Counter(), Counter(), [], Counter()
    for p in sorted(_glob.glob(f"{prefix}.*.json")):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        pids.append(d.get("pid"))
        for k, v in (d.get("counts") or {}).items():
            if isinstance(v, int):
                tot[k] += v
        for k, v in (d.get("by_length") or {}).items():
            bylen[k] += v
        for k, v in (d.get("wall_sec") or {}).items():
            wall[k] += v
    return {"counts": dict(tot), "by_length": dict(bylen),
            "wall_sec": {k: round(v, 4) for k, v in wall.items()},
            "n_processes": len(pids), "pids": pids,
            "budget_total": sum(tot[k] for k in BUDGET_KINDS)}


def install(dump_at_exit: str | None = None) -> None:
    """给 RNA 模块与 fold_compound 打补丁。重复调用安全。"""
    global _INSTALLED
    if _INSTALLED:
        if dump_at_exit:
            atexit.register(dump, dump_at_exit)
        return
    for owner, attr, kind in _TARGETS:
        obj = RNA if owner is None else getattr(RNA, owner, None)
        if obj is None:
            continue
        fn = getattr(obj, attr, None)
        if fn is None or getattr(fn, "_foldcount_wrapped", False):
            continue
        try:
            setattr(obj, attr, _wrap(fn, kind))
            _ORIG[(owner, attr)] = fn
        except (AttributeError, TypeError):
            # SWIG 某些属性只读 —— 记下来，报表里要诚实标注未覆盖项
            COUNTS[f"_unpatchable:{owner}.{attr}"] += 0
    _INSTALLED = True
    if dump_at_exit:
        atexit.register(dump, dump_at_exit)


def uninstall() -> None:
    global _INSTALLED
    for (owner, attr), fn in _ORIG.items():
        obj = RNA if owner is None else getattr(RNA, owner)
        setattr(obj, attr, fn)
    _ORIG.clear()
    _INSTALLED = False


def snapshot() -> dict:
    with _LOCK:
        return {
            "counts": dict(COUNTS),
            "wall_sec": {k: round(v, 6) for k, v in WALL.items()},
            "by_length": dict(LENGTH_HIST),
        }


def reset() -> None:
    with _LOCK:
        COUNTS.clear()
        WALL.clear()
        LENGTH_HIST.clear()


def dump(path: str, extra: dict | None = None) -> dict:
    rec = snapshot()
    rec["rna_version"] = RNA.__version__
    rec["pid"] = os.getpid()
    rec["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    # 闸的两个数：触发点（= 该报的搜索成本）和触发之后又折了多少次（= 收尾开销，
    # 应当很小）。post_gate 很大说明有人吞掉了 FoldBudgetExceeded 还在继续搜。
    rec["budget_fired_at"] = fired_at()
    rec["post_gate_folds"] = post_gate_folds()
    if extra:
        rec.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=2, sort_keys=True)
    return rec


class FoldCounter:
    """上下文管理器：进入时打补丁并归零增量，退出时给出本段增量。"""

    def __init__(self):
        self.result: dict | None = None
        self._base: dict | None = None

    def __enter__(self) -> "FoldCounter":
        install()
        self._base = snapshot()
        return self

    def __exit__(self, *exc) -> bool:
        now = snapshot()
        base = self._base or {"counts": {}, "wall_sec": {}, "by_length": {}}
        self.result = {
            sec: {
                k: now[sec].get(k, 0) - base[sec].get(k, 0)
                for k in set(now[sec]) | set(base[sec])
                if now[sec].get(k, 0) - base[sec].get(k, 0)
            }
            for sec in ("counts", "wall_sec", "by_length")
        }
        return False

    # 便捷访问
    @property
    def counts(self) -> dict:
        return (self.result or {}).get("counts", {})

    def dump(self, path: str, extra: dict | None = None) -> dict:
        rec = dict(self.result or {})
        rec["rna_version"] = RNA.__version__
        if extra:
            rec.update(extra)
        with open(path, "w") as fh:
            json.dump(rec, fh, indent=2, sort_keys=True)
        return rec
