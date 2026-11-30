#!/usr/bin/env python3
"""读 LD_PRELOAD 计数垫片的共享计数器（harness/foldshim.c 的 Python 侧）。

为什么要有这个模块
-------------------------------------------------------------------------------
`RNA.inverse_fold` / `RNA.inverse_pf_fold` 是 C 实现，内部的折叠调用在 Python 层
完全看不见 —— 所以 RNAinverse 那一行的 `counting` 字段一直标的是
`lower_bound_c_internal_invisible`（run_campaign_v2.py:477）。
baseline_fix_spec #13 要求把它变成真计数。

spec 给的办法是「在 Python 里重写 adaptive walk」，估 ~30 行。读 ViennaRNA 的
`lib/inverse.c` 可知那是低估：`inverse_fold` 做的是层次化分解（`aux_struct()` 用
`[`/`]` 标出子结构边界，主循环由内向外逐个子结构 WALK，并在 'C'/'M'/'F' 三种
`backtrack_type` 之间切换去折叠**子串**），而 Python API 不暴露 `backtrack_type`。
重写出来的不是同一个算法，spec 自己要求的忠实度验证过不去。

垫片走的是 spec 的退路（「自编带计数器的 ViennaRNA」）的更便宜版本：
不重编译、不改上游一行代码，在动态链接层把 `fold`/`pf_fold` 换成计数转发。
实测（作业 53322966）3 次 `inverse_fold` 内部数到 **29 次 `fold`**，
而返回的序列与距离和不带垫片**逐字节相同** → 纯测量。

用法
-------------------------------------------------------------------------------
启动前（LD_PRELOAD 必须在 python 起来之前设好，不能在进程内设）：

    export FOLDSHIM_SHM=$TMPDIR/foldshim.$$.shm
    export LD_PRELOAD=$PWD/build/foldshim.so
    export FOLDSHIM_LIB=<_RNA*.so 的绝对路径>

进程内：

    import foldshim
    if foldshim.active():
        base = foldshim.read()
        ...                      # 跑一道题
        delta = foldshim.delta(base)

共享内存的意义：fork 出来的子进程继承同一块映射，所以
`run_rnainverse.solve_one_bounded()` 在子进程里折的那些也算进去。
"""
from __future__ import annotations

import os
import struct

KINDS = ("fold", "pf_fold", "inverse_fold", "inverse_pf_fold")


def shm_path() -> str | None:
    p = os.environ.get("FOLDSHIM_SHM")
    return p if p else None


def active() -> bool:
    """垫片是否就位。判据是共享内存文件存在且大小对得上 ——
    只看 LD_PRELOAD 环境变量不够：变量设了但 .so 没编出来也会"看起来开着"。"""
    p = shm_path()
    if not p or not os.path.exists(p):
        return False
    try:
        return os.path.getsize(p) >= 8 * len(KINDS)
    except OSError:
        return False


def read() -> dict[str, int]:
    """当前累计计数。垫片没就位时返回全 0 并带 `_active: 0`。"""
    p = shm_path()
    if not p or not os.path.exists(p):
        return {k: 0 for k in KINDS} | {"_active": 0}
    with open(p, "rb") as fh:
        raw = fh.read(8 * len(KINDS))
    if len(raw) < 8 * len(KINDS):
        return {k: 0 for k in KINDS} | {"_active": 0}
    vals = struct.unpack("<" + "q" * len(KINDS), raw)
    return dict(zip(KINDS, vals)) | {"_active": 1}


def delta(base: dict[str, int]) -> dict[str, int]:
    """相对基线的增量。只有增量才是"这一道题花了多少" ——
    垫片的计数器是进程级累计的，还包含我们自己做的判定折叠。"""
    now = read()
    out = {k: now.get(k, 0) - base.get(k, 0) for k in KINDS}
    out["_active"] = now.get("_active", 0)
    return out


def reset() -> None:
    """把共享计数器清零（直接写文件，不经 ctypes）。"""
    p = shm_path()
    if p:
        with open(p, "r+b") as fh:
            fh.write(b"\x00" * (8 * len(KINDS)))


def provenance() -> dict:
    """留痕：报告里要能说清这些数是怎么来的。"""
    return {
        "foldshim_active": active(),
        "foldshim_shm": shm_path(),
        "foldshim_preload": os.environ.get("LD_PRELOAD"),
        "foldshim_lib": os.environ.get("FOLDSHIM_LIB"),
    }
