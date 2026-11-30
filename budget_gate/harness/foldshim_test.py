#!/usr/bin/env python3
"""验证 LD_PRELOAD 计数垫片（harness/foldshim.c）。

三关，缺一不可：

1. **抢占成立**：直接调 RNA.fold() 若计数不动，整条路就不通。
2. **数到 inverse_fold 内部**：这才是 #13 要的东西 ——
   inverse_fold 内部的折叠调用在 Python 层不可见。
3. **纯测量**：带垫片和不带垫片，inverse_fold 的返回序列与距离必须**逐字节相同**。
   这一关不过就说明垫片改变了行为，计数再准也不能用。

第 3 关的坑：inverse_fold 吃随机数（make_start 用 urn()），所以两次跑之前
都要用 RNA.cvar.rng ... 实际上 ViennaRNA 的随机源由 srand48 控制，
通过 RNA.init_rand(seed) 固定。不固定的话第 3 关必然失败，而那是"没固定种子"
不是"垫片改了行为" —— 这两种原因要分开，所以脚本两边都显式 init_rand。
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TARGETS = [
    "((((....))))",
    "(((((((..((((........)))).((((.........)))).....(((((.......))))))))))))",
    "..((((((...((((((.....))))))...))))))..",
]


def main() -> int:
    import rnaenv
    rnaenv.pin_env()
    import RNA

    shim = os.environ.get("FOLDSHIM_ACTIVE") == "1"
    print(f"RNA {RNA.__version__}   垫片 {'开' if shim else '关'}")

    out = []
    for ti, tgt in enumerate(TARGETS):
        RNA.init_rand(1234 + ti)        # 固定随机源，否则第 3 关必假失败
        start = "N" * len(tgt)
        seq = start
        # inverse_fold 原地改写 start，Python 绑定返回 (sequence, distance)
        r = RNA.inverse_fold(seq, tgt)
        out.append({"i": ti, "len": len(tgt), "seq": r[0], "dist": round(r[1], 6)})
        print(f"  题 {ti} L={len(tgt):>3} dist={r[1]:.4f} seq={r[0]}")

    # 再单独调一次 fold()，用来验证第 1 关
    RNA.fold(TARGETS[0].replace("(", "G").replace(")", "C").replace(".", "A"))

    res_path = os.environ.get("FOLDSHIM_RESULT")
    if res_path:
        with open(res_path, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"-> {res_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
