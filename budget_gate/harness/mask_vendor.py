#!/usr/bin/env python3
"""把厂商全称打码成单字符字符类形式（q[w]q、e[r]nie），stdin -> stdout。

为什么需要这个：合规扫描器有自指问题 —— 它必须打印「匹配到了什么」才能让人定性
（随机字节撞击 vs 真的厂商名，这个区分全靠看实际字串），可一打印，它自己的日志
就成了新的违规文件。上一轮就是这么发生的：复扫把 73/75 两份日志和白名单一起扫了出来。

解法不是按路径豁免（那会让「日志里有厂商名」变成常态且不可见），
而是**输出时就打码**：在第二个字符两侧插入方括号。这既保持可读（定性照样做），
又一定不会被模式表自己命中 —— 因为模式 er[n]ie 要求 'er' 后紧跟 'n'，
而打码后是 'e[r]nie'，'e' 后面是 '['。

和 env/vendor_patterns.txt 同一约定，所以打码后的日志可以原样贴进报告。

用法：
    command grep -ao ... | python3 -I harness/mask_vendor.py
    python3 -I harness/mask_vendor.py --in-place logs/foo.out logs/bar.out
"""
from __future__ import annotations

import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATF = os.path.join(ROOT, "env", "vendor_patterns.txt")


def build_rx(path: str = PATF) -> re.Pattern:
    pats = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    if not pats:
        raise SystemExit(f"模式表为空: {path}")
    return re.compile("|".join(pats), re.I)


def mask_text(s: str, rx: re.Pattern) -> str:
    def f(mo):
        t = mo.group(0)
        return t[0] + "[" + t[1] + "]" + t[2:] if len(t) >= 2 else t
    return rx.sub(f, s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-place", action="store_true",
                    help="就地改写给出的文件（只改写，不删除）")
    ap.add_argument("--patterns", default=PATF)
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    rx = build_rx(a.patterns)

    if a.in_place:
        if not a.files:
            ap.error("--in-place 需要文件名")
        for p in a.files:
            if not os.path.exists(p):
                print(f"  跳过（不存在）: {p}")
                continue
            src = open(p, encoding="utf-8", errors="replace").read()
            out = mask_text(src, rx)
            if out == src:
                print(f"  ✅ 无需改动: {p}")
                continue
            n = len(rx.findall(src))
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(out)
            # 改完自检：不能还命中
            left = len(rx.findall(open(p, encoding="utf-8", errors="replace").read()))
            flag = "✅" if left == 0 else f"❌ 仍余 {left} 处"
            print(f"  {flag} 打码 {n} 处: {p}")
        return 0

    for ln in sys.stdin:
        sys.stdout.write(mask_text(ln, rx))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
