"""产物完整性普查：逐 (method,bench,seed,chunk) 核对四件套，并列出 glob 不认的残留文件。

为什么要有这个脚本（2026-12-04）：
  修 bug 前的 topk_lock_purge.sh 用**标称块大小**判末块是否完成（ArchiveII c22
  实际只有 44 题，标称 50），把一个已完成的末块当半成品，删掉了
  jsonl / genlog / provenance.json（它从不删 verified）。
  而 topk_eval 的 merged 只遍历 raw → 那 44 条「有序列、有 p_target」的记录
  直接变成空位记 0 分。两个 bug 叠起来，表面看不出任何异常：
  进度是 207/207，分数照样算出来，只是 DesiRNA 低了一截。
  所以必须有一个**独立于评分流水线**的普查，按文件存在性与题号集合逐项核对。

同时列出目录里 _expand() 严格正则不认的文件（如 samfeo 子块加速留下的
seed7_chunk10_sub03.jsonl），它们曾被旧 glob 当成独立 run 读进来。
"""

from __future__ import annotations

import json
import os
import re
import sys

ROOT = "/path/to/RNA"
CV = os.path.join(ROOT, "results", "campaignV2")
sys.path.insert(0, os.path.join(ROOT, "harness"))
from run_campaign_v2 import BENCHES          # noqa: E402

STRICT = re.compile(r"^seed\d+_chunk\d+(\.verified)?\.jsonl$")
SUF = {"nemo": "", "rnainverse": "", "samfeo": "_fix",
       "desirna": "_fix12", "samplingdesign": "_k50"}
# (bench, 块大小, 该批的 seed 范围)
# (bench, 块大小)：**必须与权威批的分块一致**，否则题号集合核对会全军假阳性。
# 实测：ArchiveII 23 块 × 50、taneda29 1 块 × 29（29 题一块装下）、v1/v2 5 块 × 20。
# 2026-12-04 第一版把 v1/v2 也写成 50，于是 356 个格子全报「题号不对」—— 全是假阳性。
PLAN = [("archiveii", 50), ("taneda29", 50), ("v1", 20), ("v2", 20)]


def bench_ids(bench: str) -> list:
    path = os.path.join(ROOT, BENCHES[bench])
    ids = [json.loads(l)["id"] for l in open(path) if l.strip()]
    return sorted(ids)


def jsonl_ids(path: str) -> list:
    out = []
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln)["id"])
    return out


def main() -> int:
    nbad = 0
    nchecked = 0
    for bench, cs in PLAN:
        ids = bench_ids(bench)
        nchunks = (len(ids) + cs - 1) // cs
        for m, sfx in SUF.items():
            for tag in (f"{m}_{bench}_B10000{sfx}", f"{m}_{bench}_B10000{sfx}_s19"):
                d = os.path.join(CV, tag)
                if not os.path.isdir(d):
                    continue
                names = sorted(os.listdir(d))
                stray = [n for n in names
                         if n.endswith(".jsonl") and not STRICT.match(n)]
                if stray:
                    print(f"  ⚠️ {tag}: {len(stray)} 个严格正则不认的 .jsonl"
                          f"（旧 glob 会误读）例：{stray[:3]}")
                seeds = sorted({int(mm.group(1)) for n in names
                                if (mm := re.match(r"^seed(\d+)_chunk\d+", n))})
                for s in seeds:
                    for c in range(nchunks):
                        exp = ids[c * cs:(c + 1) * cs]
                        if not exp:
                            continue
                        stem = os.path.join(d, f"seed{s}_chunk{c}")
                        have = {e: os.path.exists(f"{stem}.{e}")
                                for e in ("jsonl", "verified.jsonl",
                                          "provenance.json", "genlog")}
                        if not any(have.values()):
                            continue          # 这个 (seed,chunk) 本批就没跑，跳过
                        nchecked += 1
                        probs = []
                        # genlog 只是日志，不是数据：权威批（seed0）是另一套作业脚本跑的，
                        # 日志统一写在 logs/ 下而不是逐块 genlog → 缺它不算产物问题。
                        miss = [e for e, ok in have.items()
                                if not ok and e != "genlog"]
                        if miss:
                            probs.append("缺 " + " ".join(miss))
                        for e in ("jsonl", "verified.jsonl"):
                            if not have[e]:
                                continue
                            got = jsonl_ids(f"{stem}.{e}")
                            if sorted(got) != exp:
                                probs.append(
                                    f"{e} 题号不对（{len(got)} 条，缺"
                                    f"{sorted(set(exp) - set(got))[:5]}，多"
                                    f"{sorted(set(got) - set(exp))[:5]}）")
                            if len(got) != len(set(got)):
                                probs.append(f"{e} 有重复题号")
                        if probs:
                            nbad += 1
                            print(f"  ❌ {tag} s{s} c{c}（应 {len(exp)} 题）："
                                  + "；".join(probs))
    print(f"\n普查完成：核对 {nchecked} 个 (method,bench,seed,chunk)，"
          f"有问题 {nbad} 个")
    return 0 if nbad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
