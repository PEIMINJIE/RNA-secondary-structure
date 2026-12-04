"""SamplingDesign 线程数不变性检查：8 线程重跑 vs 权威 32 线程批，逐题比 designed_sequence。

为什么要查：ArchiveII 那波 SamplingDesign 的 207 项按 32 核/项排队，而 >=32 核空闲的
节点只有 5 个（>=8 核的有 49 个）→ 32 核是纯调度瓶颈。若 8 线程结果逐字节相同，
就能把核需求从 32 降到 8，既省核时又能吃节点碎片。

⚠️ 只有逐字节相同才算数。线程数改变随机数消费顺序是常见的不可复现来源
（本项目 NEMO 就是反例：RNG 非线程安全，必须钉 OMP_NUM_THREADS=1）。
"""

from __future__ import annotations

import argparse
import glob
import json
import os


def load(path):
    out = {}
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if "id" in r:
                out[r["id"]] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True, help="8 线程产物目录")
    ap.add_argument("--canon", required=True, help="权威 32 线程产物目录")
    ap.add_argument("--field", default="designed_sequence")
    ap.add_argument("--glob", default="*.jsonl",
                    help="比哪类产物。默认 *.jsonl（生成产物，字段 designed_sequence）；"
                         "要比验证产物用 '*.verified.jsonl' 并把 --field 设成 sequence。"
                         "⚠️ 注意 *.jsonl 也会匹配到 *.verified.jsonl，所以要精确时写全。")
    a = ap.parse_args()

    tot = same = 0
    diff_ids = []
    # 🚨 2026-12-03 踩的坑：本脚本原来不检查字段是否存在，于是比一个**不存在的
    #    字段**时每条都是 None == None → 报"全部相同"。
    #    两种产物的序列字段名**不一样**：
    #        *.jsonl（生成）      → designed_sequence
    #        *.verified.jsonl    → sequence        （没有 designed_sequence！）
    #    用默认 --field designed_sequence 去比 verified 文件，会无声地全判相同。
    #    这个假阳性曾被用来支撑"SamplingDesign 8 线程与 32 线程等价、可降核"。
    #    所以下面无条件先验字段存在性，缺了就报错退出，绝不静默通过。
    pat = os.path.join(a.probe, a.glob)
    files = sorted(glob.glob(pat))
    if a.glob == "*.jsonl":        # 这个通配也会命中 *.verified.jsonl，要剔掉
        files = [f for f in files if not f.endswith(".verified.jsonl")]
    if not files:
        print(f"probe 目录没有匹配 {a.glob} 的产物: {a.probe}")
        return 1

    for f in files:
        g = os.path.join(a.canon, os.path.basename(f))
        if not os.path.exists(g):
            print(f"  {os.path.basename(f)}: 权威批缺这个 chunk，跳过")
            continue
        B, A = load(f), load(g)
        common = sorted(set(B) & set(A))
        # 字段存在性硬检查（见上面那段注释）
        for name, D in (("probe", B), ("canon", A)):
            missing = [k for k in common if a.field not in D[k]]
            if missing:
                print(f"❌ {name} 的 {len(missing)}/{len(common)} 条记录里没有字段 "
                      f"'{a.field}'（例：id {missing[:5]}）")
                some = D[common[0]] if common else {}
                print(f"   该文件实际有的字段：{sorted(some)}")
                print(f"   提示：生成产物用 designed_sequence，verified 产物用 sequence")
                return 2
        s = sum(1 for k in common if B[k].get(a.field) == A[k].get(a.field))
        tot += len(common)
        same += s
        diff_ids += [k for k in common if B[k].get(a.field) != A[k].get(a.field)]
        print(f"  {os.path.basename(f)}: {s}/{len(common)} 相同")

    print(f"\n逐字节相同 {same}/{tot}" + (f"　不同的 id: {diff_ids[:20]}" if diff_ids else ""))
    if tot == 0:
        print("没有可比的题 → 不能下结论")
        return 1
    if same == tot:
        print(f"✅ n={tot} 全部相同 → 8 线程与 32 线程等价，可把核需求降到 8")
    else:
        print(f"❌ 有 {tot - same} 题不同 → 线程数影响结果，**不能**改核需求")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
