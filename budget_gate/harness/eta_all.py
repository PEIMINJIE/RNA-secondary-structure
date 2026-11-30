"""当前所有 CPU 作业还要多久 —— 全部用 sacct 的实测时长，不建模型。

做法：对每个 array 作业，取**已完成任务**的 Elapsed 中位数作为单任务时长，
乘上还没跑的任务数和每任务核数 = 剩余核时。再除以我们实际拿得到的并发核数。

两个下界同时报：
  · 受核数约束   = 剩余核时 ÷ 可用核数
  · 受临界路径约束 = 还没跑完的最长单任务时长
取大者。只报一个会把另一个约束藏掉。

未完成作业（一个任务都没跑完）只能用同族作业的时长代，这种情况明确标出来 ——
它是估计里最不可靠的部分。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

# (作业号, 标签, 每任务核数)
JOBS = [
    ("53215065", "k50_v2", 32), ("53215066", "k50_v1", 32),
    ("53215067", "k50_taneda", 32), ("53215068", "k50_archiveii", 32),
    ("53220153", "dsfix_v2", 10), ("53220154", "dsfix_v1", 10),
    ("53220155", "dsfix_taneda", 10), ("53220156", "dsfix_archiveii", 10),
    ("53223938", "ds_s5_v2", 10),
    ("53229396", "dsfix_B100k_v2", 10),
    ("53221556", "thread_probe", 32),
]
QOS_CAP = 540          # burst-qos 的 cpu 上限
# 同族代用：没有任何任务跑完的作业，用这个作业的中位时长代替
PROXY = {"k50_v1": "k50_v2", "k50_taneda": "k50_v2", "k50_archiveii": "k50_v2",
         "dsfix_taneda": "dsfix_v2", "dsfix_archiveii": "dsfix_v2",
         "ds_s5_v2": "dsfix_v2", "dsfix_B100k_v2": "dsfix_v2",
         "thread_probe": "k50_v2"}
# B100k 的预算是 10×，解不出的运行会跑满，时长按倍数放大（标出来，这是假设不是测量）
SCALE = {"dsfix_B100k_v2": 10.0, "ds_s5_v2": 0.05, "thread_probe": 4.0}


def sacct(jobids):
    try:
        p = subprocess.run(
            ["sacct", "-j", ",".join(jobids), "-n", "-P",
             "--format=JobID%-26,State%-16,Elapsed%-14,AllocCPUS%-8"],
            capture_output=True, text=True, timeout=180)
    except Exception as e:
        print(f"sacct 调不动: {e}", file=sys.stderr)
        return {}
    out = {}
    for ln in p.stdout.splitlines():
        f = [x.strip() for x in ln.split("|")]
        if len(f) < 4 or "." in f[0]:
            continue
        m = re.match(r"^(\d+)_(\d+)$", f[0])
        if not m:
            continue
        hh = re.match(r"^(?:(\d+)-)?(\d+):(\d+):(\d+)$", f[2])
        if not hh:
            continue
        d, h, mi, s = hh.groups()
        sec = int(d or 0) * 86400 + int(h) * 3600 + int(mi) * 60 + int(s)
        out.setdefault(m.group(1), []).append((int(m.group(2)), f[1], sec))
    return out


def squeue_counts(jobid):
    def n(state):
        try:
            p = subprocess.run(["squeue", "-j", jobid, "-h", "-r", "-t", state, "-o", "%i"],
                               capture_output=True, text=True, timeout=60)
            return len([x for x in p.stdout.splitlines() if x.strip()])
        except Exception:
            return 0
    return n("RUNNING"), n("PENDING")


def main() -> int:
    rec = sacct([j for j, _t, _c in JOBS])
    med = {}

    print("=" * 86)
    print("CPU 作业剩余时间（单任务时长全部来自 sacct 实测）")
    print("=" * 86)
    print(f"{'作业':<16} {'核/任务':>7} {'已完成':>7} {'在跑':>5} {'待跑':>5} "
          f"{'实测中位':>9} {'来源':>6} {'剩余核时':>9}")

    rows = []
    for jid, tag, cpus in JOBS:
        ts = rec.get(jid, [])
        donesec = sorted(s for _i, st, s in ts if st.startswith("COMPLETED"))
        run, pend = squeue_counts(jid)
        if donesec:
            m = donesec[len(donesec) // 2]
            med[tag] = m
        rows.append((jid, tag, cpus, len(donesec), run, pend, donesec))

    total_core_h = 0.0
    crit_sec = 0.0
    proxied = []
    for jid, tag, cpus, ndone, run, pend, donesec in rows:
        if donesec:
            m = donesec[len(donesec) // 2]
            src = "实测"
        else:
            base = med.get(PROXY.get(tag, ""), 0)
            m = base * SCALE.get(tag, 1.0)
            src = "代用" if m else "未知"
            if m:
                proxied.append(tag)
        # 在跑的任务按还剩一半算（无法知道各自进度，取期望）
        remain_tasks = pend + 0.5 * run
        ch = remain_tasks * m * cpus / 3600.0
        total_core_h += ch
        if pend + run > 0:
            crit_sec = max(crit_sec, m)
        print(f"{tag:<16} {cpus:>7} {ndone:>7} {run:>5} {pend:>5} "
              f"{(f'{m / 60:.1f}min' if m else '—'):>9} {src:>6} {ch:>8.0f}")

    print()
    print(f"剩余总核时          {total_core_h:8.0f}")
    print(f"最长未完成单任务    {crit_sec / 60:7.1f} min   ← 临界路径")
    if proxied:
        print(f"⚠️ 用同族代用时长的作业（估计里最弱的一环）: {', '.join(proxied)}")
        print("   其中 dsfix_B100k_v2 按 10× 预算放大、ds_s5_v2 按 5 轮缩小、"
              "thread_probe 按 4 组放大 —— 这三个是假设不是测量。")

    print()
    print(f"{'可用核数':>8} {'受核数约束':>12} {'受临界路径':>12} {'→ 预计':>10}")
    for cores in (300, 400, QOS_CAP):
        by_c = total_core_h / cores
        eta = max(by_c, crit_sec / 3600.0)
        print(f"{cores:>8} {by_c:>10.1f}h {crit_sec / 3600.0:>10.1f}h {eta:>8.1f}h")
    print()
    print(f"QOS 上限 {QOS_CAP} 核；实测在 476–528 核之间，所以 {QOS_CAP} 那一行接近真实。")
    print("注：在跑的任务按「还剩一半」计入（无法知道各自进度，取期望值）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
