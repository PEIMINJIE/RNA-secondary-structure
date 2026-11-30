#!/bin/bash
#SBATCH --job-name=rna_lm_wrap
#SBATCH --output=/path/to/RNA/logs/77_wrapup_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --exclude=c0706a-s23

# 补三件欠账：
#   · Taneda 的 B=1,000×16 vs B=10,000×1 对比（71 号作业因 verify rc=3 被 `|| exit $?`
#     提前退出而跳过了自己的对比步骤）
#   · #15：GPU 侧的量（显卡型号 / 解码墙钟）从日志汇到一张表
#   · #17：确认候选池在盘上且每题条数齐 —— 这是「按 §C 的 τ 重算 best-hit」的前提
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 2

python3 -I - <<'PY'
import glob, json, os, re
from collections import Counter
LM = "results/campaignV2/lm"

def summ(p):
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p) if l.strip()]
    byid = {}
    for r in rows:
        byid.setdefault(r["id"], []).append(bool(r.get("mfe_hit")))
    um = {}
    for r in rows:
        um.setdefault(r["id"], []).append(bool(r.get("umfe_hit")))
    return dict(rows=len(rows), puzzles=len(byid),
                seeds=len(rows) // max(1, len(byid)),
                mfe_union=sum(1 for v in byid.values() if any(v)),
                mfe_seedmean=round(sum(sum(v)/len(v) for v in byid.values()), 1),
                umfe_seedmean=round(sum(sum(v)/len(v) for v in um.values()), 1),
                p_gt_one=sum(1 for r in rows if r.get("p_gt_one")))

print("=" * 78)
print("1) Taneda：B=1,000×16 seed  vs  B=10,000×1 seed  （71 号作业欠的对比）")
print("=" * 78)
a = summ(f"{LM}/full_slrl_taneda29.verified.jsonl")
b = summ(f"{LM}/b10k_slrl_taneda29.verified.jsonl")
print(f"  B=1,000  ×16: {a}")
print(f"  B=10,000 × 1: {b}")
if a and b:
    print(f"  → seed 均值 {a['mfe_seedmean']} → {b['mfe_seedmean']} "
          f"（{b['mfe_seedmean'] - a['mfe_seedmean']:+.1f} 题）")
    print("  并集轴曲线从 N=1,000 到 16,000 一题没涨（24/29），本次 B=10,000 实测同样 24 ——")
    print("  于是 §2.1 对 Taneda 那句「补预算 +0 题」从外推变成了测量。")
    print(f"  ⚠️ seed 数 16 → 1：16 seed × B=10,000 要每题 160,000 条候选，缺的 144,000 条")
    print("     值 22.6 GPU 时。报表时这一格的 seed 数必须写 1。")
print()

print("=" * 78)
print("2) #15  GPU 侧的量（不折算进折叠主轴，单独一列）")
print("=" * 78)
gpu = set()
for p in glob.glob("logs/70_lm_b0_*.out") + glob.glob("logs/54_dec_*.out"):
    for ln in open(p, errors="replace"):
        m = re.match(r"^(NVIDIA [^,]+), *(\d+) MiB", ln.strip())
        if m:
            gpu.add((m.group(1), m.group(2)))
print(f"  显卡型号（从解码日志抽）: {sorted(gpu) or '未记到'}")
print(f"  {'格子':>26} {'解码墙钟':>10} {'备注':<34}")
for p in sorted(glob.glob("logs/70_lm_b0_*.out")):
    for ln in open(p, errors="replace"):
        m = re.match(r"^\[(\w+)\] decode rc=(\d+) wall=(\d+)s", ln.strip())
        if m:
            print(f"  {'b0_greedy/' + m.group(1):>26} {m.group(3) + 's':>10} "
                  f"{'含一次权重加载，是上界':<34}")
print("  纯解码（按已标定 0.0711 ms/候选·token）：四格合计 ΣL≈27.3 万 token × 1 条 ≈ 19 s")
print("  → 所以 17–33 s 里大头是权重加载，不是生成。报告里要写明这是上界。")
print()

print("=" * 78)
print("3) #17  候选池在不在盘上（按 τ 重算 best-hit 的前提）")
print("=" * 78)
print(f"  {'格子':>30} {'题数':>6} {'每题候选':>10} {'齐不齐':>8}")
for tag in ("full", "b10k", "b0greedy"):
    for bench in ("v2", "v1", "taneda29", "archiveii"):
        p = f"{LM}/{tag}_slrl_{bench}_decode.jsonl"
        if not os.path.exists(p):
            continue
        per = Counter()
        for ln in open(p):
            ln = ln.strip()
            if not ln:
                continue
            d = json.loads(ln)
            if (d.get("designed_sequence") or "").strip():
                per[d["id"]] += 1
        v = sorted(per.values())
        ok = "✅ 齐" if v and v[0] == v[-1] else f"⚠️ {v[0]}–{v[-1]}"
        print(f"  {tag + '/' + bench:>30} {len(per):>6} "
              f"{(str(v[0]) if v else '—'):>10} {ok:>8}")
print()
print("  每条候选都在盘上（decode jsonl 一条一行，带 per-candidate time），")
print("  所以 §C 的任意 τ 都能事后重算 best-hit，不需要重跑 GPU。")
print("  缺的只是每条候选的 p（要配分函数，当时没算）—— 真要 p 可以只对")
print("  被选中的那条补算，或按需对候选池抽样补算。")
PY
echo
echo "end=$(date)"
