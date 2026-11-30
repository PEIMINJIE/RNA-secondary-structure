#!/bin/bash
#SBATCH --job-name=rna_b10k_post
#SBATCH --output=/path/to/RNA/logs/76_b10k_post_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --exclude=c0706a-s23
# --cpus-per-task 和 --time 由提交方给（两个 benchmark 成本差一个量级）

# #16 的 V1 / ArchiveII 后处理：best-of-N 选择 → 权威重验证 → solved@N 曲线。
#
# 和 slurm/55_lm_postprocess.sbatch 的唯一实质区别：**verify.py 的 rc=3 不当成失败。**
# verify.py 对 p > 1 的行返回 3（harness/verify.py:279），但文件是完整写出的
# （逐行标 p_gt_one、p_target 置空，见 :246）。55 号脚本写的是 `|| exit $?`，
# 于是一个**已知且已归档**的情况（Rfam-Taneda 的 id 16/23 等 MAXLOOP 不可达题）
# 会把后面的曲线步骤整个跳掉 —— 今天 71 号作业就是这么丢了自己的对比步骤。
# 这里按码区分：3 = 预期，继续；其他非零 = 致命，停。
#
# 成本标定（原始跑法实测，16 核）：
#   ArchiveII N=1,000   1.14 M 候选  16.5 min
#   V1        N=1,000×8 0.80 M 候选   3 h 02 min   ← 候选更少却慢 11 倍
#   折合单次折叠 11.7 ms。贵的不是候选总数，而是**解不出的题**
#   （要把全部候选折完），而 V1 解不出的恰好是 L=358–400 的长题。
#   外推到 N=10,000：V1 ≈ 23 核时、ArchiveII ≈ 43 核时。
#   临界路径 = 最慢的单个 (题,seed) 块 = 10,000 次折叠 × 该题的 mfe 单价，
#   所以给再多核也压不到 40–50 min 以下。

set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
BENCH=${BENCH:?要 BENCH}
N_REPEATS=${N_REPEATS:-10000}
N_SEEDS=${N_SEEDS:-1}
TAG=${TAG:-b10k}
FLAVOR=${FLAVOR:-slrl}
CPUS=${SLURM_CPUS_PER_TASK:-16}
OUT=$ROOT/results/campaignV2/lm
STEM=$OUT/${TAG}_${FLAVOR}_${BENCH}

echo "host=$(hostname) bench=$BENCH N=$N_REPEATS seeds=$N_SEEDS tag=$TAG cpus=$CPUS"

SHARDS=( "${STEM}"_s*_decode.jsonl )
[ -e "${SHARDS[0]}" ] || { echo "❌ 找不到 ${STEM}_s*_decode.jsonl"; exit 1; }
echo "分片 ${#SHARDS[@]} 个"

module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval >/dev/null 2>&1 || exit 2

# 覆盖自检：每题候选数必须恰好等于 N_REPEATS × N_SEEDS。
# 这一关必须留着 —— 分片解码共用 outdir，历史上曾因临时测试集同名而互相覆盖题号。
python3 -I - "$BENCH" "$((N_REPEATS * N_SEEDS))" "${SHARDS[@]}" <<'PY'
import json, os, sys
from collections import Counter
sys.path.insert(0, "harness")
from run_campaign_v2 import BENCHES
bench, want_each, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
ids = {json.loads(l)["id"] for l in open(BENCHES[bench]) if l.strip()}
per = Counter()
for p in files:
    for ln in open(p):
        ln = ln.strip()
        if not ln:
            continue
        d = json.loads(ln)
        if (d.get("designed_sequence") or "").strip():
            per[d["id"]] += 1
missing = sorted(ids - set(per))
bad = {i: c for i, c in per.items() if c != want_each}
print(f"[coverage] 题 {len(per)}/{len(ids)}；每题应有 {want_each} 条")
if missing:
    print(f"[coverage] ❌ 缺题 {missing[:20]}{'...' if len(missing) > 20 else ''}")
    sys.exit(9)
if bad:
    print(f"[coverage] ❌ 候选数不符的题 {len(bad)} 个，例 {dict(list(bad.items())[:10])}")
    sys.exit(9)
print("[coverage] ✅")
PY
[ $? -ne 0 ] && { echo "覆盖自检失败，不往下走"; exit 9; }

cat "${SHARDS[@]}" > "${STEM}_decode.jsonl"
echo "合并 -> ${STEM}_decode.jsonl ($(wc -l < "${STEM}_decode.jsonl") 行)"

echo
echo "=== 1. best-of-N 选择（B=$N_REPEATS，$N_SEEDS seed）==="
conda deactivate 2>/dev/null
conda activate rnad_lm || exit 2
T0=$(date +%s)
python -u -I harness/lm_select.py --decode "${STEM}_decode.jsonl" --bench "$BENCH" \
    --n-repeats "$N_REPEATS" --n-seeds "$N_SEEDS" --flavor "$FLAVOR" \
    --procs "$CPUS" --out "${STEM}.jsonl" || exit $?
echo "[timing] select $(( $(date +%s) - T0 )) s"

echo
echo "=== 2. 统一重验证（ViennaRNA 2.8.0）==="
conda deactivate 2>/dev/null
conda activate rnad_eval || exit 2
T0=$(date +%s)
python -u -I harness/verify.py --in "${STEM}.jsonl" --out "${STEM}.verified.jsonl" \
    --provenance "${STEM}.provenance.json"
vrc=$?
echo "[timing] verify $(( $(date +%s) - T0 )) s  rc=$vrc"
if [ $vrc -eq 3 ]; then
    echo "ℹ️ rc=3 = 有 p > 1 的行。这是**预期**情况（MAXLOOP 不可达的目标结构），"
    echo "   文件已完整写出、逐行标了 p_gt_one 且 p_target 置空 → 继续往下走。"
elif [ $vrc -ne 0 ]; then
    echo "❌ verify 返回 $vrc（不是 3），这是真错误，停"
    exit $vrc
fi

echo
echo "=== 3. solved@N 曲线 ==="
T0=$(date +%s)
python -u -I harness/lm_curve.py --bench "$BENCH" --procs "$CPUS" \
    --decode "${STEM}_decode.jsonl" --out "${STEM}_curve.json"
echo "[timing] curve $(( $(date +%s) - T0 )) s"

echo
echo "=== 4. 和原有格子对比（B=1,000）==="
STEM="$STEM" OUT="$OUT" BENCH="$BENCH" python3 -I - <<'PY'
import json, os
O, B, S = os.environ["OUT"], os.environ["BENCH"], os.environ["STEM"]
def summ(p):
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p) if l.strip()]
    byid = {}
    for r in rows:
        byid.setdefault(r["id"], []).append(bool(r.get("mfe_hit")))
    uni = sum(1 for v in byid.values() if any(v))
    mean = sum(sum(v) / len(v) for v in byid.values())
    nseed = len(rows) // max(1, len(byid))
    pg = sum(1 for r in rows if r.get("p_gt_one"))
    return dict(rows=len(rows), puzzles=len(byid), seeds=nseed,
                union=uni, seed_mean=round(mean, 1), p_gt_one=pg)
old = summ(os.path.join(O, f"full_slrl_{B}.verified.jsonl"))
new = summ(S + ".verified.jsonl")
print(f"  B=1,000  (原有): {old}")
print(f"  B=10,000 (本次): {new}")
if old and new:
    print(f"  → seed 均值 {old['seed_mean']} → {new['seed_mean']}"
          f"（差 {new['seed_mean'] - old['seed_mean']:+.1f} 题）")
    print(f"  ⚠️ seed 数 {old['seeds']} → {new['seeds']}：预算换 seed 的取舍，报表时必须写明。")
PY

echo
echo "end=$(date)"
