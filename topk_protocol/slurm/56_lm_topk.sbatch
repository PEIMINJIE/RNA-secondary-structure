#!/bin/bash
#SBATCH --job-name=lm_topk
#SBATCH --output=/path/to/RNA/logs/56_lmtopk_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --exclude=c0706a-s23

# RNA-Design-LM 的 10 个输出位置（统一 Top-K 协议 §3 Case B）。
#
# 这个方法每次运行**内部**就是 best-of-N：解码 N 条候选、逐条折叠、命中即停，
# 交 1 条。所以协议要的 10 个位置 = 10 次独立运行 = 把同一批候选切成 10 个 block。
#
# 已有解码：v2 = 每题 80,000 条（原按 N=10,000 × 8 block 切）
#           v1 = 每题  8,000 条（N=1,000  × 8）
#           taneda29 = 每题 16,000 条（N=1,000 × 16）→ 本来就够 10 份，不用重跑
#           archiveii = 每题 1,000 条（N=1,000 × 1）
# 重切成 10 份：**候选总数一分不变**，变的是单次运行的 N（v2 10,000→8,000，
# v1 1,000→800，archiveii 1,000→100）。这一点必须写进表里 —— 它改了方法的
# 单次预算，虽然没改总预算。
#
# 入参：BENCH N_REPEATS（重切后的每份候选数）
set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
BENCH=${BENCH:?要 BENCH}
N_REPEATS=${N_REPEATS:?要 N_REPEATS}
N_SEEDS=${N_SEEDS:-10}
FLAVOR=${FLAVOR:-slrl}
SRC=$ROOT/results/campaignV2/lm/full_${FLAVOR}_${BENCH}_decode.jsonl
STEM=$ROOT/results/campaignV2/lm/topk10_${FLAVOR}_${BENCH}

echo "host=$(hostname) bench=$BENCH N=$N_REPEATS seeds=$N_SEEDS cpus=$SLURM_CPUS_PER_TASK"
echo "解码源: $SRC"
[ -f "$SRC" ] || { echo "FATAL: 解码文件不在"; exit 3; }

module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1

# 覆盖检查：每题候选数必须正好 N_REPEATS × N_SEEDS，题号集合完整。
conda activate rnad_eval || exit 2
python3 -I - "$BENCH" "$((N_REPEATS * N_SEEDS))" "$SRC" <<'PY' || exit 4
import json, sys, collections
sys.path.insert(0, "/path/to/RNA/harness")
from lm_select import BENCHES
bench, want, src = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ids = {json.loads(l)["id"] for l in
       open("/path/to/RNA/" + BENCHES[bench]) if l.strip()}
c = collections.Counter()
for l in open(src):
    l = l.strip()
    if l:
        c[json.loads(l)["id"]] += 1
bad = {i: c.get(i, 0) for i in ids if c.get(i, 0) != want}
print(f"[cover] 题 {len(ids)}，每题应有 {want} 条；不符的 {len(bad)} 题")
if bad:
    for i, n in list(bad.items())[:10]:
        print(f"  id={i} 实有 {n}")
    raise SystemExit(5)
print("[cover] ✅ 覆盖完整")
PY

# 选择步在 rnad_lm 里跑（和权威 8-block 批次同一个 env，保证候选折叠口径一致）。
# ⚠️ 不要在这个 env 里 pip 任何东西 —— 已发表的 LM baseline 数字是在它里面产出的。
conda activate rnad_lm || exit 2
GEN_V=$(python -c "import RNA;print(RNA.__version__)" 2>/dev/null)
echo "选择步 ViennaRNA=$GEN_V（生成侧口径，按 campaign_spec v2 §3 允许各方法用各自版本）"
RNA_ALLOW_VERSION="$GEN_V" \
python -u -I harness/lm_select.py --decode "$SRC" --bench "$BENCH" \
    --n-repeats "$N_REPEATS" --n-seeds "$N_SEEDS" --flavor "$FLAVOR" \
    --procs "${SLURM_CPUS_PER_TASK:-16}" --out "${STEM}.jsonl" || exit $?

# 权威重验证永远在 rnad_eval（ViennaRNA 2.8.0），不放开版本钉死。
conda deactivate 2>/dev/null
conda activate rnad_eval || exit 2
python -u -I harness/verify.py --in "${STEM}.jsonl" --out "${STEM}.verified.jsonl" \
    --provenance "${STEM}.provenance.json"
echo "end=$(date)"
