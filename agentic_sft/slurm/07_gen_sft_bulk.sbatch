#!/bin/bash
#SBATCH --job-name=rna_gensft
#SBATCH --output=/path/to/RNA/logs/07_gensft_%A_%a.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1500M
#SBATCH --time=02:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH --array=0-539

# handoff §3 的全量 SFT 轨迹生成。shard 数 = 核数（§3.4：shard 间零通信）。
#
# 规模是按**实测**定的，不是按 handoff 的估算：
#   handoff §3.4 估 1000 万条 = 100 核时（540 核约 1 小时）。
#   gen_sft_cost.py 实测**只有均匀随机那一路**就是 468 核时（4.7×）。
#   本脚本用的是三路混合（§3.2 的 70/20/10），pilot 实测 **1.10 s/条**
#   —— 真实靶标与文法靶标要先解一遍，而解不出的那 18% 每条烧掉 400 次折叠，
#   占总折叠的 94%。按 1.10 s/条算，1000 万条 = 3,053 核时 = 540 核上 5.7 小时。
#   今晚（01:50 起、08:00 前要腾资源）装不下，所以本批取 **540 × 3,500 ≈ 189 万条**，
#   墙钟上限 90 分钟（--time-budget-sec 5400，到点干净收尾并写 stats）。
#   1000 万条的全量是白天的事，成本按 3,053 核时报，不要再引用 100 核时那个数。
#
# --balance-difficulty：§3.3(f) 要求按 n_pairs/length 分层均衡。pilot 里第 5 层占了
#   77/150，不均衡；打开它会多丢一些样本（成本上升），但几何均值指标奖励难题，值得。

set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1

SH=$(printf "%04d" "${SLURM_ARRAY_TASK_ID}")
OUT=$ROOT/data/sft/shard_${SH}.jsonl.gz
mkdir -p "$ROOT/data/sft"

if [ -s "$OUT" ]; then
  echo "SKIP shard $SH（已存在 $(stat -c%s "$OUT") 字节）"; exit 0
fi

module load conda >/dev/null 2>&1 || true
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 1

echo "host=$(hostname) shard=$SH job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} start=$(date)"

python -I harness/gen_sft.py \
    --n 3500 \
    --shard "${SLURM_ARRAY_TASK_ID}" --n-shards 540 \
    --seed 1234 \
    --source mix \
    --max-solver-folds 400 \
    --monotone-frac 0.8 \
    --n-prompt-variants 100000 \
    --balance-difficulty --balance-slack 2.0 \
    --time-budget-sec 5400 \
    --out "$OUT" \
    --stats-out "$ROOT/data/sft/shard_${SH}.stats.json"
rc=$?
echo "rc=$rc  end=$(date)"
[ -s "$OUT" ] && echo "落盘 $(stat -c%s "$OUT") 字节"
exit $rc
