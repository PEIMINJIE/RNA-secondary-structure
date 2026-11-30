#!/bin/bash
#SBATCH --job-name=rna_gentopup
#SBATCH --output=/path/to/RNA/logs/08_gentopup_%A_%a.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1500M
#SBATCH --time=01:30:00
#SBATCH --exclude=c0706a-s23
#SBATCH --array=0-539

# 补 §3.2 的 70/20/10 配比。
#
# 为什么要补：07 那批实测配比是 **89 / 9 / 2**，不是请求的 70/20/10。原因不是抽样写错，
# 而是**真实靶标与文法靶标大多解不出来**：实测解出率 real 33% / grammar 17%
# （作业 53480282；同一探针还证明我们的爬山比 ViennaRNA 自带 inverse_fold 更值：
#  real 4/12@1.86s vs 1/12@8.14s）。ArchiveII 的共识结构有相当一部分根本不是
# 任何序列的 MFE 结构，所以这不是预算问题，加预算也补不上。
#
# 修法（--real-fallback）：解不出时**不丢**，改用"最好那条序列自己的 MFE"当靶标。
# bpd=0 由构造保证，而它离原始共识结构只有 relaxed_from_bpd 的距离，所以仍带着
# 真实结构的分支复杂度（§3.2 要的正是这个）。已经花掉的折叠于是变成可用数据，
# 而不是 94% 的折叠都浪费在失败上。
# ⚠️ 这批的 target_source 带 `_relaxed` 后缀 —— 报告里**不可以**把它说成"真实靶标"。
#
# 目标量（按 07 批实测 ≈1.18M、85.4/10.2/4.4 推）：real 补 ~31 万、grammar 补 ~20 万。
#
# ⚠️ **本批不开 --balance-difficulty**。07 批开了，实测代价是：54.3 万次尝试里
# 丢掉 25.3 万（46.6%）只因为分层超额，单条成本从 pilot 的 1.10 s 涨到 **2.53 s**（2.3×），
# 540 个 shard 全部撞上 90 分钟墙钟、一个都没跑到 n=3500（实际产出 ≈118 万条而非 189 万）。
# §3.3(f) 的难度均衡**应该在训练取样时做**（加权采样 / 分层子采样），
# 那是零成本的；用拒绝采样在生成侧做，等于拿折叠调用去换一个取样器能免费做到的事。

set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1

TID=${SLURM_ARRAY_TASK_ID}
if [ "$TID" -lt 270 ]; then
  SRC=real_archiveii; N=1150
else
  SRC=synthetic_grammar; N=740
fi
SH=$((1000 + TID))
OUT=$ROOT/data/sft_topup/shard_${SH}_${SRC}.jsonl.gz
mkdir -p "$ROOT/data/sft_topup"
[ -s "$OUT" ] && { echo "SKIP $SH"; exit 0; }

module load conda >/dev/null 2>&1 || true
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 1
echo "host=$(hostname) shard=$SH src=$SRC n=$N start=$(date)"

python -I harness/gen_sft.py \
    --n "$N" --shard "$SH" --n-shards 540 --seed 5678 \
    --source "$SRC" --real-fallback \
    --max-solver-folds 400 --monotone-frac 0.8 \
    --n-prompt-variants 100000 \
    --time-budget-sec 3000 \
    --out "$OUT" \
    --stats-out "$ROOT/data/sft_topup/shard_${SH}_${SRC}.stats.json"
rc=$?
echo "rc=$rc end=$(date)"
exit $rc
