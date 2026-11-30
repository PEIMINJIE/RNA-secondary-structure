#!/bin/bash
#SBATCH --job-name=rna_sdb0s
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --array=0-15
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --exclude=c0706a-s23
#SBATCH --no-requeue
#SBATCH --output=/path/to/RNA/logs/83_sd_b0_seeds_%A_%a.out
#
# SamplingDesign 的 B=0 / B=k 左端点，跑 campaign 用的全部 16 个 seed（0–15），
# 这样才能和 campaign 的 17.6 ± 0.7（Rfam-Taneda 29 题，16 seed）做**配对比较**。
#
# 为什么要补这 16 个 seed：单 seed 试点（作业 53310751，seed=1）测到
#   B=0  13/29、B=10 16/29，而 campaign seed=1 也是 16/29，**题集逐题相同**。
# 但 campaign 的单 seed 范围是 16–19，seed=1 正好落在下界，所以单 seed 无法区分
#   「梯度没用」和「seed=1 恰好是梯度没起作用的那个 seed」。
#
# 成本：单 seed 实测 4,392 s 单线程 → 16 个 seed 并行 ≈ 73 min 墙钟、19.5 核时。
#
# 注意：每个 task 单线程（--num_threads 1 由 sd_init_b0.py 固定传入），
# 而 campaign 跑的是 32 线程。线程数只改墙钟，不改折叠次数，也不改初始化
# （init=targeted 只吃 RNG）—— 但两边线程数不同这件事要在报告里写明。

set -euo pipefail
export TMPDIR=/tmp

cd /path/to/RNA
module load conda
conda activate rnad_eval

SEED=${SLURM_ARRAY_TASK_ID}
OUT=results/sd_firsthit/b0_init_taneda29_seed${SEED}.json
mkdir -p results/sd_firsthit

echo "seed=${SEED}  host=$(hostname)  start=$(date)"
t0=$SECONDS
python3 -u harness/sd_init_b0.py \
    --bench taneda29 --seed "${SEED}" --best-k 10 \
    --timeout 1200 --out "${OUT}"
rc=$?
echo "[timing] seed=${SEED} 总 $((SECONDS - t0)) s  rc=${rc}"
echo "end=$(date)"
exit $rc
