#!/bin/bash
# seed 这条平凡构造在五个 benchmark 和 RL 训练池上的命中率，外加它和模型解出的题求交集。
# 起因：seed 在 dev 池零模型命中 14/24（58%），而 2B+seed 只有 8/48 episode ——
# 模型比直接交 seed 还差。那么训练池是不是太容易、训练分布和评测分布差多远，
# 必须量出来。
#SBATCH --job-name=rna_seedpool3
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/127_seedpool3_%j.out
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
echo "host=$(hostname) start=$(date)"
module load conda >/dev/null 2>&1
/path/to/.conda/envs/rnad_eval/bin/python -I harness/seed_vs_pool.py --pool-limit 800
echo "rc=$?"
echo "DONE_MARKER_125 end=$(date)"
