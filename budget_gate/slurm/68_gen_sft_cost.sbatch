#!/bin/bash
#SBATCH --job-name=rna_sftcost
#SBATCH --output=/path/to/RNA/logs/68_gen_sft_cost_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --exclude=c0706a-s23

# gen_sft 的真实成本标定。单核 —— 要的是干净的单次折叠单价，
# 并行效率另算（shard 之间零通信，墙钟 = 核时 ÷ 核数）。
set -uo pipefail
export TMPDIR=/tmp
export OMP_NUM_THREADS=1      # 单价测量不要让 ViennaRNA 自己开线程
cd /path/to/RNA || exit 1
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 2
python -u -I harness/gen_sft_cost.py --n 400 --cores 540
echo "rc=$?"
