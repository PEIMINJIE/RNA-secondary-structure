#!/bin/bash
#SBATCH --job-name=rna_eta
#SBATCH --output=/path/to/RNA/logs/64_eta_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --exclude=c0706a-s23

# k=50 全量（#2）的剩余时间估算。只读已有结果，1 核 10 分钟 —— 短作业回填快，
# 不跟那 119 个 32 核任务抢。
set -uo pipefail
export TMPDIR=/tmp
ROOT=/path/to/RNA
cd "$ROOT" || exit 1
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 2
python -u -I harness/eta_k50.py
echo "rc=$?"
