#!/bin/bash
# 验死 reward 的第二个退化最优（不作为）。CPU，不碰模型。
#SBATCH --job-name=rna_inact2
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/144_inact2_%j.out
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
echo "host=$(hostname) start=$(date)"
module load conda >/dev/null 2>&1
/path/to/.conda/envs/rnad_eval/bin/python -I -u _scratch/reward_inaction_check.py
echo "rc=$?"
echo "DONE_MARKER_143 end=$(date)"
