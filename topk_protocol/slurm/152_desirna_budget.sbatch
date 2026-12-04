#!/bin/bash
# DesiRNA 的折叠预算该读哪个字段 —— 交付出去的 table_s7 在四个 benchmark 上
# 都报 800，查清这是「方法固定折叠 N 次」还是「我们读的字段漏计」。
#SBATCH --job-name=rna_dsrbud
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/152_dsrbud_%j.out
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
echo "host=$(hostname) start=$(date)"
module load conda >/dev/null 2>&1
/path/to/.conda/envs/rnad_eval/bin/python -I -u harness/desirna_budget_audit.py
echo "rc=$?"
echo "DONE_MARKER_152 end=$(date)"
