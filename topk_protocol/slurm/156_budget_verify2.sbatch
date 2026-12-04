#!/bin/bash
# 独立核验 DesiRNA 更正后的折叠预算列（不走 topk_eval.py，自己的加载器 + 列定义）。
# 同时量出「缺 shared 的格有多少」—— ArchiveII 的字段是混用的，
# 那一列只能作为下界报，必须有数支撑这句话。
#SBATCH --job-name=rna_budver2
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --partition=hpg-default
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --exclude=c0706a-s23
#SBATCH -o /path/to/RNA/logs/156_budver2_%j.out
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
echo "host=$(hostname) start=$(date)"
module load conda >/dev/null 2>&1
/path/to/.conda/envs/rnad_eval/bin/python -I -u harness/desirna_budget_verify.py
echo "rc=$?"
echo "DONE_MARKER_155 end=$(date)"
