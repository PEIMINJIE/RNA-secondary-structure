#!/bin/bash
#SBATCH --job-name=rna_tanchk
#SBATCH --output=/path/to/RNA/logs/66_taneda_loopcheck_%j.out
#SBATCH --partition=hpg-default
#SBATCH --qos=YOUR_BURST_QOS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --exclude=c0706a-s23

# 核实「rf29 第 16/23 行内环超 MAXLOOP」—— HANDOVER §3 的三条待定事项都压在它上面。
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/RNA || exit 1
module load conda >/dev/null 2>&1
eval "$(conda shell.bash hook)" || exit 1
conda activate rnad_eval || exit 2
python -u -I harness/taneda_loopcheck.py
echo "rc=$?"
